#include <cstdlib>
#include <climits>
#include <cassert>
#include <cstring>
#include <immintrin.h>
#include <x86intrin.h>
#include <chrono>
#include <algorithm>
#include <string>
#include <vector>

#include "nn-executor.hpp"
#include "nn-cpu-ops.hpp"
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

// DLLAMA_PIN="0-15,22-37": executor thread i runs on the i-th CPU of the list. Ops split their work by thread
// index, so a fixed thread -> core map keeps every core on the same part of the weights (and in its socket's cache).
static std::vector<int> parsePinList() {
    std::vector<int> cpus;
    const char *env = std::getenv("DLLAMA_PIN");
    if (env == nullptr) return cpus;
    const char *c = env;
    while (*c != '\0') {
        char *end;
        long a = std::strtol(c, &end, 10);
        if (end == c) break;
        long b = a;
        if (*end == '-') {
            c = end + 1;
            b = std::strtol(c, &end, 10);
        }
        for (long i = a; i <= b; i++) cpus.push_back((int)i);
        c = *end == ',' ? end + 1 : end;
        if (*end != ',' ) break;
    }
    return cpus;
}

static void pinCurrentThread(NnUint threadIndex) {
#if defined(__linux__)
    static const std::vector<int> cpus = parsePinList();
    if (threadIndex >= cpus.size()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpus[threadIndex], &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
}


static void workerLoop(NnExecutorThread *thread);

void NnFakeNodeSynchronizer::sync(NnUint segmentIndex, NnUint nThreads, NnUint threadIndex) {
    // Nothing
}

NnNetExecution::NnNetExecution(NnUint nThreads, NnNetConfig *netConfig) {
    this->nThreads = nThreads;
    this->nBatches = netConfig->nBatches;
    this->nPipes = netConfig->nPipes;
    this->batchSize = 0; // This value must be overwritten before calling forward

    pipes = new NnByte *[netConfig->nPipes];
    for (NnUint pipeIndex = 0; pipeIndex < netConfig->nPipes; pipeIndex++) {
        NnPipeConfig *pipeConfig = &netConfig->pipes[pipeIndex];
        NnByte *pipe = new NnByte[pipeConfig->size.nBytes];
        std::memset(pipe, 0, pipeConfig->size.nBytes);
        pipes[pipeIndex] = pipe;
    }
}

NnNetExecution::~NnNetExecution() {
    for (NnUint pipeIndex = 0; pipeIndex < nPipes; pipeIndex++)
        delete[] pipes[pipeIndex];
    delete[] pipes;
}

void NnNetExecution::setBatchSize(NnUint batchSize) {
    assert(batchSize <= nBatches);
    this->batchSize = batchSize;
}

NnExecutorDevice::NnExecutorDevice(NnDevice *device, int segmentFrom, int segmentTo) {
    this->device = std::unique_ptr<NnDevice>(device);
    this->segmentFrom = segmentFrom;
    this->segmentTo = segmentTo;
}

NnExecutorException::NnExecutorException(const std::string message)
    : std::runtime_error(message) 
{}

NnExecutor::NnExecutor(NnNetConfig *netConfig, NnNodeConfig *nodeConfig, std::vector<NnExecutorDevice> *devices, NnNetExecution *netExecution, NnNodeSynchronizer *synchronizer, bool benchmark)
    : segments(nodeConfig->nSegments), steps()
{
    NnUint maxNThreads = 0;
    for (NnExecutorDevice &d : *devices) {
        if (d.device->maxNThreads() > maxNThreads)
            maxNThreads = d.device->maxNThreads();
    }
    if (netExecution->nThreads > maxNThreads)
        throw std::invalid_argument("This configuration supports max " + std::to_string(maxNThreads) + " threads");

    this->netExecution = netExecution;
    this->nodeConfig = nodeConfig;

    bool useSynchronizer = netConfig->nNodes > 1;
    startEndStep = 0u;
    mainEndStep = 0u;
    program2StartStep = 0u;
    yocoEndStep = 0u;
    for (const auto &d : *devices)
        devicePtrs.push_back(d.device.get());
    for (NnUint segmentIndex = 0; segmentIndex < nodeConfig->nSegments; segmentIndex++) {
        NnDevice *device = nullptr;
        for (NnExecutorDevice &d : *devices) {
            if (
                (d.segmentFrom == -1 && d.segmentTo == -1) ||
                (segmentIndex >= d.segmentFrom && segmentIndex <= d.segmentTo)
            ) {
                device = d.device.get();
                break;
            }
        }
        if (device == nullptr)
            throw std::invalid_argument("Cannot locate device for segment " + std::to_string(segmentIndex));

        NnSegmentConfig *segmentConfig = &nodeConfig->segments[segmentIndex];
        if (segmentConfig->nOps > 0) {
            NnDeviceSegment *segment = device->createSegment(segmentIndex);
            segments[segmentIndex] = std::unique_ptr<NnDeviceSegment>(segment);

            for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++)
                steps.push_back(NnExecutorStep{ STEP_EXECUTE_OP, segment, opIndex, &segmentConfig->ops[opIndex] });
        }
        if (useSynchronizer && segmentConfig->nSyncs > 0)
            steps.push_back(NnExecutorStep{ STEP_SYNC_NODES, nullptr, segmentIndex, nullptr });
        if (segmentIndex == 0u)
            startEndStep = (NnUint)steps.size();
        if (segmentIndex + 1u == nodeConfig->nMainSegments)
            mainEndStep = (NnUint)steps.size();
        if (nodeConfig->nProgram2StartSegment > 0u && segmentIndex + 1u == nodeConfig->nProgram2StartSegment)
            program2StartStep = (NnUint)steps.size();
        if (nodeConfig->nYocoPrefillEndSegment > 0u && segmentIndex + 1u == nodeConfig->nYocoPrefillEndSegment)
            yocoEndStep = (NnUint)steps.size();
    }

    steps.shrink_to_fit();

    // Step fusion. Every step ends in a barrier over all threads (about 1 us), which is more than a cast or a norm
    // of one row costs. Chains of such ops are run by thread 0 alone in a single step when the batch is small, and
    // runs of matmuls that do not read each other's output share one step. DLLAMA_FUSE=0 turns both off.
    {
        const char *fuseEnv = std::getenv("DLLAMA_FUSE");
        const bool fuse = !(fuseEnv != nullptr && fuseEnv[0] == '0');
        const char *batchEnv = std::getenv("DLLAMA_FUSE_BATCH");
        const char *tailEnv = std::getenv("DLLAMA_FUSE_TAIL");
        context.fuseTail = fuse && tailEnv != nullptr && tailEnv[0] == '1'; // opt-in: measured no gain
        context.fuseMaxBatch = fuse ? (batchEnv != nullptr ? (NnUint)std::atoi(batchEnv) : 16u) : 0u;
        auto isTiny = [](const NnExecutorStep &s) {
            if (s.type != STEP_EXECUTE_OP) return false;
            switch (s.opConfig->code) {
                case OP_MERGE_ADD: case OP_EMBEDDING: case OP_INV_RMS: case OP_RMS_NORM: case OP_ROPE: case OP_GELU:
                case OP_SILU: case OP_MUL: case OP_SCALE: case OP_CAST: case OP_SHIFT:
                case OP_SCALE_SILU: case OP_SIGMOID:
                case OP_PARTIAL_ROPE: case OP_MOE_GATE: case OP_SHARED_GATE_SCALE:
                    return true;
                default:
                    return false;
            }
        };
        auto same = [](const NnPointerConfig &a, const NnPointerConfig &b) { return a.source == b.source && a.pointerIndex == b.pointerIndex; };
        const NnUint n = (NnUint)steps.size();
        for (NnUint i = n; i-- > 0u;) {
            NnExecutorStep &s = steps[i];
            s.serialLen = 1u;
            s.parallelLen = 1u;
            s.tiny = isTiny(s);
            const bool hasP2 = program2StartStep > 0u;
            const bool hasYoco = yocoEndStep > 0u;
            s.entry = i == 0u || i == startEndStep || i == mainEndStep || (hasP2 && i == program2StartStep) || (hasYoco && i == yocoEndStep);
            const bool nextIsEntry = i + 1u == n || i + 1u == startEndStep || i + 1u == mainEndStep || (hasP2 && i + 1u == program2StartStep) || (hasYoco && i + 1u == yocoEndStep);
            if (!fuse || nextIsEntry || s.type != STEP_EXECUTE_OP) continue;
            if (isTiny(s) && isTiny(steps[i + 1u]))
                s.serialLen = 1u + steps[i + 1u].serialLen;
            if (s.opConfig->code == OP_MATMUL && steps[i + 1u].type == STEP_EXECUTE_OP && steps[i + 1u].opConfig->code == OP_MATMUL) {
                // the group that starts at i+1 can be extended by i if nothing in it touches i's output or feeds i
                bool independent = !same(s.opConfig->input, s.opConfig->output);
                for (NnUint k = 1u; independent && k <= steps[i + 1u].parallelLen; k++) {
                    const NnOpConfig *o = steps[i + k].opConfig;
                    independent = !same(o->input, s.opConfig->output) && !same(o->output, s.opConfig->output) && !same(o->output, s.opConfig->input);
                }
                if (independent) s.parallelLen = 1u + steps[i + 1u].parallelLen;
            }
        }
    }

    context.nThreads = netExecution->nThreads;
    context.synchronizer = synchronizer;
    context.nSteps = (NnUint)steps.size();
    if (nodeConfig->nMainSegments == 0u)
        mainEndStep = context.nSteps;
    context.steps = steps.data();
    const bool noStepTimer = std::getenv("DLLAMA_NO_STEP_TIMER") != nullptr && std::getenv("DLLAMA_NO_STEP_TIMER")[0] == '1';
    if (benchmark && !noStepTimer)
        context.timer = new Timer();
    else
        context.timer = nullptr;
    context.stepTime = new unsigned long long[context.nSteps]();
    context.threadStats = std::getenv("DLLAMA_THREAD_STATS") != nullptr;
    context.statLatency = new std::atomic<unsigned long long>[context.nSteps]();
    context.statWork = new std::atomic<unsigned long long>[context.nSteps]();
    context.statMaxWork = new std::atomic<unsigned long long>[context.nSteps]();
    context.statCount = new std::atomic<unsigned long long>[context.nSteps]();
    context.releaseTsc.store(0);

    context.generation.store(0u);
    context.finishedWorkers.store(0u);
    context.sleepingWorkers.store(0u);
    context.shutdown = false;
    threads = new NnExecutorThread[netExecution->nThreads];
    for (NnUint threadIndex = 0; threadIndex < netExecution->nThreads; threadIndex++) {
        NnExecutorThread *thread = &threads[threadIndex];
        thread->threadIndex = threadIndex;
        thread->context = &context;
    }
    // Do NOT pin main thread here: child threads spawned during weight load/repack would inherit a 1-core mask!
    // Thread 0 is pinned lazily on the first forward() call instead.
    for (NnUint threadIndex = 1; threadIndex < netExecution->nThreads; threadIndex++)
        threads[threadIndex].handler = std::thread(workerLoop, &threads[threadIndex]);
}

NnExecutor::~NnExecutor() {
    {
        std::lock_guard<std::mutex> lock(context.mutex);
        context.shutdown = true;
        context.generation.fetch_add(1u);
    }
    context.cond.notify_all();
    for (NnUint threadIndex = 1; threadIndex < context.nThreads; threadIndex++)
        if (threads[threadIndex].handler.joinable())
            threads[threadIndex].handler.join();
    if (context.timer != nullptr)
        delete context.timer;
    delete[] context.stepTime;
    delete[] threads;
}

void NnExecutor::loadWeight(const char *name, NnUint opIndex, NnSize offset, NnSize nBytes, NnByte *weight) {
    // every op with this name and index gets the weight: a graph may run the same layer in two programs
    bool found = false;
    for (NnUint segmentIndex = 0; segmentIndex < nodeConfig->nSegments; segmentIndex++) {
        NnSegmentConfig *segmentConfig = &nodeConfig->segments[segmentIndex];
        for (NnUint i = 0; i < segmentConfig->nOps; i++) {
            NnOpConfig *opConfig = &segmentConfig->ops[i];
            if (opConfig->index == opIndex && opConfig->weightSize.nBytes > 0 && std::strcmp(opConfig->name, name) == 0) {
                NnDeviceSegment *segment = segments[segmentIndex].get();
                assert(segment != nullptr);
                segment->loadWeight(i, offset, nBytes, weight);
                found = true;
            }
        }
    }
    if (!found)
        throw std::invalid_argument("Cannot locate op by name: " + std::string(name));
}

bool NnExecutor::tryActivateWeightCache(unsigned long long rootModelKey) {
    if (devicePtrs.empty()) return false;
    std::vector<NnDeviceSegment *> rawSegs;
    rawSegs.reserve(segments.size());
    for (const auto &sp : segments) rawSegs.push_back(sp.get());
    for (NnDevice *d : devicePtrs) {
        if (!d->tryActivateWeightCache(rootModelKey, rawSegs))
            return false;
    }
    return true;
}

void NnExecutor::commitWeightCache(unsigned long long rootModelKey) {
    std::vector<NnDeviceSegment *> rawSegs;
    rawSegs.reserve(segments.size());
    for (const auto &sp : segments) rawSegs.push_back(sp.get());
    for (NnDevice *d : devicePtrs)
        d->commitWeightCache(rootModelKey, rawSegs);
}

void NnExecutor::invalidateWeightCache() {
    std::vector<NnDeviceSegment *> rawSegs;
    rawSegs.reserve(segments.size());
    for (const auto &sp : segments) rawSegs.push_back(sp.get());
    for (NnDevice *d : devicePtrs)
        d->invalidateWeightCache(rawSegs);
}

void NnExecutor::runCachedPostLoadHooks() {
    std::vector<NnDeviceSegment *> rawSegs;
    rawSegs.reserve(segments.size());
    for (const auto &sp : segments) rawSegs.push_back(sp.get());
    for (NnDevice *d : devicePtrs)
        d->runCachedPostLoadHooks(rawSegs);
}

inline void executeStep(NnExecutorStep *step, NnUint nThreads, NnExecutorThread *thread, NnExecutorContext *context) {
    if (step->type == STEP_EXECUTE_OP) {
        step->segment->forward(step->arg0, nThreads, thread->threadIndex, context->batchSize);
    } else if (step->type == STEP_SYNC_NODES) {
        context->synchronizer->sync(step->arg0, nThreads, thread->threadIndex);
    } else {
        throw std::invalid_argument("Unsupported step type");
    }
}

static inline void cpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

static void runSteps(NnExecutorThread *thread) {
    NnExecutorContext *context = thread->context;
    NnUint nThreads = context->nThreads;
    NnUint doneCount = nThreads - 1;

    while (context->isAlive.load()) {
        const unsigned int currentStepIndex = context->currentStepIndex.load();
        if (currentStepIndex == context->stepEnd)
            break;

        NnExecutorStep *step = &context->steps[currentStepIndex];
        const bool isLeader = thread->threadIndex == 0u;
        const bool serial = context->fuseSerial && step->serialLen > 1u;
        NnUint groupLen = serial ? step->serialLen : step->parallelLen;
        bool fusedW13 = false;
        bool fusedSyncSerial = false;
        NnUint fusedQwen4Kind = 0u; // 1=HcNorm+Cast, 2=HcMix+Cast, 3=MoeMergeSum+MergeAdd+Cast
        // 1. Fuse [W1, W3, SILU, MUL, CAST(Q80)] (5-op Llama) or [W1, W3, SILU(fusedMul), CAST(Q80)] (4-op Qwen4/MoE)
        if (context->fuseSerial && !serial && step->parallelLen == 2u &&
            step[0].type == STEP_EXECUTE_OP) {
            if (currentStepIndex + 5u <= context->stepEnd &&
                step[2].type == STEP_EXECUTE_OP && step[3].type == STEP_EXECUTE_OP && step[4].type == STEP_EXECUTE_OP &&
                step[2].opConfig->code == OP_SILU && step[3].opConfig->code == OP_MUL &&
                step[4].opConfig->code == OP_CAST && !step[2].entry && !step[3].entry && !step[4].entry &&
                step[0].segment == step[4].segment && step[0].arg0 + 4u == step[4].arg0) {
                fusedW13 = true;
                groupLen = 5u;
            } else if (currentStepIndex + 4u <= context->stepEnd &&
                step[2].type == STEP_EXECUTE_OP && step[3].type == STEP_EXECUTE_OP &&
                step[2].opConfig->code == OP_SILU && step[3].opConfig->code == OP_CAST &&
                step[2].opConfig->config != nullptr &&
                ((const NnSiluOpCodeConfig *)step[2].opConfig->config)->fusedMulBufferIndexPlus1 > 0u &&
                !step[2].entry && !step[3].entry &&
                step[0].segment == step[3].segment && step[0].arg0 + 3u == step[3].arg0) {
                fusedW13 = true;
                groupLen = 4u;
            }
        }
        // 1b. Fuse Qwen4 parallel pairs/triples: [HC_NORM, CAST], [HC_MIX, CAST], [MERGE_SUM, MERGE_ADD, CAST]
        if (context->fuseSerial && !serial && !fusedW13 && step[0].type == STEP_EXECUTE_OP) {
            const NnOpCode c0 = step[0].opConfig->code;
            if ((c0 == OP_HC_NORM || c0 == OP_HC_MIX) &&
                currentStepIndex + 2u <= context->stepEnd &&
                step[1].type == STEP_EXECUTE_OP && step[1].opConfig->code == OP_CAST && !step[1].entry &&
                step[0].segment == step[1].segment && step[0].arg0 + 1u == step[1].arg0) {
                fusedQwen4Kind = (c0 == OP_HC_NORM) ? 1u : 2u;
                groupLen = 2u;
            } else if (c0 == OP_MERGE_SUM &&
                currentStepIndex + 3u <= context->stepEnd &&
                step[1].type == STEP_EXECUTE_OP && step[1].opConfig->code == OP_MERGE_ADD && !step[1].entry &&
                step[2].type == STEP_EXECUTE_OP && step[2].opConfig->code == OP_CAST && !step[2].entry &&
                step[0].segment == step[2].segment && step[0].arg0 + 2u == step[2].arg0) {
                fusedQwen4Kind = 3u;
                groupLen = 3u;
            } else if (c0 == OP_MATMUL &&
                currentStepIndex + 3u <= context->stepEnd &&
                step[1].type == STEP_EXECUTE_OP && step[1].opConfig->code == OP_MATMUL && !step[1].entry &&
                step[2].type == STEP_EXECUTE_OP && step[2].opConfig->code == OP_DSV4_SWIGLU_CLAMP && !step[2].entry &&
                step[0].segment == step[2].segment && step[0].arg0 + 2u == step[2].arg0) {
                fusedQwen4Kind = 4u;
                groupLen = 3u;
            }
        }
        // 1c. DSV4 Split-Half Compute-Comm Overlap + Fused W2/WoB+Cast (works for all batch sizes when fuse enabled!)
        if (context->fuseMaxBatch > 0u && !serial && !fusedW13 && fusedQwen4Kind == 0u && step[0].type == STEP_EXECUTE_OP) {
            const NnOpCode c0 = step[0].opConfig->code;
            if (c0 == OP_MATMUL &&
                currentStepIndex + 6u <= context->stepEnd &&
                step[1].type == STEP_EXECUTE_OP && step[1].opConfig->code == OP_MATMUL && !step[1].entry &&
                step[2].type == STEP_EXECUTE_OP && step[2].opConfig->code == OP_MERGE_SUM && !step[2].entry &&
                step[3].type == STEP_EXECUTE_OP && step[3].opConfig->code == OP_MERGE_ADD && !step[3].entry &&
                step[4].type == STEP_EXECUTE_OP && step[4].opConfig->code == OP_CAST && !step[4].entry &&
                step[5].type == STEP_SYNC_NODES && !step[5].entry &&
                step[0].segment == step[4].segment && step[0].arg0 + 4u == step[4].arg0 &&
                step[0].segment->canFuseDsv4FfnW2Cast(step[0].arg0)) {
                fusedQwen4Kind = 6u;
                groupLen = 6u;
            } else if (c0 == OP_MATMUL &&
                currentStepIndex + 3u <= context->stepEnd &&
                step[1].type == STEP_EXECUTE_OP && step[1].opConfig->code == OP_CAST && !step[1].entry &&
                step[2].type == STEP_SYNC_NODES && !step[2].entry &&
                step[0].segment == step[1].segment && step[0].arg0 + 1u == step[1].arg0 &&
                step[0].segment->canFuseDsv4WoBCast(step[0].arg0)) {
                fusedQwen4Kind = 5u;
                groupLen = 3u;
            } else if (c0 == OP_DSV4_HC_POST &&
                currentStepIndex + 3u <= context->stepEnd &&
                step[1].type == STEP_EXECUTE_OP && step[1].opConfig->code == OP_DSV4_HC_MIXES && !step[1].entry &&
                step[2].type == STEP_EXECUTE_OP && step[2].opConfig->code == OP_DSV4_HC_PRE_NORM_CAST && !step[2].entry &&
                step[0].segment == step[2].segment && step[0].arg0 + 2u == step[2].arg0 &&
                step[0].segment->canFuseDsv4HcPostMixPreNorm(step[0].arg0)) {
                fusedQwen4Kind = 7u;
                groupLen = 3u;
            }
        }
        // 2. Collapse local-board SYNC + following serial chain into 1 leader step (saves 25 barriers/tok!)
        if (context->fuseSerial && step->type == STEP_SYNC_NODES &&
            context->synchronizer->isSingleThreadSync() &&
            currentStepIndex + 1u < context->stepEnd &&
            step[1].type == STEP_EXECUTE_OP && step[1].tiny && !step[1].entry) {
            fusedSyncSerial = true;
            groupLen = 1u + step[1].serialLen;
        }
        // 3. Fold single tiny cast right after OP_MULTIHEAD_ATT (block_cast_y2) into the finishing thread (saves 12 barriers/tok!)
        NnUint tailLen = 0u;
        bool finishRunsTail = false;
        if (context->fuseSerial && !serial && !fusedW13 && !fusedSyncSerial && fusedQwen4Kind == 0u &&
            step->type == STEP_EXECUTE_OP && step->opConfig->code == OP_MULTIHEAD_ATT &&
            currentStepIndex + groupLen < context->stepEnd &&
            step[groupLen].type == STEP_EXECUTE_OP && step[groupLen].opConfig->code == OP_CAST &&
            step[groupLen].serialLen == 1u && !step[groupLen].entry) {
            tailLen = 1u;
            finishRunsTail = true;
        } else if (context->fuseSerial && !serial && !fusedW13 && !fusedSyncSerial && fusedQwen4Kind == 0u &&
            step->type == STEP_EXECUTE_OP && step->opConfig->code == OP_MATMUL &&
            currentStepIndex + groupLen < context->stepEnd &&
            step[groupLen].type == STEP_EXECUTE_OP && step[groupLen].opConfig->code == OP_SHARED_GATE_SCALE &&
            !step[groupLen].entry) {
            tailLen = 1u;
            finishRunsTail = true;
        } else if (context->fuseSerial && context->fuseTail && !serial && !fusedW13 && !fusedSyncSerial && fusedQwen4Kind == 0u &&
                   currentStepIndex + groupLen < context->stepEnd) {
            const NnExecutorStep *next = &step[groupLen];
            if (next->type == STEP_EXECUTE_OP && next->tiny && !next->entry)
                tailLen = next->serialLen;
        }
        const unsigned long long tsc0 = context->threadStats ? __rdtsc() : 0u;
        auto runSerialOps = [&](NnExecutorStep *base, NnUint len) {
            const bool fused = len == 4u &&
                base[0].opConfig->code == OP_MERGE_ADD && base[1].opConfig->code == OP_INV_RMS &&
                base[2].opConfig->code == OP_RMS_NORM && base[3].opConfig->code == OP_CAST &&
                base[0].segment == base[3].segment && base[0].arg0 + 3u == base[3].arg0 &&
                base[0].segment->forwardSerialChain(base[0].arg0, 4u, context->batchSize);
            if (!fused) {
                for (NnUint k = 0u; k < len; k++)
                    base[k].segment->forward(base[k].arg0, 1u, 0u, context->batchSize);
            }
        };
        try {
            if (fusedSyncSerial) {
                if (isLeader) {
                    context->synchronizer->sync(step[0].arg0, nThreads, 0u);
                    runSerialOps(&step[1], groupLen - 1u);
                }
            } else if (fusedW13) {
                if (!step[0].segment->forwardW13ActQ80(step[0].arg0, groupLen, nThreads, thread->threadIndex, context->batchSize)) {
                    // fallback: run [W1, W3] as a joint matmul group if possible (e.g. Qwen4 shared expert d0=64 on 16t)
                    if (!step[0].segment->forwardGroup(step[0].arg0, 2u, nThreads, thread->threadIndex, context->batchSize)) {
                        executeStep(&step[0], nThreads, thread, context);
                        executeStep(&step[1], nThreads, thread, context);
                    }
                    groupLen = 2u;
                }
            } else if (fusedQwen4Kind == 1u) {
                if (!step[0].segment->forwardHcNormCast(step[0].arg0, nThreads, thread->threadIndex, context->batchSize)) {
                    executeStep(&step[0], nThreads, thread, context);
                    groupLen = 1u;
                }
            } else if (fusedQwen4Kind == 2u) {
                if (!step[0].segment->forwardHcMixCast(step[0].arg0, nThreads, thread->threadIndex, context->batchSize)) {
                    executeStep(&step[0], nThreads, thread, context);
                    groupLen = 1u;
                }
            } else if (fusedQwen4Kind == 3u) {
                if (!step[0].segment->forwardMoeMergeAddCast(step[0].arg0, nThreads, thread->threadIndex, context->batchSize)) {
                    executeStep(&step[0], nThreads, thread, context);
                    groupLen = 1u;
                }
            } else if (fusedQwen4Kind == 4u) {
                if (!step[0].segment->forwardDsv4W13ClampQ80(step[0].arg0, nThreads, thread->threadIndex, context->batchSize)) {
                    executeStep(&step[0], nThreads, thread, context);
                    groupLen = 1u;
                }
            } else if (fusedQwen4Kind == 7u) {
                if (!step[0].segment->forwardDsv4HcPostMixPreNorm(step[0].arg0, nThreads, thread->threadIndex, context->batchSize)) {
                    executeStep(&step[0], nThreads, thread, context);
                    groupLen = 1u;
                }
            } else if (fusedQwen4Kind == 5u || fusedQwen4Kind == 6u) {
                const NnUint segIdx = step[groupLen - 1u].arg0;
                NnUint totalBlocks = 0u, half0 = 0u;
                const bool doSplit = context->synchronizer->canSplitPairedReduce(segIdx, context->batchSize, totalBlocks, half0);
                if (doSplit) {
                    if (fusedQwen4Kind == 5u)
                        step[0].segment->forwardDsv4WoBCastRange(step[0].arg0, nThreads, thread->threadIndex, context->batchSize, 0u, half0);
                    else
                        step[0].segment->forwardDsv4FfnW2CastRange(step[0].arg0, nThreads, thread->threadIndex, context->batchSize, 0u, half0);
                    context->splitBarrier.wait(nThreads);
                    if (isLeader)
                        context->synchronizer->startAsyncPairedReduceSub(segIdx, 0u, half0);
                    if (fusedQwen4Kind == 5u)
                        step[0].segment->forwardDsv4WoBCastRange(step[0].arg0, nThreads, thread->threadIndex, context->batchSize, half0, totalBlocks - half0);
                    else
                        step[0].segment->forwardDsv4FfnW2CastRange(step[0].arg0, nThreads, thread->threadIndex, context->batchSize, half0, totalBlocks - half0);
                    context->splitBarrier.wait(nThreads);
                    if (isLeader) {
                        const NnUint tSync0 = context->timer != nullptr ? context->timer->elapsedMicroseconds() : 0u;
                        context->synchronizer->waitAsyncPairedReduceSub();
                        context->synchronizer->startAsyncPairedReduceSub(segIdx, half0, totalBlocks - half0);
                        context->synchronizer->waitAsyncPairedReduceSub();
                        if (context->timer != nullptr) {
                            const NnUint tSync1 = context->timer->elapsedMicroseconds();
                            context->splitSyncTimeUs = (tSync1 >= tSync0) ? (tSync1 - tSync0) : 0u;
                            context->usedSplitSync = true;
                        }
                    }
                } else {
                    if (fusedQwen4Kind == 5u)
                        step[0].segment->forwardDsv4WoBCastRange(step[0].arg0, nThreads, thread->threadIndex, context->batchSize, 0u, 0u);
                    else
                        step[0].segment->forwardDsv4FfnW2CastRange(step[0].arg0, nThreads, thread->threadIndex, context->batchSize, 0u, 0u);
                    context->splitBarrier.wait(nThreads);
                    const NnUint tSync0 = (isLeader && context->timer != nullptr) ? context->timer->elapsedMicroseconds() : 0u;
                    context->synchronizer->sync(segIdx, nThreads, thread->threadIndex);
                    if (isLeader && context->timer != nullptr) {
                        const NnUint tSync1 = context->timer->elapsedMicroseconds();
                        context->splitSyncTimeUs = (tSync1 >= tSync0) ? (tSync1 - tSync0) : 0u;
                        context->usedSplitSync = true;
                    }
                }
            } else if (serial) {
                if (isLeader)
                    runSerialOps(step, groupLen);
            } else if (groupLen > 1u && step[0].type == STEP_EXECUTE_OP &&
                       step[0].segment == step[groupLen - 1u].segment &&
                       step[0].arg0 + groupLen - 1u == step[groupLen - 1u].arg0 &&
                       step[0].segment->forwardGroup(step[0].arg0, groupLen, nThreads, thread->threadIndex, context->batchSize)) {
                // handled jointly across the matmul group
            } else {
                for (NnUint k = 0u; k < groupLen; k++)
                    executeStep(&step[k], nThreads, thread, context);
            }
        } catch (const std::runtime_error &e) {
            context->isAlive.store(false);
            printf("🚨 Execution error: %s\n", e.what());
            break;
        }

        if (context->threadStats) {
            const unsigned long long tsc1 = __rdtsc(), released = context->releaseTsc.load(std::memory_order_relaxed);
            if ((!serial && !fusedSyncSerial) || isLeader) {
                const unsigned long long work = tsc1 - tsc0;
                context->statWork[currentStepIndex] += work;
                if (released != 0u && tsc0 > released) context->statLatency[currentStepIndex] += tsc0 - released;
                unsigned long long m = context->statMaxWork[currentStepIndex].load(std::memory_order_relaxed);
                while (work > m && !context->statMaxWork[currentStepIndex].compare_exchange_weak(m, work)) {}
            }
        }
        const NnUint totalLen = groupLen + tailLen;
        NnUint currentCount = context->doneThreadCount.fetch_add(1u, std::memory_order_acq_rel);
        bool finish = (tailLen == 0u || finishRunsTail) && currentCount == doneCount;
        if (finishRunsTail && finish) {
            // The last thread of attention already has y hot in its L1d cache -> quantize directly!
            try {
                for (NnUint k = groupLen; k < totalLen; k++)
                    step[k].segment->forward(step[k].arg0, 1u, 0u, context->batchSize);
            } catch (const std::runtime_error &e) {
                context->isAlive.store(false);
                printf("🚨 Execution error: %s\n", e.what());
                break;
            }
        } else if (tailLen > 0u && !finishRunsTail && isLeader) {
            while (context->doneThreadCount.load(std::memory_order_acquire) != nThreads && context->isAlive.load(std::memory_order_relaxed))
                cpuRelax();
            if (!context->isAlive.load())
                break;
            try {
                for (NnUint k = groupLen; k < totalLen; k++)
                    step[k].segment->forward(step[k].arg0, 1u, 0u, context->batchSize);
            } catch (const std::runtime_error &e) {
                context->isAlive.store(false);
                printf("🚨 Execution error: %s\n", e.what());
                break;
            }
            finish = true;
        }
        if (finish) {
            for (NnUint k = 0u; k < totalLen; k++)
                if (step[k].type == STEP_EXECUTE_OP)
                    step[k].segment->afterForward(step[k].arg0, context->batchSize);
            if (context->timer != nullptr) {
                NnUint time = context->timer->elapsedMicroseconds();
                if (context->usedSplitSync) {
                    const NnUint sUs = std::min(time, context->splitSyncTimeUs);
                    context->totalTime[STEP_SYNC_NODES] += sUs;
                    context->totalTime[STEP_EXECUTE_OP] += (time - sUs);
                    context->usedSplitSync = false;
                    context->splitSyncTimeUs = 0u;
                } else {
                    context->totalTime[step->type] += time;
                }
                context->stepTime[currentStepIndex] += time;
                context->timer->reset();
            }

            if (context->threadStats) {
                // the longest thread of this round goes into the count slot's partner: keep a running sum of maxima
                context->statCount[currentStepIndex] += 1u;
                context->statLatency[currentStepIndex] += 0u;
                context->releaseTsc.store(__rdtsc(), std::memory_order_relaxed);
            }
            context->doneThreadCount.store(0);
            NnUint nextStepIndex = currentStepIndex + totalLen;
            if (nextStepIndex == context->jumpFrom)
                nextStepIndex = context->jumpTo;
            context->currentStepIndex.store(nextStepIndex);
        } else {
            while (
                context->currentStepIndex.load(std::memory_order_acquire) == currentStepIndex &&
                context->isAlive.load(std::memory_order_relaxed)
            ) cpuRelax();
        }
    }
}

#define WORKER_SPIN_ITERATIONS 4000000u

static void workerLoop(NnExecutorThread *thread) {
    NnExecutorContext *context = thread->context;
    pinCurrentThread(thread->threadIndex);
    NnUint seen = 0u;
    for (;;) {
        NnUint spins = 0u;
        while (context->generation.load(std::memory_order_acquire) == seen && spins < WORKER_SPIN_ITERATIONS) {
            cpuRelax();
            spins++;
        }
        if (context->generation.load(std::memory_order_acquire) == seen) {
            std::unique_lock<std::mutex> lock(context->mutex);
            context->sleepingWorkers.fetch_add(1u, std::memory_order_seq_cst);
            context->cond.wait(lock, [&] { return context->generation.load(std::memory_order_seq_cst) != seen; });
            context->sleepingWorkers.fetch_sub(1u, std::memory_order_relaxed);
        }
        seen = context->generation.load(std::memory_order_acquire);
        if (context->shutdown)
            return;
        runSteps(thread);
        context->finishedWorkers.fetch_add(1u, std::memory_order_release);
    }
}

void NnExecutor::forward(NnUint program) {
    if (hasAsyncRepacksPending()) waitAllAsyncRepacks();
    static thread_local bool pinnedT0 = false;
    if (!pinnedT0) {
        pinCurrentThread(0u);
        pinnedT0 = true;
    }
    assert(netExecution->batchSize > 0);
    NnUint startStep = 0u;
    if (program == 0u) {
        context.stepEnd = mainEndStep;
        context.jumpFrom = UINT_MAX;
        context.jumpTo = 0u;
    } else if (program == 1u) {
        if (mainEndStep == context.nSteps)
            throw NnExecutorException("This graph has no draft program");
        if (program2StartStep > 0u) {
            startStep = mainEndStep;
            context.stepEnd = program2StartStep;
            context.jumpFrom = UINT_MAX;
            context.jumpTo = 0u;
        } else {
            context.stepEnd = context.nSteps;
            context.jumpFrom = startEndStep;
            context.jumpTo = mainEndStep;
        }
    } else if (program == 2u) {
        if (program2StartStep == 0u || program2StartStep >= context.nSteps)
            throw NnExecutorException("This graph has no program 2");
        startStep = program2StartStep;
        context.stepEnd = context.nSteps;
        context.jumpFrom = UINT_MAX;
        context.jumpTo = 0u;
    } else if (program == 3u) {
        if (yocoEndStep == 0u || yocoEndStep > mainEndStep)
            throw NnExecutorException("This graph has no YOCO prefill program");
        startStep = 0u;
        context.stepEnd = yocoEndStep;
        context.jumpFrom = UINT_MAX;
        context.jumpTo = 0u;
    } else {
        throw NnExecutorException("Unsupported program index");
    }

    NnUint nThreads = netExecution->nThreads;
    context.isAlive.store(true, std::memory_order_relaxed);
    context.currentStepIndex.store(startStep, std::memory_order_relaxed);
    context.doneThreadCount.store(0u, std::memory_order_relaxed);
    context.batchSize = netExecution->batchSize;
    context.fuseSerial = netExecution->batchSize <= context.fuseMaxBatch;
    context.splitSyncTimeUs = 0u;
    context.usedSplitSync = false;

    if (context.timer != nullptr) {
        std::memset(context.totalTime, 0, sizeof(context.totalTime));
        context.timer->reset();
    }

    context.finishedWorkers.store(0u, std::memory_order_relaxed);
    context.generation.fetch_add(1u, std::memory_order_seq_cst);
    if (context.sleepingWorkers.load(std::memory_order_seq_cst) > 0u) {
        std::lock_guard<std::mutex> lock(context.mutex);
        context.cond.notify_all();
    }
    runSteps(&threads[0]);
    while (context.finishedWorkers.load(std::memory_order_acquire) != nThreads - 1u)
        cpuRelax();

    if (!context.isAlive.load())
        throw NnExecutorException("Execution failed in one of the threads");
}

void NnExecutor::resetStepTimes() {
    for (NnUint i = 0; i < context.nSteps; i++) {
        context.stepTime[i] = 0;
        if (context.threadStats) {
            context.statCount[i].store(0, std::memory_order_relaxed);
            context.statLatency[i].store(0, std::memory_order_relaxed);
            context.statWork[i].store(0, std::memory_order_relaxed);
            context.statMaxWork[i].store(0, std::memory_order_relaxed);
        }
    }
}

void NnExecutor::printStepTimes(NnUint nForwards) {
    if (context.threadStats) {
        // ticks -> us with the TSC rate measured over the run so far
        static const unsigned long long tsc0 = __rdtsc();
        static const auto wall0 = std::chrono::steady_clock::now();
        struct Agg { std::string name; double latency, work, count; NnUint steps; };
        std::vector<Agg> aggs;
        for (NnUint i = 0; i < context.nSteps; i++) {
            const double c = (double)context.statCount[i].exchange(0);
            const double l = (double)context.statLatency[i].exchange(0), w = (double)context.statWork[i].exchange(0);
            context.statMaxWork[i].store(0);
            if (c == 0.0) continue;
            std::string name = steps[i].type == STEP_SYNC_NODES ? std::string("SYNC") : std::string(steps[i].opConfig->name);
            bool found = false;
            for (auto &a : aggs) if (a.name == name) { a.latency += l; a.work += w; a.count += c; a.steps++; found = true; break; }
            if (!found) aggs.push_back(Agg{name, l, w, c, 1u});
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - wall0).count();
        const double ticksPerUs = us > 1000.0 ? (double)(__rdtsc() - tsc0) / us : 2200.0;
        printf("THREADS (per step, us: avg start latency per thread, avg work per thread)");
        for (auto &a : aggs)
            printf(" | %s lat %.2f work %.2f", a.name.c_str(), a.latency / a.count / context.nThreads / ticksPerUs, a.work / a.count / context.nThreads / ticksPerUs);
        printf("\n");
    }
    std::vector<std::pair<std::string, unsigned long long>> byName;
    if (std::getenv("DLLAMA_STEP_DUMP")) {
        printf("STEPS");
        for (NnUint i = 0; i < context.nSteps && i < 64u; i++)
            printf(" | %s %.1f", steps[i].type == STEP_SYNC_NODES ? "SYNC" : steps[i].opConfig->name, (double)context.stepTime[i] / nForwards);
        printf("\n");
    }
    for (NnUint i = 0; i < context.nSteps; i++) {
        std::string name = steps[i].type == STEP_SYNC_NODES ? std::string("SYNC") : std::string(steps[i].opConfig->name);
        bool found = false;
        for (auto &p : byName) if (p.first == name) { p.second += context.stepTime[i]; found = true; break; }
        if (!found) byName.push_back(std::make_pair(name, context.stepTime[i]));
        context.stepTime[i] = 0;
    }
    std::sort(byName.begin(), byName.end(), [](const std::pair<std::string, unsigned long long> &a, const std::pair<std::string, unsigned long long> &b) { return a.second > b.second; });
    printf("⏱️ steps/forward %u |", context.nSteps);
    for (auto &p : byName) printf(" %s %.0f", p.first.c_str(), (double)p.second / nForwards);
    printf(" (us/token)\n");
    fflush(stdout);
}

NnUint NnExecutor::getTotalTime(NnExecutorStepType type) {
    assert((NnUint)type < N_STEP_TYPES);
    return context.totalTime[type];
}
