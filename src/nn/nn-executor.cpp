#include <climits>
#include <cassert>
#include <cstring>
#include <immintrin.h>
#include <algorithm>
#include <string>
#include <vector>

#include "nn-executor.hpp"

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
    }

    steps.shrink_to_fit();

    context.nThreads = netExecution->nThreads;
    context.synchronizer = synchronizer;
    context.nSteps = (NnUint)steps.size();
    if (nodeConfig->nMainSegments == 0u)
        mainEndStep = context.nSteps;
    context.steps = steps.data();
    if (benchmark)
        context.timer = new Timer();
    else
        context.timer = nullptr;
    context.stepTime = new unsigned long long[context.nSteps]();

    context.generation.store(0u);
    context.finishedWorkers.store(0u);
    context.shutdown = false;
    threads = new NnExecutorThread[netExecution->nThreads];
    for (NnUint threadIndex = 0; threadIndex < netExecution->nThreads; threadIndex++) {
        NnExecutorThread *thread = &threads[threadIndex];
        thread->threadIndex = threadIndex;
        thread->context = &context;
    }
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
        try {
            executeStep(step, nThreads, thread, context);
        } catch (const std::runtime_error &e) {
            context->isAlive.store(false);
            printf("🚨 Execution error: %s\n", e.what());
            break;
        }

        NnUint currentCount = context->doneThreadCount.fetch_add(1);
        if (currentCount == doneCount) {
            if (step->type == STEP_EXECUTE_OP)
                step->segment->afterForward(step->arg0, context->batchSize);
            if (context->timer != nullptr) {
                NnUint time = context->timer->elapsedMicroseconds();
                context->totalTime[step->type] += time;
                context->stepTime[currentStepIndex] += time;
                context->timer->reset();
            }

            context->doneThreadCount.store(0);
            NnUint nextStepIndex = currentStepIndex + 1u;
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

#define WORKER_SPIN_ITERATIONS 200000u

static void workerLoop(NnExecutorThread *thread) {
    NnExecutorContext *context = thread->context;
    NnUint seen = 0u;
    for (;;) {
        NnUint spins = 0u;
        while (context->generation.load(std::memory_order_acquire) == seen && spins < WORKER_SPIN_ITERATIONS) {
            cpuRelax();
            spins++;
        }
        if (context->generation.load(std::memory_order_acquire) == seen) {
            std::unique_lock<std::mutex> lock(context->mutex);
            context->cond.wait(lock, [&] { return context->generation.load() != seen; });
        }
        seen = context->generation.load(std::memory_order_acquire);
        if (context->shutdown)
            return;
        runSteps(thread);
        context->finishedWorkers.fetch_add(1u, std::memory_order_release);
    }
}

void NnExecutor::forward(NnUint program) {
    assert(netExecution->batchSize > 0);
    if (program == 0u) {
        context.stepEnd = mainEndStep;
        context.jumpFrom = UINT_MAX;
        context.jumpTo = 0u;
    } else {
        if (program != 1u || mainEndStep == context.nSteps)
            throw NnExecutorException("This graph has no draft program");
        context.stepEnd = context.nSteps;
        context.jumpFrom = startEndStep;
        context.jumpTo = mainEndStep;
    }

    NnUint nThreads = netExecution->nThreads;
    context.isAlive.exchange(true);
    context.currentStepIndex.exchange(0);
    context.doneThreadCount.exchange(0);
    context.batchSize = netExecution->batchSize;

    if (context.timer != nullptr) {
        std::memset(context.totalTime, 0, sizeof(context.totalTime));
        context.timer->reset();
    }

    context.finishedWorkers.store(0u);
    {
        std::lock_guard<std::mutex> lock(context.mutex);
        context.generation.fetch_add(1u, std::memory_order_release);
    }
    context.cond.notify_all();
    runSteps(&threads[0]);
    while (context.finishedWorkers.load(std::memory_order_acquire) != nThreads - 1u)
        cpuRelax();

    if (!context.isAlive.load())
        throw NnExecutorException("Execution failed in one of the threads");
}

void NnExecutor::printStepTimes(NnUint nForwards) {
    std::vector<std::pair<std::string, unsigned long long>> byName;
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
