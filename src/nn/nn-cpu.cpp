#include "nn-cpu.hpp"
#include "nn-cpu-ops.hpp"
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#endif

#define DEBUG_CPU_OP_QUANTS false

#define BUFFER_ALIGNMENT 64

#if defined(__linux__)
#include <mutex>
#include <cstdlib>
#include <cstdio>
#include <sched.h>
#include <sys/syscall.h>
#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
#ifndef MAP_HUGE_1GB
#define MAP_HUGE_1GB (30 << MAP_HUGE_SHIFT)
#endif
static long localNumaFree1GbPages() {
    unsigned cpu = 0u, node = 0u;
    if (syscall(SYS_getcpu, &cpu, &node, nullptr) != 0)
        return 0;
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/hugepages/hugepages-1048576kB/free_hugepages", node);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    long n = 0;
    if (fscanf(f, "%ld", &n) != 1) n = 0;
    fclose(f);
    return n;
}
struct ThpArena {
    std::mutex mu;
    std::vector<std::pair<void *, NnSize>> slabs;
    NnByte *cur = nullptr;
    NnSize rem = 0;
    bool enabled;
    bool try1gb;
    NnUint slabs1gb = 0u;
    ThpArena() {
        const char *e = std::getenv("DLLAMA_NO_THP");
        enabled = !(e != nullptr && e[0] == '1');
        const char *h1 = std::getenv("DLLAMA_HUGEPAGE_1GB");
        try1gb = (h1 != nullptr && h1[0] == '1');
    }
    NnByte *alloc(NnSize size) {
        if (!enabled || size < 65536u) return nullptr;
        const NnSize aligned = (size + BUFFER_ALIGNMENT - 1u) & ~((NnSize)BUFFER_ALIGNMENT - 1u);
        std::lock_guard<std::mutex> lock(mu);
        if (aligned > rem) {
            bool got1gb = false;
#if defined(MAP_HUGETLB)
            if (try1gb) {
                const NnSize hp1g = (NnSize)1u << 30;
                const NnSize raw1g = ((aligned + hp1g - 1u) & ~(hp1g - 1u));
                const long needPages = (long)(raw1g >> 30);
                // Check local NUMA node free 1GB hugepages BEFORE mmap to prevent lazy SIGBUS under numactl --membind!
                if (localNumaFree1GbPages() >= needPages) {
                    void *p1g = mmap(nullptr, raw1g, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB, -1, 0);
                    if (p1g != MAP_FAILED) {
                        for (long pg = 0; pg < needPages; pg++)
                            ((volatile NnByte *)p1g)[(NnSize)pg << 30] = 0;
                        if (slabs1gb == 0u)
                            printf("🧠 Using 1 GB HugeTLB slabs for weight/buffer arena\n");
                        slabs1gb += (NnUint)needPages;
                        slabs.push_back(std::make_pair(p1g, raw1g));
                        cur = (NnByte *)p1g;
                        rem = raw1g;
                        got1gb = true;
                    }
                }
                if (!got1gb) {
                    if (slabs1gb > 0u)
                        printf("🧠 Allocated %u x 1 GB HugeTLB slabs on local NUMA node; spilling remainder to 2 MB THP\n", slabs1gb);
                    try1gb = false;
                }
            }
#endif
            if (!got1gb) {
                const NnSize hp = (NnSize)2u << 20;
                const NnSize slabMin = (NnSize)16u << 20;
                const NnSize rawSize = ((std::max(aligned, slabMin) + hp - 1u) & ~(hp - 1u));
                // Over-allocate by 2 MB so the usable base is guaranteed 2 MB aligned for THP
                void *p = mmap(nullptr, rawSize + hp, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p == MAP_FAILED) return nullptr;
                uintptr_t addr = (uintptr_t)p;
                uintptr_t alignedAddr = (addr + hp - 1u) & ~(hp - 1u);
                if (alignedAddr > addr) munmap(p, alignedAddr - addr);
                uintptr_t tail = (addr + rawSize + hp) - (alignedAddr + rawSize);
                if (tail > 0) munmap((void *)(alignedAddr + rawSize), tail);
                void *base = (void *)alignedAddr;
                madvise(base, rawSize, MADV_HUGEPAGE);
                mlock(base, rawSize);
                slabs.push_back(std::make_pair(base, rawSize));
                cur = (NnByte *)base;
                rem = rawSize;
            }
        }
        NnByte *out = cur;
        cur += aligned;
        rem -= aligned;
        return out;
    }
    bool owns(const void *ptr) {
        std::lock_guard<std::mutex> lock(mu);
        uintptr_t a = (uintptr_t)ptr;
        for (const auto &sl : slabs) {
            uintptr_t b = (uintptr_t)sl.first;
            if (a >= b && a < b + sl.second) return true;
        }
        return false;
    }
};
static ThpArena gThpArena;
#endif

static NnByte *allocAlignedBuffer(NnSize size) {
    NnByte *buffer;
#ifdef _WIN32
    buffer = (NnByte *)_aligned_malloc(size, BUFFER_ALIGNMENT);
    if (buffer == NULL)
        throw std::runtime_error("_aligned_malloc failed");
#else
#if defined(__linux__)
    if (NnByte *p = gThpArena.alloc(size))
        return p;
#endif
    if (posix_memalign((void **)&buffer, BUFFER_ALIGNMENT, size) != 0)
        throw std::runtime_error("posix_memalign failed");
    mlock(buffer, size);
#endif
    return buffer;
}

static void releaseAlignedBuffer(NnByte *buffer) {
#ifdef _WIN32
    _aligned_free(buffer);
#else
#if defined(__linux__)
    if (gThpArena.owns(buffer)) return;
#endif
    free(buffer);
#endif
}

NnCpuDevice::NnCpuDevice(NnNetConfig *netConfig, NnNodeConfig *nodeConfig, NnNetExecution *netExecution) {
    this->netConfig = netConfig;
    this->nodeConfig = nodeConfig;
    this->netExecution = netExecution;

    printCpuInstructionSet();

    nBuffers = nodeConfig->nBuffers;
    buffers = new NnByte *[nBuffers];
    for (NnUint bufferIndex = 0; bufferIndex < nBuffers; bufferIndex++) {
        NnBufferConfig *config = &nodeConfig->buffers[bufferIndex];
        NnByte *buffer = allocAlignedBuffer(config->size.nBytes);
        if (config->initZero)
            std::memset(buffer, 0, config->size.nBytes);
        buffers[bufferIndex] = buffer;
    }

    bufferFlags = new NnByte[nBuffers];
    std::memset(bufferFlags, 0, nBuffers * sizeof(NnByte));
}

NnCpuDevice::~NnCpuDevice() {
    for (NnUint bufferIndex = 0; bufferIndex < nBuffers; bufferIndex++)
        releaseAlignedBuffer(buffers[bufferIndex]);
    delete[] buffers;
    delete[] bufferFlags;
}

NnUint NnCpuDevice::maxNThreads() {
    return std::thread::hardware_concurrency();
}

NnDeviceSegment *NnCpuDevice::createSegment(NnUint segmentIndex) {
    NnSegmentConfig *segmentConfig = &nodeConfig->segments[segmentIndex];
    assert(segmentConfig->nOps > 0);

    std::vector<NnOpQuantType> opQuants(segmentConfig->nOps);
    std::vector<NnCpuOpForward> opForwardLocal(segmentConfig->nOps);
    std::vector<NnSize3D> inputSizes(segmentConfig->nOps);
    std::vector<NnSize3D> outputSizes(segmentConfig->nOps);

    std::vector<std::vector<NnByte *>> inputsPtr(segmentConfig->nOps);
    std::vector<std::vector<NnByte *>> outputsPtr(segmentConfig->nOps);

    for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
        NnOpConfig *opConfig = &segmentConfig->ops[opIndex];
        NnSize3D inputSize;
        NnSize3D outputSize;
        inputsPtr[opIndex] = resolvePointer(&inputSize, &opConfig->input);
        outputsPtr[opIndex] = resolvePointer(&outputSize, &opConfig->output);
        NnOpQuantType opQuant = getOpQuantType(
            inputSize.floatType,
            opConfig->weightSize.floatType,
            outputSize.floatType);
#if DEBUG_CPU_OP_QUANTS
            printf("%20s %2d: %s\n", opConfig->name, opConfig->index, opQuantTypeToString(opQuant));
#endif
        NnCpuOpForward forward = getCpuOpForward(opConfig->code, opQuant);
        if (forward == nullptr) {
            throw std::invalid_argument(
                std::string("Unsupported CPU op code: ") + opCodeToString(opConfig->code) + 
                ", quant: " + opQuantTypeToString(opQuant) +
                ", op name: " + opConfig->name);
        }
        inputSizes[opIndex] = inputSize;
        outputSizes[opIndex] = outputSize;
        opQuants[opIndex] = opQuant;
        opForwardLocal[opIndex] = forward;
    }

    NnCpuOpForward *opForward = new NnCpuOpForward[segmentConfig->nOps];
    NnCpuOpContext *opContexts = new NnCpuOpContext[segmentConfig->nOps];

    for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
        NnOpConfig *opConfig = &segmentConfig->ops[opIndex];
        NnCpuOpContext *opContext = &opContexts[opIndex];
        NnCpuOpForwardInit opInit = getCpuOpForwardInit(opConfig->code, opQuants[opIndex]);
        opContext->name = opConfig->name;
        opContext->opConfig = opConfig->config;
        opContext->weightSize = opConfig->weightSize;
        opContext->weightLoaded = 0u;
        opContext->isMatmul = opConfig->code == OP_MATMUL || opConfig->code == OP_DSV4_GROUP_MATMUL;
        opContext->isIndexer = opConfig->code == OP_QWEN4_INDEXER;
        opContext->isDsv4HcMixes = opConfig->code == OP_DSV4_HC_MIXES;
        opContext->isDsv4EngramEmbed = opConfig->code == OP_DSV4_ENGRAM_EMBED;
        opContext->weightRepacked = false;
        opContext->weightF16 = false;
        opContext->weightQ80 = false;
        opContext->nBatches = netConfig->nBatches;
        opContext->pipes = netExecution->pipes;
        opContext->pipeConfigs = netConfig->pipes;
        opContext->buffers = buffers;
        opContext->bufferConfigs = nodeConfig->buffers;
        opContext->bufferFlags = bufferFlags;

        opContext->input = new NnByte *[inputsPtr[opIndex].size()];
        opContext->inputSize = inputSizes[opIndex];
        opContext->hasInputContinuousMemory = hasPointerContinuousMemory(&opConfig->input);
        std::memcpy(opContext->input, inputsPtr[opIndex].data(), inputsPtr[opIndex].size() * sizeof(NnByte *));

        opContext->output = new NnByte *[outputsPtr[opIndex].size()];
        opContext->outputSize = outputSizes[opIndex];
        opContext->hasOutputContinuousMemory = hasPointerContinuousMemory(&opConfig->output);
        std::memcpy(opContext->output, outputsPtr[opIndex].data(), outputsPtr[opIndex].size() * sizeof(NnByte *));

#if not(DEBUG_USE_MMAP_FOR_WEIGHTS)
        if (opContext->weightSize.nBytes > 0)
            opContext->weight = allocAlignedBuffer(opContext->weightSize.nBytes);
        else
            opContext->weight = nullptr;
#endif

        if (opInit != nullptr)
            opInit(opContext);
        opForward[opIndex] = opForwardLocal[opIndex];
    }
    return new NnCpuDeviceSegment(opForward, opContexts, segmentConfig->nOps);
}

NnCpuDeviceSegment::~NnCpuDeviceSegment() {
    for (NnUint opIndex = 0; opIndex < nOps; opIndex++) {
        NnCpuOpContext *context = &opContexts[opIndex];
        delete[] context->input;
        delete[] context->output;
#if not(DEBUG_USE_MMAP_FOR_WEIGHTS)
        if (context->weightSize.nBytes > 0)
            releaseAlignedBuffer(context->weight);
#endif
    }
    delete[] opForward;
    delete[] opContexts;
}

std::vector<NnByte *> NnCpuDevice::resolvePointer(NnSize3D *pntrSize, NnPointerConfig *pointerConfig) {
    NnByte *source;
    NnSize3D *sourceSize;

    switch (pointerConfig->source) {
    case SRC_BUFFER:
        source = buffers[pointerConfig->pointerIndex];
        sourceSize = &nodeConfig->buffers[pointerConfig->pointerIndex].size;
        break;
    case SRC_PIPE:
        source = netExecution->pipes[pointerConfig->pointerIndex];
        sourceSize = &netConfig->pipes[pointerConfig->pointerIndex].size;
        break;
    default:
        throw std::invalid_argument("Unsupported pointer type");
    }

    switch (pointerConfig->type) {
    case PNTR_RAW: {
        *pntrSize = size1D(sourceSize->floatType, sourceSize->length);
        return std::vector<NnByte *>{source};
    }
    case PNTR_BATCH:
    case PNTR_BATCHED_SLICE: {
        ASSERT_EQ(sourceSize->y, netConfig->nBatches);
        std::vector<NnByte *> pntr(sourceSize->z * sourceSize->y);

        NnSize batchBytes = getBytes(sourceSize->floatType, sourceSize->x);
        for (NnUint z = 0u; z < sourceSize->z; z++) {
            for (NnUint y = 0u; y < sourceSize->y; y++)
                pntr[z * sourceSize->y + y] = &source[(z * sourceSize->y + y) * batchBytes];
        }
        *pntrSize = *sourceSize;

        if (pointerConfig->type == PNTR_BATCHED_SLICE) {
            assert(sourceSize->x % netConfig->nNodes == 0);
            NnUint xSlice = sourceSize->x / netConfig->nNodes;
            NnSize xSliceBytes = getBytes(sourceSize->floatType, xSlice);
            for (NnUint z = 0; z < sourceSize->z; z++) {
                for (NnUint y = 0; y < sourceSize->y; y++)
                    pntr[z * sourceSize->y + y] = &pntr[z * sourceSize->y + y][xSliceBytes * nodeConfig->nodeIndex];
            }
            *pntrSize = size3D(sourceSize->floatType, sourceSize->z, sourceSize->y, xSlice);
        }
        return pntr;
    }
    default:
        throw std::invalid_argument("Unsupported pointer config");
    }
}

void NnCpuDeviceSegment::loadWeight(NnUint opIndex, NnSize offset, NnSize nBytes, NnByte *weight) {
    assert(opIndex >= 0u);
    assert(opIndex < nOps);
    NnCpuOpContext *context = &opContexts[opIndex];
    assert(offset + nBytes <= context->weightSize.nBytes);
#if DEBUG_USE_MMAP_FOR_WEIGHTS
    assert(offset == 0u);
    context->weight = weight;
#else
    std::memcpy(&context->weight[offset], weight, nBytes);
    context->weightLoaded += nBytes;
    if (context->weightLoaded == context->weightSize.nBytes)
        enqueueAsyncRepack(context);
#endif
}

static FILE *openDumpFile() {
    const char *path = std::getenv("DLLAMA_DUMP");
    return path != nullptr && path[0] != 0 ? fopen(path, "wb") : nullptr;
}

// Debug aid: DLLAMA_DUMP=<file> records the F32 output of every op, to compare runs or other implementations.
static FILE *dumpFile = openDumpFile();

static void dumpOpOutput(NnCpuOpContext *context, NnUint batchSize) {
    FILE *file = dumpFile;
    if (file == nullptr || context->outputSize.floatType != F_32 || context->outputSize.z != 1u ||
        context->outputSize.y != context->nBatches || context->outputSize.x > (1u << 20))
        return;
    const std::uint32_t head[4] = {0x444C4431u, (std::uint32_t)std::strlen(context->name), batchSize, context->outputSize.x};
    fwrite(head, sizeof(head), 1, file);
    fwrite(context->name, 1, head[1], file);
    for (NnUint y = 0u; y < batchSize; y++)
        fwrite(context->output[y], sizeof(float), context->outputSize.x, file);
    fflush(file);
}

void NnCpuDeviceSegment::forward(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
    NnCpuOpContext *context = &opContexts[opIndex];
    // printf("forward: %d %s (%d/%d)\n", opIndex, context->name, threadIndex + 1, nThreads); fflush(stdout);
    opForward[opIndex](nThreads, threadIndex, batchSize, context);
}

bool NnCpuDeviceSegment::forwardGroup(NnUint opIndex, NnUint nOps, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
    return matmulGroupForward_Q80_Q40_F32(&opContexts[opIndex], nOps, nThreads, threadIndex, batchSize);
}

bool NnCpuDeviceSegment::forwardSerialChain(NnUint opIndex, NnUint nOps, NnUint batchSize) {
    return fusedMergeAddNormCast_F32_Q80(&opContexts[opIndex], nOps, batchSize);
}

bool NnCpuDeviceSegment::forwardW13ActQ80(NnUint opIndex, NnUint nOps, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
    return fusedW13ActQ80_Q80_Q40x8_Q80(&opContexts[opIndex], nOps, nThreads, threadIndex, batchSize);
}

bool NnCpuDeviceSegment::forwardHcNormCast(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
    return fusedHcNormCast_F32_Q80(&opContexts[opIndex], nThreads, threadIndex, batchSize);
}

bool NnCpuDeviceSegment::forwardHcMixCast(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
    return fusedHcMixCast_F32_Q80(&opContexts[opIndex], nThreads, threadIndex, batchSize);
}

bool NnCpuDeviceSegment::forwardMoeMergeAddCast(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
    return fusedMoeMergeAddCast_F32_Q80(&opContexts[opIndex], nThreads, threadIndex, batchSize);
}

bool NnCpuDeviceSegment::forwardDsv4W13ClampQ80(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
    return fusedDsv4W13ClampQ80(&opContexts[opIndex], nThreads, threadIndex, batchSize);
}
bool NnCpuDeviceSegment::canFuseDsv4WoBCast(NnUint opIndex) {
    return ::canFuseDsv4WoBCast(&opContexts[opIndex]);
}
bool NnCpuDeviceSegment::forwardDsv4WoBCastRange(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnUint blockStart, NnUint blockCount) {
    return fusedDsv4WoBCastRange(&opContexts[opIndex], nThreads, threadIndex, batchSize, blockStart, blockCount);
}
bool NnCpuDeviceSegment::canFuseDsv4FfnW2Cast(NnUint opIndex) {
    return ::canFuseDsv4FfnW2Cast(&opContexts[opIndex]);
}
bool NnCpuDeviceSegment::forwardDsv4FfnW2CastRange(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnUint blockStart, NnUint blockCount) {
    return fusedDsv4FfnW2CastRange(&opContexts[opIndex], nThreads, threadIndex, batchSize, blockStart, blockCount);
}
bool NnCpuDeviceSegment::canFuseDsv4HcPostMixPreNorm(NnUint opIndex) {
    return ::canFuseDsv4HcPostMixPreNorm(&opContexts[opIndex]);
}
bool NnCpuDeviceSegment::forwardDsv4HcPostMixPreNorm(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
    return fusedDsv4HcPostMixPreNorm(&opContexts[opIndex], nThreads, threadIndex, batchSize);
}

void NnCpuDeviceSegment::afterForward(NnUint opIndex, NnUint batchSize) {
    if (dumpFile != nullptr)
        dumpOpOutput(&opContexts[opIndex], batchSize);
}
