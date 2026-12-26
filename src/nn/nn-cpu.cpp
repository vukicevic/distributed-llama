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
#include <sys/stat.h>
#include <string>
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

struct WeightCacheMetaHeader {
    unsigned int magic;       // 0x444C5743 "DLWC"
    unsigned int version;     // 1
    unsigned long long rootModelKey;
    unsigned long long localGraphHash;
    unsigned long long slabBytes;
    unsigned long long spillBytes;
    unsigned long long totalWeightBytes;
    unsigned int nWeightOps;
    unsigned int complete;
};

static inline unsigned long long fnv1aUpdate(unsigned long long h, const void *data, size_t len) {
    const unsigned char *b = (const unsigned char *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (unsigned long long)b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static unsigned long long computeNodeGraphWeightHash(const NnNetConfig *netConfig, const NnNodeConfig *nodeConfig,
    NnSize &outTotalAlignedBytes, NnUint &outNWeightOps) {
    unsigned long long h = 14695981039346656037ULL;
    h = fnv1aUpdate(h, &netConfig->nNodes, sizeof(netConfig->nNodes));
    h = fnv1aUpdate(h, &nodeConfig->nodeIndex, sizeof(nodeConfig->nodeIndex));
    h = fnv1aUpdate(h, &nodeConfig->nSegments, sizeof(nodeConfig->nSegments));
    outTotalAlignedBytes = 0u;
    outNWeightOps = 0u;
    for (NnUint si = 0u; si < nodeConfig->nSegments; si++) {
        const NnSegmentConfig &seg = nodeConfig->segments[si];
        h = fnv1aUpdate(h, &seg.nOps, sizeof(seg.nOps));
        for (NnUint oi = 0u; oi < seg.nOps; oi++) {
            const NnOpConfig &op = seg.ops[oi];
            if (op.weightSize.nBytes > 0u) {
                const NnSize aligned = (op.weightSize.nBytes + BUFFER_ALIGNMENT - 1u) & ~((NnSize)BUFFER_ALIGNMENT - 1u);
                outTotalAlignedBytes += aligned;
                outNWeightOps++;
                h = fnv1aUpdate(h, &op.code, sizeof(op.code));
                h = fnv1aUpdate(h, op.name, std::strlen(op.name));
                h = fnv1aUpdate(h, &op.weightSize.floatType, sizeof(op.weightSize.floatType));
                h = fnv1aUpdate(h, &op.weightSize.nBytes, sizeof(op.weightSize.nBytes));
                h = fnv1aUpdate(h, &op.input.source, sizeof(op.input.source));
            }
        }
    }
    return h;
}

struct WeightCacheArena {
    bool enabled = false;
    NnUint nodeIndex = 0u;
    unsigned long long localGraphHash = 0ULL;
    NnSize totalWeightBytes = 0u;
    NnUint nWeightOps = 0u;
    std::string slabPath;
    std::string spillPath;
    std::string metaPath;
    NnByte *slabPtr = nullptr;
    NnSize slabBytes = 0u;
    NnSize slabCursor = 0u;
    NnByte *spillPtr = nullptr;
    NnSize spillBytes = 0u;
    NnSize spillCursor = 0u;

    void initForNode(const NnNetConfig *netConfig, const NnNodeConfig *nodeConfig) {
        const char *env = std::getenv("DLLAMA_WEIGHT_CACHE");
        if (env == nullptr || env[0] != '1') return;
        nodeIndex = nodeConfig->nodeIndex;
        localGraphHash = computeNodeGraphWeightHash(netConfig, nodeConfig, totalWeightBytes, nWeightOps);
        if (totalWeightBytes == 0u) return;

        slabPath = "/dev/hugepages1g/dllama_w_n" + std::to_string(nodeIndex) + ".slab";
        spillPath = "/dev/shm/dllama_w_n" + std::to_string(nodeIndex) + "_spill.slab";
        metaPath = "/dev/shm/dllama_w_n" + std::to_string(nodeIndex) + ".meta";

        bool reuseExisting = false;
        WeightCacheMetaHeader prev{};
        FILE *mf = std::fopen(metaPath.c_str(), "rb");
        if (mf != nullptr) {
            if (std::fread(&prev, sizeof(prev), 1, mf) == 1 &&
                prev.magic == 0x444C5743u && prev.version == 1u &&
                prev.localGraphHash == localGraphHash &&
                prev.totalWeightBytes == totalWeightBytes &&
                prev.nWeightOps == nWeightOps &&
                prev.complete == 1u) {
                struct stat st1{}, st2{};
                bool ok1 = (prev.slabBytes == 0u) || (::stat(slabPath.c_str(), &st1) == 0 && (NnSize)st1.st_size == prev.slabBytes);
                bool ok2 = (prev.spillBytes == 0u) || (::stat(spillPath.c_str(), &st2) == 0 && (NnSize)st2.st_size == prev.spillBytes);
                if (ok1 && ok2)
                    reuseExisting = true;
            }
            std::fclose(mf);
        }

        if (reuseExisting) {
            if (prev.slabBytes > 0u) {
                int fd = ::open(slabPath.c_str(), O_RDWR);
                if (fd >= 0) {
                    void *p = ::mmap(nullptr, prev.slabBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                    ::close(fd);
                    if (p != MAP_FAILED) {
                        slabPtr = (NnByte *)p;
                        slabBytes = prev.slabBytes;
                    } else {
                        reuseExisting = false;
                    }
                } else {
                    reuseExisting = false;
                }
            }
            if (reuseExisting && prev.spillBytes > 0u) {
                int fd = ::open(spillPath.c_str(), O_RDWR);
                if (fd >= 0) {
                    void *p = ::mmap(nullptr, prev.spillBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                    ::close(fd);
                    if (p != MAP_FAILED) {
                        ::madvise(p, prev.spillBytes, MADV_HUGEPAGE);
                        spillPtr = (NnByte *)p;
                        spillBytes = prev.spillBytes;
                    } else {
                        reuseExisting = false;
                    }
                } else {
                    reuseExisting = false;
                }
            }
            if (!reuseExisting) {
                if (slabPtr) { ::munmap(slabPtr, slabBytes); slabPtr = nullptr; slabBytes = 0u; }
                if (spillPtr) { ::munmap(spillPtr, spillBytes); spillPtr = nullptr; spillBytes = 0u; }
            }
        }

        if (!reuseExisting) {
            ::unlink(metaPath.c_str());
            ::unlink(slabPath.c_str());
            ::unlink(spillPath.c_str());

            const NnSize hp1g = (NnSize)1u << 30;
            const NnSize hp2m = (NnSize)2u << 20;
            const char *h1Env = std::getenv("DLLAMA_HUGEPAGE_1GB");
            const bool want1g = (h1Env != nullptr && h1Env[0] == '1');
            long avail1g = want1g ? localNumaFree1GbPages() : 0;
            const long need1g = (long)((totalWeightBytes + hp1g - 1u) >> 30);
            const long use1g = std::min(avail1g, need1g);

            if (use1g > 0) {
                const NnSize sBytes = (NnSize)use1g << 30;
                int fd = ::open(slabPath.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0666);
                if (fd >= 0) {
                    if (::ftruncate(fd, (off_t)sBytes) == 0) {
                        void *p = ::mmap(nullptr, sBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                        if (p != MAP_FAILED) {
                            const long nTouchT = std::min<long>(16, use1g);
                            std::vector<std::thread> touchTs;
                            touchTs.reserve((size_t)nTouchT);
                            for (long ti = 0; ti < nTouchT; ti++) {
                                const long p0 = use1g * ti / nTouchT;
                                const long p1 = use1g * (ti + 1) / nTouchT;
                                touchTs.emplace_back([p, p0, p1]() {
                                    for (long pg = p0; pg < p1; pg++)
                                        ((volatile NnByte *)p)[(NnSize)pg << 30] = 0;
                                });
                            }
                            for (auto &th : touchTs) th.join();
                            slabPtr = (NnByte *)p;
                            slabBytes = sBytes;
                            printf("🧠 Weight cache: backed %.2f GB in %ld x 1 GB HugeTLB (%s)\n",
                                (double)std::min(totalWeightBytes, slabBytes) / 1e9, use1g, slabPath.c_str());
                        }
                    }
                    ::close(fd);
                    if (slabPtr == nullptr) ::unlink(slabPath.c_str());
                }
            }

            NnSize spNeed = 0u;
            if (totalWeightBytes > slabBytes) {
                NnSize sim = 0u;
                for (NnUint si = 0u; si < nodeConfig->nSegments; si++) {
                    const NnSegmentConfig &seg = nodeConfig->segments[si];
                    for (NnUint oi = 0u; oi < seg.nOps; oi++) {
                        const NnSize wb = seg.ops[oi].weightSize.nBytes;
                        if (wb == 0u) continue;
                        const NnSize al = (wb + BUFFER_ALIGNMENT - 1u) & ~((NnSize)BUFFER_ALIGNMENT - 1u);
                        if (sim + al <= slabBytes) sim += al;
                        else spNeed += al;
                    }
                }
            }
            if (spNeed > 0u) {
                const NnSize spBytes = (spNeed + hp2m - 1u) & ~(hp2m - 1u);
                int fd = ::open(spillPath.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0666);
                if (fd >= 0) {
                    if (::ftruncate(fd, (off_t)spBytes) == 0) {
                        void *p = ::mmap(nullptr, spBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                        if (p != MAP_FAILED) {
                            ::madvise(p, spBytes, MADV_HUGEPAGE);
                            spillPtr = (NnByte *)p;
                            spillBytes = spBytes;
                        }
                    }
                    ::close(fd);
                    if (spillPtr == nullptr) ::unlink(spillPath.c_str());
                }
            }
        }

        enabled = (slabPtr != nullptr || spillPtr != nullptr);
        slabCursor = 0u;
        spillCursor = 0u;
    }

    NnByte *allocWeight(NnSize size) {
        if (!enabled) return nullptr;
        const NnSize aligned = (size + BUFFER_ALIGNMENT - 1u) & ~((NnSize)BUFFER_ALIGNMENT - 1u);
        if (slabPtr != nullptr && slabCursor + aligned <= slabBytes) {
            NnByte *out = slabPtr + slabCursor;
            slabCursor += aligned;
            return out;
        }
        if (spillPtr != nullptr && spillCursor + aligned <= spillBytes) {
            NnByte *out = spillPtr + spillCursor;
            spillCursor += aligned;
            return out;
        }
        return nullptr;
    }

    bool owns(const void *ptr) const {
        if (!enabled) return false;
        uintptr_t a = (uintptr_t)ptr;
        if (slabPtr && a >= (uintptr_t)slabPtr && a < (uintptr_t)slabPtr + slabBytes) return true;
        if (spillPtr && a >= (uintptr_t)spillPtr && a < (uintptr_t)spillPtr + spillBytes) return true;
        return false;
    }

    void unmapKeepFiles() {
        if (slabPtr) { ::munmap(slabPtr, slabBytes); slabPtr = nullptr; }
        if (spillPtr) { ::munmap(spillPtr, spillBytes); spillPtr = nullptr; }
        enabled = false;
    }
};
static WeightCacheArena gWeightCacheArena;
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
    if (gWeightCacheArena.owns(buffer) || gThpArena.owns(buffer)) return;
#endif
    free(buffer);
#endif
}

NnCpuDevice::NnCpuDevice(NnNetConfig *netConfig, NnNodeConfig *nodeConfig, NnNetExecution *netExecution) {
    this->netConfig = netConfig;
    this->nodeConfig = nodeConfig;
    this->netExecution = netExecution;

    printCpuInstructionSet();

#if defined(__linux__)
    gWeightCacheArena.initForNode(netConfig, nodeConfig);
#endif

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
#if defined(__linux__)
    gWeightCacheArena.unmapKeepFiles();
#endif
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
        if (opContext->weightSize.nBytes > 0) {
            NnByte *wp = nullptr;
#if defined(__linux__)
            wp = gWeightCacheArena.allocWeight(opContext->weightSize.nBytes);
#endif
            opContext->weight = (wp != nullptr) ? wp : allocAlignedBuffer(opContext->weightSize.nBytes);
        } else {
            opContext->weight = nullptr;
        }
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


void NnCpuDeviceSegment::collectWeightFlags(std::vector<NnByte> &flags) const {
    for (NnUint i = 0u; i < nOps; i++) {
        const NnCpuOpContext &c = opContexts[i];
        if (c.weightSize.nBytes > 0u) {
            NnByte f = 0u;
            if (c.weightRepacked) f |= 1u;
            if (c.weightF16) f |= 2u;
            if (c.weightQ80) f |= 4u;
            flags.push_back(f);
        }
    }
}

bool NnCpuDeviceSegment::restoreWeightFlags(const std::vector<NnByte> &flags, NnSize &cursor) {
    for (NnUint i = 0u; i < nOps; i++) {
        NnCpuOpContext &c = opContexts[i];
        if (c.weightSize.nBytes > 0u) {
            if (cursor >= flags.size()) return false;
            const NnByte f = flags[cursor++];
            c.weightRepacked = (f & 1u) != 0u;
            c.weightF16 = (f & 2u) != 0u;
            c.weightQ80 = (f & 4u) != 0u;
            c.weightLoaded = c.weightSize.nBytes;
        }
    }
    return true;
}

void NnCpuDeviceSegment::invalidateWeightCache() {
    for (NnUint i = 0u; i < nOps; i++) {
        NnCpuOpContext &c = opContexts[i];
        if (c.weightSize.nBytes > 0u) {
            c.weightRepacked = false;
            c.weightF16 = false;
            c.weightQ80 = false;
            c.weightLoaded = 0u;
        }
    }
}

void NnCpuDeviceSegment::runCachedPostLoadHooks() {
    for (NnUint i = 0u; i < nOps; i++) {
        NnCpuOpContext &c = opContexts[i];
        if (c.isDsv4EngramEmbed && c.weightSize.nBytes > 0u)
            repackWeightIfPossible(&c);
    }
}

bool NnCpuDevice::tryActivateWeightCache(unsigned long long rootModelKey, const std::vector<NnDeviceSegment *> &segs) {
#if defined(__linux__)
    if (!gWeightCacheArena.enabled || rootModelKey == 0ULL) return false;
    FILE *mf = std::fopen(gWeightCacheArena.metaPath.c_str(), "rb");
    if (mf == nullptr) return false;
    WeightCacheMetaHeader hdr{};
    bool ok = (std::fread(&hdr, sizeof(hdr), 1, mf) == 1 &&
               hdr.magic == 0x444C5743u && hdr.version == 1u &&
               hdr.rootModelKey == rootModelKey &&
               hdr.localGraphHash == gWeightCacheArena.localGraphHash &&
               hdr.slabBytes == gWeightCacheArena.slabBytes &&
               hdr.spillBytes == gWeightCacheArena.spillBytes &&
               hdr.totalWeightBytes == gWeightCacheArena.totalWeightBytes &&
               hdr.nWeightOps == gWeightCacheArena.nWeightOps &&
               hdr.complete == 1u);
    std::vector<NnByte> flags;
    if (ok) {
        flags.resize(hdr.nWeightOps);
        if (hdr.nWeightOps > 0u && std::fread(flags.data(), 1, hdr.nWeightOps, mf) != hdr.nWeightOps)
            ok = false;
    }
    std::fclose(mf);
    if (!ok) {
        ::unlink(gWeightCacheArena.metaPath.c_str());
        return false;
    }
    NnSize cursor = 0u;
    for (NnDeviceSegment *seg : segs) {
        if (seg == nullptr) continue;
        if (!seg->restoreWeightFlags(flags, cursor)) {
            invalidateWeightCache(segs);
            return false;
        }
    }
    if (cursor != flags.size()) {
        invalidateWeightCache(segs);
        return false;
    }
    printf("⚡ Weight cache HIT on node %u (%.2f GB in 1 GB HugeTLB, %u ops)\n",
        gWeightCacheArena.nodeIndex, (double)gWeightCacheArena.totalWeightBytes / 1e9, hdr.nWeightOps);
    fflush(stdout);
    return true;
#else
    (void)rootModelKey; (void)segs;
    return false;
#endif
}

void NnCpuDevice::commitWeightCache(unsigned long long rootModelKey, const std::vector<NnDeviceSegment *> &segs) {
#if defined(__linux__)
    if (!gWeightCacheArena.enabled || rootModelKey == 0ULL) return;
    std::vector<NnByte> flags;
    flags.reserve(gWeightCacheArena.nWeightOps);
    for (NnDeviceSegment *seg : segs)
        if (seg != nullptr) seg->collectWeightFlags(flags);
    if (flags.size() != gWeightCacheArena.nWeightOps) return;

    WeightCacheMetaHeader hdr{};
    hdr.magic = 0x444C5743u;
    hdr.version = 1u;
    hdr.rootModelKey = rootModelKey;
    hdr.localGraphHash = gWeightCacheArena.localGraphHash;
    hdr.slabBytes = gWeightCacheArena.slabBytes;
    hdr.spillBytes = gWeightCacheArena.spillBytes;
    hdr.totalWeightBytes = gWeightCacheArena.totalWeightBytes;
    hdr.nWeightOps = gWeightCacheArena.nWeightOps;
    hdr.complete = 1u;

    const std::string tmpPath = gWeightCacheArena.metaPath + ".tmp";
    FILE *mf = std::fopen(tmpPath.c_str(), "wb");
    if (mf == nullptr) return;
    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, mf) == 1);
    if (ok && !flags.empty())
        ok = (std::fwrite(flags.data(), 1, flags.size(), mf) == flags.size());
    if (std::fclose(mf) != 0) ok = false;
    if (ok) {
        ::rename(tmpPath.c_str(), gWeightCacheArena.metaPath.c_str());
        printf("💾 Weight cache saved on node %u (%.2f GB, %u ops)\n",
            gWeightCacheArena.nodeIndex, (double)gWeightCacheArena.totalWeightBytes / 1e9, hdr.nWeightOps);
        fflush(stdout);
    } else {
        ::unlink(tmpPath.c_str());
    }
#else
    (void)rootModelKey; (void)segs;
#endif
}

void NnCpuDevice::invalidateWeightCache(const std::vector<NnDeviceSegment *> &segs) {
#if defined(__linux__)
    if (gWeightCacheArena.enabled)
        ::unlink(gWeightCacheArena.metaPath.c_str());
#endif
    for (NnDeviceSegment *seg : segs)
        if (seg != nullptr) seg->invalidateWeightCache();
}

void NnCpuDevice::runCachedPostLoadHooks(const std::vector<NnDeviceSegment *> &segs) {
    for (NnDeviceSegment *seg : segs)
        if (seg != nullptr) seg->runCachedPostLoadHooks();
}
