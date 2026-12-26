#ifndef NN_EXECUTOR_H
#define NN_EXECUTOR_H

#include "nn-core.hpp"
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <vector>
#include <stdexcept>
#include "pthread.h"

class NnDeviceSegment {
public:
    virtual ~NnDeviceSegment() {};
    virtual void loadWeight(NnUint opIndex, NnSize offset, NnSize nBytes, NnByte *weight) = 0;
    virtual void forward(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) = 0;
    virtual bool forwardGroup(NnUint opIndex, NnUint nOps, NnUint nThreads, NnUint threadIndex, NnUint batchSize) { return false; }
    virtual bool forwardSerialChain(NnUint opIndex, NnUint nOps, NnUint batchSize) { return false; }
    virtual bool forwardW13ActQ80(NnUint opIndex, NnUint nOps, NnUint nThreads, NnUint threadIndex, NnUint batchSize) { return false; }
    virtual bool forwardHcNormCast(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) { return false; }
    virtual bool forwardHcMixCast(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) { return false; }
    virtual bool forwardMoeMergeAddCast(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) { return false; }
    virtual bool forwardDsv4W13ClampQ80(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) { return false; }
    virtual bool canFuseDsv4WoBCast(NnUint opIndex) { return false; }
    virtual bool forwardDsv4WoBCastRange(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnUint blockStart, NnUint blockCount) { return false; }
    virtual bool canFuseDsv4FfnW2Cast(NnUint opIndex) { return false; }
    virtual bool forwardDsv4FfnW2CastRange(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnUint blockStart, NnUint blockCount) { return false; }
    virtual bool canFuseDsv4HcPostMixPreNorm(NnUint opIndex) { return false; }
    virtual bool forwardDsv4HcPostMixPreNorm(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) { return false; }
    // called by one thread after every thread has finished the op
    virtual void afterForward(NnUint opIndex, NnUint batchSize) {}
    virtual void collectWeightFlags(std::vector<NnByte> &flags) const {}
    virtual bool restoreWeightFlags(const std::vector<NnByte> &flags, NnSize &cursor) { return true; }
    virtual void invalidateWeightCache() {}
    virtual void runCachedPostLoadHooks() {}
};

class NnDevice {
public:
    virtual NnUint maxNThreads() = 0;
    virtual ~NnDevice() {}
    virtual NnDeviceSegment *createSegment(NnUint segmentIndex) = 0;
    virtual bool tryActivateWeightCache(unsigned long long rootModelKey, const std::vector<NnDeviceSegment *> &segs) { return false; }
    virtual void commitWeightCache(unsigned long long rootModelKey, const std::vector<NnDeviceSegment *> &segs) {}
    virtual void invalidateWeightCache(const std::vector<NnDeviceSegment *> &segs) {}
    virtual void runCachedPostLoadHooks(const std::vector<NnDeviceSegment *> &segs) {}
};

class NnNodeSynchronizer {
public:
    virtual ~NnNodeSynchronizer() {};
    virtual void sync(NnUint segmentIndex, NnUint nThreads, NnUint threadIndex) = 0;
    virtual bool isSingleThreadSync() { return false; }
    virtual bool canSplitPairedReduce(NnUint segmentIndex, NnUint batchSize, NnUint &outTotalBlocks, NnUint &outHalf0Blocks) { return false; }
    virtual void startAsyncPairedReduceSub(NnUint segmentIndex, NnUint blockStart, NnUint blockCount) {}
    virtual void waitAsyncPairedReduceSub() {}
};

struct NnExecutorSpinBarrier {
    char padA[64];
    std::atomic_uint arrived;
    char padB[64];
    std::atomic_uint gen;
    char padC[64];
    NnExecutorSpinBarrier() : arrived(0u), gen(0u) {}
    void wait(NnUint nThreads) {
        if (nThreads <= 1u) return;
        const NnUint g = gen.load(std::memory_order_acquire);
        if (arrived.fetch_add(1u, std::memory_order_acq_rel) == nThreads - 1u) {
            arrived.store(0u, std::memory_order_relaxed);
            gen.store(g + 1u, std::memory_order_release);
        } else {
            while (gen.load(std::memory_order_acquire) == g) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
        }
    }
};

class NnFakeNodeSynchronizer : public NnNodeSynchronizer {
public:
    ~NnFakeNodeSynchronizer() override {};
    void sync(NnUint segmentIndex, NnUint nThreads, NnUint threadIndex) override;
};

class NnNetExecution {
public:
    NnUint nThreads;
    NnUint nPipes;
    NnByte **pipes;
    NnUint batchSize;
    NnUint nBatches;
    NnNetExecution(NnUint nThreads, NnNetConfig *netConfig);
    ~NnNetExecution();
    void setBatchSize(NnUint batchSize);
};

enum NnExecutorStepType {
    STEP_EXECUTE_OP,
    STEP_SYNC_NODES,
};

#define N_STEP_TYPES STEP_SYNC_NODES + 1

class NnExecutorDevice {
public:
    std::unique_ptr<NnDevice> device;
    int segmentFrom;
    int segmentTo;
    NnExecutorDevice(NnDevice *device, int segmentFrom, int segmentTo);
};

typedef struct {
    NnExecutorStepType type;
    NnDeviceSegment *segment;
    NnUint arg0;
    NnOpConfig *opConfig;
    NnUint serialLen;   // this and the next serialLen-1 steps are tiny ops: one thread can run them in one step
    bool tiny;          // a tiny op (see serialLen)
    bool entry;         // a program can start or resume here: no group may run into it
    NnUint parallelLen; // this and the next parallelLen-1 steps are independent matmuls: no barrier needed between them
} NnExecutorStep;

// Hot atomics live on separate cache lines (as in ggml's threadpool) so the barrier counter does not
// invalidate the line every waiting thread polls.
typedef struct {
    NnUint nThreads;
    NnUint nSteps;
    // the running program: steps until stepEnd, with one jump
    NnUint stepEnd;
    NnUint jumpFrom;
    NnUint jumpTo;
    NnExecutorStep *steps;
    NnNodeSynchronizer *synchronizer;
    NnUint batchSize;
    bool fuseSerial; // set per forward: small batches run chains of tiny ops on one thread
    NnUint fuseMaxBatch;
    bool fuseTail; // a chain of tiny ops is run by thread 0 at the end of the step before it
    Timer *timer;
    NnUint totalTime[N_STEP_TYPES];
    NnUint splitSyncTimeUs;
    bool usedSplitSync;
    NnExecutorSpinBarrier splitBarrier;
    unsigned long long *stepTime; // per-step wall time (us), only when timer != nullptr
    // DLLAMA_THREAD_STATS=1: per step, summed over threads (TSC ticks): time from release to pickup, time in the op,
    // and the longest op time of any thread
    bool threadStats;
    std::atomic<unsigned long long> *statLatency, *statWork, *statMaxWork, *statCount;
    std::atomic<unsigned long long> releaseTsc;
    char pad0[64];
    std::atomic_uint currentStepIndex;
    char pad1[64];
    std::atomic_uint doneThreadCount;
    char pad2[64];
    std::atomic_bool isAlive;
    char pad3[64];
    // Persistent worker pool: workers wait for a new generation instead of being created per forward.
    std::atomic_uint generation;
    char pad4[64];
    std::atomic_uint finishedWorkers;
    char pad5[64];
    std::atomic_uint sleepingWorkers;
    char pad6[64];
    bool shutdown;
    std::mutex mutex;
    std::condition_variable cond;
} NnExecutorContext;

typedef struct {
    NnUint threadIndex;
    NnExecutorContext *context;
    std::thread handler;
} NnExecutorThread;

class NnExecutorException : public std::runtime_error {
public:
    NnExecutorException(const std::string message);
};

class NnExecutor {
private:
    NnNetExecution *netExecution;
    NnNodeConfig *nodeConfig;
    std::vector<NnDevice *> devicePtrs;
    std::vector<std::unique_ptr<NnDeviceSegment>> segments;
    std::vector<NnExecutorStep> steps;
    NnExecutorThread *threads;
    NnExecutorContext context;
    NnUint startEndStep;
    NnUint mainEndStep;
    NnUint program2StartStep;
    NnUint yocoEndStep;
public:
    NnExecutor(NnNetConfig *netConfig, NnNodeConfig *nodeConfig, std::vector<NnExecutorDevice> *device, NnNetExecution *netExecution, NnNodeSynchronizer *synchronizer, bool benchmark);
    ~NnExecutor();
    void loadWeight(const char *name, NnUint opIndex, NnSize offset, NnSize nBytes, NnByte *weight);
    bool tryActivateWeightCache(unsigned long long rootModelKey);
    void commitWeightCache(unsigned long long rootModelKey);
    void invalidateWeightCache();
    void runCachedPostLoadHooks();
    // program 1 (a draft block, see NnNodeConfig::nMainSegments) exists only in some graphs
    bool hasYocoPrefill() const { return yocoEndStep > 0u; }
    void forward(NnUint program = 0u);
    NnUint getTotalTime(NnExecutorStepType type);
    // Prints wall time per op name accumulated since the last call (us per forward), then resets.
    void resetStepTimes();
    void printStepTimes(NnUint nForwards);
};

#endif