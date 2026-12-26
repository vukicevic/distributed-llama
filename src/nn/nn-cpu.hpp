#ifndef NN_CPU_H
#define NN_CPU_H

#include <vector>
#include "nn-executor.hpp"
#include "nn-cpu-ops.hpp"

#define DEBUG_USE_MMAP_FOR_WEIGHTS false

class NnCpuDevice : public NnDevice {
public:
    NnByte **buffers;
private:
    NnNetConfig *netConfig;
    NnNodeConfig *nodeConfig;
    NnNetExecution *netExecution;
    NnUint nBuffers;
    NnByte *bufferFlags;
public:
    NnCpuDevice(NnNetConfig *netConfig, NnNodeConfig *nodeConfig, NnNetExecution *netExecution);
    ~NnCpuDevice() override;
    NnUint maxNThreads() override;
    NnDeviceSegment *createSegment(NnUint segmentIndex) override;
    std::vector<NnByte *> resolvePointer(NnSize3D *pntrSize, NnPointerConfig *pointerConfig);
    bool tryActivateWeightCache(unsigned long long rootModelKey, const std::vector<NnDeviceSegment *> &segs) override;
    void commitWeightCache(unsigned long long rootModelKey, const std::vector<NnDeviceSegment *> &segs) override;
    void invalidateWeightCache(const std::vector<NnDeviceSegment *> &segs) override;
    void runCachedPostLoadHooks(const std::vector<NnDeviceSegment *> &segs) override;
};

class NnCpuDeviceSegment : public NnDeviceSegment {
public:
    NnUint nOps;
    NnCpuOpForward *opForward;
    NnCpuOpContext *opContexts;
    NnCpuDeviceSegment(NnCpuOpForward *opForward, NnCpuOpContext *opContexts, NnUint nOps)
        : opForward(opForward), opContexts(opContexts), nOps(nOps) {}
    ~NnCpuDeviceSegment() override;
    void loadWeight(NnUint opIndex, NnSize offset, NnSize nBytes, NnByte *weight) override;
    void forward(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) override;
    bool forwardGroup(NnUint opIndex, NnUint nOps, NnUint nThreads, NnUint threadIndex, NnUint batchSize) override;
    bool forwardSerialChain(NnUint opIndex, NnUint nOps, NnUint batchSize) override;
    bool forwardW13ActQ80(NnUint opIndex, NnUint nOps, NnUint nThreads, NnUint threadIndex, NnUint batchSize) override;
    bool forwardHcNormCast(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) override;
    bool forwardHcMixCast(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) override;
    bool forwardMoeMergeAddCast(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) override;
    bool forwardDsv4W13ClampQ80(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) override;
    bool canFuseDsv4WoBCast(NnUint opIndex) override;
    bool forwardDsv4WoBCastRange(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnUint blockStart, NnUint blockCount) override;
    bool canFuseDsv4FfnW2Cast(NnUint opIndex) override;
    bool forwardDsv4FfnW2CastRange(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnUint blockStart, NnUint blockCount) override;
    bool canFuseDsv4HcPostMixPreNorm(NnUint opIndex) override;
    bool forwardDsv4HcPostMixPreNorm(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) override;
    void afterForward(NnUint opIndex, NnUint batchSize) override;
    void collectWeightFlags(std::vector<NnByte> &flags) const override;
    bool restoreWeightFlags(const std::vector<NnByte> &flags, NnSize &cursor) override;
    void invalidateWeightCache() override;
    void runCachedPostLoadHooks() override;
};

#endif