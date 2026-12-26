#ifndef NN_CPU_OPS_H
#define NN_CPU_OPS_H

#include "nn-core.hpp"

#define ASSERT_EQ(a, b) \
    if (a != b) { \
        printf("Assertion failed: %d != %d (%s:%d)\n", a, b, __FILE__, __LINE__); \
        exit(-1); \
    }

typedef struct {
    const char *name;
    NnUint nBatches;
    NnByte *bufferFlags;
    NnByte **buffers;
    NnBufferConfig *bufferConfigs;
    NnByte **pipes;
    NnPipeConfig *pipeConfigs;
    void *opConfig;

    NnByte **input;
    NnSize3D inputSize;
    bool hasInputContinuousMemory;

    NnByte **output;
    NnSize3D outputSize;
    bool hasOutputContinuousMemory;

    NnByte *weight;
    NnSize3D weightSize;
    NnSize weightLoaded;
    bool isMatmul;
    bool isIndexer;
    bool isDsv4HcMixes;
    bool isDsv4EngramEmbed;
    bool weightF16; // F32 router/indexer weight converted to F16 in place
    bool weightQ80; // F32 router weight quantized to Q80 in place
    bool weightRepacked; // Q40 weights rearranged into 8-row interleaved blocks (llama.cpp q4_0_8x8 layout)
} NnCpuOpContext;

void repackWeightIfPossible(NnCpuOpContext *context);
void enqueueAsyncRepack(NnCpuOpContext *context);
void waitAllAsyncRepacks();
bool hasAsyncRepacksPending();
bool fusedMergeAddNormCast_F32_Q80(NnCpuOpContext *contexts, NnUint nOps, NnUint batchSize);
bool fusedW13ActQ80_Q80_Q40x8_Q80(NnCpuOpContext *contexts, NnUint nOps, NnUint nThreads, NnUint threadIndex, NnUint batchSize);
bool matmulGroupForward_Q80_Q40_F32(NnCpuOpContext *contexts, NnUint nOps, NnUint nThreads, NnUint threadIndex, NnUint batchSize);
bool fusedHcNormCast_F32_Q80(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize);
bool fusedHcMixCast_F32_Q80(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize);
bool fusedMoeMergeAddCast_F32_Q80(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize);
bool fusedDsv4W13ClampQ80(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize);
bool canFuseDsv4WoBCast(const NnCpuOpContext *contexts);
bool fusedDsv4WoBCastRange(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnUint blockStart, NnUint blockCount);
bool canFuseDsv4FfnW2Cast(const NnCpuOpContext *contexts);
bool fusedDsv4FfnW2CastRange(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnUint blockStart, NnUint blockCount);
bool canFuseDsv4HcPostMixPreNorm(const NnCpuOpContext *contexts);
bool fusedDsv4HcPostMixPreNorm(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize);

typedef void (*NnCpuOpForwardInit)(NnCpuOpContext *context);
typedef void (*NnCpuOpForward)(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context);
typedef bool (*NnCpuFusionForward)(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize);
typedef bool (*NnCpuCanFuseFn)(const NnCpuOpContext *contexts);
typedef bool (*NnCpuRangeFusionForward)(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnUint blockStart, NnUint blockCount);

void registerCpuOp(NnOpCode code, NnOpQuantType quantType, NnCpuOpForwardInit initFn, NnCpuOpForward fwdFn);
void registerCpuOpInit(NnOpCode code, NnCpuOpForwardInit initFn);
void registerCpuFusionHcNormCast(NnCpuFusionForward fn);
void registerCpuFusionHcMixCast(NnCpuFusionForward fn);
void registerCpuFusionMoeMergeAddCast(NnCpuFusionForward fn);
void registerCpuFusionDsv4W13ClampQ80(NnCpuFusionForward fn);
void registerCpuFusionDsv4WoBCast(NnCpuCanFuseFn canFn, NnCpuRangeFusionForward fn);
void registerCpuFusionDsv4FfnW2Cast(NnCpuCanFuseFn canFn, NnCpuRangeFusionForward fn);
void registerCpuFusionDsv4HcPostMixPreNorm(NnCpuCanFuseFn canFn, NnCpuFusionForward fn);
typedef void (*NnCpuOpHook)(NnCpuOpContext *context);
void registerCpuDsv4EngramPreload(NnCpuOpHook fn);

struct NnCpuOpRegistrar {
    NnCpuOpRegistrar(NnOpCode code, NnOpQuantType quantType, NnCpuOpForwardInit initFn, NnCpuOpForward fwdFn) {
        registerCpuOp(code, quantType, initFn, fwdFn);
    }
};

void printCpuInstructionSet();
NnCpuOpForwardInit getCpuOpForwardInit(NnOpCode code, NnOpQuantType quantType);
NnCpuOpForward getCpuOpForward(NnOpCode code, NnOpQuantType quantType);

void softmax_F32(float *x, const NnUint size);

#endif
