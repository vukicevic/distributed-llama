#ifndef NN_CORE_H
#define NN_CORE_H

#include <chrono>
#include <list>
#include <memory>
#include <cstdint>
#include "nn-quants.hpp"

// primitives

typedef struct {
    NnFloatType floatType;
    NnUint z;
    NnUint y;
    NnUint x;
    NnSize length;
    NnSize nBytes;
    NnSize nBytesXY;
} NnSize3D;

// slices

typedef struct {
    NnUint kvDim0;
    NnSize3D keySize;
    NnSize3D valueSize;
} NnKvCacheSlice;

typedef struct {
    NnFloatType type;
    NnUint nNodes;
    NnUint d0;
    NnUint n;
    NnSize3D size;
    NnSize3D sliceSize;
} NnRowMatmulSlice;

typedef struct {
    NnFloatType type;
    NnUint nNodes;
    NnUint n;
    NnUint n0;
    NnUint d;
    NnSize3D size;
    NnSize3D sliceSize;
} NnColMatmulSlice;

typedef struct {
    NnUint qDim0;
    NnUint qDimStart;
    NnUint qDimEnd;
    NnUint qShift;
    NnUint kvDim;
    NnUint kvDim0;
    NnUint kvDimStart;
    NnUint sliceDim;
    NnUint seqLen;
    NnUint headDim;
    NnUint nKvHeads;
    float ropeTheta;
    NnSize3D cacheSize;
} NnRopeSlice;

typedef struct {
    NnUint nHeads;
    NnUint nHeads0;
    NnSize3D attSize;
} NnMultiHeadAttSlice;

// base enums

enum NnOpCode {
    OP_MERGE_ADD,
    OP_MERGE_SUM,
    OP_EMBEDDING,
    OP_INV_RMS,
    OP_RMS_NORM,
    OP_MATMUL,
    OP_ROPE,
    OP_MULTIHEAD_ATT,
    OP_GELU,
    OP_SILU,
    OP_MUL,
    OP_SCALE,
    OP_CAST,
    OP_REPEAT_Z,
    OP_SHIFT,
    OP_SOFTMAX,
    OP_MOE_GATE,
    OP_SIGMOID_MUL,
    OP_PARTIAL_ROPE,
    OP_CAUSAL_CONV1D,
    OP_GATED_DELTA_NET,
    OP_RMS_NORM_ZERO_CENTERED,
    OP_HC_NORM,
    OP_HC_MIX,
    OP_HC_COMBINE,
    OP_SCALE_SILU,
    OP_SIGMOID,
    OP_NGRAM_EMBED,
    OP_PLE_GATE,
    OP_DILATED_CONV1D,
    OP_HC_HISTORY,
    OP_HC_PAIR,
    OP_HC_STACK,
    OP_QWEN4_INDEXER,
    OP_SHARED_GATE_SCALE,
    OP_DSV4_HC_FLAT_NORM,
    OP_DSV4_HC_SINKHORN,
    OP_DSV4_HC_PRE,
    OP_DSV4_HC_POST,
    OP_DSV4_ROPE,
    OP_DSV4_KV_WRITE,
    OP_DSV4_SWA_ATT,
    OP_DSV4_GROUP_MATMUL,
    OP_DSV4_MOE_GATE,
    OP_DSV4_SWIGLU_CLAMP,
    OP_DSV4_ENGRAM_EMBED,
    OP_DSV4_ENGRAM_GATE,
    OP_DSV4_HC_MIXES,
    OP_DSV4_HC_PRE_NORM_CAST,
    OP_DSV4_DSPARK_FEAT,
    OP_DSV4_DSPARK_ATT,
    OP_DSV4_DSPARK_MARKOV_EMBED,
    OP_DSV4_DSPARK_ADD_CONF,
    OP_DSV4_DSA_COMPRESS,
    OP_DSV4_DSA_INDEX_K_WRITE,
    OP_DSV4_DSA_INDEX,
};

enum NnOpQuantType {
    // <input>_<weight>_<output>
    F32_F32_F32,
    F32_Q40_F32,
    F32_Q40_Q80,
    F32_Q80_F32,
    F32_F32_Q80,
    Q80_Q80_Q80,
    Q80_Q80_F32,
    Q80_Q40_F32,
    Q80_MXFP4_F32,
    Q80_F32_F32,
    F32_F32_F16,
};

#define N_OP_CODES (OP_DSV4_DSA_INDEX + 1)
#define N_OP_QUANTS (F32_F32_F16 + 1)

enum NnPointerSource {
    SRC_PIPE,
    SRC_BUFFER,
};

enum NnPointerType {
    PNTR_RAW,
    PNTR_BATCH,
    PNTR_BATCHED_SLICE
};

enum NnSyncType {
    SYNC_WITH_ROOT, // whole pipe to all nodes
    SYNC_NODE_SLICES, // my slice of pipe to all nodes
    SYNC_NODE_SLICES_EXCEPT_ROOT, // only workers send slices to root, root does not send
    SYNC_NODE_SLICES_REDUCE, // my slice is summed across all nodes (enables 2-level intra-host pre-reduce)
    SYNC_FROM_NODE, // ownerNode broadcasts partIndex/nParts of pipe to all other nodes
};

enum NnHiddenAct {
    HIDDEN_ACT_GELU,
    HIDDEN_ACT_SILU,
};

enum NnRopeType {
    ROPE_LLAMA = 0,
    ROPE_FALCON = 1,
    ROPE_LLAMA3_1 = 2,
};

enum NnAttentionMask {
    ATTENTION_MASK_CAUSAL = 0,
    ATTENTION_MASK_BIDIRECTIONAL = 1,
};

enum NnBatchMode {
    BATCH_MODE_ALL = 0,
    BATCH_MODE_LAST = 1,
    BATCH_MODE_SPEC_OR_LAST = 2, // all rows for spec-verify (<=8), last row only for large prefill batches
};

typedef struct {
    NnUint begin;
    NnUint end;
} NnBatchRange;

inline NnBatchRange getBatchRange(NnUint batchSize, NnBatchMode batchMode) {
    if (batchMode == BATCH_MODE_LAST && batchSize > 0u)
        return {batchSize - 1u, batchSize};
    if (batchMode == BATCH_MODE_SPEC_OR_LAST && batchSize > 16u)
        return {batchSize - 1u, batchSize};
    return {0u, batchSize};
}

// base configs

typedef struct {
    char *name;
    NnSize3D size;
} NnPipeConfig;

typedef struct {
    char *name;
    NnSize3D size;
    bool initZero;
} NnBufferConfig;

typedef struct {
    NnPointerSource source;
    NnUint pointerIndex;
    NnPointerType type;
} NnPointerConfig;

typedef struct {
    NnOpCode code;
    char *name;
    NnUint index;
    NnPointerConfig input;
    NnPointerConfig output;
    NnSize3D weightSize;
    NnByte *config;
    NnUint configSize;
} NnOpConfig;

typedef struct {
    NnUint pipeIndex;
} NnPreSyncConfig;

typedef struct {
    NnUint pipeIndex;
    NnSyncType syncType;
    NnUint ownerNode;
    NnUint partIndex;
    NnUint nParts;
} NnSyncConfig;

typedef struct  {
    NnUint nOps;
    NnOpConfig *ops;
    NnUint nSyncs;
    NnSyncConfig *syncs;
} NnSegmentConfig;

typedef struct {
    NnUint nBatches;
    NnUint nNodes;
    NnUint nPipes;
    NnPipeConfig *pipes;
    NnUint nPreSyncs;
    NnPreSyncConfig *preSyncs;
} NnNetConfig;

typedef struct {
    NnUint nodeIndex;
    NnUint nBuffers;
    NnBufferConfig *buffers;
    NnUint nSegments;
    NnSegmentConfig *segments;
    // 0: one program, all segments.
    // If nProgram2StartSegment == 0: program 0 = [0, nMainSegments), program 1 = seg 0 + [nMainSegments, nSegments).
    // If nProgram2StartSegment > 0: program 0 = [0, nMainSegments), program 1 = [nMainSegments, nProgram2StartSegment),
    //   program 2 = [nProgram2StartSegment, nSegments).
    NnUint nMainSegments;
    NnUint nProgram2StartSegment;
    NnUint nYocoPrefillEndSegment;
} NnNodeConfig;

// op configs

typedef struct {
    // empty
} NnEmbeddingOpConfig;

typedef struct {
    float epsilon;
    NnUint nColumns;
    NnBatchMode batchMode;
} NnInvRmsOpConfig;

typedef struct {
    NnUint invRmsBufferIndex;
    NnUint nColumns;
    NnBatchMode batchMode;
    NnUint fusedInvRms; // 1: compute 1/rms in this op (no separate INV_RMS step)
    float fusedEpsilon;
} NnRmsNormOpConfig;

typedef struct {
    NnUint nExperts;
    NnUint nActiveExperts;
    NnUint activeExpertIndexesBufferIndex;
    NnBatchMode batchMode;
} NnMatmulOpConfig;

typedef struct {
    NnRopeType type;
    NnUint isQ; // Cannot use `bool` here due to GPU memory alignment
    NnUint positionPipeIndex;
    NnUint ropeCacheBufferIndex;
    float ropeScalingFactor;
    float ropeScalingLowFreqFactor;
    float ropeScalingHighFreqFactor;
    NnUint ropeScalingOrigMaxSeqLen;
    NnRopeSlice slice;
} NnRopeOpConfig;

typedef struct {
    NnUint nHeads;
    NnUint nHeads0;
    NnUint nKvHeads;
    NnUint headDim;
    NnUint seqLen;
    NnUint qSliceD0;
    NnUint kvDim0;
    NnUint positionPipeIndex;
    NnUint queryBufferIndex;
    NnUint keyCacheBufferIndex;
    NnUint valueCacheBufferIndex;
    NnUint attBufferIndex;
    NnAttentionMask attentionMask;
    NnUint kvF16; // 1: key/value caches hold 16-bit floats (written by SHIFT with f16 = 1)
    NnUint sparseSelBufferIndexPlus1; // >0: [nBatches, sparseStride] int32 selected token positions ([0]=count, [1..count]=pos)
    NnUint sparseStride;              // int32 elements per batch row in sparseSelBuffer
} NnMultiHeadAttOpConfig;

typedef struct {
    NnBatchMode batchMode;
} NnMergeAddOpCodeConfig;

typedef struct {
    NnUint fusedScaleBufferIndexPlus1; // >0: multiply each z input by scale[z * nBatches + y] (fused SCALE)
} NnMergeSumOpCodeConfig;

typedef struct {
    NnUint fusedMulBufferIndexPlus1; // >0: multiply the result by this buffer (fused MUL)
} NnSiluOpCodeConfig;

typedef struct {
    NnUint multiplierBufferIndex;
} NnMulOpCodeConfig;

typedef struct {
    NnUint scaleBufferIndex;
} NnScaleOpCodeConfig;

typedef struct {
    NnBatchMode batchMode;
} NnCastOpCodeConfig;

typedef struct {
    // empty
} NnRepeatZOpCodeConfig;

typedef struct {
    NnUint indexPipeIndex;
    NnUint f16;     // 1: store the row as 16-bit floats (half the bytes of the slot)
    NnUint headDim; // >0 with f16: store head-major [nKvHeads0][seqLen][headDim] for contiguous per-head attention scans
    NnUint seqLen;  // >0 with f16: explicit slot count (lets the KV buffer be allocated at half F32 size)
} NnShiftOpCodeConfig;

typedef struct {
    // empty
} NnSoftmaxOpCodeConfig;

typedef struct {
    NnUint k;
    NnUint normTopk;
    NnUint indexesBufferIndex;
    NnUint inputIsLogits; // 1: input is raw router logits (SOFTMAX skipped); requires normTopk == 1
} NnMoeGateOpCodeConfig;

typedef struct {
    NnUint multiplierBufferIndex;
} NnSigmoidMulOpConfig;

typedef struct {
    NnUint isQ;
    NnUint positionPipeIndex;
    NnUint ropeCacheBufferIndex;
    NnUint rotaryDim;
    NnRopeSlice slice;
} NnPartialRopeOpConfig;

typedef struct {
    NnUint stateBufferIndex;
    NnUint positionPipeIndex;
    NnUint kernelSize;
    NnUint applySilu;
} NnCausalConv1DOpConfig;

typedef struct {
    NnUint keyBufferIndex;
    NnUint valueBufferIndex;
    NnUint aBufferIndex;
    NnUint bBufferIndex;
    NnUint recurrentStateBufferIndex;
    NnUint positionPipeIndex;
    NnUint nKeyHeads;
    NnUint nValueHeads;
    NnUint keyHeadDim;
    NnUint valueHeadDim;
    // 0: one state, updated in place. >= 2: that many states per head, found by position, so that positions can be
    // replayed (speculative decoding). The state buffer then has nStateSlots * keyHeadDim + 1 rows per head.
    NnUint nStateSlots;
} NnGatedDeltaNetOpConfig;

#define NN_HC_MAX_STREAMS 8
#define NN_NGRAM_MAX_GRAM 8
#define NN_NGRAM_MAX_HEADS 32

typedef struct {
    NnUint nStreams;
    float epsilon;
} NnHcNormOpConfig;

typedef struct {
    NnUint gateBufferIndex;
    NnUint nStreams;
} NnHcMixOpConfig;

typedef struct {
    NnUint injectBufferIndex;
    NnUint nStreams;
    float injectScale;
    NnUint isInit; // 1: every stream becomes a copy of the input
} NnHcCombineOpConfig;

typedef struct {
    float scale;
} NnScaleSiluOpConfig;

typedef struct {
    // empty
} NnSigmoidOpConfig;

typedef struct {
    // empty
} NnSharedGateScaleOpConfig;

typedef struct {
    NnUint positionPipeIndex;
    NnUint historyBufferIndex;
    NnUint nGram;
    NnUint headsPerGram;
    NnUint headDim;
    NnUint eosToken;
    std::uint64_t multipliers[NN_NGRAM_MAX_GRAM];
    std::uint64_t offsets[NN_NGRAM_MAX_HEADS];
    std::uint64_t vocabSizes[NN_NGRAM_MAX_HEADS];
} NnNgramEmbedOpConfig;

typedef struct {
    NnUint queryBufferIndex;
    NnUint valueBufferIndex;
    NnUint nStreams;
} NnPleGateOpConfig;

typedef struct {
    NnUint stateBufferIndex;
    NnUint positionPipeIndex;
    NnUint kernelSize;
    NnUint dilation;
    NnUint applySilu;
} NnDilatedConv1DOpConfig;

#define NN_HC_HISTORY_SHIFT 0u // out[b] = wide residual of the previous position, then keep in[b] for its position
#define NN_HC_HISTORY_LOAD 1u  // out[b] = wide residual kept for the previous position
#define NN_HC_HISTORY_STORE 2u // keep in[b] for its position

typedef struct {
    NnUint ringBufferIndex;
    NnUint positionPipeIndex;
    NnUint mode;
} NnHcHistoryOpConfig;

typedef struct {
    NnUint streamsBufferIndex;
    NnUint nStreams;
} NnHcPairOpConfig;

typedef struct {
    NnUint nStreams;
} NnHcStackOpConfig;

typedef struct {
    NnUint positionPipeIndex;
    NnUint ropeCacheBufferIndex;
    NnUint kRawRingBufferIndex;     // persistent [ringSize, headDim] F32 ring buffer
    NnUint pooledKCacheBufferIndex; // persistent [seqLen/compressRatio, headDim/2 or headDim] F16/F32 pooled K cache
    NnUint nHeads;
    NnUint headDim;
    NnUint rotaryDim;
    NnUint topK;
    NnUint compressRatio;
    NnUint seqLen;
    NnUint ringSize;
    NnUint kvOnly;
    NnUint pooledF16;
    float epsilon;
} NnQwen4IndexerOpConfig;

// DeepSeek-V4.1 op configs
typedef struct {
    float epsilon;
} NnDsv4HcFlatNormOpConfig;

typedef struct {
    NnUint hcCount;       // 4
    NnUint sinkhornIters; // 20
    float hcEps;          // 1e-6
} NnDsv4HcSinkhornOpConfig;

typedef struct {
    NnUint mixBufferIndex;
    NnUint hcCount;       // 4
    NnUint copyStream0;   // 1 on layer 0 attention (identity stream 0), 0 otherwise
} NnDsv4HcPreOpConfig;

typedef struct {
    NnUint residualBufferIndex;
    NnUint mixBufferIndex;
    NnUint hcCount;       // 4
} NnDsv4HcPostOpConfig;

typedef struct {
    NnUint positionPipeIndex;
    NnUint ropeCacheBufferIndex;
    NnUint nHeads;
    NnUint headDim;       // 512
    NnUint rotaryDim;     // 64
    NnUint rotaryOffset;  // 448
    NnUint seqLen;
    float ropeTheta;      // 10000 (layers 0-1) or 160000 (layers 2-39)
    NnUint ropeOrigCtx;   // 0 (no YaRN) or 65536 (YaRN)
    float yarnFactor;     // 16.0
    float yarnBetaFast;   // 32.0
    float yarnBetaSlow;   // 1.0
    NnUint isInverse;     // 0 forward, 1 inverse (deRoPE after attention)
} NnDsv4RopeOpConfig;

typedef struct {
    NnUint positionPipeIndex;
    NnUint windowSize;    // 128
    NnUint ringCapacity;  // 0 => windowSize; 256 => rollback-safe ring for speculative decoding
} NnDsv4KvWriteOpConfig;

typedef struct {
    NnUint positionPipeIndex;
    NnUint kvCacheBufferIndex;   // persistent [ringCapacity, headDim] F32 ring
    NnUint localHeads;
    NnUint headDim;              // 512
    NnUint windowSize;           // 128
    float kqScale;               // 1 / sqrt(headDim)
    NnUint ropeCacheBufferIndex; // UINT_MAX = plain F32; otherwise apply inline inverse RoPE + Q80 output
    NnUint rotaryDim;            // 64
    NnUint rotaryOffset;         // 448
    NnUint seqLen;
    NnUint ringCapacity;         // 0 => windowSize; 256 => rollback-safe ring
    NnUint compressKvBufferIndex;   // UINT_MAX => SWA-only; otherwise [seqLen/ratio, headDim] F32
    NnUint compressTopkBufferIndex; // UINT_MAX => SWA-only; otherwise [nBatches, compressTopK] int32-as-F32
    NnUint compressTopK;            // 512 (0 => disabled)
    NnUint isYocoConsumer;          // 1 for layers >= yoco boundary (clamp SWA window start to gDsv4YocoSwaMinPos)
} NnDsv4SwaAttOpConfig;

typedef struct {
    NnUint hcCount;       // 4
    NnUint sinkhornIters; // 20
    float normEps;        // 1e-20
    float hcEps;          // 1e-6
} NnDsv4HcMixesOpConfig;

typedef struct {
    NnUint mixBufferIndex;
    NnUint curF32BufferIndex; // UINT_MAX if F32 copy not needed (attn); valid buffer for FFN router
    NnUint hcCount;           // 4
    NnUint copyStream0;       // 1 on layer 0 attn
    float epsilon;            // 1e-20
} NnDsv4HcPreNormCastOpConfig;

typedef struct {
    NnUint nGroups;       // localGroups = oGroups / nNodes
    NnUint groupIn;       // (nHeads / oGroups) * headDim = 4096
    NnUint groupOut;      // oLoraRank = 1024
} NnDsv4GroupMatmulOpConfig;

typedef struct {
    NnUint k;                  // 6
    NnUint indexesBufferIndex; // [nBatches, k] F32 expert indices
    NnUint normWeights;        // 1
    float routedScale;         // 1.5
    float normEps;             // 1e-20
    NnUint layerIdx;           // 0..nLayers-1 for main MoE, ~0u for DSpark
    NnUint nLayers;            // >0 for main MoE, 0 for DSpark/test
} NnDsv4MoeGateOpConfig;

typedef struct {
    NnUint upBufferIndex;
    float limit;               // 10.0
} NnDsv4SwigluClampOpConfig;

#define NN_DSV4_ENGRAM_MAX_PATH 512
typedef struct {
    NnUint positionPipeIndex;
    NnUint historyBufferIndex; // persistent [seqLen] int32 stored as F32-typed buffer
    NnUint nGram;              // 4
    NnUint headsPerGram;       // 8
    NnUint headDim;            // 256
    NnUint padTokenId;         // 2
    NnUint nRows;              // 768022850
    std::uint64_t multipliers[NN_NGRAM_MAX_GRAM];
    std::uint64_t offsets[NN_NGRAM_MAX_HEADS];
    std::uint64_t vocabSizes[NN_NGRAM_MAX_HEADS];
    std::uint64_t tableFileOffset; // byte offset of per_layer_token_embd.weight inside external shard
    char tableFilePath[NN_DSV4_ENGRAM_MAX_PATH]; // path to external GGUF shard 8 (optional)
    NnUint colStart; // first head column owned by this node (0..nCols-1)
    NnUint colCount; // number of head columns owned (0 => all nCols)
    NnUint loadToRam; // 1 => preload owned row slice into local NUMA RAM on weight load
} NnDsv4EngramEmbedOpConfig;

typedef struct {
    NnUint resBufferIndex; // inpL [nBatches, hcCount * dim], updated in place
    NnUint hcCount;        // 4
    NnUint dim;            // 5120
    float normEps;         // 1e-20
} NnDsv4EngramGateOpConfig;

typedef struct {
    NnUint hcCount;        // 4
    NnUint slotIndex;      // 0, 1, 2 for target layers
    NnUint nTargetLayers;  // 3
} NnDsv4DsparkFeatOpConfig;

typedef struct {
    NnUint positionPipeIndex;
    NnUint kvCacheBufferIndex;   // persistent [ringCapacity, headDim] F32 ring (committed main KV)
    NnUint blockKvBufferIndex;   // temporary [nBatches, headDim] F32 block KV
    NnUint localHeads;
    NnUint headDim;              // 512
    NnUint windowSize;           // 128
    NnUint ringCapacity;         // 256
    float kqScale;               // 1 / sqrt(headDim)
    NnUint ropeCacheBufferIndex; // plain RoPE cache (theta=10000)
    NnUint rotaryDim;            // 64
    NnUint rotaryOffset;         // 448
    NnUint seqLen;
} NnDsv4DsparkAttOpConfig;

typedef struct {
    NnUint q80BufferIndex; // UINT_MAX or [nBatches, markovRank] Q80 buffer
    NnUint vocabSize;
    NnUint markovRank;     // 256
} NnDsv4DsparkMarkovEmbedOpConfig;

typedef struct {
    NnUint positionPipeIndex;    // holds step_i in [0, blockSize)
    NnUint baseLogitsBufferIndex;// [nBatches, localVocab] F32 from Program 1
    NnUint xPreBufferIndex;      // [nBatches, dim] F32 (un-normed hc_pre from Program 1)
    NnUint markovEmbBufferIndex; // [nBatches, markovRank] F32 from markov_embed
    NnUint confPipeIndex;        // [nBatches, 1] F32 pipe for confidence output on root
    NnUint dim;                  // 5120
    NnUint markovRank;           // 256
    NnUint computeConf;          // 1 on root, 0 on workers
} NnDsv4DsparkAddConfOpConfig;

typedef struct {
    NnUint positionPipeIndex;
    NnUint gateBufferIndex;        // UINT_MAX if compressRatio == 1; otherwise [nBatches, headDim] F32
    NnUint kvStateBufferIndex;     // UINT_MAX if compressRatio == 1; otherwise [stateRingCap, headDim] F32
    NnUint scoreStateBufferIndex;  // UINT_MAX if compressRatio == 1; otherwise [stateRingCap, headDim] F32
    NnUint compressKvCacheBufferIndex; // persistent [seqLen/ratio, headDim] F32
    NnUint ropeCacheBufferIndex;   // yarnRopeCacheBuf
    NnUint compressRatio;          // 1 or 2
    NnUint headDim;                // 512
    NnUint rotaryDim;              // 64
    NnUint rotaryOffset;           // 448
    NnUint seqLen;
    NnUint stateRingCap;           // 16 (rollback-safe partial group ring)
    float normEps;                 // 1e-20
} NnDsv4DsaCompressOpConfig;

typedef struct {
    NnUint positionPipeIndex;
    NnUint indexKCacheBufferIndex; // persistent [seqLen/ratio, indexHeadDim] F32
    NnUint ropeCacheBufferIndex;   // yarnRopeCacheBuf
    NnUint compressRatio;          // 1 or 2
    NnUint indexHeadDim;           // 128
    NnUint rotaryDim;              // 64
    NnUint rotaryOffset;           // 64
    NnUint seqLen;
    float normEps;                 // 1e-20
} NnDsv4DsaIndexKWriteOpConfig;

typedef struct {
    NnUint positionPipeIndex;
    NnUint weightsBufferIndex;     // [nBatches, indexNHeads] F32 from dsa_idx_proj
    NnUint indexKCacheBufferIndex; // persistent [seqLen/ratio, indexHeadDim] F32
    NnUint ropeCacheBufferIndex;   // yarnRopeCacheBuf
    NnUint candMaskBufferIndex;    // UINT_MAX or [nBatches, maxCandLen] uint8-as-F32
    NnUint compressRatio;          // 1 or 2
    NnUint indexNHeads;            // 32
    NnUint indexHeadDim;           // 128
    NnUint rotaryDim;              // 64
    NnUint rotaryOffset;           // 64
    NnUint topK;                   // 512
    NnUint seqLen;
    NnUint isCandidateSource;      // 1 on layer 20
    NnUint usesCandidates;         // 1 on layers 24,28,32,36
    NnUint candTopKBlocks;         // 2048
    NnUint candBlockSize;          // 8
} NnDsv4DsaIndexOpConfig;

// utility functions

const char *opCodeToString(NnOpCode code);
const char *opQuantTypeToString(NnOpQuantType type);
const char *hiddenActToString(NnHiddenAct act);
const char *ropeTypeToString(NnRopeType type);

NnSize getBytes(NnFloatType floatType, NnSize n);
NnSize getBlockSize(NnFloatType floatType);
NnOpQuantType getOpQuantType(NnFloatType input, NnFloatType weight, NnFloatType output);
NnSize3D size0();
NnSize3D size1D(NnFloatType floatType, NnUint x);
NnSize3D size2D(NnFloatType floatType, NnUint y, NnUint x);
NnSize3D size3D(NnFloatType floatType, NnUint z, NnUint y, NnUint x);
NnPointerConfig pointerBatchConfig(NnPointerSource source, NnUint index);
NnPointerConfig pointerBatchedSliceConfig(NnPointerSource source, NnUint index);
NnPointerConfig pointerRawConfig(NnPointerSource source, NnUint index);
bool hasPointerContinuousMemory(NnPointerConfig *config);

void releaseNetConfig(NnNetConfig *netConfig);
void releaseNodeConfig(NnNodeConfig *nodeConfig);

void printNodeRequiredMemory(NnNetConfig *netConfig, NnNodeConfig *nodeConfig);

class Timer {
private:
    std::chrono::time_point<std::chrono::high_resolution_clock> startTime;
public:
    Timer();
    void reset();
    NnUint elapsedMiliseconds();
    NnUint elapsedMicroseconds();
};

// slicers

NnKvCacheSlice sliceKvCache(NnUint kvDim, NnUint seqLen, NnUint nNodes);
NnRowMatmulSlice sliceRowMatmul(NnFloatType type, NnUint nNodes, NnUint n, NnUint d);
NnColMatmulSlice sliceColMatmul(NnFloatType type, NnUint nNodes, NnUint n, NnUint d);
NnRopeSlice sliceRope(NnRopeType type, NnUint qDim, NnUint kvDim, NnUint nKvHeads, NnUint nNodes, NnUint seqLen, NnUint headDim, float ropeTheta, NnUint nodeIndex, NnUint nKvNodes = 0u);
NnUint kvSliceNodes(NnUint nKvHeads, NnUint nNodes);
NnMultiHeadAttSlice sliceMultiHeadAtt(NnUint nHeads, NnUint seqLen, NnUint nNodes, NnUint nBatches);

// splitters

NnUint splitRowMatmulWeight(NnRowMatmulSlice *slice, NnUint nodeIndex, NnByte *weight, NnByte *weight0);
NnUint splitColMatmulWeight(NnColMatmulSlice *slice, NnUint nodeIndex, NnByte *weight, NnByte *weight0);

// rope

void fullfillRopeCache(const NnRopeOpConfig *config, float *cache);

extern NnUint gDsv4TreeCommitBranch;
extern float gDsv4MoeTopP;
extern NnUint gDsv4MoeMinK;
extern NnUint gDsv4MoeEdgeProtect;
extern char gDsv4MoeModeDesc[96];
void dsv4ResetMoeStats();
void dsv4RecordMoeKept(NnUint layerIdx, NnUint kept);
void dsv4GetMoeRawStats(unsigned long long *outSum, unsigned long long *outCnt);
double dsv4GetMoeAvgK(unsigned long long *outTokens = nullptr);
void dsv4PrintMoeLayerStats(const char *tag);
extern NnUint gDsv4TreeCommitPos;
extern NnUint gDsv4TreeCommitToken;
extern NnUint gDsv4YocoSwaMinPos;
extern NnUint gDsv4MoeSpecBudget;    // 0 = off, >=6 = MoE-Spec per-layer active expert cap during decode verify (batch 2..8)
extern NnUint gDsv4DsaRefreshInterval; // 1 = exact every step, >1 = HKV working-set reuse interval in decode
extern NnUint gNnSyncQ4Mode;         // 0 = Q8_0 wire, 1 = FWHT-32 + Q4_0 wire, 2 = Echo + FWHT-32 + Q4_0 wire
void nnResetEchoError();

#define LLM_PROGRAM_YOCO_PREFILL 3u
#define LLM_PROGRAM_KV_SLOT 0xFFFFFFFEu
#define DSV4_KV_SLOT_FLAG_LOAD_SNAP 1u
#define DSV4_KV_SLOT_FLAG_SAVE_SNAP 2u
void dsv4ExecuteKvSlotOp(NnUint saveSlot, NnUint saveLen, NnUint loadSlot, NnUint flags, NnUint snapSlot);
void dsv4ClearKvRegistry();

#endif
