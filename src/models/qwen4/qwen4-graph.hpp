#ifndef QWEN4_GRAPH_HPP
#define QWEN4_GRAPH_HPP

#include "../../graphs/graph.hpp"
#include <cstdint>

// Header keys of a Qwen4 model file, written by converter/convert-model-qwen4-gguf.py
enum Qwen4LlmHeaderKey {
    QWEN4_VERSION = 0,
    QWEN4_ARCH_TYPE = 1,
    QWEN4_DIM = 2,
    QWEN4_N_LAYERS = 3,
    QWEN4_N_HEADS = 4,
    QWEN4_N_KV_HEADS = 5,
    QWEN4_VOCAB_SIZE = 6,
    QWEN4_SEQ_LEN = 7,
    QWEN4_ROPE_THETA = 8,
    QWEN4_WEIGHT_FLOAT_TYPE = 9,
    QWEN4_HEAD_DIM = 10,
    QWEN4_ROTARY_DIM = 11,
    QWEN4_NORM_EPSILON = 12,
    QWEN4_FULL_ATTENTION_INTERVAL = 13,
    QWEN4_LINEAR_CONV_KERNEL_DIM = 14,
    QWEN4_LINEAR_KEY_HEAD_DIM = 15,
    QWEN4_LINEAR_VALUE_HEAD_DIM = 16,
    QWEN4_LINEAR_N_KEY_HEADS = 17,
    QWEN4_LINEAR_N_VALUE_HEADS = 18,
    QWEN4_N_EXPERTS = 19,
    QWEN4_N_ACTIVE_EXPERTS = 20,
    QWEN4_MOE_HIDDEN_DIM = 21,
    QWEN4_SHARED_HIDDEN_DIM = 22,
    QWEN4_HC_COUNT = 23,
    QWEN4_HC_LOW_RANK = 24,
    QWEN4_PLE_LAYER = 25,
    QWEN4_PLE_NGRAM_SIZE = 26,
    QWEN4_PLE_HEADS_PER_NGRAM = 27,
    QWEN4_PLE_CONV_KERNEL = 28,
    QWEN4_PLE_HEAD_DIM = 29,
    QWEN4_PLE_N_ROWS = 30,
    QWEN4_PLE_EOS_TOKEN_ID = 31,
    QWEN4_PLE_IMAGE_TOKEN_ID = 32,
    QWEN4_ROPE_SECTION_0 = 33,
    QWEN4_ROPE_SECTION_1 = 34,
    QWEN4_ROPE_SECTION_2 = 35,
    QWEN4_INDEXER_N_HEADS = 36,
    QWEN4_INDEXER_HEAD_DIM = 37,
    QWEN4_INDEXER_TOP_K = 38,
    QWEN4_INDEXER_COMPRESS_RATIO = 39,
    QWEN4_N_MTP_LAYERS = 40,
    QWEN4_N_HEADER_KEYS = 41,
};

#define QWEN4_ARCH 0xABCF01
#define QWEN4_DEFAULT_SEQ_LEN 4096u
// Recurrent state is kept for this many positions back, so a speculative batch of up to
// QWEN4_REPLAY_DEPTH - 1 rejected draft tokens can be replayed.
#define QWEN4_REPLAY_DEPTH 9u

struct Qwen4LlmHeader : public LlmHeader {
    int values[QWEN4_N_HEADER_KEYS];
    NnUint dim;
    NnUint nLayers;
    NnUint nHeads;
    NnUint headDim;
    NnUint rotaryDim;
    NnUint qDim;
    NnUint kvDim;
    float ropeTheta;
    float normEpsilon;
    NnUint fullAttentionInterval;
    NnUint linearConvKernelDim;
    NnUint linearKeyHeadDim;
    NnUint linearValueHeadDim;
    NnUint linearNKeyHeads;
    NnUint linearNValueHeads;
    NnUint nExperts;
    NnUint nActiveExperts;
    NnUint moeHiddenDim;
    NnUint sharedHiddenDim;
    NnUint hcCount;
    NnUint hcLowRank;
    NnUint pleLayer;
    NnUint pleNgramSize;
    NnUint pleHeadsPerNgram;
    NnUint pleConvKernel;
    NnUint pleHeadDim;
    NnUint pleNRows;
    NnUint pleEosTokenId;
    NnUint pleNHeads; // (ngram size - 1) * heads per ngram
    NnUint pleDim;    // pleNHeads * pleHeadDim
    // multipliers [ngram size], head offsets [pleNHeads], head vocab sizes [pleNHeads]
    std::int64_t pleHash[NN_NGRAM_MAX_GRAM + 2 * NN_NGRAM_MAX_HEADS];
    NnUint pleHashCount;
};

struct Qwen4Graph : public LlmGraph {
    NnRowMatmulSlice qSlice;
    NnRowMatmulSlice gateSlice;
    NnRowMatmulSlice kSlice;
    NnRowMatmulSlice vSlice;
    NnColMatmulSlice woSlice;
    NnRowMatmulSlice linearQSlice;
    NnRowMatmulSlice linearKSlice;
    NnRowMatmulSlice linearVSlice;
    NnRowMatmulSlice linearZSlice;
    NnRowMatmulSlice linearASlice;
    NnRowMatmulSlice linearBSlice;
    NnColMatmulSlice linearOutSlice;
    NnRowMatmulSlice w1Slice;
    NnColMatmulSlice w2Slice;
    NnRowMatmulSlice w3Slice;
    NnRowMatmulSlice shared1Slice;
    NnColMatmulSlice shared2Slice;
    NnRowMatmulSlice shared3Slice;
    NnRowMatmulSlice wclsSlice;
    NnUint xPipeIndex;
    NnUint plePipeIndex;
    NnSize3D tokenEmbeddingSize;
    NnSize3D pleTableSize;
    NnSize3D pleKeySize;
    NnSize3D pleValueSize;
    NnSize3D pleConvSize;
    NnSize3D hcNormSize;
    NnSize3D hcDownSize;
    NnSize3D hcInjectSize;
    NnSize3D hcUpSize;
    NnSize3D moeGateSize;
    NnSize3D sharedGateSize;
    NnSize3D qkRmsNormSize;
    bool hasMtp; // the MTP draft block is built as program 1
    bool useIndexer; // QSA sparse attention indexer (top-k pooled blocks)
};

// The draft block is built when the caller asked for draft tokens and the file has one (DLLAMA_MTP=0 turns it off).
bool qwen4HasMtp(const LlmHeader *header);

#endif
