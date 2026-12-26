#ifndef DSV41_GRAPH_HPP
#define DSV41_GRAPH_HPP

#include "../../graphs/graph.hpp"
#include <cstdint>
#include <string>
#include <vector>

// Header keys of a DeepSeek-V4.1-Flash model file written by converter/convert-model-dsv41-gguf.py
enum Dsv41LlmHeaderKey {
    DSV41_VERSION = 0,
    DSV41_ARCH_TYPE = 1,
    DSV41_DIM = 2,
    DSV41_N_LAYERS = 3,
    DSV41_N_HEADS = 4,
    DSV41_N_KV_HEADS = 5,
    DSV41_VOCAB_SIZE = 6,
    DSV41_MAX_SEQ_LEN = 7,
    DSV41_ROPE_THETA = 8,
    DSV41_COMPRESS_ROPE_THETA = 9,
    DSV41_ROPE_ORIG_CTX = 10,
    DSV41_ROPE_YARN_FACTOR = 11,
    DSV41_ROPE_YARN_BETA_FAST = 12,
    DSV41_ROPE_YARN_BETA_SLOW = 13,
    DSV41_WEIGHT_FLOAT_TYPE = 14,
    DSV41_EXPERT_FLOAT_TYPE = 15,
    DSV41_HEAD_DIM = 16,
    DSV41_ROTARY_DIM = 17,
    DSV41_Q_LORA_RANK = 18,
    DSV41_O_LORA_RANK = 19,
    DSV41_O_GROUPS = 20,
    DSV41_SLIDING_WINDOW = 21,
    DSV41_N_EXPERTS = 22,
    DSV41_N_ACTIVE_EXPERTS = 23,
    DSV41_MOE_HIDDEN_DIM = 24,
    DSV41_SHARED_HIDDEN_DIM = 25,
    DSV41_ROUTED_SCALE_X1000 = 26,
    DSV41_SWIGLU_LIMIT_X1000 = 27,
    DSV41_HC_COUNT = 28,
    DSV41_HC_SINKHORN_ITERS = 29,
    DSV41_ENGRAM_N_LAYERS = 30,
    DSV41_ENGRAM_LAYER_0 = 31,
    DSV41_ENGRAM_LAYER_1 = 32,
    DSV41_ENGRAM_NGRAM_SIZE = 33,
    DSV41_ENGRAM_HEADS_PER_NGRAM = 34,
    DSV41_ENGRAM_HEAD_DIM = 35,
    DSV41_ENGRAM_N_ROWS = 36,
    DSV41_ENGRAM_PAD_ID = 37,
    DSV41_INDEXER_N_HEADS = 38,
    DSV41_INDEXER_HEAD_DIM = 39,
    DSV41_INDEXER_TOP_K = 40,
    DSV41_CAND_SRC_LAYER = 41,
    DSV41_CAND_TOPK_BLOCKS = 42,
    DSV41_CAND_BLOCK_SIZE = 43,
    DSV41_N_HEADER_KEYS = 44,
};

#define DSV41_ARCH 0xABD001
#define DSV41_DEFAULT_SEQ_LEN 4096u
#define DSV41_MAX_ENGRAM_LAYERS 2u
#define DSV41_MAX_LAYERS 64u
#define DSV41_DSPARK_MAX_TARGETS 4u

enum Dsv41DsparkHeaderKey {
    DSPARK_VERSION = 0,
    DSPARK_DIM = 1,
    DSPARK_N_LAYERS = 2,
    DSPARK_N_HEADS = 3,
    DSPARK_N_KV_HEADS = 4,
    DSPARK_HEAD_DIM = 5,
    DSPARK_ROTARY_DIM = 6,
    DSPARK_Q_LORA_RANK = 7,
    DSPARK_O_LORA_RANK = 8,
    DSPARK_O_GROUPS = 9,
    DSPARK_SLIDING_WINDOW = 10,
    DSPARK_ROPE_THETA = 11,
    DSPARK_N_EXPERTS = 12,
    DSPARK_N_ACTIVE_EXPERTS = 13,
    DSPARK_MOE_HIDDEN_DIM = 14,
    DSPARK_SHARED_HIDDEN_DIM = 15,
    DSPARK_ROUTED_SCALE_X1000 = 16,
    DSPARK_SWIGLU_LIMIT_X1000 = 17,
    DSPARK_HC_COUNT = 18,
    DSPARK_HC_SINKHORN_ITERS = 19,
    DSPARK_VOCAB_SIZE = 20,
    DSPARK_BLOCK_SIZE = 21,
    DSPARK_NOISE_TOKEN_ID = 22,
    DSPARK_MARKOV_RANK = 23,
    DSPARK_N_TARGET_LAYERS = 24,
    DSPARK_TARGET_LAYER_0 = 25,
    DSPARK_TARGET_LAYER_1 = 26,
    DSPARK_TARGET_LAYER_2 = 27,
    DSPARK_WEIGHT_FLOAT_TYPE = 28,
    DSPARK_EXPERT_FLOAT_TYPE = 29,
    DSPARK_N_HEADER_KEYS = 30,
};

enum Dsv41DsaHeaderKey {
    DSA_VERSION = 0,
    DSA_DIM = 1,
    DSA_N_LAYERS = 2,
    DSA_HEAD_DIM = 3,
    DSA_Q_LORA_RANK = 4,
    DSA_ROTARY_DIM = 5,
    DSA_INDEX_N_HEADS = 6,
    DSA_INDEX_HEAD_DIM = 7,
    DSA_INDEX_TOPK = 8,
    DSA_CAND_SOURCE_LAYER = 9,
    DSA_CAND_TOPK_BLOCKS = 10,
    DSA_CAND_BLOCK_SIZE = 11,
    DSA_N_KV_SOURCES = 12,
    DSA_N_IDX_SOURCES = 13,
    DSA_WEIGHT_FLOAT_TYPE = 14,
    DSA_N_HEADER_KEYS = 15,
};

struct Dsv41LlmHeader : public LlmHeader {
    int values[DSV41_N_HEADER_KEYS];
    NnUint dim;
    NnUint nLayers;
    NnUint nHeads;
    NnUint headDim;
    NnUint rotaryDim;
    NnUint qLoraRank;
    NnUint oLoraRank;
    NnUint oGroups;
    NnUint slidingWindow;
    NnFloatType expertType;
    float ropeTheta;
    float compressRopeTheta;
    NnUint ropeOrigCtx;
    float ropeYarnFactor;
    float ropeYarnBetaFast;
    float ropeYarnBetaSlow;
    float normEpsilon;
    float hcEpsilon;
    NnUint nExperts;
    NnUint nActiveExperts;
    NnUint moeHiddenDim;
    NnUint sharedHiddenDim;
    float routedScale;
    float swigluLimit;
    NnUint hcCount;
    NnUint hcSinkhornIters;
    NnUint engramNLayers;
    int engramLayers[DSV41_MAX_ENGRAM_LAYERS];
    NnUint engramNgramSize;
    NnUint engramHeadsPerNgram;
    NnUint engramNHeads; // (ngramSize - 1) * headsPerNgram = 24
    NnUint engramHeadDim;
    NnUint engramDim;    // engramNHeads * engramHeadDim = 6144
    NnUint engramNRows;
    NnUint engramPadId;
    NnUint engramHashCount;
    std::int64_t engramHash[DSV41_MAX_ENGRAM_LAYERS * (NN_NGRAM_MAX_GRAM + 2u * NN_NGRAM_MAX_HEADS)];
    std::int32_t compressRatios[DSV41_MAX_LAYERS];
    // Optional DSpark speculative draft model (loaded when DLLAMA_DSPARK_MODEL is set)
    bool hasDspark;
    std::string dsparkPath;
    NnSize dsparkHeaderSize;
    NnSize dsparkFileSize;
    NnUint dsparkNLayers;
    NnUint dsparkSlidingWindow;
    float dsparkRopeTheta;
    NnUint dsparkNExperts;
    NnUint dsparkNActiveExperts;
    NnUint dsparkMoeHiddenDim;
    NnUint dsparkSharedHiddenDim;
    float dsparkRoutedScale;
    float dsparkSwigluLimit;
    NnUint dsparkBlockSize;
    NnUint dsparkNoiseTokenId;
    NnUint dsparkMarkovRank;
    NnUint dsparkNTargetLayers;
    NnUint dsparkTargetLayers[DSV41_DSPARK_MAX_TARGETS];
    NnFloatType dsparkWeightType;
    NnFloatType dsparkExpertType;
    // Optional DSA (Compressed KV + Indexer) sideband (loaded when DLLAMA_DSA_MODEL is set)
    bool hasDsa;
    std::string dsaPath;
    NnSize dsaHeaderSize;
    NnSize dsaFileSize;
    NnUint dsaIndexNHeads;
    NnUint dsaIndexHeadDim;
    NnUint dsaIndexTopK;
    int dsaCandSourceLayer;
    NnUint dsaCandTopKBlocks;
    NnUint dsaCandBlockSize;
    NnFloatType dsaWeightType;
    std::vector<int> dsaKvSources;
    std::vector<int> dsaIdxSources;
};

struct Dsv41LlmGraph : public LlmGraph {
    NnUint xPipeIndex;
    NnUint engramPipeIndices[DSV41_MAX_ENGRAM_LAYERS];
    NnSize3D tokenEmbeddingSize;
    NnSize3D engramTokenMapSize;
    NnSize3D engramTokenMapWeightSize;
    std::vector<NnUint> engramRamNodes;
    NnSize3D engramGateSize;
    NnSize3D hcMixesWeightSize;
    NnSize3D rmsNormSize;
    NnSize3D qANormSize;
    NnSize3D kvNormSize;
    NnSize3D wqaSize;
    NnSize3D wkvSize;
    NnSize3D moeGateSize;
    NnSize3D moeBiasSize;
    NnRowMatmulSlice engramKvSlice;
    NnRowMatmulSlice wqbSlice;
    NnRowMatmulSlice sinksSlice;
    NnColMatmulSlice wobSlice;
    NnRowMatmulSlice moeW1Slice;
    NnRowMatmulSlice moeW3Slice;
    NnColMatmulSlice moeW2Slice;
    NnRowMatmulSlice shW1Slice;
    NnRowMatmulSlice shW3Slice;
    NnColMatmulSlice shW2Slice;
    NnRowMatmulSlice wclsSlice;
    NnUint localGroups;
    NnUint groupIn;
    NnSize woAGroupBytes;
    // On-the-fly dense Q4_0 overrides (main model only; file layout & DSpark keep original types)
    NnFloatType mainDenseWt;
    NnFloatType mainWqaWt;
    NnFloatType mainLogitsWt;
    NnSize3D mainWqaSize;
    NnRowMatmulSlice mainWqbSlice;
    NnColMatmulSlice mainWobSlice;
    NnRowMatmulSlice mainShW1Slice;
    NnRowMatmulSlice mainShW3Slice;
    NnColMatmulSlice mainShW2Slice;
    NnRowMatmulSlice mainWclsSlice;
    NnSize mainWoAGroupBytes;
    // Direct pointers into node 0 engram_embed op configs so loadGraph can populate external table path/offset from .m.json
    NnDsv4EngramEmbedOpConfig *engramOpConfigs[DSV41_MAX_ENGRAM_LAYERS];
    // DSpark graph slices & sizes
    bool useDspark;
    NnSize3D dsparkMoeGateSize;
    NnSize3D dsparkMoeBiasSize;
    NnSize3D dsparkMarkovW1Size;
    NnSize3D dsparkConfProjSize;
    NnRowMatmulSlice dsparkFcSlice;
    NnRowMatmulSlice dsparkMoeW1Slice;
    NnRowMatmulSlice dsparkMoeW3Slice;
    NnColMatmulSlice dsparkMoeW2Slice;
    NnRowMatmulSlice dsparkShW1Slice;
    NnRowMatmulSlice dsparkShW3Slice;
    NnColMatmulSlice dsparkShW2Slice;
    NnRowMatmulSlice dsparkMarkovW2Slice;
    // On-the-fly Q4_0 overrides for DSpark draft model (Weights That Stay: L3-resident draft head, 100% lossless!)
    NnFloatType dsparkDenseWt;
    NnFloatType dsparkLogitsWt;
    NnSize3D dsparkWqaSize;
    NnRowMatmulSlice dsparkWqbSlice;
    NnColMatmulSlice dsparkWobSlice;
    NnSize dsparkWoAGroupBytes;
    NnRowMatmulSlice dsparkFcQSlice;
    NnRowMatmulSlice dsparkShW1QSlice;
    NnRowMatmulSlice dsparkShW3QSlice;
    NnColMatmulSlice dsparkShW2QSlice;
    NnRowMatmulSlice dsparkMarkovW2QSlice;
    NnRowMatmulSlice dsparkWclsSlice;
    // DSA graph sizes
    bool useDsa;
    NnSize3D dsaCompKvSize;
    NnSize3D dsaCompGateSize;
    NnSize3D dsaCompNormSize;
    NnSize3D dsaIdxKSize;
    NnSize3D dsaIdxKNormSize;
    NnSize3D dsaIdxQbSize;
    NnSize3D dsaIdxProjSize;
};

class Dsv41LlmModel : public LlmModel {
public:
    Dsv41LlmModel();
    std::unique_ptr<LlmHeader> loadHeader(
        FILE *file, int magic, NnUint maxSeqLen, NnFloatType syncType) const override;
    void printHeader(const LlmHeader *header) const override;
    std::unique_ptr<LlmGraph> buildGraph(
        LlmHeader *header, NnUint nNodes, NnUint nBatches) const override;
    void loadGraph(const char *path, LlmGraph *graph, NnRootWeightLoader *loader) const override;
    NnUint kvRollbackWindow(const LlmHeader *header) const override {
        const Dsv41LlmHeader *h = (const Dsv41LlmHeader *)header;
        NnUint w = h->slidingWindow > 0u ? h->slidingWindow : 128u;
        if (h->hasDspark && h->dsparkSlidingWindow > 0u && h->dsparkSlidingWindow < w)
            w = h->dsparkSlidingWindow;
        return w;
    }
    NnUint kvPrefixAlign(const LlmHeader *header) const override {
        const Dsv41LlmHeader *h = (const Dsv41LlmHeader *)header;
        NnUint r = 1u;
        if (h->hasDsa) {
            for (NnUint il = 0u; il < h->nLayers; il++)
                if (h->compressRatios[il] > (int)r) r = (NnUint)h->compressRatios[il];
        }
        return r;
    }
    bool supportsKvSnapshot(const LlmHeader *header) const override {
        return header->magic == LLM_MAGIC_DSV41;
    }
    bool hasDraftBlock(const LlmHeader *header) const override {
        const Dsv41LlmHeader *h = (const Dsv41LlmHeader *)header;
        return h->magic == LLM_MAGIC_DSV41 && h->hasDspark && h->specDraft > 0u;
    }
    bool isDspark(const LlmHeader *header) const override {
        return hasDraftBlock(header);
    }
    NnUint dsparkBlockSize(const LlmHeader *header) const override {
        const Dsv41LlmHeader *h = (const Dsv41LlmHeader *)header;
        return h->hasDspark ? h->dsparkBlockSize : 0u;
    }
    NnUint dsparkNoiseTokenId(const LlmHeader *header) const override {
        const Dsv41LlmHeader *h = (const Dsv41LlmHeader *)header;
        return h->hasDspark ? h->dsparkNoiseTokenId : 0u;
    }
    Summary summary(const LlmHeader *header) const override {
        const Dsv41LlmHeader *h = (const Dsv41LlmHeader *)header;
        return Summary{"DeepSeek-V4.1", h->dim, h->nLayers, h->nExperts, h->nActiveExperts};
    }
};

#endif
