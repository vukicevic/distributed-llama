#include "qwen4-graph.hpp"
#include "../../nn/nn-config-builder.hpp"
#include "../../mmap.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Qwen4 (llama.cpp arch "qwen4exp"): hyper-connections (hcCount residual streams, a low-rank mixer in place
// of the layer norms), linear (gated delta net) and full attention layers, MoE with a shared expert, and
// n-gram hash embeddings (PLE) added before one layer.
//
// Split between nodes: attention heads, experts' hidden units and the shared expert are sliced as in the
// other graphs. More nodes than KV heads is allowed: nodes then share KV heads. The wide residual and both mixers of a layer run on every node in full, so a layer still
// needs only two syncs. The sparse attention indexer is not used.
//
// MTP draft block (program 1, built when draft tokens are requested): one more full-attention layer that reads
// the wide residual of the previous position and the embedding of the current token, and predicts the token
// after it. Its K and V are also written at the end of every model forward, so its cache is always complete.

#define BUF(i) pointerBatchConfig(SRC_BUFFER, i)
#define PIPE(i) pointerBatchConfig(SRC_PIPE, i)

static bool isFullAttentionLayer(const Qwen4LlmHeader *header, NnUint layerIndex) {
    return (layerIndex + 1u) % header->fullAttentionInterval == 0u;
}

class Qwen4LlmModel : public LlmModel {
public:
    Qwen4LlmModel() : LlmModel({LLM_MAGIC_QWEN4}) {}
    std::unique_ptr<LlmHeader> loadHeader(
        FILE *file, int magic, NnUint maxSeqLen, NnFloatType syncType) const override;
    void printHeader(const LlmHeader *header) const override;
    std::unique_ptr<LlmGraph> buildGraph(
        LlmHeader *header, NnUint nNodes, NnUint nBatches) const override;
    void loadGraph(const char *path, LlmGraph *graph, NnRootWeightLoader *loader) const override;
    bool hasRecurrentState() const override { return true; }
    NnUint maxSpecDraft() const override { return QWEN4_REPLAY_DEPTH - 1u; }
    bool hasDraftBlock(const LlmHeader *header) const override { return qwen4HasMtp(header); }
};

static NnSize3D sizeRows(NnFloatType type, NnSize nRows, NnUint rowSize) {
    // size2D multiplies in 32 bits, which the PLE table overflows
    const NnSize length = nRows * (NnSize)rowSize;
    const NnSize nBytes = getBytes(type, length);
    return {type, 1u, (NnUint)nRows, rowSize, length, nBytes, nBytes};
}

std::unique_ptr<LlmHeader> Qwen4LlmModel::loadHeader(
    FILE *file, int magic, NnUint maxSeqLen, NnFloatType syncType) const {
    std::unique_ptr<Qwen4LlmHeader> header(new Qwen4LlmHeader());
    Qwen4LlmHeader *h = header.get();
    h->magic = magic;
    std::memset(h->values, 0, sizeof(h->values));

    if (fread(&h->headerSize, sizeof(int), 1, file) != 1)
        throw std::runtime_error("Cannot read Qwen4 header size");
    if (h->headerSize < 2u * sizeof(int) || (h->headerSize - 2u * sizeof(int)) % (2u * sizeof(int)) != 0u)
        throw std::runtime_error("Invalid Qwen4 header size");
    std::vector<int> buffer((h->headerSize - 2u * sizeof(int)) / sizeof(int));
    if (!buffer.empty() && fread(buffer.data(), buffer.size() * sizeof(int), 1, file) != 1)
        throw std::runtime_error("Cannot read Qwen4 header values");
    for (NnSize i = 0; i < buffer.size(); i += 2) {
        if (buffer[i] < 0 || buffer[i] >= QWEN4_N_HEADER_KEYS)
            throw std::runtime_error("Unsupported Qwen4 header key");
        h->values[buffer[i]] = buffer[i + 1];
    }
    const int *v = h->values;
    if (v[QWEN4_ARCH_TYPE] != QWEN4_ARCH)
        throw std::runtime_error("Unsupported Qwen4 architecture");
    h->version = v[QWEN4_VERSION];
    h->dim = v[QWEN4_DIM];
    h->nLayers = v[QWEN4_N_LAYERS];
    h->nHeads = v[QWEN4_N_HEADS];
    h->nKvHeads = v[QWEN4_N_KV_HEADS];
    h->vocabSize = v[QWEN4_VOCAB_SIZE];
    h->seqLen = v[QWEN4_SEQ_LEN];
    h->ropeTheta = (float)v[QWEN4_ROPE_THETA];
    h->weightType = (NnFloatType)v[QWEN4_WEIGHT_FLOAT_TYPE];
    h->headDim = v[QWEN4_HEAD_DIM];
    h->rotaryDim = v[QWEN4_ROTARY_DIM];
    h->normEpsilon = convertNormEpsilon(v[QWEN4_NORM_EPSILON]);
    h->fullAttentionInterval = v[QWEN4_FULL_ATTENTION_INTERVAL];
    h->linearConvKernelDim = v[QWEN4_LINEAR_CONV_KERNEL_DIM];
    h->linearKeyHeadDim = v[QWEN4_LINEAR_KEY_HEAD_DIM];
    h->linearValueHeadDim = v[QWEN4_LINEAR_VALUE_HEAD_DIM];
    h->linearNKeyHeads = v[QWEN4_LINEAR_N_KEY_HEADS];
    h->linearNValueHeads = v[QWEN4_LINEAR_N_VALUE_HEADS];
    h->nExperts = v[QWEN4_N_EXPERTS];
    h->nActiveExperts = v[QWEN4_N_ACTIVE_EXPERTS];
    h->moeHiddenDim = v[QWEN4_MOE_HIDDEN_DIM];
    h->sharedHiddenDim = v[QWEN4_SHARED_HIDDEN_DIM];
    h->hcCount = v[QWEN4_HC_COUNT];
    h->hcLowRank = v[QWEN4_HC_LOW_RANK];
    h->pleLayer = v[QWEN4_PLE_LAYER];
    h->pleNgramSize = v[QWEN4_PLE_NGRAM_SIZE];
    h->pleHeadsPerNgram = v[QWEN4_PLE_HEADS_PER_NGRAM];
    h->pleConvKernel = v[QWEN4_PLE_CONV_KERNEL];
    h->pleHeadDim = v[QWEN4_PLE_HEAD_DIM];
    h->pleNRows = v[QWEN4_PLE_N_ROWS];
    h->pleEosTokenId = v[QWEN4_PLE_EOS_TOKEN_ID];

    if (h->weightType != F_Q40)
        throw std::runtime_error("Qwen4 needs Q40 weights");
    if (syncType != F_Q80)
        throw std::runtime_error("Qwen4 needs --buffer-float-type q80");
    if (h->fullAttentionInterval == 0u || h->hcCount == 0u || h->hcCount > NN_HC_MAX_STREAMS)
        throw std::runtime_error("Invalid Qwen4 header");
    if (h->pleNgramSize < 2u || h->pleNgramSize > NN_NGRAM_MAX_GRAM)
        throw std::runtime_error("Unsupported Qwen4 n-gram size");
    h->pleNHeads = (h->pleNgramSize - 1u) * h->pleHeadsPerNgram;
    if (h->pleNHeads > NN_NGRAM_MAX_HEADS)
        throw std::runtime_error("Unsupported number of Qwen4 n-gram heads");
    h->pleDim = h->pleNHeads * h->pleHeadDim;
    h->qDim = h->headDim * h->nHeads;
    h->kvDim = h->headDim * h->nKvHeads;
    h->origSeqLen = h->seqLen;
    if (maxSeqLen > 0u) {
        if (h->seqLen > maxSeqLen) h->seqLen = maxSeqLen;
    } else if (h->seqLen > QWEN4_DEFAULT_SEQ_LEN) {
        // the model allows 1M tokens; the KV cache for that would not fit
        h->seqLen = QWEN4_DEFAULT_SEQ_LEN;
    }
    h->syncType = syncType;

    // The hash constants sit behind the embedding and the PLE table, and the graph needs them before any weight
    h->pleHashCount = h->pleNgramSize + 2u * h->pleNHeads;
    const NnSize hashOffset = h->headerSize +
        size2D(F_32, h->vocabSize, h->dim).nBytes +
        sizeRows(F_Q40, h->pleNRows, h->pleHeadDim).nBytes;
    const off_t position = ftello(file);
    if (fseeko(file, (off_t)hashOffset, SEEK_SET) != 0 ||
        fread(h->pleHash, sizeof(std::int64_t), h->pleHashCount, file) != h->pleHashCount ||
        fseeko(file, position, SEEK_SET) != 0)
        throw std::runtime_error("Cannot read Qwen4 n-gram hash constants");
    return std::unique_ptr<LlmHeader>(header.release());
}

void Qwen4LlmModel::printHeader(const LlmHeader *baseHeader) const {
    const Qwen4LlmHeader *h = static_cast<const Qwen4LlmHeader *>(baseHeader);
    printf("💡 Arch: Qwen4\n");
    printf("💡 Dim: %u\n", h->dim);
    printf("💡 HeadDim: %u\n", h->headDim);
    printf("💡 RotaryDim: %u\n", h->rotaryDim);
    printf("💡 VocabSize: %u\n", h->vocabSize);
    printf("💡 nLayers: %u\n", h->nLayers);
    printf("💡 nHeads: %u\n", h->nHeads);
    printf("💡 nKvHeads: %u\n", h->nKvHeads);
    printf("💡 FullAttentionInterval: %u\n", h->fullAttentionInterval);
    printf("💡 LinearHeads: k=%u, v=%u\n", h->linearNKeyHeads, h->linearNValueHeads);
    printf("💡 nExperts: %u\n", h->nExperts);
    printf("💡 nActiveExperts: %u\n", h->nActiveExperts);
    printf("💡 MoeHiddenDim: %u (shared %u)\n", h->moeHiddenDim, h->sharedHiddenDim);
    printf("💡 HyperConnections: %u streams, rank %u\n", h->hcCount, h->hcLowRank);
    printf("💡 Ple: layer %u, %u-gram, %u heads x %u, %u rows\n",
        h->pleLayer, h->pleNgramSize, h->pleNHeads, h->pleHeadDim, h->pleNRows);
    if (h->seqLen != h->origSeqLen)
        printf("💡 OrigSeqLen: %u\n", h->origSeqLen);
    printf("💡 SeqLen: %u\n", h->seqLen);
    printf("💡 NormEpsilon: %f\n", h->normEpsilon);
    printf("💡 RopeTheta: %.0f\n", h->ropeTheta);
}

bool qwen4HasMtp(const LlmHeader *header) {
    const Qwen4LlmHeader *h = static_cast<const Qwen4LlmHeader *>(header);
    const char *env = std::getenv("DLLAMA_MTP");
    return h->magic == LLM_MAGIC_QWEN4 && h->specDraft > 0u && h->values[QWEN4_N_MTP_LAYERS] == 1 &&
        !(env != nullptr && env[0] == '0');
}

struct Qwen4MixBuffers {
    NnUint res;      // hcCount * dim, the wide residual
    NnUint xn;       // normalized streams
    NnUint xnQ;
    NnUint lo;       // low-rank activations
    NnUint loQ;
    NnUint gate;     // hcCount * dim
    NnUint y;        // mixed stream, dim
    NnUint yQ;
    NnUint unusedExperts;
};

// Hyper-connection mixer: res -> y (and the scatter weights for the combine that follows the block).
// Weight ops are named <prefix>_norm, <prefix>_down, <prefix>_inject, <prefix>_up.
static void addHcMix(
    NnSegmentConfigBuilder &s, const Qwen4LlmHeader *h, const Qwen4Graph &n, const Qwen4MixBuffers &b,
    const std::string &prefix, NnUint index, bool hasInject, NnUint injectBufferIndex) {
    const NnMatmulOpConfig plain{0, 0, b.unusedExperts};
    s.addOp(OP_HC_NORM, (prefix + "_norm").c_str(), index, BUF(b.res), BUF(b.xn),
        n.hcNormSize, NnHcNormOpConfig{h->hcCount, h->normEpsilon});
    s.addOp(OP_CAST, (prefix + "_cast_xn").c_str(), index, BUF(b.xn), BUF(b.xnQ), size0(), NnCastOpCodeConfig{});
    s.addOp(OP_MATMUL, (prefix + "_down").c_str(), index, BUF(b.xnQ), BUF(b.lo), n.hcDownSize, plain);
    if (hasInject)
        s.addOp(OP_MATMUL, (prefix + "_inject").c_str(), index, BUF(b.xnQ), BUF(injectBufferIndex), n.hcInjectSize, plain);
    s.addOp(OP_SCALE_SILU, (prefix + "_lo_act").c_str(), index, BUF(b.lo), BUF(b.lo),
        size0(), NnScaleSiluOpConfig{1.0f / (float)h->hcCount});
    s.addOp(OP_CAST, (prefix + "_cast_lo").c_str(), index, BUF(b.lo), BUF(b.loQ), size0(), NnCastOpCodeConfig{});
    s.addOp(OP_MATMUL, (prefix + "_up").c_str(), index, BUF(b.loQ), BUF(b.gate), n.hcUpSize, plain);
    s.addOp(OP_HC_MIX, (prefix + "_mix").c_str(), index, BUF(b.xn), BUF(b.y),
        size0(), NnHcMixOpConfig{b.gate, h->hcCount});
    s.addOp(OP_CAST, (prefix + "_cast_y").c_str(), index, BUF(b.y), BUF(b.yQ), size0(), NnCastOpCodeConfig{});
}

std::unique_ptr<LlmGraph> Qwen4LlmModel::buildGraph(
    LlmHeader *baseHeader, NnUint nNodes, NnUint nBatches) const {
    Qwen4LlmHeader *h = static_cast<Qwen4LlmHeader *>(baseHeader);
    const NnUint hcDim = h->hcCount * h->dim;
    const NnUint linearKeyDim = h->linearNKeyHeads * h->linearKeyHeadDim;
    const NnUint linearValueDim = h->linearNValueHeads * h->linearValueHeadDim;
    const NnUint localLinearKeyHeads = h->linearNKeyHeads / nNodes;
    const NnUint localLinearValueHeads = h->linearNValueHeads / nNodes;
    const float injectScale = 1.0f / (float)h->hcCount;

    // with more nodes than KV heads, K and V are cut into nKvHeads slices and several nodes hold the same one
    const NnUint nKvNodes = kvSliceNodes(h->nKvHeads, nNodes);
    if (h->nHeads % nNodes != 0u)
        throw std::runtime_error("The number of nodes must divide the number of attention heads");
    if (h->linearNKeyHeads % nNodes != 0u || h->linearNValueHeads % nNodes != 0u)
        throw std::runtime_error("The number of nodes must divide the number of linear attention heads");

    std::unique_ptr<Qwen4Graph> graph(new Qwen4Graph());
    Qwen4Graph &n = *graph;
    const NnFloatType wt = h->weightType;
    n.header = h;
    n.hasMtp = qwen4HasMtp(h);
    n.tokenEmbeddingSize = size2D(F_32, h->vocabSize, h->dim);
    n.pleTableSize = sizeRows(F_Q40, h->pleNRows, h->pleHeadDim);
    n.pleKeySize = size2D(wt, h->pleDim, hcDim);
    n.pleValueSize = size2D(wt, h->pleDim, h->dim);
    n.pleConvSize = size2D(F_32, hcDim, h->pleConvKernel);
    n.hcNormSize = size1D(F_32, hcDim);
    n.hcDownSize = size2D(wt, hcDim, h->hcLowRank);
    n.hcInjectSize = size2D(wt, hcDim, h->hcCount);
    n.hcUpSize = size2D(wt, h->hcLowRank, hcDim);
    n.moeGateSize = size2D(F_32, h->dim, h->nExperts);
    n.sharedGateSize = size2D(F_32, h->dim, 1u);
    n.qkRmsNormSize = size1D(F_32, h->headDim);

    n.qSlice = sliceRowMatmul(wt, nNodes, h->dim, h->qDim);
    n.gateSlice = sliceRowMatmul(wt, nNodes, h->dim, h->qDim);
    n.kSlice = sliceRowMatmul(wt, nKvNodes, h->dim, h->kvDim);
    n.vSlice = sliceRowMatmul(wt, nKvNodes, h->dim, h->kvDim);
    n.woSlice = sliceColMatmul(wt, nNodes, h->qDim, h->dim);
    n.linearQSlice = sliceRowMatmul(wt, nNodes, h->dim, linearKeyDim);
    n.linearKSlice = sliceRowMatmul(wt, nNodes, h->dim, linearKeyDim);
    n.linearVSlice = sliceRowMatmul(wt, nNodes, h->dim, linearValueDim);
    n.linearZSlice = sliceRowMatmul(wt, nNodes, h->dim, linearValueDim);
    n.linearASlice = sliceRowMatmul(wt, nNodes, h->dim, h->linearNValueHeads);
    n.linearBSlice = sliceRowMatmul(wt, nNodes, h->dim, h->linearNValueHeads);
    n.linearOutSlice = sliceColMatmul(wt, nNodes, linearValueDim, h->dim);
    n.w1Slice = sliceRowMatmul(wt, nNodes, h->dim, h->moeHiddenDim);
    n.w2Slice = sliceColMatmul(wt, nNodes, h->moeHiddenDim, h->dim);
    n.w3Slice = sliceRowMatmul(wt, nNodes, h->dim, h->moeHiddenDim);
    n.shared1Slice = sliceRowMatmul(wt, nNodes, h->dim, h->sharedHiddenDim);
    n.shared2Slice = sliceColMatmul(wt, nNodes, h->sharedHiddenDim, h->dim);
    n.shared3Slice = sliceRowMatmul(wt, nNodes, h->dim, h->sharedHiddenDim);
    n.wclsSlice = sliceRowMatmul(wt, nNodes, h->dim, h->vocabSize);

    const NnKvCacheSlice kvCacheSlice = sliceKvCache(h->kvDim, h->seqLen, nKvNodes);
    const NnMultiHeadAttSlice multiHeadAttSlice = sliceMultiHeadAtt(h->nHeads, h->seqLen, nNodes, nBatches);
#if defined(__AVX2__) && defined(__F16C__)
    const char *kvF16Env = std::getenv("DLLAMA_KV_F16");
    const NnUint kvF16 = (h->headDim % 8u == 0u && !(kvF16Env != nullptr && kvF16Env[0] == '0')) ? 1u : 0u;
#else
    const NnUint kvF16 = 0u;
#endif
    const NnUint indexerNHeads = (NnUint)h->values[QWEN4_INDEXER_N_HEADS];
    const NnUint indexerHeadDim = (NnUint)h->values[QWEN4_INDEXER_HEAD_DIM];
    const NnUint indexerTopK = (NnUint)h->values[QWEN4_INDEXER_TOP_K];
    const NnUint indexerCompressRatio = (NnUint)h->values[QWEN4_INDEXER_COMPRESS_RATIO];
    const char *idxEnv = std::getenv("DLLAMA_INDEXER");
    const bool useIndexer = indexerNHeads > 0u && indexerHeadDim > 0u && indexerTopK > 0u &&
        indexerCompressRatio > 1u && (indexerTopK % indexerCompressRatio == 0u) &&
        !(idxEnv != nullptr && idxEnv[0] == '0');
    n.useIndexer = useIndexer;
    const NnUint sparseStride = useIndexer ? (1u + indexerTopK + indexerCompressRatio - 1u) : 0u;
    const NnSize indexerWeightFloats = useIndexer
        ? ((NnSize)indexerNHeads * indexerHeadDim * h->dim + (NnSize)indexerHeadDim * h->dim + 2u * indexerHeadDim)
        : 0u;
#if defined(__AVX2__) && defined(__F16C__)
    const char *idxF32Env = std::getenv("DLLAMA_INDEXER_F32");
    const char *idxF16Env = std::getenv("DLLAMA_INDEXER_F16");
    const bool idxForceF32 = idxF32Env != nullptr && idxF32Env[0] == '1';
    const bool idxForceF16 = idxF16Env != nullptr && idxF16Env[0] == '1';
    const NnUint indexerPooledF16 = (!idxForceF32 && !idxForceF16 && indexerHeadDim % Q80_BLOCK_SIZE == 0u) ? 2u
        : ((!idxForceF32 && indexerHeadDim % 8u == 0u) ? 1u : 0u);
#else
    const NnUint indexerPooledF16 = 0u;
#endif
    const NnUint indexerRingSize = 64u;
    const NnUint indexerMaxPools = useIndexer ? std::max(1u, h->seqLen / indexerCompressRatio) : 0u;
    const NnSize3D kvKeySize = kvF16
        ? size1D(F_32, ((NnSize)h->seqLen * kvCacheSlice.kvDim0 + 1u) / 2u)
        : kvCacheSlice.keySize;
    const NnSize3D kvValueSize = kvF16
        ? size1D(F_32, ((NnSize)h->seqLen * kvCacheSlice.kvDim0 + 1u) / 2u)
        : kvCacheSlice.valueSize;

    NnNetConfigBuilder netBuilder(nNodes, nBatches);
    n.positionPipeIndex = netBuilder.addPipe("POS", size2D(F_32, nBatches, 1));
    n.tokenPipeIndex = netBuilder.addPipe("TOK", size2D(F_32, nBatches, 1));
    n.xPipeIndex = netBuilder.addPipe("X", size2D(F_32, nBatches, h->dim));
    n.plePipeIndex = netBuilder.addPipe("PLE", size2D(F_32, nBatches, h->pleDim));
    n.outputPipeIndex = netBuilder.addPipe("LG", size2D(F_32, nBatches, h->vocabSize));
    const NnUint zqPipeIndex = netBuilder.addPipe("ZQ", size2D(h->syncType, nBatches, h->dim * nNodes));
    netBuilder.addPreSync(n.positionPipeIndex);
    n.netConfig = netBuilder.build();
    n.nodeConfigs = new NnNodeConfig[nNodes]();

    for (NnUint nodeIndex = 0; nodeIndex < nNodes; nodeIndex++) {
        NnNodeConfigBuilder nodeBuilder(nodeIndex);
        Qwen4MixBuffers mb;
        mb.res = nodeBuilder.addBuffer("res", size2D(F_32, nBatches, hcDim));
        mb.xn = nodeBuilder.addBuffer("hc_xn", size2D(F_32, nBatches, hcDim));
        mb.xnQ = nodeBuilder.addBuffer("q_hc_xn", size2D(h->syncType, nBatches, hcDim));
        mb.lo = nodeBuilder.addBuffer("hc_lo", size2D(F_32, nBatches, h->hcLowRank));
        mb.loQ = nodeBuilder.addBuffer("q_hc_lo", size2D(h->syncType, nBatches, h->hcLowRank));
        mb.gate = nodeBuilder.addBuffer("hc_gate", size2D(F_32, nBatches, hcDim));
        mb.y = nodeBuilder.addBuffer("y", size2D(F_32, nBatches, h->dim));
        mb.yQ = nodeBuilder.addBuffer("q_y", size2D(h->syncType, nBatches, h->dim));
        mb.unusedExperts = nodeBuilder.addBuffer("unused_expert", size1D(F_32, 1));
        const NnUint yBufferIndex = mb.y;
        const NnUint yqBufferIndex = mb.yQ;
        const NnUint attInjectBufferIndex = nodeBuilder.addBuffer("hc_inject_att", size2D(F_32, nBatches, h->hcCount));
        const NnUint ffInjectBufferIndex = nodeBuilder.addBuffer("hc_inject_ff", size2D(F_32, nBatches, h->hcCount));
        const NnUint invRmsBufferIndex = nodeBuilder.addBuffer(
            "inv_rms", size2D(F_32, nBatches, std::max(h->nHeads / nNodes, localLinearValueHeads)));
        const NnUint outputSliceBufferIndex = nodeBuilder.addBuffer("output", size2D(F_32, nBatches, h->dim));
        const NnUint logitsSliceBufferIndex = nodeBuilder.addBuffer(
            "lg", size2D(F_32, nBatches, h->vocabSize / nNodes));
        const NnMatmulOpConfig plain{0, 0, mb.unusedExperts};

        // feed forward
        const NnUint sharedDBufferIndex = nodeBuilder.addBuffer("sh_d", size2D(F_32, nBatches, n.shared1Slice.d0));
        const NnUint sharedDQBufferIndex = nodeBuilder.addBuffer("q_sh_d", size2D(h->syncType, nBatches, n.shared1Slice.d0));
        const NnUint sharedLBufferIndex = nodeBuilder.addBuffer("sh_l", size2D(F_32, nBatches, n.shared3Slice.d0));
        const NnUint sharedOutBufferIndex = nodeBuilder.addBuffer("sh_out", size2D(F_32, nBatches, h->dim));
        const NnUint sharedGateBufferIndex = nodeBuilder.addBuffer("sh_gate", size2D(F_32, nBatches, 1));
        const NnUint moeGtBufferIndex = nodeBuilder.addBuffer("gt", size2D(F_32, nBatches, h->nExperts));
        const NnUint moeExpertIndexesBufferIndex = nodeBuilder.addBuffer("act_exp_ix", size2D(F_32, nBatches, h->nActiveExperts));
        const NnUint moeYBufferIndex = nodeBuilder.addBuffer("moe_y", size3D(F_32, h->nActiveExperts, nBatches, h->dim));
        const NnUint moeYqBufferIndex = nodeBuilder.addBuffer("q_moe_y", size3D(h->syncType, h->nActiveExperts, nBatches, h->dim));
        const NnUint moeDBufferIndex = nodeBuilder.addBuffer("moe_d", size3D(F_32, h->nActiveExperts, nBatches, n.w1Slice.d0));
        const NnUint moeDQBufferIndex = nodeBuilder.addBuffer("q_moe_d", size3D(h->syncType, h->nActiveExperts, nBatches, n.w1Slice.d0));
        const NnUint moeLBufferIndex = nodeBuilder.addBuffer("moe_l", size3D(F_32, h->nActiveExperts, nBatches, n.w3Slice.d0));
        const NnUint moeSBufferIndex = nodeBuilder.addBuffer("moe_s", size3D(F_32, h->nActiveExperts, nBatches, 1));

        NnSegmentConfigBuilder start;
        if (nodeIndex == 0) {
            start.addOp(OP_EMBEDDING, "embedding", 0, PIPE(n.tokenPipeIndex), PIPE(n.xPipeIndex),
                n.tokenEmbeddingSize, NnEmbeddingOpConfig{});
            const NnUint historyBufferIndex = nodeBuilder.addBuffer("ple_tokens", size1D(F_32, h->seqLen));
            NnNgramEmbedOpConfig ngram;
            std::memset(&ngram, 0, sizeof(ngram));
            ngram.positionPipeIndex = n.positionPipeIndex;
            ngram.historyBufferIndex = historyBufferIndex;
            ngram.nGram = h->pleNgramSize;
            ngram.headsPerGram = h->pleHeadsPerNgram;
            ngram.headDim = h->pleHeadDim;
            ngram.eosToken = h->pleEosTokenId;
            for (NnUint i = 0u; i < h->pleNgramSize; i++)
                ngram.multipliers[i] = (std::uint64_t)h->pleHash[i];
            for (NnUint i = 0u; i < h->pleNHeads; i++) {
                ngram.offsets[i] = (std::uint64_t)h->pleHash[h->pleNgramSize + i];
                ngram.vocabSizes[i] = (std::uint64_t)h->pleHash[h->pleNgramSize + h->pleNHeads + i];
                if (ngram.vocabSizes[i] == 0u || ngram.offsets[i] + ngram.vocabSizes[i] > h->pleNRows)
                    throw std::runtime_error("Invalid Qwen4 n-gram hash constants");
            }
            start.addOp(OP_NGRAM_EMBED, "ple_embed", 0, PIPE(n.tokenPipeIndex), PIPE(n.plePipeIndex),
                n.pleTableSize, ngram);
        }
        start.addSync(n.xPipeIndex, SYNC_WITH_ROOT);
        start.addSync(n.plePipeIndex, SYNC_WITH_ROOT);
        nodeBuilder.addSegment(start.build());

        // Shared full-attention RoPE table, attention scratch, and QSA sparse selection scratch across layers.
        const NnRopeSlice fullRopeSlice = sliceRope(
            ROPE_FALCON, h->qDim, h->kvDim, h->nKvHeads, nNodes,
            h->seqLen, h->headDim, h->ropeTheta, nodeIndex, nKvNodes);
        const NnUint fullRopeCacheBufferIndex = nodeBuilder.addBuffer("partial_rope_cache", fullRopeSlice.cacheSize);
        const NnUint fullAttentionBufferIndex = nodeBuilder.addBuffer("full_att", multiHeadAttSlice.attSize);
        const NnUint sparseSelBufferIndex = useIndexer
            ? nodeBuilder.addBuffer("qsa_sel", size2D(F_32, nBatches, sparseStride))
            : 0u;

        // Full attention of one layer. With kvOnly only K, V and indexer K cache of the batch rows are updated.
        const auto addFullAtt = [&](NnSegmentConfigBuilder &mixer, NnUint layerIndex,
                NnUint &keyCacheBufferIndex, NnUint &valueCacheBufferIndex,
                NnUint &idxKRawBufferIndex, NnUint &idxPooledKBufferIndex, bool kvOnly) {
                const NnUint qBufferIndex = nodeBuilder.addBuffer("full_q", size2D(F_32, nBatches, n.qSlice.d0));
                const NnUint kTempBufferIndex = nodeBuilder.addBuffer("full_k_temp", size2D(F_32, nBatches, n.kSlice.d0));
                const NnUint vTempBufferIndex = nodeBuilder.addBuffer("full_v_temp", size2D(F_32, nBatches, n.vSlice.d0));
                const NnUint gateBufferIndex = nodeBuilder.addBuffer("full_gate", size2D(F_32, nBatches, n.gateSlice.d0));
                const NnUint attentionOutputBufferIndex = nodeBuilder.addBuffer("full_output", size2D(F_32, nBatches, n.qSlice.d0));
                const NnUint attentionOutputQBufferIndex = nodeBuilder.addBuffer("q_full_output", size2D(h->syncType, nBatches, n.qSlice.d0));
                if (keyCacheBufferIndex == UINT_MAX) {
                    keyCacheBufferIndex = nodeBuilder.addBuffer("full_k_cache", kvKeySize);
                    valueCacheBufferIndex = nodeBuilder.addBuffer("full_v_cache", kvValueSize);
                }
                if (useIndexer && idxKRawBufferIndex == UINT_MAX) {
                    idxKRawBufferIndex = nodeBuilder.addBuffer("idx_k_raw_ring", size2D(F_32, indexerRingSize, indexerHeadDim), true);
                    const NnUint poolRowFloats = indexerPooledF16 == 2u
                        ? (((indexerHeadDim / Q80_BLOCK_SIZE) * (NnUint)sizeof(NnBlockQ80) + 3u) / 4u)
                        : (indexerPooledF16 == 1u ? (indexerHeadDim / 2u) : indexerHeadDim);
                    idxPooledKBufferIndex = nodeBuilder.addBuffer("idx_pooled_k", size2D(F_32, indexerMaxPools, poolRowFloats), true);
                }
                const NnUint localQHeads = h->nHeads / nNodes;
                const NnUint localKvHeads = h->nKvHeads / nKvNodes;

                if (!kvOnly) {
                mixer.addOp(OP_MATMUL, "block_matmul_q", layerIndex, BUF(yqBufferIndex), BUF(qBufferIndex),
                    size2D(wt, n.qSlice.n, n.qSlice.d0), plain);
                mixer.addOp(OP_MATMUL, "block_matmul_gate", layerIndex, BUF(yqBufferIndex), BUF(gateBufferIndex),
                    size2D(wt, n.gateSlice.n, n.gateSlice.d0), plain);
                }
                mixer.addOp(OP_MATMUL, "block_matmul_k", layerIndex, BUF(yqBufferIndex), BUF(kTempBufferIndex),
                    size2D(wt, n.kSlice.n, n.kSlice.d0), plain);
                mixer.addOp(OP_MATMUL, "block_matmul_v", layerIndex, BUF(yqBufferIndex), BUF(vTempBufferIndex),
                    size2D(wt, n.vSlice.n, n.vSlice.d0), plain);
                if (!kvOnly) {
                // the converter folded the norm weights to (1 + w), so these are plain RMS norms
                mixer.addOp(OP_INV_RMS, "block_norm_pre_q", layerIndex, BUF(qBufferIndex), BUF(invRmsBufferIndex),
                    size0(), NnInvRmsOpConfig{h->normEpsilon, localQHeads});
                mixer.addOp(OP_RMS_NORM, "block_norm_q", layerIndex, BUF(qBufferIndex), BUF(qBufferIndex),
                    n.qkRmsNormSize, NnRmsNormOpConfig{invRmsBufferIndex, localQHeads});
                }
                mixer.addOp(OP_INV_RMS, "block_norm_pre_k", layerIndex, BUF(kTempBufferIndex), BUF(invRmsBufferIndex),
                    size0(), NnInvRmsOpConfig{h->normEpsilon, localKvHeads});
                mixer.addOp(OP_RMS_NORM, "block_norm_k", layerIndex, BUF(kTempBufferIndex), BUF(kTempBufferIndex),
                    n.qkRmsNormSize, NnRmsNormOpConfig{invRmsBufferIndex, localKvHeads});
                if (!kvOnly) {
                mixer.addOp(OP_PARTIAL_ROPE, "block_partial_rope_q", layerIndex, BUF(qBufferIndex), BUF(qBufferIndex),
                    size0(), NnPartialRopeOpConfig{1, n.positionPipeIndex, fullRopeCacheBufferIndex, h->rotaryDim, fullRopeSlice});
                }
                mixer.addOp(OP_PARTIAL_ROPE, "block_partial_rope_k", layerIndex, BUF(kTempBufferIndex), BUF(kTempBufferIndex),
                    size0(), NnPartialRopeOpConfig{0, n.positionPipeIndex, fullRopeCacheBufferIndex, h->rotaryDim, fullRopeSlice});
                mixer.addOp(OP_SHIFT, "block_shift_k", layerIndex, BUF(kTempBufferIndex),
                    pointerRawConfig(SRC_BUFFER, keyCacheBufferIndex), size0(),
                    NnShiftOpCodeConfig{n.positionPipeIndex, kvF16, kvF16 ? h->headDim : 0u, kvF16 ? h->seqLen : 0u});
                mixer.addOp(OP_SHIFT, "block_shift_v", layerIndex, BUF(vTempBufferIndex),
                    pointerRawConfig(SRC_BUFFER, valueCacheBufferIndex), size0(),
                    NnShiftOpCodeConfig{n.positionPipeIndex, kvF16, kvF16 ? h->headDim : 0u, kvF16 ? h->seqLen : 0u});
                if (useIndexer) {
                    mixer.addOp(OP_QWEN4_INDEXER, "block_indexer", layerIndex,
                        BUF(yBufferIndex), BUF(sparseSelBufferIndex),
                        size1D(F_32, (NnUint)indexerWeightFloats),
                        NnQwen4IndexerOpConfig{
                            n.positionPipeIndex, fullRopeCacheBufferIndex,
                            idxKRawBufferIndex, idxPooledKBufferIndex,
                            indexerNHeads, indexerHeadDim, h->rotaryDim,
                            indexerTopK, indexerCompressRatio, h->seqLen,
                            indexerRingSize, kvOnly ? 1u : 0u, indexerPooledF16, h->normEpsilon});
                }
                if (kvOnly)
                    return;
                mixer.addOp(OP_MULTIHEAD_ATT, "block_multihead_att", layerIndex,
                    BUF(attentionOutputBufferIndex), BUF(attentionOutputBufferIndex), size0(),
                    NnMultiHeadAttOpConfig{multiHeadAttSlice.nHeads, multiHeadAttSlice.nHeads0,
                        h->nKvHeads, h->headDim, h->seqLen, n.qSlice.d0, kvCacheSlice.kvDim0,
                        n.positionPipeIndex, qBufferIndex, keyCacheBufferIndex, valueCacheBufferIndex,
                        fullAttentionBufferIndex, ATTENTION_MASK_CAUSAL, kvF16,
                        useIndexer ? (sparseSelBufferIndex + 1u) : 0u, sparseStride});
                mixer.addOp(OP_SIGMOID_MUL, "block_attention_gate", layerIndex,
                    BUF(attentionOutputBufferIndex), BUF(attentionOutputBufferIndex), size0(),
                    NnSigmoidMulOpConfig{gateBufferIndex});
                mixer.addOp(OP_CAST, "block_cast_attention", layerIndex,
                    BUF(attentionOutputBufferIndex), BUF(attentionOutputQBufferIndex), size0(), NnCastOpCodeConfig{});
                mixer.addOp(OP_MATMUL, "block_matmul_wo", layerIndex,
                    BUF(attentionOutputQBufferIndex), BUF(outputSliceBufferIndex),
                    size2D(wt, n.woSlice.n0, n.woSlice.d), plain);
        };

        // Shared expert and routed experts of one layer: y -> its slice of the layer output
        const auto addFfOps = [&](NnSegmentConfigBuilder &ff, NnUint layerIndex) {
            // shared expert, scaled by its own sigmoid gate
            ff.addOp(OP_MATMUL, "block_shared_matmul_w1", layerIndex, BUF(yqBufferIndex), BUF(sharedDBufferIndex),
                size2D(wt, n.shared1Slice.n, n.shared1Slice.d0), plain);
            ff.addOp(OP_MATMUL, "block_shared_matmul_w3", layerIndex, BUF(yqBufferIndex), BUF(sharedLBufferIndex),
                size2D(wt, n.shared3Slice.n, n.shared3Slice.d0), plain);
            ff.addOp(OP_SILU, "block_shared_act", layerIndex, BUF(sharedDBufferIndex), BUF(sharedDBufferIndex),
                size0(), NnSiluOpCodeConfig{sharedLBufferIndex + 1u});
            ff.addOp(OP_CAST, "block_shared_cast_d", layerIndex, BUF(sharedDBufferIndex), BUF(sharedDQBufferIndex),
                size0(), NnCastOpCodeConfig{});
            ff.addOp(OP_MATMUL, "block_shared_matmul_w2", layerIndex, BUF(sharedDQBufferIndex), BUF(sharedOutBufferIndex),
                size2D(wt, n.shared2Slice.n0, n.shared2Slice.d), plain);
            ff.addOp(OP_MATMUL, "block_shared_gate", layerIndex, BUF(yBufferIndex), BUF(sharedGateBufferIndex),
                n.sharedGateSize, plain);
            ff.addOp(OP_SIGMOID, "block_shared_gate_act", layerIndex, BUF(sharedGateBufferIndex), BUF(sharedGateBufferIndex),
                size0(), NnSigmoidOpConfig{});
            ff.addOp(OP_SCALE, "block_shared_scale", layerIndex, BUF(sharedOutBufferIndex), BUF(sharedOutBufferIndex),
                size0(), NnScaleOpCodeConfig{sharedGateBufferIndex});

            // routed experts (reuse already-quantized yqBufferIndex instead of re-quantizing 8x)
            ff.addOp(OP_REPEAT_Z, "block_moe_y_repeat", layerIndex, BUF(yqBufferIndex), BUF(moeYqBufferIndex),
                size0(), NnRepeatZOpCodeConfig{});
            ff.addOp(OP_MATMUL, "block_moe_gate", layerIndex, BUF(yBufferIndex), BUF(moeGtBufferIndex),
                n.moeGateSize, NnMatmulOpConfig{0, 0, moeExpertIndexesBufferIndex});
            ff.addOp(OP_MOE_GATE, "block_moe_gate2", layerIndex, BUF(moeGtBufferIndex), BUF(moeSBufferIndex),
                size0(), NnMoeGateOpCodeConfig{h->nActiveExperts, 1u, moeExpertIndexesBufferIndex, 1u});
            ff.addOp(OP_MATMUL, "block_matmul_w1", layerIndex, BUF(moeYqBufferIndex), BUF(moeDBufferIndex),
                size3D(wt, h->nExperts, n.w1Slice.n, n.w1Slice.d0),
                NnMatmulOpConfig{h->nExperts, h->nActiveExperts, moeExpertIndexesBufferIndex});
            ff.addOp(OP_MATMUL, "block_matmul_w3", layerIndex, BUF(moeYqBufferIndex), BUF(moeLBufferIndex),
                size3D(wt, h->nExperts, n.w3Slice.n, n.w3Slice.d0),
                NnMatmulOpConfig{h->nExperts, h->nActiveExperts, moeExpertIndexesBufferIndex});
            ff.addOp(OP_SILU, "block_act", layerIndex, BUF(moeDBufferIndex), BUF(moeDBufferIndex),
                size0(), NnSiluOpCodeConfig{moeLBufferIndex + 1u});
            ff.addOp(OP_CAST, "block_cast_d2", layerIndex, BUF(moeDBufferIndex), BUF(moeDQBufferIndex),
                size0(), NnCastOpCodeConfig{});
            ff.addOp(OP_MATMUL, "block_matmul_w2", layerIndex, BUF(moeDQBufferIndex), BUF(moeYBufferIndex),
                size3D(wt, h->nExperts, n.w2Slice.n0, n.w2Slice.d),
                NnMatmulOpConfig{h->nExperts, h->nActiveExperts, moeExpertIndexesBufferIndex});
            ff.addOp(OP_MERGE_SUM, "block_moe_merge_sum", layerIndex, BUF(moeYBufferIndex), BUF(yBufferIndex),
                size0(), NnMergeSumOpCodeConfig{moeSBufferIndex + 1u});
            ff.addOp(OP_MERGE_ADD, "block_ff_add_shared", layerIndex, BUF(sharedOutBufferIndex), BUF(yBufferIndex),
                size0(), NnMergeAddOpCodeConfig{});
            ff.addOp(OP_CAST, "block_cast_d3", layerIndex, BUF(yBufferIndex),
                pointerBatchedSliceConfig(SRC_PIPE, zqPipeIndex), size0(), NnCastOpCodeConfig{});
        };

        for (NnUint layerIndex = 0; layerIndex < h->nLayers; layerIndex++) {
            NnSegmentConfigBuilder mixer;
            if (layerIndex == 0) {
                mixer.addOp(OP_HC_COMBINE, "block_hc_init", layerIndex, PIPE(n.xPipeIndex), BUF(mb.res),
                    size0(), NnHcCombineOpConfig{0u, h->hcCount, 0.0f, 1u});
            } else {
                mixer.addOp(OP_HC_COMBINE, "block_hc_combine_ff", layerIndex - 1u, PIPE(zqPipeIndex), BUF(mb.res),
                    size0(), NnHcCombineOpConfig{ffInjectBufferIndex, h->hcCount, injectScale, 0u});
            }

            if (layerIndex == h->pleLayer) {
                const NnUint pleQBufferIndex = nodeBuilder.addBuffer("q_ple", size2D(h->syncType, nBatches, h->pleDim));
                const NnUint pleKeyBufferIndex = nodeBuilder.addBuffer("ple_key", size2D(F_32, nBatches, hcDim));
                const NnUint pleQueryBufferIndex = nodeBuilder.addBuffer("ple_query", size2D(F_32, nBatches, hcDim));
                const NnUint pleValueBufferIndex = nodeBuilder.addBuffer("ple_value", size2D(F_32, nBatches, h->dim));
                const NnUint pleGatedBufferIndex = nodeBuilder.addBuffer("ple_gated", size2D(F_32, nBatches, hcDim));
                const NnUint pleNormBufferIndex = nodeBuilder.addBuffer("ple_norm", size2D(F_32, nBatches, hcDim));
                const NnUint pleConvBufferIndex = nodeBuilder.addBuffer("ple_conv_out", size2D(F_32, nBatches, hcDim));
                const NnUint pleConvStateBufferIndex = nodeBuilder.addBuffer("ple_conv_state",
                    size2D(F_32, hcDim, (h->pleConvKernel - 1u) * h->pleNgramSize + 1u + QWEN4_REPLAY_DEPTH), true);
                const NnHcNormOpConfig norm{h->hcCount, h->normEpsilon};
                mixer.addOp(OP_CAST, "ple_cast", layerIndex, PIPE(n.plePipeIndex), BUF(pleQBufferIndex),
                    size0(), NnCastOpCodeConfig{});
                mixer.addOp(OP_MATMUL, "ple_key", layerIndex, BUF(pleQBufferIndex), BUF(pleKeyBufferIndex),
                    n.pleKeySize, plain);
                mixer.addOp(OP_MATMUL, "ple_value", layerIndex, BUF(pleQBufferIndex), BUF(pleValueBufferIndex),
                    n.pleValueSize, plain);
                mixer.addOp(OP_HC_NORM, "ple_norm_key", layerIndex, BUF(pleKeyBufferIndex), BUF(pleKeyBufferIndex),
                    n.hcNormSize, norm);
                mixer.addOp(OP_HC_NORM, "ple_norm_query", layerIndex, BUF(mb.res), BUF(pleQueryBufferIndex),
                    n.hcNormSize, norm);
                mixer.addOp(OP_PLE_GATE, "ple_gate", layerIndex, BUF(pleKeyBufferIndex), BUF(pleGatedBufferIndex),
                    size0(), NnPleGateOpConfig{pleQueryBufferIndex, pleValueBufferIndex, h->hcCount});
                mixer.addOp(OP_HC_NORM, "ple_norm_conv", layerIndex, BUF(pleGatedBufferIndex), BUF(pleNormBufferIndex),
                    n.hcNormSize, norm);
                mixer.addOp(OP_DILATED_CONV1D, "ple_conv", layerIndex, BUF(pleNormBufferIndex), BUF(pleConvBufferIndex),
                    n.pleConvSize, NnDilatedConv1DOpConfig{pleConvStateBufferIndex, n.positionPipeIndex,
                        h->pleConvKernel, h->pleNgramSize, 1u});
                mixer.addOp(OP_MERGE_ADD, "ple_add_gated", layerIndex, BUF(pleGatedBufferIndex), BUF(mb.res),
                    size0(), NnMergeAddOpCodeConfig{});
                mixer.addOp(OP_MERGE_ADD, "ple_add_conv", layerIndex, BUF(pleConvBufferIndex), BUF(mb.res),
                    size0(), NnMergeAddOpCodeConfig{});
            }

            addHcMix(mixer, h, n, mb, "block_hc_att", layerIndex, true, attInjectBufferIndex);

            if (isFullAttentionLayer(h, layerIndex)) {
                NnUint keyCacheBufferIndex = UINT_MAX, valueCacheBufferIndex = UINT_MAX;
                NnUint idxKRawBufferIndex = UINT_MAX, idxPooledKBufferIndex = UINT_MAX;
                addFullAtt(mixer, layerIndex, keyCacheBufferIndex, valueCacheBufferIndex, idxKRawBufferIndex, idxPooledKBufferIndex, false);
            } else {
                const NnUint qBufferIndex = nodeBuilder.addBuffer("linear_q", size2D(F_32, nBatches, n.linearQSlice.d0));
                const NnUint kBufferIndex = nodeBuilder.addBuffer("linear_k", size2D(F_32, nBatches, n.linearKSlice.d0));
                const NnUint vBufferIndex = nodeBuilder.addBuffer("linear_v", size2D(F_32, nBatches, n.linearVSlice.d0));
                const NnUint zBufferIndex = nodeBuilder.addBuffer("linear_z", size2D(F_32, nBatches, n.linearZSlice.d0));
                const NnUint aBufferIndex = nodeBuilder.addBuffer("linear_a", size2D(F_32, nBatches, n.linearASlice.d0));
                const NnUint bBufferIndex = nodeBuilder.addBuffer("linear_b", size2D(F_32, nBatches, n.linearBSlice.d0));
                const NnUint qConvStateBufferIndex = nodeBuilder.addBuffer(
                    "linear_q_conv_state", size2D(F_32, n.linearQSlice.d0, h->linearConvKernelDim + QWEN4_REPLAY_DEPTH), true);
                const NnUint kConvStateBufferIndex = nodeBuilder.addBuffer(
                    "linear_k_conv_state", size2D(F_32, n.linearKSlice.d0, h->linearConvKernelDim + QWEN4_REPLAY_DEPTH), true);
                const NnUint vConvStateBufferIndex = nodeBuilder.addBuffer(
                    "linear_v_conv_state", size2D(F_32, n.linearVSlice.d0, h->linearConvKernelDim + QWEN4_REPLAY_DEPTH), true);
                const NnUint recurrentStateBufferIndex = nodeBuilder.addBuffer(
                    "linear_recurrent_state", size3D(F_32, localLinearValueHeads,
                        (QWEN4_REPLAY_DEPTH + 1u) * h->linearKeyHeadDim + 1u, h->linearValueHeadDim), true);
                const NnUint coreOutputBufferIndex = nodeBuilder.addBuffer(
                    "linear_core_output", size2D(F_32, nBatches, n.linearVSlice.d0));
                const NnUint coreOutputQBufferIndex = nodeBuilder.addBuffer(
                    "q_linear_core_output", size2D(h->syncType, nBatches, n.linearVSlice.d0));

                mixer.addOp(OP_MATMUL, "block_linear_matmul_q", layerIndex, BUF(yqBufferIndex), BUF(qBufferIndex),
                    size2D(wt, n.linearQSlice.n, n.linearQSlice.d0), plain);
                mixer.addOp(OP_MATMUL, "block_linear_matmul_k", layerIndex, BUF(yqBufferIndex), BUF(kBufferIndex),
                    size2D(wt, n.linearKSlice.n, n.linearKSlice.d0), plain);
                mixer.addOp(OP_MATMUL, "block_linear_matmul_v", layerIndex, BUF(yqBufferIndex), BUF(vBufferIndex),
                    size2D(wt, n.linearVSlice.n, n.linearVSlice.d0), plain);
                mixer.addOp(OP_MATMUL, "block_linear_matmul_z", layerIndex, BUF(yqBufferIndex), BUF(zBufferIndex),
                    size2D(wt, n.linearZSlice.n, n.linearZSlice.d0), plain);
                mixer.addOp(OP_MATMUL, "block_linear_matmul_a", layerIndex, BUF(yqBufferIndex), BUF(aBufferIndex),
                    size2D(wt, n.linearASlice.n, n.linearASlice.d0), plain);
                mixer.addOp(OP_MATMUL, "block_linear_matmul_b", layerIndex, BUF(yqBufferIndex), BUF(bBufferIndex),
                    size2D(wt, n.linearBSlice.n, n.linearBSlice.d0), plain);
                mixer.addOp(OP_CAUSAL_CONV1D, "block_linear_conv_q", layerIndex, BUF(qBufferIndex), BUF(qBufferIndex),
                    size2D(F_32, n.linearQSlice.d0, h->linearConvKernelDim),
                    NnCausalConv1DOpConfig{qConvStateBufferIndex, n.positionPipeIndex, h->linearConvKernelDim, 1});
                mixer.addOp(OP_CAUSAL_CONV1D, "block_linear_conv_k", layerIndex, BUF(kBufferIndex), BUF(kBufferIndex),
                    size2D(F_32, n.linearKSlice.d0, h->linearConvKernelDim),
                    NnCausalConv1DOpConfig{kConvStateBufferIndex, n.positionPipeIndex, h->linearConvKernelDim, 1});
                mixer.addOp(OP_CAUSAL_CONV1D, "block_linear_conv_v", layerIndex, BUF(vBufferIndex), BUF(vBufferIndex),
                    size2D(F_32, n.linearVSlice.d0, h->linearConvKernelDim),
                    NnCausalConv1DOpConfig{vConvStateBufferIndex, n.positionPipeIndex, h->linearConvKernelDim, 1});
                mixer.addOp(OP_GATED_DELTA_NET, "block_linear_delta", layerIndex, BUF(qBufferIndex), BUF(coreOutputBufferIndex),
                    size2D(F_32, 2, localLinearValueHeads),
                    NnGatedDeltaNetOpConfig{kBufferIndex, vBufferIndex, aBufferIndex, bBufferIndex,
                        recurrentStateBufferIndex, n.positionPipeIndex, localLinearKeyHeads,
                        localLinearValueHeads, h->linearKeyHeadDim, h->linearValueHeadDim, QWEN4_REPLAY_DEPTH + 1u});
                mixer.addOp(OP_INV_RMS, "block_linear_norm_pre", layerIndex,
                    BUF(coreOutputBufferIndex), BUF(invRmsBufferIndex), size0(),
                    NnInvRmsOpConfig{h->normEpsilon, localLinearValueHeads});
                mixer.addOp(OP_RMS_NORM, "block_linear_norm", layerIndex,
                    BUF(coreOutputBufferIndex), BUF(coreOutputBufferIndex),
                    size1D(F_32, h->linearValueHeadDim),
                    NnRmsNormOpConfig{invRmsBufferIndex, localLinearValueHeads});
                // unlike Qwen3.5 the output gate is a sigmoid, not SiLU
                mixer.addOp(OP_SIGMOID_MUL, "block_linear_z_gate", layerIndex,
                    BUF(coreOutputBufferIndex), BUF(coreOutputBufferIndex), size0(),
                    NnSigmoidMulOpConfig{zBufferIndex});
                mixer.addOp(OP_CAST, "block_cast_linear_output", layerIndex,
                    BUF(coreOutputBufferIndex), BUF(coreOutputQBufferIndex), size0(), NnCastOpCodeConfig{});
                mixer.addOp(OP_MATMUL, "block_matmul_wo", layerIndex,
                    BUF(coreOutputQBufferIndex), BUF(outputSliceBufferIndex),
                    size2D(wt, n.linearOutSlice.n0, n.linearOutSlice.d), plain);
            }
            mixer.addOp(OP_CAST, "block_cast_mixer_output", layerIndex, BUF(outputSliceBufferIndex),
                pointerBatchedSliceConfig(SRC_PIPE, zqPipeIndex), size0(), NnCastOpCodeConfig{});
            mixer.addSync(zqPipeIndex, SYNC_NODE_SLICES);
            nodeBuilder.addSegment(mixer.build());

            NnSegmentConfigBuilder ff;
            ff.addOp(OP_HC_COMBINE, "block_hc_combine_att", layerIndex, PIPE(zqPipeIndex), BUF(mb.res),
                size0(), NnHcCombineOpConfig{attInjectBufferIndex, h->hcCount, injectScale, 0u});
            addHcMix(ff, h, n, mb, "block_hc_ff", layerIndex, true, ffInjectBufferIndex);

            addFfOps(ff, layerIndex);
            ff.addSync(zqPipeIndex, SYNC_NODE_SLICES);
            nodeBuilder.addSegment(ff.build());
        }

        // the final mixer is the output norm
        NnSegmentConfigBuilder end;
        end.addOp(OP_HC_COMBINE, "block_hc_combine_ff", h->nLayers - 1u, PIPE(zqPipeIndex), BUF(mb.res),
            size0(), NnHcCombineOpConfig{ffInjectBufferIndex, h->hcCount, injectScale, 0u});
        addHcMix(end, h, n, mb, "final_hc", 0, false, 0u);
        end.addOp(OP_MATMUL, "final_matmul_logits", 0, BUF(yqBufferIndex), BUF(logitsSliceBufferIndex),
            size2D(wt, n.wclsSlice.n, n.wclsSlice.d0), plain);
        end.addOp(OP_CAST, "final_cast_logits", 0, BUF(logitsSliceBufferIndex),
            pointerBatchedSliceConfig(SRC_PIPE, n.outputPipeIndex), size0(), NnCastOpCodeConfig{});

        // MTP draft block, stored as one more layer
        const NnUint mtpLayer = h->nLayers;
        NnUint mtpKeyCache = UINT_MAX, mtpValueCache = UINT_MAX;
        NnUint mtpIdxKRaw = UINT_MAX, mtpIdxPooledK = UINT_MAX;
        NnUint mtpRing = 0u, mtpH = 0u, mtpE = 0u, mtpPair = 0u, mtpPairQ = 0u, mtpProj = 0u, mtpZero = 0u;
        // res = eh_proj([norm(token embedding), norm(previous wide residual) stream c]) for every stream c
        const auto addMtpInput = [&](NnSegmentConfigBuilder &s) {
            const NnHcNormOpConfig whole{1u, h->normEpsilon};
            s.addOp(OP_HC_NORM, "mtp_enorm", mtpLayer, PIPE(n.xPipeIndex), BUF(mtpE), size1D(F_32, h->dim), whole);
            s.addOp(OP_HC_NORM, "mtp_hnorm", mtpLayer, BUF(mtpH), BUF(mtpH), n.hcNormSize, whole);
            s.addOp(OP_HC_PAIR, "mtp_pair", mtpLayer, BUF(mtpE), BUF(mtpPair), size0(), NnHcPairOpConfig{mtpH, h->hcCount});
            s.addOp(OP_CAST, "mtp_cast_pair", mtpLayer, BUF(mtpPair), BUF(mtpPairQ), size0(), NnCastOpCodeConfig{});
            s.addOp(OP_MATMUL, "mtp_eh_proj", mtpLayer, BUF(mtpPairQ), BUF(mtpProj),
                size3D(wt, 1u, 2u * h->dim, h->dim), NnMatmulOpConfig{1u, h->hcCount, mtpZero});
            s.addOp(OP_HC_STACK, "mtp_stack", mtpLayer, BUF(mtpProj), BUF(mb.res), size0(), NnHcStackOpConfig{h->hcCount});
        };
        if (n.hasMtp) {
            mtpRing = nodeBuilder.addBuffer("mtp_h_ring", size2D(F_32, QWEN4_REPLAY_DEPTH + 2u, hcDim), true);
            mtpH = nodeBuilder.addBuffer("mtp_h", size2D(F_32, nBatches, hcDim));
            mtpE = nodeBuilder.addBuffer("mtp_e", size2D(F_32, nBatches, h->dim));
            mtpPair = nodeBuilder.addBuffer("mtp_pair", size3D(F_32, h->hcCount, nBatches, 2u * h->dim));
            mtpPairQ = nodeBuilder.addBuffer("q_mtp_pair", size3D(h->syncType, h->hcCount, nBatches, 2u * h->dim));
            mtpProj = nodeBuilder.addBuffer("mtp_proj", size3D(F_32, h->hcCount, nBatches, h->dim));
            mtpZero = nodeBuilder.addBuffer("mtp_zero", size2D(F_32, nBatches, h->hcCount), true);
            // keep the draft block's cache complete: its K and V for the rows of this forward
            end.addOp(OP_HC_HISTORY, "mtp_h_shift", mtpLayer, BUF(mb.res), BUF(mtpH), size0(),
                NnHcHistoryOpConfig{mtpRing, n.positionPipeIndex, NN_HC_HISTORY_SHIFT});
            addMtpInput(end);
            addHcMix(end, h, n, mb, "block_hc_att", mtpLayer, true, attInjectBufferIndex);
            addFullAtt(end, mtpLayer, mtpKeyCache, mtpValueCache, mtpIdxKRaw, mtpIdxPooledK, true);
        }
        end.addSync(n.outputPipeIndex, SYNC_NODE_SLICES_EXCEPT_ROOT);
        nodeBuilder.addSegment(end.build());

        if (n.hasMtp) {
            nodeBuilder.endMainProgram();
            NnSegmentConfigBuilder att;
            att.addOp(OP_HC_HISTORY, "mtp_h_load", mtpLayer, BUF(mtpH), BUF(mtpH), size0(),
                NnHcHistoryOpConfig{mtpRing, n.positionPipeIndex, NN_HC_HISTORY_LOAD});
            addMtpInput(att);
            addHcMix(att, h, n, mb, "block_hc_att", mtpLayer, true, attInjectBufferIndex);
            addFullAtt(att, mtpLayer, mtpKeyCache, mtpValueCache, mtpIdxKRaw, mtpIdxPooledK, false);
            att.addOp(OP_CAST, "block_cast_mixer_output", mtpLayer, BUF(outputSliceBufferIndex),
                pointerBatchedSliceConfig(SRC_PIPE, zqPipeIndex), size0(), NnCastOpCodeConfig{});
            att.addSync(zqPipeIndex, SYNC_NODE_SLICES);
            nodeBuilder.addSegment(att.build());

            NnSegmentConfigBuilder ff;
            ff.addOp(OP_HC_COMBINE, "block_hc_combine_att", mtpLayer, PIPE(zqPipeIndex), BUF(mb.res),
                size0(), NnHcCombineOpConfig{attInjectBufferIndex, h->hcCount, injectScale, 0u});
            addHcMix(ff, h, n, mb, "block_hc_ff", mtpLayer, true, ffInjectBufferIndex);
            addFfOps(ff, mtpLayer);
            ff.addSync(zqPipeIndex, SYNC_NODE_SLICES);
            nodeBuilder.addSegment(ff.build());

            NnSegmentConfigBuilder head;
            head.addOp(OP_HC_COMBINE, "block_hc_combine_ff", mtpLayer, PIPE(zqPipeIndex), BUF(mb.res),
                size0(), NnHcCombineOpConfig{ffInjectBufferIndex, h->hcCount, injectScale, 0u});
            // the next draft step reads this residual
            head.addOp(OP_HC_HISTORY, "mtp_h_store", mtpLayer, BUF(mb.res), BUF(mb.res), size0(),
                NnHcHistoryOpConfig{mtpRing, n.positionPipeIndex, NN_HC_HISTORY_STORE});
            addHcMix(head, h, n, mb, "mtp_hc", mtpLayer, false, 0u);
            head.addOp(OP_MATMUL, "mtp_matmul_logits", mtpLayer, BUF(yqBufferIndex), BUF(logitsSliceBufferIndex),
                size2D(wt, n.wclsSlice.n, n.wclsSlice.d0), plain);
            head.addOp(OP_CAST, "mtp_cast_logits", mtpLayer, BUF(logitsSliceBufferIndex),
                pointerBatchedSliceConfig(SRC_PIPE, n.outputPipeIndex), size0(), NnCastOpCodeConfig{});
            head.addSync(n.outputPipeIndex, SYNC_NODE_SLICES_EXCEPT_ROOT);
            nodeBuilder.addSegment(head.build());
        }
        n.nodeConfigs[nodeIndex] = nodeBuilder.build();
    }
    return std::unique_ptr<LlmGraph>(graph.release());
}

void Qwen4LlmModel::loadGraph(
    const char *path, LlmGraph *baseGraph, NnRootWeightLoader *loader) const {
    Qwen4Graph *graph = static_cast<Qwen4Graph *>(baseGraph);
    const Qwen4LlmHeader *h = static_cast<const Qwen4LlmHeader *>(graph->header);
    const NnUint nNodes = graph->netConfig.nNodes;
    MmapFile file;
    openMmapFile(&file, path, h->fileSize);
#if DEBUG_USE_MMAP_FOR_WEIGHTS
    assert(nNodes == 1u);
#else
    std::unique_ptr<MmapFile, void(*)(MmapFile *)> fdPtr(&file, closeMmapFile);
#endif
    printf("💿 Loading weights...\n");
    NnSize offset = h->headerSize;
    const auto take = [&](NnSize nBytes) -> NnByte * {
        if (offset > h->fileSize || nBytes > h->fileSize - offset)
            throw std::runtime_error("Truncated weight file at byte " + std::to_string(offset));
        NnByte *weight = static_cast<NnByte *>(file.data) + offset;
        offset += nBytes;
        return weight;
    };
    const auto row = [&](const char *name, NnUint layer, NnRowMatmulSlice &slice) {
        loader->loadRowMatmulSlices(name, layer, 0u, &slice, take(slice.size.nBytes));
    };
    const auto col = [&](const char *name, NnUint layer, NnColMatmulSlice &slice) {
        loader->loadColMatmulSlices(name, layer, 0u, &slice, take(slice.size.nBytes));
    };
    const auto all = [&](const char *name, NnUint layer, NnSize nBytes) {
        loader->loadAll(name, layer, nBytes, take(nBytes));
    };
    const auto mix = [&](const std::string &prefix, NnUint layer, bool hasInject) {
        all((prefix + "_norm").c_str(), layer, graph->hcNormSize.nBytes);
        all((prefix + "_down").c_str(), layer, graph->hcDownSize.nBytes);
        if (hasInject)
            all((prefix + "_inject").c_str(), layer, graph->hcInjectSize.nBytes);
        all((prefix + "_up").c_str(), layer, graph->hcUpSize.nBytes);
    };

    NnRowMatmulSlice convKey = sliceRowMatmul(F_32, nNodes, h->linearConvKernelDim,
        h->linearNKeyHeads * h->linearKeyHeadDim);
    NnRowMatmulSlice convValue = sliceRowMatmul(F_32, nNodes, h->linearConvKernelDim,
        h->linearNValueHeads * h->linearValueHeadDim);
    // [a, dt_bias] as two rows, sliced by columns into [local a, local dt_bias]
    NnColMatmulSlice delta = sliceColMatmul(F_32, nNodes, h->linearNValueHeads, 2u);
    std::vector<float> deltaWeights(2u * h->linearNValueHeads);

    loader->loadRoot("embedding", 0u, graph->tokenEmbeddingSize.nBytes, take(graph->tokenEmbeddingSize.nBytes));
    loader->loadRoot("ple_embed", 0u, graph->pleTableSize.nBytes, take(graph->pleTableSize.nBytes));
    take(h->pleHashCount * sizeof(std::int64_t)); // read with the header
    all("ple_key", h->pleLayer, graph->pleKeySize.nBytes);
    all("ple_value", h->pleLayer, graph->pleValueSize.nBytes);
    all("ple_norm_key", h->pleLayer, graph->hcNormSize.nBytes);
    all("ple_norm_query", h->pleLayer, graph->hcNormSize.nBytes);
    all("ple_norm_conv", h->pleLayer, graph->hcNormSize.nBytes);
    all("ple_conv", h->pleLayer, graph->pleConvSize.nBytes);

    const auto loadLayer = [&](NnUint layer, bool isFull) {
        mix("block_hc_att", layer, true);
        if (isFull) {
            row("block_matmul_q", layer, graph->qSlice);
            row("block_matmul_gate", layer, graph->gateSlice);
            row("block_matmul_k", layer, graph->kSlice);
            row("block_matmul_v", layer, graph->vSlice);
            col("block_matmul_wo", layer, graph->woSlice);
            all("block_norm_q", layer, graph->qkRmsNormSize.nBytes);
            all("block_norm_k", layer, graph->qkRmsNormSize.nBytes);
        } else {
            row("block_linear_matmul_q", layer, graph->linearQSlice);
            row("block_linear_matmul_k", layer, graph->linearKSlice);
            row("block_linear_matmul_v", layer, graph->linearVSlice);
            row("block_linear_matmul_z", layer, graph->linearZSlice);
            row("block_linear_matmul_b", layer, graph->linearBSlice);
            row("block_linear_matmul_a", layer, graph->linearASlice);
            row("block_linear_conv_q", layer, convKey);
            row("block_linear_conv_k", layer, convKey);
            row("block_linear_conv_v", layer, convValue);
            // the file has a = -exp(A_log) as llama.cpp stores it; the op wants A_log
            std::memcpy(deltaWeights.data(), take(delta.size.nBytes), delta.size.nBytes);
            for (NnUint i = 0u; i < h->linearNValueHeads; i++)
                deltaWeights[i] = logf(-deltaWeights[i]);
            loader->loadColMatmulSlices("block_linear_delta", layer, 0u, &delta, (NnByte *)deltaWeights.data());
            all("block_linear_norm", layer, size1D(F_32, h->linearValueHeadDim).nBytes);
            col("block_matmul_wo", layer, graph->linearOutSlice);
        }
        mix("block_hc_ff", layer, true);
        all("block_moe_gate", layer, graph->moeGateSize.nBytes);
        for (NnUint e = 0u; e < h->nExperts; e++)
            loader->loadRowMatmulSlices("block_matmul_w1", layer, e, &graph->w1Slice, take(graph->w1Slice.size.nBytes));
        for (NnUint e = 0u; e < h->nExperts; e++)
            loader->loadRowMatmulSlices("block_matmul_w3", layer, e, &graph->w3Slice, take(graph->w3Slice.size.nBytes));
        for (NnUint e = 0u; e < h->nExperts; e++)
            loader->loadColMatmulSlices("block_matmul_w2", layer, e, &graph->w2Slice, take(graph->w2Slice.size.nBytes));
        row("block_shared_matmul_w1", layer, graph->shared1Slice);
        row("block_shared_matmul_w3", layer, graph->shared3Slice);
        col("block_shared_matmul_w2", layer, graph->shared2Slice);
        all("block_shared_gate", layer, graph->sharedGateSize.nBytes);
    };
    for (NnUint layer = 0u; layer < h->nLayers; layer++)
        loadLayer(layer, isFullAttentionLayer(h, layer));
    mix("final_hc", 0u, false);
    NnByte *logitsWeight = take(graph->wclsSlice.size.nBytes);
    loader->loadRowMatmulSlices("final_matmul_logits", 0u, 0u, &graph->wclsSlice, logitsWeight);
    // the indexer weights follow, then the MTP block
    const NnSize indexerHeads = (NnSize)h->values[QWEN4_INDEXER_N_HEADS];
    const NnSize indexerDim = (NnSize)h->values[QWEN4_INDEXER_HEAD_DIM];
    const NnSize indexerBytes = (indexerHeads * indexerDim * h->dim + indexerDim * h->dim + 2u * indexerDim) * sizeof(float);
    if (graph->useIndexer || graph->hasMtp) {
        for (NnUint layer = 0u; layer < h->nLayers; layer++) {
            if (isFullAttentionLayer(h, layer)) {
                if (graph->useIndexer)
                    all("block_indexer", layer, indexerBytes);
                else
                    take(indexerBytes);
            }
        }
    }
    if (graph->hasMtp) {
        const NnUint mtpLayer = h->nLayers;
        loadLayer(mtpLayer, true);
        if (graph->useIndexer)
            all("block_indexer", mtpLayer, indexerBytes);
        else
            take(indexerBytes);
        all("mtp_eh_proj", mtpLayer, size2D(h->weightType, 2u * h->dim, h->dim).nBytes);
        all("mtp_enorm", mtpLayer, size1D(F_32, h->dim).nBytes);
        all("mtp_hnorm", mtpLayer, graph->hcNormSize.nBytes);
        mix("mtp_hc", mtpLayer, false);
        // the draft block shares the output matrix
        loader->loadRowMatmulSlices("mtp_matmul_logits", mtpLayer, 0u, &graph->wclsSlice, logitsWeight);
        if (offset != h->fileSize)
            throw std::runtime_error("Unexpected layout of the Qwen4 MTP block");
    }
    printf("💿 Qwen4 weights loaded (%zu of %zu bytes used)\n", (size_t)offset, (size_t)h->fileSize);
    loader->finish();
}

static const LlmModel &getQwen4LlmModel() {
    static Qwen4LlmModel model;
    return model;
}
static LlmModelRegistrar sQwen4ModelRegistrar(&getQwen4LlmModel());
