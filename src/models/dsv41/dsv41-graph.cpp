#include "dsv41-graph.hpp"
#include "../../nn/nn-config-builder.hpp"
#include "../../mmap.hpp"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <map>
#include <string>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

#define PIPE(i) pointerBatchConfig(SRC_PIPE, i)
#define BUF(i) pointerBatchConfig(SRC_BUFFER, i)

Dsv41LlmModel::Dsv41LlmModel() : LlmModel({ LLM_MAGIC_DSV41 }) {}

static std::vector<NnUint> parseEngramRamNodes(NnUint nNodes, NnUint engramNLayers, NnUint engramNHeads) {
    std::vector<NnUint> out;
    const char *env = std::getenv("DLLAMA_ENGRAM_RAM");
    if (env == nullptr || env[0] == 0 || (env[0] == '0' && env[1] == 0))
        return out;
    const char *p = env;
    while (*p) {
        while (*p == ',' || *p == ' ') p++;
        if (!*p) break;
        char *end = nullptr;
        unsigned long v = std::strtoul(p, &end, 10);
        if (end == p) break;
        if (v >= nNodes)
            throw std::runtime_error("DLLAMA_ENGRAM_RAM node index out of range");
        out.push_back((NnUint)v);
        p = end;
    }
    if (out.empty()) return out;
    if (engramNLayers == 0u || out.size() % engramNLayers != 0u)
        throw std::runtime_error("DLLAMA_ENGRAM_RAM node count must be a multiple of engramNLayers");
    const NnUint perLayer = (NnUint)(out.size() / engramNLayers);
    if (engramNHeads % perLayer != 0u)
        throw std::runtime_error("DLLAMA_ENGRAM_RAM nodes-per-layer must divide engramNHeads (24)");
    return out;
}

static int findDsaKvSource(const Dsv41LlmHeader *h, NnUint layer) {
    for (size_t i = 0; i < h->dsaKvSources.size(); i++)
        if (h->dsaKvSources[i] == (int)layer) return (int)i;
    return -1;
}

static int findDsaKvOwner(const Dsv41LlmHeader *h, NnUint layer) {
    int owner = -1;
    for (size_t i = 0; i < h->dsaKvSources.size(); i++)
        if (h->dsaKvSources[i] <= (int)layer) owner = (int)i;
    return owner;
}

static bool isDsaIdxSource(const Dsv41LlmHeader *h, NnUint layer) {
    for (int l : h->dsaIdxSources)
        if (l == (int)layer) return true;
    return false;
}

static int findEngramIndex(const Dsv41LlmHeader *h, NnUint layer) {
    for (NnUint e = 0u; e < h->engramNLayers; e++) {
        if (h->engramLayers[e] == (int)layer)
            return (int)e;
    }
    return -1;
}

static bool parseEngramFromManifest(const char *modelPath, std::string &outPath, std::uint64_t &outOffset) {
    std::string manifestPath = std::string(modelPath) + ".json";
    std::ifstream ifs(manifestPath.c_str());
    if (!ifs.is_open()) return false;
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    std::size_t pos = content.find("\"engram_table\"");
    if (pos == std::string::npos) return false;
    std::size_t sp = content.find("\"shard_path\"", pos);
    if (sp != std::string::npos) {
        std::size_t q1 = content.find("\"", content.find(":", sp) + 1);
        std::size_t q2 = (q1 != std::string::npos) ? content.find("\"", q1 + 1) : std::string::npos;
        if (q1 != std::string::npos && q2 != std::string::npos)
            outPath = content.substr(q1 + 1, q2 - q1 - 1);
    }
    std::size_t op = content.find("\"data_offset\"", pos);
    if (op != std::string::npos) {
        std::size_t colon = content.find(":", op);
        if (colon != std::string::npos)
            outOffset = std::strtoull(content.c_str() + colon + 1, nullptr, 10);
    }
    return !outPath.empty();
}

std::unique_ptr<LlmHeader> Dsv41LlmModel::loadHeader(
    FILE *file, int magic, const NnUint maxSeqLen, const NnFloatType syncType) const {
    (void)magic;
    std::unique_ptr<Dsv41LlmHeader> header(new Dsv41LlmHeader());
    Dsv41LlmHeader *h = header.get();
    std::memset(h->values, 0, sizeof(h->values));
    std::memset(h->engramHash, 0, sizeof(h->engramHash));
    std::memset(h->compressRatios, 0, sizeof(h->compressRatios));

    int headerSize = 0;
    if (fread(&headerSize, sizeof(int), 1, file) != 1)
        throw std::runtime_error("Cannot read DeepSeek-V4.1 header size");
    if (headerSize < 8 || (headerSize - 8) % (int)(2 * sizeof(int)) != 0)
        throw std::runtime_error("Invalid DeepSeek-V4.1 header size");
    h->headerSize = (NnSize)headerSize;

    const int nInts = (headerSize - 8) / (int)sizeof(int);
    std::vector<int> buf(nInts);
    if (fread(buf.data(), sizeof(int), nInts, file) != (size_t)nInts)
        throw std::runtime_error("Cannot read DeepSeek-V4.1 header");
    for (size_t i = 0; i < buf.size(); i += 2) {
        if (buf[i] < 0 || buf[i] >= DSV41_N_HEADER_KEYS)
            throw std::runtime_error("Unsupported DeepSeek-V4.1 header key: " + std::to_string(buf[i]));
        h->values[buf[i]] = buf[i + 1];
    }

    const int *v = h->values;
    if (v[DSV41_ARCH_TYPE] != DSV41_ARCH)
        throw std::runtime_error("Unsupported DeepSeek-V4.1 architecture");

    h->version = v[DSV41_VERSION];
    h->dim = (NnUint)v[DSV41_DIM];
    h->nLayers = (NnUint)v[DSV41_N_LAYERS];
    h->nHeads = (NnUint)v[DSV41_N_HEADS];
    h->nKvHeads = (NnUint)v[DSV41_N_KV_HEADS];
    h->vocabSize = (NnUint)v[DSV41_VOCAB_SIZE];
    h->seqLen = (NnUint)v[DSV41_MAX_SEQ_LEN];
    h->ropeTheta = (float)v[DSV41_ROPE_THETA];
    h->compressRopeTheta = (float)v[DSV41_COMPRESS_ROPE_THETA];
    h->ropeOrigCtx = (NnUint)v[DSV41_ROPE_ORIG_CTX];
    h->ropeYarnFactor = (float)v[DSV41_ROPE_YARN_FACTOR];
    h->ropeYarnBetaFast = (float)v[DSV41_ROPE_YARN_BETA_FAST];
    h->ropeYarnBetaSlow = (float)v[DSV41_ROPE_YARN_BETA_SLOW];
    h->weightType = (NnFloatType)v[DSV41_WEIGHT_FLOAT_TYPE];
    h->expertType = (NnFloatType)v[DSV41_EXPERT_FLOAT_TYPE];
    h->headDim = (NnUint)v[DSV41_HEAD_DIM];
    h->rotaryDim = (NnUint)v[DSV41_ROTARY_DIM];
    h->qLoraRank = (NnUint)v[DSV41_Q_LORA_RANK];
    h->oLoraRank = (NnUint)v[DSV41_O_LORA_RANK];
    h->oGroups = (NnUint)v[DSV41_O_GROUPS];
    h->slidingWindow = (NnUint)v[DSV41_SLIDING_WINDOW];
    h->nExperts = (NnUint)v[DSV41_N_EXPERTS];
    h->nActiveExperts = (NnUint)v[DSV41_N_ACTIVE_EXPERTS];
    h->moeHiddenDim = (NnUint)v[DSV41_MOE_HIDDEN_DIM];
    h->sharedHiddenDim = (NnUint)v[DSV41_SHARED_HIDDEN_DIM];
    h->routedScale = (float)v[DSV41_ROUTED_SCALE_X1000] / 1000.0f;
    h->swigluLimit = (float)v[DSV41_SWIGLU_LIMIT_X1000] / 1000.0f;
    h->hcCount = (NnUint)v[DSV41_HC_COUNT];
    h->hcSinkhornIters = (NnUint)v[DSV41_HC_SINKHORN_ITERS];
    h->normEpsilon = 1e-20f;
    h->hcEpsilon = 1e-6f;

    h->engramNLayers = (NnUint)v[DSV41_ENGRAM_N_LAYERS];
    h->engramLayers[0] = v[DSV41_ENGRAM_LAYER_0];
    h->engramLayers[1] = v[DSV41_ENGRAM_LAYER_1];
    h->engramNgramSize = (NnUint)v[DSV41_ENGRAM_NGRAM_SIZE];
    h->engramHeadsPerNgram = (NnUint)v[DSV41_ENGRAM_HEADS_PER_NGRAM];
    h->engramHeadDim = (NnUint)v[DSV41_ENGRAM_HEAD_DIM];
    h->engramNRows = (NnUint)v[DSV41_ENGRAM_N_ROWS];
    h->engramPadId = (NnUint)v[DSV41_ENGRAM_PAD_ID];
    h->engramNHeads = (h->engramNgramSize - 1u) * h->engramHeadsPerNgram;
    h->engramDim = h->engramNHeads * h->engramHeadDim;

    if (h->weightType != F_Q80 && h->weightType != F_Q40)
        throw std::runtime_error("DeepSeek-V4.1 needs Q80 or Q40 non-expert weights");
    if (h->expertType != F_MXFP4 && h->expertType != F_Q40)
        throw std::runtime_error("DeepSeek-V4.1 needs MXFP4 or Q40 expert weights");
    if (h->nLayers == 0u || h->nLayers > DSV41_MAX_LAYERS)
        throw std::runtime_error("Unsupported DeepSeek-V4.1 layer count");
    if (h->hcCount == 0u || h->hcCount > NN_HC_MAX_STREAMS)
        throw std::runtime_error("Unsupported DeepSeek-V4.1 hcCount");
    if (h->engramNLayers > DSV41_MAX_ENGRAM_LAYERS || h->engramNHeads > NN_NGRAM_MAX_HEADS)
        throw std::runtime_error("Unsupported DeepSeek-V4.1 Engram config");

    h->origSeqLen = h->seqLen;
    if (maxSeqLen > 0u) {
        if (h->seqLen > maxSeqLen) h->seqLen = maxSeqLen;
    } else if (h->seqLen > DSV41_DEFAULT_SEQ_LEN) {
        h->seqLen = DSV41_DEFAULT_SEQ_LEN;
    }
    h->syncType = syncType;

    // Read engram_hash_data + compress_ratios stored right after embedding (+ token_map)
    h->engramHashCount = h->engramNLayers * (h->engramNgramSize + 2u * h->engramNHeads);
    const NnSize embBytes = size2D(h->weightType, h->vocabSize, h->dim).nBytes;
    const NnSize hashOffset = h->headerSize + embBytes;
    const NnSize ratiosOffset = hashOffset + (NnSize)h->engramHashCount * sizeof(std::int64_t)
        + (NnSize)h->vocabSize * sizeof(std::int32_t);
    const off_t pos = ftello(file);
    if (h->engramHashCount > 0u) {
        if (fseeko(file, (off_t)hashOffset, SEEK_SET) != 0 ||
            fread(h->engramHash, sizeof(std::int64_t), h->engramHashCount, file) != h->engramHashCount)
            throw std::runtime_error("Cannot read DeepSeek-V4.1 Engram hash constants");
    }
    if (fseeko(file, (off_t)ratiosOffset, SEEK_SET) != 0 ||
        fread(h->compressRatios, sizeof(std::int32_t), h->nLayers, file) != h->nLayers ||
        fseeko(file, pos, SEEK_SET) != 0)
        throw std::runtime_error("Cannot read DeepSeek-V4.1 compress ratios");

    h->hasDspark = false;
    h->dsparkHeaderSize = 0u;
    h->dsparkFileSize = 0u;
    h->dsparkNLayers = 0u;
    h->dsparkBlockSize = 0u;
    h->dsparkNoiseTokenId = 0u;
    h->dsparkMarkovRank = 0u;
    h->dsparkNTargetLayers = 0u;
    std::memset(h->dsparkTargetLayers, 0, sizeof(h->dsparkTargetLayers));
    const char *dsparkEnv = std::getenv("DLLAMA_DSPARK_MODEL");
    if (dsparkEnv != nullptr && dsparkEnv[0] != 0) {
        FILE *df = fopen(dsparkEnv, "rb");
        if (df == nullptr)
            throw std::runtime_error("Cannot open DLLAMA_DSPARK_MODEL: " + std::string(dsparkEnv));
        int dMagic = 0, dHeaderSize = 0;
        if (fread(&dMagic, sizeof(int), 1, df) != 1 || dMagic != LLM_MAGIC_DSV41_DSPARK ||
            fread(&dHeaderSize, sizeof(int), 1, df) != 1 || dHeaderSize < 8 ||
            (dHeaderSize - 8) % (int)(2 * sizeof(int)) != 0) {
            fclose(df);
            throw std::runtime_error("Invalid DSpark model header: " + std::string(dsparkEnv));
        }
        const int dnInts = (dHeaderSize - 8) / (int)sizeof(int);
        std::vector<int> dbuf(dnInts);
        if (fread(dbuf.data(), sizeof(int), dnInts, df) != (size_t)dnInts) {
            fclose(df);
            throw std::runtime_error("Truncated DSpark model header");
        }
        fseeko(df, 0, SEEK_END);
        const NnSize dFileSize = (NnSize)ftello(df);
        fclose(df);
        int dv[DSPARK_N_HEADER_KEYS] = {};
        for (size_t i = 0; i < dbuf.size(); i += 2) {
            if (dbuf[i] >= 0 && dbuf[i] < DSPARK_N_HEADER_KEYS)
                dv[dbuf[i]] = dbuf[i + 1];
        }
        if ((NnUint)dv[DSPARK_DIM] != h->dim || (NnUint)dv[DSPARK_N_HEADS] != h->nHeads ||
            (NnUint)dv[DSPARK_HEAD_DIM] != h->headDim || (NnUint)dv[DSPARK_ROTARY_DIM] != h->rotaryDim ||
            (NnUint)dv[DSPARK_Q_LORA_RANK] != h->qLoraRank || (NnUint)dv[DSPARK_O_LORA_RANK] != h->oLoraRank ||
            (NnUint)dv[DSPARK_O_GROUPS] != h->oGroups || (NnUint)dv[DSPARK_VOCAB_SIZE] != h->vocabSize ||
            (NnUint)dv[DSPARK_HC_COUNT] != h->hcCount)
            throw std::runtime_error("DSpark model dimensions do not match main DeepSeek-V4.1 model");
        h->hasDspark = true;
        h->dsparkPath = dsparkEnv;
        h->dsparkHeaderSize = (NnSize)dHeaderSize;
        h->dsparkFileSize = dFileSize;
        h->dsparkNLayers = (NnUint)dv[DSPARK_N_LAYERS];
        h->dsparkSlidingWindow = (NnUint)dv[DSPARK_SLIDING_WINDOW];
        h->dsparkRopeTheta = (float)dv[DSPARK_ROPE_THETA];
        h->dsparkNExperts = (NnUint)dv[DSPARK_N_EXPERTS];
        h->dsparkNActiveExperts = (NnUint)dv[DSPARK_N_ACTIVE_EXPERTS];
        h->dsparkMoeHiddenDim = (NnUint)dv[DSPARK_MOE_HIDDEN_DIM];
        h->dsparkSharedHiddenDim = (NnUint)dv[DSPARK_SHARED_HIDDEN_DIM];
        h->dsparkRoutedScale = (float)dv[DSPARK_ROUTED_SCALE_X1000] / 1000.0f;
        h->dsparkSwigluLimit = (float)dv[DSPARK_SWIGLU_LIMIT_X1000] / 1000.0f;
        h->dsparkBlockSize = (NnUint)dv[DSPARK_BLOCK_SIZE];
        h->dsparkNoiseTokenId = (NnUint)dv[DSPARK_NOISE_TOKEN_ID];
        h->dsparkMarkovRank = (NnUint)dv[DSPARK_MARKOV_RANK];
        h->dsparkNTargetLayers = (NnUint)dv[DSPARK_N_TARGET_LAYERS];
        h->dsparkTargetLayers[0] = (NnUint)dv[DSPARK_TARGET_LAYER_0];
        h->dsparkTargetLayers[1] = (NnUint)dv[DSPARK_TARGET_LAYER_1];
        h->dsparkTargetLayers[2] = (NnUint)dv[DSPARK_TARGET_LAYER_2];
        h->dsparkWeightType = (NnFloatType)dv[DSPARK_WEIGHT_FLOAT_TYPE];
        h->dsparkExpertType = (NnFloatType)dv[DSPARK_EXPERT_FLOAT_TYPE];
        if (const char *tgtEnv = std::getenv("DLLAMA_DSPARK_TARGET_LAYERS")) {
            if (tgtEnv[0] != 0) {
                NnUint idx = 0u;
                const char *p = tgtEnv;
                while (*p && idx < DSV41_DSPARK_MAX_TARGETS) {
                    while (*p == ',' || *p == ' ') p++;
                    if (!*p) break;
                    char *end = nullptr;
                    h->dsparkTargetLayers[idx++] = (NnUint)std::strtoul(p, &end, 10);
                    if (end == p) break;
                    p = end;
                }
            }
        }
        for (NnUint t = 0u; t < h->dsparkNTargetLayers; t++) {
            if (h->dsparkTargetLayers[t] >= h->nLayers)
                throw std::runtime_error("DSpark target layer " + std::to_string(h->dsparkTargetLayers[t]) +
                    " >= main nLayers " + std::to_string(h->nLayers));
        }
    }

    h->hasDsa = false;
    h->dsaHeaderSize = 0u;
    h->dsaFileSize = 0u;
    h->dsaIndexNHeads = 0u;
    h->dsaIndexHeadDim = 0u;
    h->dsaIndexTopK = 0u;
    h->dsaCandSourceLayer = -1;
    h->dsaCandTopKBlocks = 0u;
    h->dsaCandBlockSize = 0u;
    h->dsaWeightType = F_Q80;
    const char *dsaEnv = std::getenv("DLLAMA_DSA_MODEL");
    if (dsaEnv != nullptr && dsaEnv[0] != 0) {
        FILE *af = fopen(dsaEnv, "rb");
        if (af == nullptr)
            throw std::runtime_error("Cannot open DLLAMA_DSA_MODEL: " + std::string(dsaEnv));
        int aMagic = 0, aHeaderSize = 0;
        if (fread(&aMagic, sizeof(int), 1, af) != 1 || aMagic != LLM_MAGIC_DSV41_DSA ||
            fread(&aHeaderSize, sizeof(int), 1, af) != 1 || aHeaderSize < 8 ||
            (aHeaderSize - 8) % (int)(2 * sizeof(int)) != 0) {
            fclose(af);
            throw std::runtime_error("Invalid DSA sideband header: " + std::string(dsaEnv));
        }
        const int anInts = (aHeaderSize - 8) / (int)sizeof(int);
        std::vector<int> abuf(anInts);
        if (fread(abuf.data(), sizeof(int), anInts, af) != (size_t)anInts) {
            fclose(af);
            throw std::runtime_error("Truncated DSA sideband header");
        }
        int av[DSA_N_HEADER_KEYS] = {};
        for (size_t i = 0; i < abuf.size(); i += 2)
            if (abuf[i] >= 0 && abuf[i] < DSA_N_HEADER_KEYS) av[abuf[i]] = abuf[i + 1];
        if ((NnUint)av[DSA_DIM] != h->dim || (NnUint)av[DSA_N_LAYERS] != h->nLayers ||
            (NnUint)av[DSA_HEAD_DIM] != h->headDim || (NnUint)av[DSA_Q_LORA_RANK] != h->qLoraRank ||
            (NnUint)av[DSA_ROTARY_DIM] != h->rotaryDim) {
            fclose(af);
            throw std::runtime_error("DSA sideband dimensions do not match main DeepSeek-V4.1 model");
        }
        const NnUint nKvSrc = (NnUint)av[DSA_N_KV_SOURCES];
        const NnUint nIdxSrc = (NnUint)av[DSA_N_IDX_SOURCES];
        h->dsaKvSources.resize(nKvSrc);
        h->dsaIdxSources.resize(nIdxSrc);
        if ((nKvSrc > 0u && fread(h->dsaKvSources.data(), sizeof(int), nKvSrc, af) != nKvSrc) ||
            (nIdxSrc > 0u && fread(h->dsaIdxSources.data(), sizeof(int), nIdxSrc, af) != nIdxSrc)) {
            fclose(af);
            throw std::runtime_error("Truncated DSA source layer tables");
        }
        fseeko(af, 0, SEEK_END);
        const NnSize aFileSize = (NnSize)ftello(af);
        fclose(af);
        h->hasDsa = true;
        h->dsaPath = dsaEnv;
        h->dsaHeaderSize = (NnSize)aHeaderSize + (NnSize)(nKvSrc + nIdxSrc) * sizeof(int);
        h->dsaFileSize = aFileSize;
        h->dsaIndexNHeads = (NnUint)av[DSA_INDEX_N_HEADS];
        h->dsaIndexHeadDim = (NnUint)av[DSA_INDEX_HEAD_DIM];
        h->dsaIndexTopK = (NnUint)av[DSA_INDEX_TOPK];
        h->dsaCandSourceLayer = av[DSA_CAND_SOURCE_LAYER];
        h->dsaCandTopKBlocks = (NnUint)av[DSA_CAND_TOPK_BLOCKS];
        h->dsaCandBlockSize = (NnUint)av[DSA_CAND_BLOCK_SIZE];
        h->dsaWeightType = (NnFloatType)av[DSA_WEIGHT_FLOAT_TYPE];
    }

    return std::unique_ptr<LlmHeader>(header.release());
}

void Dsv41LlmModel::printHeader(const LlmHeader *baseHeader) const {
    const Dsv41LlmHeader *h = static_cast<const Dsv41LlmHeader *>(baseHeader);
    printf("💡 Arch: DeepSeek-V4.1-Flash\n");
    printf("💡 Dim: %u, Layers: %u, Vocab: %u\n", h->dim, h->nLayers, h->vocabSize);
    printf("💡 Attention: %u Q heads, %u KV head (MQA), headDim=%u, rotaryDim=%u, SWA=%u\n",
        h->nHeads, h->nKvHeads, h->headDim, h->rotaryDim, h->slidingWindow);
    printf("💡 LoRA: q_rank=%u, o_rank=%u x %u groups\n", h->qLoraRank, h->oLoraRank, h->oGroups);
    printf("💡 MoE: %u/%u experts (%s), hidden=%u, shared=%u, scale=%.2f, clamp=%.1f\n",
        h->nActiveExperts, h->nExperts, floatTypeToString(h->expertType),
        h->moeHiddenDim, h->sharedHiddenDim, h->routedScale, h->swigluLimit);
    printf("💡 Weights: non-expert=%s, sync=%s\n",
        floatTypeToString(h->weightType), floatTypeToString(h->syncType));
    printf("💡 mHC: %u streams, %u Sinkhorn iters\n", h->hcCount, h->hcSinkhornIters);
    printf("💡 Engram: %u layers (%d, %d), %u-gram, %u heads x %u (%u rows external)\n",
        h->engramNLayers, h->engramLayers[0], h->engramLayers[1],
        h->engramNgramSize, h->engramNHeads, h->engramHeadDim, h->engramNRows);
    printf("💡 SeqLen: %u (orig %u)\n", h->seqLen, h->origSeqLen);
    if (h->hasDsa) {
        printf("💡 DSA: %zu KV sources, %zu indexer sources (%u heads x %u, top-%u, cand=%d:%ux%u, %s)\n",
            h->dsaKvSources.size(), h->dsaIdxSources.size(), h->dsaIndexNHeads, h->dsaIndexHeadDim,
            h->dsaIndexTopK, h->dsaCandSourceLayer, h->dsaCandTopKBlocks, h->dsaCandBlockSize,
            floatTypeToString(h->dsaWeightType));
    }
    if (h->hasDspark) {
        printf("💡 DSpark: %u layers, block=%u, noise=%u, markovRank=%u, targets=[%u,%u,%u], MoE=%u/%u (%s)\n",
            h->dsparkNLayers, h->dsparkBlockSize, h->dsparkNoiseTokenId, h->dsparkMarkovRank,
            h->dsparkTargetLayers[0], h->dsparkTargetLayers[1], h->dsparkTargetLayers[2],
            h->dsparkNActiveExperts, h->dsparkNExperts, floatTypeToString(h->dsparkExpertType));
    }
}

static void parseDenseQ4Mode(NnFloatType wt, NnFloatType &denseWt, NnFloatType &wqaWt, NnFloatType &logitsWt) {
    denseWt = wt;
    wqaWt = wt;
    logitsWt = wt;
    if (wt != F_Q80) return;
    const char *env = std::getenv("DLLAMA_DENSE_Q4");
    if (env == nullptr || env[0] == 0 || std::strcmp(env, "0") == 0) return;
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "q40") == 0) {
        denseWt = F_Q40;
    } else if (std::strcmp(env, "wqa") == 0 || std::strcmp(env, "q40_wqa") == 0) {
        denseWt = F_Q40;
        wqaWt = F_Q40;
    } else if (std::strcmp(env, "all") == 0 || std::strcmp(env, "q40_all") == 0) {
        denseWt = F_Q40;
        wqaWt = F_Q40;
        logitsWt = F_Q40;
    } else {
        throw std::runtime_error(std::string("Unknown DLLAMA_DENSE_Q4 mode: ") + env);
    }
}

static void convertQ80ToQ40(const NnByte *srcQ80, std::vector<NnByte> &dstQ40, NnSize srcBytes) {
    assert(srcBytes % sizeof(NnBlockQ80) == 0u);
    const NnSize nBlocks = srcBytes / sizeof(NnBlockQ80);
    dstQ40.resize(nBlocks * sizeof(NnBlockQ40));
    const NnBlockQ80 *src = (const NnBlockQ80 *)srcQ80;
    NnBlockQ40 *dst = (NnBlockQ40 *)dstQ40.data();
    const NnUint hwT = std::max<NnUint>(1u, std::min<NnUint>(16u, (NnUint)std::thread::hardware_concurrency()));
    const NnUint nT = (nBlocks >= 4096u) ? hwT : 1u;
    auto work = [&](NnSize b0, NnSize b1) {
        float tmp[Q80_BLOCK_SIZE];
        for (NnSize b = b0; b < b1; b++) {
            dequantizeQ80toF32(&src[b], tmp, Q80_BLOCK_SIZE, 1u, 0u);
            quantizeF32toQ40(tmp, &dst[b], Q40_BLOCK_SIZE, 1u, 0u);
        }
    };
    if (nT <= 1u) {
        work(0u, nBlocks);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve(nT);
    for (NnUint t = 0u; t < nT; t++) {
        const NnSize b0 = nBlocks * t / nT;
        const NnSize b1 = nBlocks * (t + 1u) / nT;
        ts.emplace_back(work, b0, b1);
    }
    for (auto &th : ts) th.join();
}

// ---------------------------------------------------------------------------
// On-the-fly abliteration projection from safetensors edit file
// (e.g. OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored edit.safetensors):
//   W' = W - (scale * s) * B * (B^T * W)
// applied in F32 during weight load right before Q4_0 / Q8_0 quantization.
// ---------------------------------------------------------------------------
struct Dsv4AbliterateEdit {
    bool active = false;
    std::string path;
    float scale = 1.0f;
    NnUint dim = 0u;
    NnUint rank = 0u;
    std::vector<std::vector<float>> basis; // [layer][dim * rank], row-major
    std::vector<float> woBStrength;        // [layer]
    std::vector<float> shW2Strength;       // [layer]
    NnUint nWoB = 0u;
    NnUint nShW2 = 0u;

    static bool skipWs(const std::string &s, size_t &p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) p++;
        return p < s.size();
    }

    static bool parseJsonString(const std::string &s, size_t &p, std::string &out) {
        if (!skipWs(s, p) || s[p] != '"') return false;
        p++;
        out.clear();
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\' && p < s.size()) {
                out.push_back(s[p++]);
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static bool skipJsonValue(const std::string &s, size_t &p, size_t &valStart, size_t &valEnd) {
        if (!skipWs(s, p)) return false;
        valStart = p;
        char c = s[p];
        if (c == '"') {
            std::string dummy;
            if (!parseJsonString(s, p, dummy)) return false;
            valEnd = p;
            return true;
        }
        if (c == '{' || c == '[') {
            char openC = c;
            char closeC = (c == '{') ? '}' : ']';
            int depth = 0;
            bool inStr = false;
            while (p < s.size()) {
                char ch = s[p++];
                if (inStr) {
                    if (ch == '\\' && p < s.size()) { p++; continue; }
                    if (ch == '"') inStr = false;
                } else {
                    if (ch == '"') inStr = true;
                    else if (ch == openC) depth++;
                    else if (ch == closeC) {
                        depth--;
                        if (depth == 0) { valEnd = p; return true; }
                    }
                }
            }
            return false;
        }
        while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']') p++;
        valEnd = p;
        return valEnd > valStart;
    }

    static bool parseUintArray(const std::string &obj, const char *keyName, std::vector<uint64_t> &out) {
        out.clear();
        std::string pat = std::string("\"") + keyName + "\"";
        size_t pos = obj.find(pat);
        if (pos == std::string::npos) return false;
        pos = obj.find('[', pos + pat.size());
        if (pos == std::string::npos) return false;
        pos++;
        while (pos < obj.size()) {
            while (pos < obj.size() && (obj[pos] == ' ' || obj[pos] == ',' || obj[pos] == '\t' || obj[pos] == '\n' || obj[pos] == '\r')) pos++;
            if (pos >= obj.size() || obj[pos] == ']') return pos < obj.size();
            char *endp = nullptr;
            unsigned long long v = std::strtoull(obj.c_str() + pos, &endp, 10);
            if (endp == obj.c_str() + pos) return false;
            out.push_back((uint64_t)v);
            pos = (size_t)(endp - obj.c_str());
        }
        return false;
    }

    static bool parseStrField(const std::string &obj, const char *keyName, std::string &out) {
        std::string pat = std::string("\"") + keyName + "\"";
        size_t pos = obj.find(pat);
        if (pos == std::string::npos) return false;
        pos = obj.find(':', pos + pat.size());
        if (pos == std::string::npos) return false;
        pos++;
        return parseJsonString(obj, pos, out);
    }

    void loadFromEnv(NnUint nLayers, NnUint modelDim) {
        const char *envPath = std::getenv("DLLAMA_ABLITERATE_EDIT");
        if (envPath == nullptr || envPath[0] == 0 || (envPath[0] == '0' && envPath[1] == 0))
            return;

        scale = 1.0f;
        const char *envScale = std::getenv("DLLAMA_ABLITERATE_SCALE");
        if (envScale != nullptr && envScale[0] != 0) {
            char *endp = nullptr;
            float s = std::strtof(envScale, &endp);
            if (endp == envScale || !std::isfinite(s))
                throw std::runtime_error(std::string("Invalid DLLAMA_ABLITERATE_SCALE: ") + envScale);
            scale = s;
        }
        if (std::fabs(scale) < 1e-9f)
            return;

        path = envPath;
        dim = modelDim;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f)
            throw std::runtime_error("Cannot open DLLAMA_ABLITERATE_EDIT file: " + path);
        const std::streamsize fileSize = f.tellg();
        if (fileSize < 16)
            throw std::runtime_error("Invalid safetensors file (too small): " + path);
        f.seekg(0, std::ios::beg);

        uint64_t headerLen = 0;
        f.read(reinterpret_cast<char *>(&headerLen), sizeof(headerLen));
        if (!f || headerLen == 0 || headerLen > 64u * 1024u * 1024u || 8ULL + headerLen > (uint64_t)fileSize)
            throw std::runtime_error("Invalid safetensors header length in: " + path);

        std::string header(headerLen, '\0');
        f.read(&header[0], (std::streamsize)headerLen);
        if (!f)
            throw std::runtime_error("Failed reading safetensors header: " + path);

        const uint64_t dataBase = 8ULL + headerLen;
        const uint64_t dataBytes = (uint64_t)fileSize - dataBase;
        std::vector<NnByte> rawData((size_t)dataBytes);
        if (dataBytes > 0) {
            f.read(reinterpret_cast<char *>(rawData.data()), (std::streamsize)dataBytes);
            if (!f)
                throw std::runtime_error("Failed reading safetensors data: " + path);
        }

        basis.assign(nLayers, {});
        woBStrength.assign(nLayers, 0.0f);
        shW2Strength.assign(nLayers, 0.0f);

        size_t p = 0;
        if (!skipWs(header, p) || header[p] != '{')
            throw std::runtime_error("Malformed safetensors JSON header: " + path);
        p++;
        while (skipWs(header, p)) {
            if (header[p] == '}') break;
            if (header[p] == ',') { p++; continue; }
            std::string key;
            if (!parseJsonString(header, p, key))
                throw std::runtime_error("Malformed key in safetensors JSON: " + path);
            if (!skipWs(header, p) || header[p] != ':')
                throw std::runtime_error("Expected ':' in safetensors JSON: " + path);
            p++;
            size_t vs = 0, ve = 0;
            if (!skipJsonValue(header, p, vs, ve))
                throw std::runtime_error("Malformed value in safetensors JSON: " + path);
            if (key == "__metadata__") continue;

            const std::string obj = header.substr(vs, ve - vs);
            std::string dtype;
            std::vector<uint64_t> shape, offsets;
            if (!parseStrField(obj, "dtype", dtype) || !parseUintArray(obj, "shape", shape) || !parseUintArray(obj, "data_offsets", offsets) || offsets.size() != 2u)
                throw std::runtime_error("Malformed tensor entry '" + key + "' in " + path);
            if (dtype != "F32")
                throw std::runtime_error("Unsupported dtype '" + dtype + "' for '" + key + "' (expected F32)");
            if (offsets[0] > offsets[1] || offsets[1] > dataBytes)
                throw std::runtime_error("Out-of-bounds data_offsets for '" + key + "' in " + path);
            const size_t nBytes = (size_t)(offsets[1] - offsets[0]);
            const float *srcF32 = reinterpret_cast<const float *>(rawData.data() + offsets[0]);

            if (key.rfind("basis.layer", 0) == 0) {
                char *endp = nullptr;
                unsigned long layer = std::strtoul(key.c_str() + 11, &endp, 10);
                if (endp == key.c_str() + 11 || *endp != '\0') continue;
                if (layer >= nLayers) continue;
                if (shape.size() != 2u || shape[0] != (uint64_t)modelDim || shape[1] < 1u || shape[1] > 16u)
                    throw std::runtime_error("Unexpected basis shape for '" + key + "'");
                if (rank == 0u) rank = (NnUint)shape[1];
                else if (rank != (NnUint)shape[1])
                    throw std::runtime_error("Inconsistent basis rank across layers in " + path);
                const size_t expectBytes = (size_t)(shape[0] * shape[1] * sizeof(float));
                if (nBytes != expectBytes)
                    throw std::runtime_error("Byte size mismatch for '" + key + "'");
                basis[layer].assign(srcF32, srcF32 + (size_t)(shape[0] * shape[1]));
            } else if (key.rfind("strength.layer", 0) == 0) {
                char *endp = nullptr;
                unsigned long layer = std::strtoul(key.c_str() + 14, &endp, 10);
                if (endp == key.c_str() + 14 || layer >= nLayers) continue;
                if (nBytes != sizeof(float))
                    throw std::runtime_error("Expected scalar F32 strength for '" + key + "'");
                const std::string suffix(endp);
                if (suffix == ".attn.wo_b") {
                    woBStrength[layer] = srcF32[0];
                    if (std::fabs(srcF32[0]) > 0.0f) nWoB++;
                } else if (suffix == ".ffn.shared_experts.w2") {
                    shW2Strength[layer] = srcF32[0];
                    if (std::fabs(srcF32[0]) > 0.0f) nShW2++;
                }
            }
        }

        if (rank == 0u || (nWoB == 0u && nShW2 == 0u))
            throw std::runtime_error("No usable abliteration basis/strength tensors found in " + path);

        // Validate every targeted layer has its basis loaded
        for (NnUint il = 0u; il < nLayers; il++) {
            if ((std::fabs(woBStrength[il]) > 0.0f || std::fabs(shW2Strength[il]) > 0.0f) && basis[il].empty())
                throw std::runtime_error("Missing basis.layer" + std::to_string(il) + " in " + path);
        }

        active = true;
        printf("🔓 On-the-fly abliteration loaded (%s): rank=%u, scale=%.2f, %u wo_b + %u sh_w2 tensors\n",
            path.c_str(), rank, scale, nWoB, nShW2);
        fflush(stdout);
    }

    bool lookup(const char *opName, NnUint layer, float &outSEff, const float *&outBasis) const {
        if (!active || layer >= basis.size() || basis[layer].empty()) return false;
        float s = 0.0f;
        if (std::strcmp(opName, "block_wo_b") == 0) {
            s = woBStrength[layer];
        } else if (std::strcmp(opName, "block_sh_w2") == 0) {
            s = shW2Strength[layer];
        } else {
            return false;
        }
        outSEff = s * scale;
        if (std::fabs(outSEff) < 1e-9f) return false;
        outBasis = basis[layer].data();
        return true;
    }
};

// Project W' = W - sEff * B * (B^T * W) in F32 on a row-major [outDim x inDim] Q8_0 matrix
// and quantize directly into dstType (F_Q40 or F_Q80) with 16 threads, column-block tiled.
static void projectAndQuantizeColWeight(
    const NnByte *srcQ80,
    std::vector<NnByte> &dstOut,
    NnUint outDim,
    NnUint inDim,
    NnFloatType dstType,
    const float *basis,
    NnUint rank,
    float sEff,
    double *outProjRatio
) {
    assert(inDim % Q80_BLOCK_SIZE == 0u);
    assert(Q80_BLOCK_SIZE == Q40_BLOCK_SIZE);
    assert(rank >= 1u && rank <= 16u);
    const NnSize nBlocksPerRow = inDim / Q80_BLOCK_SIZE;
    const NnSize totalBlocks = (NnSize)outDim * nBlocksPerRow;
    const bool toQ40 = (dstType == F_Q40);
    if (!toQ40 && dstType != F_Q80)
        throw std::runtime_error("projectAndQuantizeColWeight only supports F_Q40 or F_Q80 destination");

    dstOut.resize(totalBlocks * (toQ40 ? sizeof(NnBlockQ40) : sizeof(NnBlockQ80)));
    const NnBlockQ80 *src = reinterpret_cast<const NnBlockQ80 *>(srcQ80);
    NnBlockQ40 *dst40 = toQ40 ? reinterpret_cast<NnBlockQ40 *>(dstOut.data()) : nullptr;
    NnBlockQ80 *dst80 = toQ40 ? nullptr : reinterpret_cast<NnBlockQ80 *>(dstOut.data());

    const NnUint hwT = std::max<NnUint>(1u, std::min<NnUint>(16u, (NnUint)std::thread::hardware_concurrency()));
    const NnUint nT = (nBlocksPerRow >= 16u) ? std::min<NnUint>(hwT, (NnUint)nBlocksPerRow) : 1u;
    std::vector<double> tBeforeSq(nT, 0.0);
    std::vector<double> tAfterSq(nT, 0.0);

    auto work = [&](NnUint tid, NnSize b0, NnSize b1) {
        std::vector<float> tile((size_t)outDim * Q80_BLOCK_SIZE);
        double cBefore[16][Q80_BLOCK_SIZE];
        double cAfter[16][Q80_BLOCK_SIZE];
        float qrow[Q80_BLOCK_SIZE];
        double localBeforeSq = 0.0;
        double localAfterSq = 0.0;

        for (NnSize b = b0; b < b1; b++) {
            for (NnUint k = 0u; k < rank; k++)
                std::memset(cBefore[k], 0, sizeof(cBefore[k]));

            // Pass 1: dequantize column-block b across all outDim rows & compute C = B^T * W_b
            for (NnUint r = 0u; r < outDim; r++) {
                float *row = &tile[(size_t)r * Q80_BLOCK_SIZE];
                dequantizeQ80toF32(&src[(NnSize)r * nBlocksPerRow + b], row, Q80_BLOCK_SIZE, 1u, 0u);
                const float *br = &basis[(size_t)r * rank];
                for (NnUint k = 0u; k < rank; k++) {
                    const double bv = (double)br[k];
                    double *ck = cBefore[k];
                    for (NnUint c = 0u; c < Q80_BLOCK_SIZE; c++)
                        ck[c] += bv * (double)row[c];
                }
            }

            if (outProjRatio != nullptr) {
                for (NnUint k = 0u; k < rank; k++) {
                    std::memset(cAfter[k], 0, sizeof(cAfter[k]));
                    for (NnUint c = 0u; c < Q80_BLOCK_SIZE; c++)
                        localBeforeSq += cBefore[k][c] * cBefore[k][c];
                }
            }

            // Pass 2: W'_b = W_b - sEff * B * C, then quantize directly to destination format
            for (NnUint r = 0u; r < outDim; r++) {
                float *row = &tile[(size_t)r * Q80_BLOCK_SIZE];
                const float *br = &basis[(size_t)r * rank];
                for (NnUint k = 0u; k < rank; k++) {
                    const double sb = (double)sEff * (double)br[k];
                    const double *ck = cBefore[k];
                    for (NnUint c = 0u; c < Q80_BLOCK_SIZE; c++)
                        row[c] -= (float)(sb * ck[c]);
                }
                const NnSize dstIdx = (NnSize)r * nBlocksPerRow + b;
                if (toQ40) {
                    quantizeF32toQ40(row, &dst40[dstIdx], Q40_BLOCK_SIZE, 1u, 0u);
                    if (outProjRatio != nullptr)
                        dequantizeQ40toF32(&dst40[dstIdx], qrow, Q40_BLOCK_SIZE, 1u, 0u);
                } else {
                    quantizeF32toQ80(row, &dst80[dstIdx], Q80_BLOCK_SIZE, 1u, 0u);
                    if (outProjRatio != nullptr)
                        dequantizeQ80toF32(&dst80[dstIdx], qrow, Q80_BLOCK_SIZE, 1u, 0u);
                }
                if (outProjRatio != nullptr) {
                    for (NnUint k = 0u; k < rank; k++) {
                        const double bv = (double)br[k];
                        double *ak = cAfter[k];
                        for (NnUint c = 0u; c < Q80_BLOCK_SIZE; c++)
                            ak[c] += bv * (double)qrow[c];
                    }
                }
            }

            if (outProjRatio != nullptr) {
                for (NnUint k = 0u; k < rank; k++)
                    for (NnUint c = 0u; c < Q80_BLOCK_SIZE; c++)
                        localAfterSq += cAfter[k][c] * cAfter[k][c];
            }
        }
        tBeforeSq[tid] = localBeforeSq;
        tAfterSq[tid] = localAfterSq;
    };

    if (nT <= 1u) {
        work(0u, 0u, nBlocksPerRow);
    } else {
        std::vector<std::thread> ts;
        ts.reserve(nT);
        for (NnUint t = 0u; t < nT; t++) {
            const NnSize b0 = nBlocksPerRow * t / nT;
            const NnSize b1 = nBlocksPerRow * (t + 1u) / nT;
            ts.emplace_back(work, t, b0, b1);
        }
        for (auto &th : ts) th.join();
    }

    if (outProjRatio != nullptr) {
        double bSq = 0.0, aSq = 0.0;
        for (NnUint t = 0u; t < nT; t++) {
            bSq += tBeforeSq[t];
            aSq += tAfterSq[t];
        }
        *outProjRatio = (bSq > 0.0) ? std::sqrt(aSq / bSq) : 0.0;
    }
}

std::unique_ptr<LlmGraph> Dsv41LlmModel::buildGraph(
    LlmHeader *baseHeader, const NnUint nNodes, const NnUint nBatches) const {
    Dsv41LlmHeader *h = static_cast<Dsv41LlmHeader *>(baseHeader);
    if (h->oGroups % nNodes != 0u)
        throw std::runtime_error("DeepSeek-V4.1 requires nNodes to divide o_groups (8)");
    if (h->nHeads % nNodes != 0u || h->moeHiddenDim % nNodes != 0u || h->vocabSize % nNodes != 0u)
        throw std::runtime_error("DeepSeek-V4.1 requires nNodes to divide nHeads, moeHiddenDim, and vocabSize");

    std::unique_ptr<Dsv41LlmGraph> gPtr(new Dsv41LlmGraph());
    Dsv41LlmGraph &g = *gPtr;
    g.header = h;
    for (NnUint e = 0u; e < DSV41_MAX_ENGRAM_LAYERS; e++) {
        g.engramPipeIndices[e] = UINT_MAX;
        g.engramOpConfigs[e] = nullptr;
    }
    const bool useDspark = hasDraftBlock(h);
    g.useDspark = useDspark;
    const bool useDsa = h->hasDsa;
    g.useDsa = useDsa;
    if (useDspark) {
        if (nBatches < h->dsparkBlockSize)
            throw std::runtime_error("DeepSeek-V4.1 DSpark requires --batches >= " + std::to_string(h->dsparkBlockSize));
        if (h->dsparkMoeHiddenDim % nNodes != 0u || h->dsparkSharedHiddenDim % nNodes != 0u || h->dim % nNodes != 0u)
            throw std::runtime_error("DSpark requires nNodes to divide dim and hidden dims");
    }

    const NnFloatType wt = h->weightType;
    const NnFloatType et = h->expertType;
    const NnUint hc = h->hcCount;
    const NnUint hcDim = hc * h->dim;
    const NnUint hcMixDim = (2u + hc) * hc;
    const NnUint localHeads = h->nHeads / nNodes;
    const NnUint qDim = h->nHeads * h->headDim;
    const NnUint localQDim = localHeads * h->headDim;
    g.localGroups = h->oGroups / nNodes;
    g.groupIn = (h->nHeads / h->oGroups) * h->headDim;
    g.woAGroupBytes = size2D(wt, g.groupIn, h->oLoraRank).nBytes;

    g.tokenEmbeddingSize = size2D(wt, h->vocabSize, h->dim);
    g.engramRamNodes = parseEngramRamNodes(nNodes, h->engramNLayers, h->engramNHeads);
    const bool useRamEngram = !g.engramRamNodes.empty();
    g.engramTokenMapSize = size1D(F_32, h->vocabSize); // raw int32[vocabSize]
    g.engramTokenMapWeightSize = useRamEngram ? size1D(F_32, h->vocabSize + 128u) : g.engramTokenMapSize;
    g.engramGateSize = size1D(F_32, hcDim);
    g.hcMixesWeightSize = size1D(F_32, hcMixDim * hcDim + hcMixDim + 3u);
    g.rmsNormSize = size1D(F_32, h->dim);
    g.qANormSize = size1D(F_32, h->qLoraRank);
    g.kvNormSize = size1D(F_32, h->headDim);
    g.wqaSize = size2D(wt, h->dim, h->qLoraRank);
    g.wkvSize = size2D(wt, h->dim, h->headDim);
    g.moeGateSize = size2D(F_32, h->dim, h->nExperts);
    g.moeBiasSize = size1D(F_32, h->nExperts);

    g.engramKvSlice = sliceRowMatmul(wt, nNodes, h->engramDim, h->dim * (hc + 1u));
    g.wqbSlice = sliceRowMatmul(wt, nNodes, h->qLoraRank, qDim);
    g.sinksSlice = sliceRowMatmul(F_32, nNodes, 1u, h->nHeads);
    g.wobSlice = sliceColMatmul(wt, nNodes, h->oGroups * h->oLoraRank, h->dim);
    g.moeW1Slice = sliceRowMatmul(et, nNodes, h->dim, h->moeHiddenDim);
    g.moeW3Slice = sliceRowMatmul(et, nNodes, h->dim, h->moeHiddenDim);
    g.moeW2Slice = sliceColMatmul(et, nNodes, h->moeHiddenDim, h->dim);
    g.shW1Slice = sliceRowMatmul(wt, nNodes, h->dim, h->sharedHiddenDim);
    g.shW3Slice = sliceRowMatmul(wt, nNodes, h->dim, h->sharedHiddenDim);
    g.shW2Slice = sliceColMatmul(wt, nNodes, h->sharedHiddenDim, h->dim);
    g.wclsSlice = sliceRowMatmul(wt, nNodes, h->dim, h->vocabSize);

    parseDenseQ4Mode(wt, g.mainDenseWt, g.mainWqaWt, g.mainLogitsWt);
    g.mainWqaSize = size2D(g.mainWqaWt, h->dim, h->qLoraRank);
    g.mainWqbSlice = sliceRowMatmul(g.mainDenseWt, nNodes, h->qLoraRank, qDim);
    g.mainWoAGroupBytes = size2D(g.mainDenseWt, g.groupIn, h->oLoraRank).nBytes;
    g.mainWobSlice = sliceColMatmul(g.mainDenseWt, nNodes, h->oGroups * h->oLoraRank, h->dim);
    g.mainShW1Slice = sliceRowMatmul(g.mainDenseWt, nNodes, h->dim, h->sharedHiddenDim);
    g.mainShW3Slice = sliceRowMatmul(g.mainDenseWt, nNodes, h->dim, h->sharedHiddenDim);
    g.mainShW2Slice = sliceColMatmul(g.mainDenseWt, nNodes, h->sharedHiddenDim, h->dim);
    g.mainWclsSlice = sliceRowMatmul(g.mainLogitsWt, nNodes, h->dim, h->vocabSize);
    if (g.mainDenseWt != wt || g.mainWqaWt != wt || g.mainLogitsWt != wt) {
        printf("💡 On-the-fly dense quant: wq_b/wo_a/wo_b/sh=%s, wq_a=%s, final_logits=%s\n",
            floatTypeToString(g.mainDenseWt), floatTypeToString(g.mainWqaWt), floatTypeToString(g.mainLogitsWt));
    }
    if (useDsa) {
        const NnFloatType awt = h->dsaWeightType;
        g.dsaCompKvSize = size2D(awt, h->dim, h->headDim);
        g.dsaCompGateSize = size2D(awt, h->dim, h->headDim);
        g.dsaCompNormSize = size1D(F_32, h->headDim);
        g.dsaIdxKSize = size2D(awt, h->headDim, h->dsaIndexHeadDim);
        g.dsaIdxKNormSize = size1D(F_32, h->dsaIndexHeadDim);
        g.dsaIdxQbSize = size2D(awt, h->qLoraRank, h->dsaIndexNHeads * h->dsaIndexHeadDim);
        g.dsaIdxProjSize = size2D(awt, h->dim, h->dsaIndexNHeads);
    }
    if (useDspark) {
        const NnFloatType dwt = h->dsparkWeightType;
        const NnFloatType det = h->dsparkExpertType;
        g.dsparkFcSlice = sliceRowMatmul(dwt, nNodes, h->dsparkNTargetLayers * h->dim, h->dim);
        g.dsparkMoeGateSize = size2D(F_32, h->dim, h->dsparkNExperts);
        g.dsparkMoeBiasSize = size1D(F_32, h->dsparkNExperts);
        g.dsparkMoeW1Slice = sliceRowMatmul(det, nNodes, h->dim, h->dsparkMoeHiddenDim);
        g.dsparkMoeW3Slice = sliceRowMatmul(det, nNodes, h->dim, h->dsparkMoeHiddenDim);
        g.dsparkMoeW2Slice = sliceColMatmul(det, nNodes, h->dsparkMoeHiddenDim, h->dim);
        g.dsparkShW1Slice = sliceRowMatmul(dwt, nNodes, h->dim, h->dsparkSharedHiddenDim);
        g.dsparkShW3Slice = sliceRowMatmul(dwt, nNodes, h->dim, h->dsparkSharedHiddenDim);
        g.dsparkShW2Slice = sliceColMatmul(dwt, nNodes, h->dsparkSharedHiddenDim, h->dim);
        g.dsparkMarkovW1Size = size2D(dwt, h->vocabSize, h->dsparkMarkovRank);
        g.dsparkMarkovW2Slice = sliceRowMatmul(dwt, nNodes, h->dsparkMarkovRank, h->vocabSize);
        g.dsparkConfProjSize = size1D(F_32, h->dim + h->dsparkMarkovRank);

        const char *dq4Env = std::getenv("DLLAMA_DSPARK_Q4");
        const bool dsparkQ4 = (dq4Env != nullptr && dq4Env[0] == '1');
        g.dsparkDenseWt = (dsparkQ4 && dwt == F_Q80) ? F_Q40 : dwt;
        g.dsparkLogitsWt = (dsparkQ4 && wt == F_Q80) ? F_Q40 : g.mainLogitsWt;
        g.dsparkWqaSize = size2D(g.dsparkDenseWt, h->dim, h->qLoraRank);
        g.dsparkWqbSlice = sliceRowMatmul(g.dsparkDenseWt, nNodes, h->qLoraRank, qDim);
        g.dsparkWobSlice = sliceColMatmul(g.dsparkDenseWt, nNodes, h->oGroups * h->oLoraRank, h->dim);
        g.dsparkWoAGroupBytes = size2D(g.dsparkDenseWt, g.groupIn, h->oLoraRank).nBytes;
        g.dsparkFcQSlice = sliceRowMatmul(g.dsparkDenseWt, nNodes, h->dsparkNTargetLayers * h->dim, h->dim);
        g.dsparkShW1QSlice = sliceRowMatmul(g.dsparkDenseWt, nNodes, h->dim, h->dsparkSharedHiddenDim);
        g.dsparkShW3QSlice = sliceRowMatmul(g.dsparkDenseWt, nNodes, h->dim, h->dsparkSharedHiddenDim);
        g.dsparkShW2QSlice = sliceColMatmul(g.dsparkDenseWt, nNodes, h->dsparkSharedHiddenDim, h->dim);
        g.dsparkMarkovW2QSlice = sliceRowMatmul(g.dsparkDenseWt, nNodes, h->dsparkMarkovRank, h->vocabSize);
        g.dsparkWclsSlice = sliceRowMatmul(g.dsparkLogitsWt, nNodes, h->dim, h->vocabSize);
        if (g.dsparkDenseWt != dwt || g.dsparkLogitsWt != g.mainLogitsWt) {
            printf("💡 On-the-fly DSpark Q4: dense=%s, dspark_final_logits=%s (target final_logits=%s untouched)\n",
                floatTypeToString(g.dsparkDenseWt), floatTypeToString(g.dsparkLogitsWt), floatTypeToString(g.mainLogitsWt));
        }
    }

    NnNetConfigBuilder netBuilder(nNodes, nBatches);
    g.positionPipeIndex = netBuilder.addPipe("POS", size2D(F_32, nBatches, 1u));
    g.tokenPipeIndex = netBuilder.addPipe("TOKEN", size2D(F_32, nBatches, 1u));
    g.xPipeIndex = netBuilder.addPipe("X", size2D(F_32, nBatches, h->dim));
    const NnUint zSyncPipeIndex = netBuilder.addPipe("Z_SYNC", size2D(h->syncType, nBatches, h->dim * nNodes));
    const NnUint engramKvPipeIndex = netBuilder.addPipe("ENGRAM_KV", size2D(F_32, nBatches, h->dim * (hc + 1u)));
    for (NnUint e = 0u; e < h->engramNLayers; e++) {
        g.engramPipeIndices[e] = netBuilder.addPipe("ENGRAM_IN", size2D(F_Q80, nBatches, h->engramDim));
    }
    g.outputPipeIndex = netBuilder.addPipe("LOGITS", size2D(F_32, nBatches, h->vocabSize));
    const NnUint dsparkMainXPipeIndex = useDspark ? netBuilder.addPipe("DSPARK_MAIN_X", size2D(F_32, nBatches, h->dim)) : UINT_MAX;
    g.dsparkConfPipeIndex = useDspark ? netBuilder.addPipe("DSPARK_CONF", size2D(F_32, nBatches, 1u)) : UINT_MAX;
    netBuilder.addPreSync(g.positionPipeIndex);
    if (useRamEngram)
        netBuilder.addPreSync(g.tokenPipeIndex);
    g.netConfig = netBuilder.build();
    g.nodeConfigs = new NnNodeConfig[nNodes];

    const NnMatmulOpConfig plainMatmul{ 0u, 0u, 0u, BATCH_MODE_ALL };
    const float kqScale = 1.0f / std::sqrt((float)h->headDim);

    for (NnUint nodeIndex = 0u; nodeIndex < nNodes; nodeIndex++) {
        NnNodeConfigBuilder nodeBuilder(nodeIndex);

        // Persistent buffers
        const NnUint hcResBuf = nodeBuilder.addBuffer("hc_res", size2D(F_32, nBatches, hcDim));
        const NnUint attnMixBuf = nodeBuilder.addBuffer("hc_attn_mix", size2D(F_32, nBatches, hcMixDim));
        const NnUint ffnMixBuf = nodeBuilder.addBuffer("hc_ffn_mix", size2D(F_32, nBatches, hcMixDim));

        const NnUint curBuf = nodeBuilder.addBuffer("cur", size2D(F_32, nBatches, h->dim));
        const NnUint curQBuf = nodeBuilder.addBuffer("cur_q", size2D(F_Q80, nBatches, h->dim));
        const NnUint invRmsBuf = nodeBuilder.addBuffer("inv_rms", size2D(F_32, nBatches, 1u));

        // Attention buffers
        const NnUint qrBuf = nodeBuilder.addBuffer("qr", size2D(F_32, nBatches, h->qLoraRank));
        const NnUint qrQBuf = nodeBuilder.addBuffer("qr_q", size2D(F_Q80, nBatches, h->qLoraRank));
        const NnUint qBuf = nodeBuilder.addBuffer("q", size2D(F_32, nBatches, localQDim));
        const NnUint kvBuf = nodeBuilder.addBuffer("kv", size2D(F_32, nBatches, h->headDim));
        const NnUint attOutQBuf = nodeBuilder.addBuffer("att_out_q", size2D(F_Q80, nBatches, localQDim));
        const NnUint oaBuf = nodeBuilder.addBuffer("oa", size2D(F_32, nBatches, g.localGroups * h->oLoraRank));
        const NnUint oaQBuf = nodeBuilder.addBuffer("oa_q", size2D(F_Q80, nBatches, g.localGroups * h->oLoraRank));
        const NnUint outSliceBuf = nodeBuilder.addBuffer("out_slice", size2D(F_32, nBatches, h->dim));

        const NnUint plainRopeCacheBuf = nodeBuilder.addBuffer("rope_plain", size2D(F_32, h->seqLen, h->rotaryDim));
        const NnUint yarnRopeCacheBuf = nodeBuilder.addBuffer("rope_yarn", size2D(F_32, h->seqLen, h->rotaryDim));

        // MoE & Shared buffers
        const NnUint moeLogitsBuf = nodeBuilder.addBuffer("moe_logits", size2D(F_32, nBatches, h->nExperts));
        const NnUint moeIdxBuf = nodeBuilder.addBuffer("moe_idx", size2D(F_32, nBatches, h->nActiveExperts));
        const NnUint moeWeightBuf = nodeBuilder.addBuffer("moe_w", size3D(F_32, h->nActiveExperts, nBatches, 1u));
        const NnUint moeDBuf = nodeBuilder.addBuffer("moe_d", size3D(F_32, h->nActiveExperts, nBatches, g.moeW1Slice.d0));
        const NnUint moeLBuf = nodeBuilder.addBuffer("moe_l", size3D(F_32, h->nActiveExperts, nBatches, g.moeW3Slice.d0));
        const NnUint moeDQBuf = nodeBuilder.addBuffer("moe_d_q", size3D(F_Q80, h->nActiveExperts, nBatches, g.moeW1Slice.d0));
        const NnUint moeOutBuf = nodeBuilder.addBuffer("moe_out", size3D(F_32, h->nActiveExperts, nBatches, h->dim));

        const NnUint shDBuf = nodeBuilder.addBuffer("sh_d", size2D(F_32, nBatches, g.shW1Slice.d0));
        const NnUint shLBuf = nodeBuilder.addBuffer("sh_l", size2D(F_32, nBatches, g.shW3Slice.d0));
        const NnUint shDQBuf = nodeBuilder.addBuffer("sh_d_q", size2D(F_Q80, nBatches, g.shW1Slice.d0));
        const NnUint shOutBuf = nodeBuilder.addBuffer("sh_out", size2D(F_32, nBatches, h->dim));

        const NnUint engramKvSliceBuf = nodeBuilder.addBuffer("engram_kv_slice", size2D(F_32, nBatches, g.engramKvSlice.d0));
        const NnUint logitsSliceBuf = nodeBuilder.addBuffer("logits_slice", size2D(F_32, nBatches, g.wclsSlice.d0));
        const NnUint mainRingCap = (h->slidingWindow > 0u) ? (h->slidingWindow * 2u) : 256u;

        // DSA (Compressed KV + Indexer) buffers
        NnUint dsaCompKvTmpBuf = UINT_MAX, dsaCompGateTmpBuf = UINT_MAX, dsaCompLatQBuf = UINT_MAX;
        NnUint dsaIdxKTmpBuf = UINT_MAX, dsaIdxQBuf = UINT_MAX, dsaIdxWBuf = UINT_MAX;
        NnUint dsaTopkBuf = UINT_MAX, dsaCandMaskBuf = UINT_MAX;
        std::vector<NnUint> dsaCompKvCacheBufs, dsaIdxKCacheBufs, dsaKvStateBufs, dsaScoreStateBufs;
        if (useDsa) {
            dsaCompKvTmpBuf = nodeBuilder.addBuffer("dsa_comp_kv_tmp", size2D(F_32, nBatches, h->headDim));
            dsaCompGateTmpBuf = nodeBuilder.addBuffer("dsa_comp_gate_tmp", size2D(F_32, nBatches, h->headDim));
            dsaCompLatQBuf = nodeBuilder.addBuffer("dsa_comp_lat_q", size2D(F_Q80, nBatches, h->headDim));
            dsaIdxKTmpBuf = nodeBuilder.addBuffer("dsa_idx_k_tmp", size2D(F_32, nBatches, h->dsaIndexHeadDim));
            dsaIdxQBuf = nodeBuilder.addBuffer("dsa_idx_q", size2D(F_32, nBatches, h->dsaIndexNHeads * h->dsaIndexHeadDim));
            dsaIdxWBuf = nodeBuilder.addBuffer("dsa_idx_w", size2D(F_32, nBatches, h->dsaIndexNHeads));
            dsaTopkBuf = nodeBuilder.addBuffer("dsa_topk", size2D(F_32, nBatches, h->dsaIndexTopK));
            dsaCandMaskBuf = nodeBuilder.addBuffer("dsa_cand_mask", size2D(F_32, nBatches, (h->seqLen + 3u) / 4u), true);
            const size_t nSrc = h->dsaKvSources.size();
            dsaCompKvCacheBufs.resize(nSrc, UINT_MAX);
            dsaIdxKCacheBufs.resize(nSrc, UINT_MAX);
            dsaKvStateBufs.resize(nSrc, UINT_MAX);
            dsaScoreStateBufs.resize(nSrc, UINT_MAX);
            for (size_t s = 0; s < nSrc; s++) {
                const NnUint sl = (NnUint)h->dsaKvSources[s];
                const NnUint r = (h->compressRatios[sl] > 0) ? (NnUint)h->compressRatios[sl] : 1u;
                const NnUint nSlots = std::max(1u, (h->seqLen + r - 1u) / r);
                dsaCompKvCacheBufs[s] = nodeBuilder.addBuffer("dsa_comp_kv_cache", size2D(F_16, nSlots, h->headDim), true);
                const bool dsaIdxQ80 = (h->dsaIndexHeadDim % Q80_BLOCK_SIZE == 0u) &&
                    !(std::getenv("DLLAMA_DSA_IDX_I8") != nullptr && std::getenv("DLLAMA_DSA_IDX_I8")[0] == '0');
                dsaIdxKCacheBufs[s] = nodeBuilder.addBuffer("dsa_idx_k_cache",
                    size2D(dsaIdxQ80 ? F_Q80 : F_16, nSlots, h->dsaIndexHeadDim), true);
                if (r > 1u) {
                    dsaKvStateBufs[s] = nodeBuilder.addBuffer("dsa_kv_state", size2D(F_32, 16u, h->headDim), true);
                    dsaScoreStateBufs[s] = nodeBuilder.addBuffer("dsa_score_state", size2D(F_32, 16u, h->headDim), true);
                }
            }
        }

        // DSpark buffers (only allocated when DSpark draft model is active)
        NnUint dsparkFeatBuf = UINT_MAX, dsparkFeatQBuf = UINT_MAX, dsparkFcSliceBuf = UINT_MAX;
        NnUint dsparkXPreBuf = UINT_MAX, dsparkBaseLogitsBuf = UINT_MAX;
        NnUint dsparkMarkovEmbBuf = UINT_MAX, dsparkMarkovEmbQBuf = UINT_MAX, dsparkMarkovBiasBuf = UINT_MAX;
        NnUint dsparkMoeLogitsBuf = UINT_MAX, dsparkMoeIdxBuf = UINT_MAX, dsparkMoeWeightBuf = UINT_MAX;
        NnUint dsparkMoeDBuf = UINT_MAX, dsparkMoeLBuf = UINT_MAX, dsparkMoeDQBuf = UINT_MAX, dsparkMoeOutBuf = UINT_MAX;
        NnUint dsparkShDBuf = UINT_MAX, dsparkShLBuf = UINT_MAX, dsparkShDQBuf = UINT_MAX, dsparkShOutBuf = UINT_MAX;
        std::vector<NnUint> dsparkKvCacheBufs;
        const NnUint dsparkRingCap = (useDspark && h->dsparkSlidingWindow > 0u) ? (h->dsparkSlidingWindow * 2u) : 256u;
        if (useDspark) {
            dsparkFeatBuf = nodeBuilder.addBuffer("dspark_feat", size2D(F_32, nBatches, h->dsparkNTargetLayers * h->dim));
            dsparkFeatQBuf = nodeBuilder.addBuffer("dspark_feat_q", size2D(F_Q80, nBatches, h->dsparkNTargetLayers * h->dim));
            dsparkFcSliceBuf = nodeBuilder.addBuffer("dspark_fc_slice", size2D(F_32, nBatches, g.dsparkFcSlice.d0));
            dsparkXPreBuf = nodeBuilder.addBuffer("dspark_x_pre", size2D(F_32, nBatches, h->dim));
            dsparkBaseLogitsBuf = nodeBuilder.addBuffer("dspark_base_logits", size2D(F_32, nBatches, g.wclsSlice.d0));
            dsparkMarkovEmbBuf = nodeBuilder.addBuffer("dspark_markov_emb", size2D(F_32, nBatches, h->dsparkMarkovRank));
            dsparkMarkovEmbQBuf = nodeBuilder.addBuffer("dspark_markov_emb_q", size2D(F_Q80, nBatches, h->dsparkMarkovRank));
            dsparkMarkovBiasBuf = nodeBuilder.addBuffer("dspark_markov_bias", size2D(F_32, nBatches, g.dsparkMarkovW2Slice.d0));
            dsparkMoeLogitsBuf = nodeBuilder.addBuffer("dspark_moe_logits", size2D(F_32, nBatches, h->dsparkNExperts));
            dsparkMoeIdxBuf = nodeBuilder.addBuffer("dspark_moe_idx", size2D(F_32, nBatches, h->dsparkNActiveExperts));
            dsparkMoeWeightBuf = nodeBuilder.addBuffer("dspark_moe_w", size3D(F_32, h->dsparkNActiveExperts, nBatches, 1u));
            dsparkMoeDBuf = nodeBuilder.addBuffer("dspark_moe_d", size3D(F_32, h->dsparkNActiveExperts, nBatches, g.dsparkMoeW1Slice.d0));
            dsparkMoeLBuf = nodeBuilder.addBuffer("dspark_moe_l", size3D(F_32, h->dsparkNActiveExperts, nBatches, g.dsparkMoeW3Slice.d0));
            dsparkMoeDQBuf = nodeBuilder.addBuffer("dspark_moe_d_q", size3D(F_Q80, h->dsparkNActiveExperts, nBatches, g.dsparkMoeW1Slice.d0));
            dsparkMoeOutBuf = nodeBuilder.addBuffer("dspark_moe_out", size3D(F_32, h->dsparkNActiveExperts, nBatches, h->dim));
            dsparkShDBuf = nodeBuilder.addBuffer("dspark_sh_d", size2D(F_32, nBatches, g.dsparkShW1Slice.d0));
            dsparkShLBuf = nodeBuilder.addBuffer("dspark_sh_l", size2D(F_32, nBatches, g.dsparkShW3Slice.d0));
            dsparkShDQBuf = nodeBuilder.addBuffer("dspark_sh_d_q", size2D(F_Q80, nBatches, g.dsparkShW1Slice.d0));
            dsparkShOutBuf = nodeBuilder.addBuffer("dspark_sh_out", size2D(F_32, nBatches, h->dim));
            dsparkKvCacheBufs.resize(h->dsparkNLayers);
            for (NnUint dl = 0u; dl < h->dsparkNLayers; dl++)
                dsparkKvCacheBufs[dl] = nodeBuilder.addBuffer("dspark_kv_cache", size2D(F_16, dsparkRingCap, h->headDim));
        }

        // Segment 0: Embedding + Engram lookup (root-only disk pread OR split in-RAM across owner nodes)
        NnSegmentConfigBuilder start;
        if (nodeIndex == 0u) {
            start.addOp(OP_EMBEDDING, "embedding", 0u, PIPE(g.tokenPipeIndex), PIPE(g.xPipeIndex),
                g.tokenEmbeddingSize, NnEmbeddingOpConfig{});
        }
        const auto makeEngramCfg = [&](NnUint e, NnUint colStart, NnUint colCount, NnUint loadToRam) {
            const NnUint histBuf = nodeBuilder.addBuffer("engram_hist", size1D(F_32, h->seqLen));
            NnDsv4EngramEmbedOpConfig ecfg;
            std::memset(&ecfg, 0, sizeof(ecfg));
            ecfg.positionPipeIndex = g.positionPipeIndex;
            ecfg.historyBufferIndex = histBuf;
            ecfg.nGram = h->engramNgramSize;
            ecfg.headsPerGram = h->engramHeadsPerNgram;
            ecfg.headDim = h->engramHeadDim;
            ecfg.padTokenId = h->engramPadId;
            ecfg.nRows = h->engramNRows;
            ecfg.colStart = colStart;
            ecfg.colCount = colCount;
            ecfg.loadToRam = loadToRam;
            const NnUint multOff = e * h->engramNgramSize;
            const NnUint offBase = h->engramNLayers * h->engramNgramSize + e * h->engramNHeads;
            const NnUint primeBase = h->engramNLayers * (h->engramNgramSize + h->engramNHeads) + e * h->engramNHeads;
            for (NnUint k = 0u; k < h->engramNgramSize; k++)
                ecfg.multipliers[k] = (std::uint64_t)h->engramHash[multOff + k];
            for (NnUint k = 0u; k < h->engramNHeads; k++) {
                ecfg.offsets[k] = (std::uint64_t)h->engramHash[offBase + k];
                ecfg.vocabSizes[k] = (std::uint64_t)h->engramHash[primeBase + k];
            }
            return ecfg;
        };
        if (!useRamEngram) {
            if (nodeIndex == 0u) {
                for (NnUint e = 0u; e < h->engramNLayers; e++) {
                    start.addOp(OP_DSV4_ENGRAM_EMBED, "engram_embed", e,
                        PIPE(g.tokenPipeIndex), PIPE(g.engramPipeIndices[e]),
                        g.engramTokenMapWeightSize, makeEngramCfg(e, 0u, h->engramNHeads, 0u));
                }
            }
            start.addSync(g.xPipeIndex, SYNC_WITH_ROOT);
            for (NnUint e = 0u; e < h->engramNLayers; e++)
                start.addSync(g.engramPipeIndices[e], SYNC_WITH_ROOT);
        } else {
            const NnUint perLayer = (NnUint)(g.engramRamNodes.size() / h->engramNLayers);
            const NnUint colsPerNode = h->engramNHeads / perLayer;
            for (NnUint e = 0u; e < h->engramNLayers; e++) {
                for (NnUint p = 0u; p < perLayer; p++) {
                    const NnUint owner = g.engramRamNodes[e * perLayer + p];
                    if (nodeIndex == owner) {
                        const NnUint opIdx = e * perLayer + p;
                        start.addOp(OP_DSV4_ENGRAM_EMBED, "engram_embed", opIdx,
                            PIPE(g.tokenPipeIndex), PIPE(g.engramPipeIndices[e]),
                            g.engramTokenMapWeightSize, makeEngramCfg(e, p * colsPerNode, colsPerNode, 1u));
                    }
                }
            }
            // All Segment 0 syncs use SYNC_FROM_NODE (serialized cleanly on thread 0 -> zero socket contention!)
            start.addSyncFromNode(g.xPipeIndex, 0u, 0u, 1u);
            for (NnUint e = 0u; e < h->engramNLayers; e++) {
                for (NnUint p = 0u; p < perLayer; p++) {
                    const NnUint owner = g.engramRamNodes[e * perLayer + p];
                    start.addSyncFromNode(g.engramPipeIndices[e], owner, p, perLayer);
                }
            }
        }
        NnSegmentConfig startSeg = start.build();
        if (nodeIndex == 0u) {
            for (NnUint oi = 0u; oi < startSeg.nOps; oi++) {
                if (startSeg.ops[oi].code == OP_DSV4_ENGRAM_EMBED) {
                    const NnUint e = startSeg.ops[oi].index;
                    if (e < DSV41_MAX_ENGRAM_LAYERS)
                        g.engramOpConfigs[e] = (NnDsv4EngramEmbedOpConfig *)startSeg.ops[oi].config;
                }
            }
        }
        nodeBuilder.addSegment(startSeg);

        // Layers 0 .. nLayers-1
        int yocoLayer = -1;
        if (useDsa && !h->dsaKvSources.empty()) {
            const NnUint cand = (NnUint)h->dsaKvSources.back();
            if (cand > 0u && cand < h->nLayers && h->compressRatios[cand] > 0) {
                bool ok = true;
                for (NnUint e = 0u; e < h->engramNLayers; e++)
                    if (h->engramLayers[e] >= (int)cand) ok = false;
                if (useDspark)
                    for (NnUint t = 0u; t < h->dsparkNTargetLayers; t++)
                        if (h->dsparkTargetLayers[t] < cand) ok = false;
                if (ok) yocoLayer = (int)cand;
            }
        }
        for (NnUint il = 0u; il < h->nLayers; il++) {
            const int eIdx = findEngramIndex(h, il);
            if (eIdx >= 0) {
                // Engram KV matmul (row-sliced) + sync + gate update on hcRes
                NnSegmentConfigBuilder es;
                if (il == 0u) {
                    es.addOp(OP_HC_COMBINE, "hc_init", 0u, PIPE(g.xPipeIndex), BUF(hcResBuf),
                        size0(), NnHcCombineOpConfig{ 0u, hc, 0.0f, 1u });
                } else {
                    es.addOp(OP_DSV4_HC_POST, "block_hc_ffn_post", il - 1u, PIPE(zSyncPipeIndex), BUF(hcResBuf),
                        size0(), NnDsv4HcPostOpConfig{ hcResBuf, ffnMixBuf, hc });
                }
                es.addOp(OP_MATMUL, "block_engram_kv", il,
                    PIPE(g.engramPipeIndices[eIdx]), BUF(engramKvSliceBuf),
                    size2D(wt, g.engramKvSlice.n, g.engramKvSlice.d0), plainMatmul);
                es.addOp(OP_CAST, "block_engram_kv_cast", il,
                    BUF(engramKvSliceBuf), pointerBatchedSliceConfig(SRC_PIPE, engramKvPipeIndex),
                    size0(), NnCastOpCodeConfig{});
                es.addSync(engramKvPipeIndex, SYNC_NODE_SLICES);
                nodeBuilder.addSegment(es.build());
            }

            // Attention segment (split at YOCO boundary layer so program 3 computes final shared DSA KV/Indexer K and stops)
            const bool isYocoBoundary = (yocoLayer >= 0 && (int)il == yocoLayer);
            const bool useYarn = (h->compressRatios[il] != 0);
            const NnUint ropeCache = useYarn ? yarnRopeCacheBuf : plainRopeCacheBuf;
            const float ropeTheta = useYarn ? h->compressRopeTheta : h->ropeTheta;
            const NnUint ropeOrig = useYarn ? h->ropeOrigCtx : 0u;
            const NnUint rotaryOff = h->headDim - h->rotaryDim;

            NnSegmentConfigBuilder att;
            if (eIdx >= 0) {
                att.addOp(OP_DSV4_ENGRAM_GATE, "block_engram_gate", il,
                    PIPE(engramKvPipeIndex), BUF(hcResBuf),
                    g.engramGateSize, NnDsv4EngramGateOpConfig{ hcResBuf, hc, h->dim, h->normEpsilon });
            } else if (il == 0u) {
                att.addOp(OP_HC_COMBINE, "hc_init", 0u, PIPE(g.xPipeIndex), BUF(hcResBuf),
                    size0(), NnHcCombineOpConfig{ 0u, hc, 0.0f, 1u });
            } else {
                att.addOp(OP_DSV4_HC_POST, "block_hc_ffn_post", il - 1u, PIPE(zSyncPipeIndex), BUF(hcResBuf),
                    size0(), NnDsv4HcPostOpConfig{ hcResBuf, ffnMixBuf, hc });
            }

            if (useDspark) {
                for (NnUint t = 0u; t < h->dsparkNTargetLayers; t++) {
                    if (h->dsparkTargetLayers[t] == il) {
                        att.addOp(OP_DSV4_DSPARK_FEAT, "dspark_feat", t, BUF(hcResBuf), BUF(dsparkFeatBuf),
                            size0(), NnDsv4DsparkFeatOpConfig{ hc, t, h->dsparkNTargetLayers });
                    }
                }
            }

            // Fused Attention mHC mixes (flat RMSNorm + Q80x8/F32 hc_fn + Sinkhorn-20)
            att.addOp(OP_DSV4_HC_MIXES, "block_hc_attn_mixes", il, BUF(hcResBuf), BUF(attnMixBuf),
                g.hcMixesWeightSize, NnDsv4HcMixesOpConfig{ hc, h->hcSinkhornIters, h->normEpsilon, h->hcEpsilon });

            // Fused Pre-collapse + RMSNorm + Q80 cast (1 barrier instead of 4!)
            att.addOp(OP_DSV4_HC_PRE_NORM_CAST, "block_attn_norm", il, BUF(hcResBuf), BUF(curQBuf),
                g.rmsNormSize, NnDsv4HcPreNormCastOpConfig{ ffnMixBuf, ~0u, hc, (il == 0u) ? 1u : 0u, h->normEpsilon });

            const auto addDsaKvProducer = [&](NnSegmentConfigBuilder &seg, NnUint ratio, int kvSrcIdx) {
                seg.addOp(OP_MATMUL, "dsa_comp_kv", il, BUF(curQBuf), BUF(dsaCompKvTmpBuf), g.dsaCompKvSize, plainMatmul);
                if (ratio > 1u)
                    seg.addOp(OP_MATMUL, "dsa_comp_gate", il, BUF(curQBuf), BUF(dsaCompGateTmpBuf), g.dsaCompGateSize, plainMatmul);
                seg.addOp(OP_DSV4_DSA_COMPRESS, "dsa_comp_norm", il, BUF(dsaCompKvTmpBuf), BUF(dsaCompLatQBuf),
                    g.dsaCompNormSize,
                    NnDsv4DsaCompressOpConfig{ g.positionPipeIndex,
                        (ratio > 1u) ? dsaCompGateTmpBuf : UINT_MAX,
                        (ratio > 1u) ? dsaKvStateBufs[kvSrcIdx] : UINT_MAX,
                        (ratio > 1u) ? dsaScoreStateBufs[kvSrcIdx] : UINT_MAX,
                        dsaCompKvCacheBufs[kvSrcIdx], yarnRopeCacheBuf, ratio, h->headDim,
                        h->rotaryDim, rotaryOff, h->seqLen, 16u, h->normEpsilon });
                seg.addOp(OP_MATMUL, "dsa_idx_k", il, BUF(dsaCompLatQBuf), BUF(dsaIdxKTmpBuf), g.dsaIdxKSize, plainMatmul);
                seg.addOp(OP_DSV4_DSA_INDEX_K_WRITE, "dsa_idx_k_norm", il, BUF(dsaIdxKTmpBuf), BUF(dsaIdxKTmpBuf),
                    g.dsaIdxKNormSize,
                    NnDsv4DsaIndexKWriteOpConfig{ g.positionPipeIndex, dsaIdxKCacheBufs[kvSrcIdx], yarnRopeCacheBuf,
                        ratio, h->dsaIndexHeadDim, h->rotaryDim, h->dsaIndexHeadDim - h->rotaryDim,
                        h->seqLen, h->normEpsilon });
            };

            if (isYocoBoundary) {
                const int kvSrcIdx = findDsaKvSource(h, il);
                assert(kvSrcIdx >= 0);
                addDsaKvProducer(att, (NnUint)h->compressRatios[il], kvSrcIdx);
                nodeBuilder.addSegment(att.build());
                nodeBuilder.markYocoPrefillEnd();
                att = NnSegmentConfigBuilder();
            }

            // Q LoRA + KV MQA fused group: [block_wq_a, block_wkv] share curQBuf -> 1 barrier-free dispatch!
            att.addOp(OP_MATMUL, "block_wq_a", il, BUF(curQBuf), BUF(qrBuf), g.mainWqaSize, plainMatmul);
            att.addOp(OP_MATMUL, "block_wkv", il, BUF(curQBuf), BUF(kvBuf), g.wkvSize, plainMatmul);
            att.addOp(OP_INV_RMS, "block_qa_inv_rms", il, BUF(qrBuf), BUF(invRmsBuf),
                size0(), NnInvRmsOpConfig{ h->normEpsilon, 1u });
            att.addOp(OP_RMS_NORM, "block_attn_q_a_norm", il, BUF(qrBuf), BUF(qrBuf),
                g.qANormSize, NnRmsNormOpConfig{ invRmsBuf, 1u });
            att.addOp(OP_CAST, "block_qa_cast", il, BUF(qrBuf), BUF(qrQBuf), size0(), NnCastOpCodeConfig{});
            att.addOp(OP_MATMUL, "block_wq_b", il, BUF(qrQBuf), BUF(qBuf),
                size2D(g.mainDenseWt, g.mainWqbSlice.n, g.mainWqbSlice.d0), plainMatmul);

            att.addOp(OP_DSV4_ROPE, "block_q_rope", il, BUF(qBuf), BUF(qBuf), size0(),
                NnDsv4RopeOpConfig{ g.positionPipeIndex, ropeCache, localHeads, h->headDim, h->rotaryDim, rotaryOff,
                    h->seqLen, ropeTheta, ropeOrig, h->ropeYarnFactor, h->ropeYarnBetaFast, h->ropeYarnBetaSlow, 0u });

            // KV MQA norm -> RoPE -> rollback-safe 2x ring write (wkv already fused with wq_a above!)
            const NnUint kvCacheBuf = nodeBuilder.addBuffer("swa_kv_cache", size2D(F_16, mainRingCap, h->headDim));
            att.addOp(OP_INV_RMS, "block_kv_inv_rms", il, BUF(kvBuf), BUF(invRmsBuf),
                size0(), NnInvRmsOpConfig{ h->normEpsilon, 1u });
            att.addOp(OP_RMS_NORM, "block_attn_kv_norm", il, BUF(kvBuf), BUF(kvBuf),
                g.kvNormSize, NnRmsNormOpConfig{ invRmsBuf, 1u });
            att.addOp(OP_DSV4_ROPE, "block_kv_rope", il, BUF(kvBuf), BUF(kvBuf), size0(),
                NnDsv4RopeOpConfig{ g.positionPipeIndex, ropeCache, 1u, h->headDim, h->rotaryDim, rotaryOff,
                    h->seqLen, ropeTheta, ropeOrig, h->ropeYarnFactor, h->ropeYarnBetaFast, h->ropeYarnBetaSlow, 0u });
            att.addOp(OP_DSV4_KV_WRITE, "block_kv_write", il, BUF(kvBuf), pointerRawConfig(SRC_BUFFER, kvCacheBuf),
                size0(), NnDsv4KvWriteOpConfig{ g.positionPipeIndex, h->slidingWindow, mainRingCap });

            // DSA Compressed KV + Indexer (for layers with compress_ratio > 0 when DLLAMA_DSA_MODEL is loaded)
            NnUint compKvBufForAtt = UINT_MAX;
            NnUint compTopkBufForAtt = UINT_MAX;
            NnUint compTopKForAtt = 0u;
            if (useDsa && h->compressRatios[il] > 0) {
                const NnUint ratio = (NnUint)h->compressRatios[il];
                const int kvSrcIdx = findDsaKvSource(h, il);
                const int kvOwnerIdx = findDsaKvOwner(h, il);
                assert(kvOwnerIdx >= 0);
                if (kvSrcIdx >= 0 && !isYocoBoundary) {
                    addDsaKvProducer(att, ratio, kvSrcIdx);
                }
                if (isDsaIdxSource(h, il)) {
                    att.addOp(OP_MATMUL, "dsa_idx_qb", il, BUF(qrQBuf), BUF(dsaIdxQBuf), g.dsaIdxQbSize, plainMatmul);
                    att.addOp(OP_MATMUL, "dsa_idx_proj", il, BUF(curQBuf), BUF(dsaIdxWBuf), g.dsaIdxProjSize, plainMatmul);
                    const NnUint isCandSrc = ((int)il == h->dsaCandSourceLayer) ? 1u : 0u;
                    const NnUint usesCand = (h->dsaCandSourceLayer >= 0 && (int)il > h->dsaCandSourceLayer) ? 1u : 0u;
                    att.addOp(OP_DSV4_DSA_INDEX, "dsa_idx_select", il, BUF(dsaIdxQBuf), BUF(dsaTopkBuf), size0(),
                        NnDsv4DsaIndexOpConfig{ g.positionPipeIndex, dsaIdxWBuf, dsaIdxKCacheBufs[kvOwnerIdx],
                            yarnRopeCacheBuf, dsaCandMaskBuf, ratio, h->dsaIndexNHeads, h->dsaIndexHeadDim,
                            h->rotaryDim, h->dsaIndexHeadDim - h->rotaryDim, h->dsaIndexTopK, h->seqLen,
                            isCandSrc, usesCand, h->dsaCandTopKBlocks, h->dsaCandBlockSize });
                }
                compKvBufForAtt = dsaCompKvCacheBufs[kvOwnerIdx];
                compTopkBufForAtt = dsaTopkBuf;
                compTopKForAtt = h->dsaIndexTopK;
            }

            // Fused SWA-128 (+ optional DSA compressed KV) attention + learned sinks + inline inverse RoPE + Q80 cast!
            att.addOp(OP_DSV4_SWA_ATT, "block_attn_sinks", il, BUF(qBuf), BUF(attOutQBuf),
                size1D(F_32, localHeads),
                NnDsv4SwaAttOpConfig{ g.positionPipeIndex, kvCacheBuf, localHeads, h->headDim, h->slidingWindow, kqScale,
                    ropeCache, h->rotaryDim, rotaryOff, h->seqLen, mainRingCap,
                    compKvBufForAtt, compTopkBufForAtt, compTopKForAtt, (yocoLayer >= 0 && (int)il >= yocoLayer) ? 1u : 0u });
            att.addOp(OP_DSV4_GROUP_MATMUL, "block_wo_a", il, BUF(attOutQBuf), BUF(oaBuf),
                size3D(g.mainDenseWt, g.localGroups, g.groupIn, h->oLoraRank),
                NnDsv4GroupMatmulOpConfig{ g.localGroups, g.groupIn, h->oLoraRank });
            att.addOp(OP_CAST, "block_oa_cast", il, BUF(oaBuf), BUF(oaQBuf), size0(), NnCastOpCodeConfig{});
            att.addOp(OP_MATMUL, "block_wo_b", il, BUF(oaQBuf), BUF(outSliceBuf),
                size2D(g.mainDenseWt, g.mainWobSlice.n0, g.mainWobSlice.d), plainMatmul);
            att.addOp(OP_CAST, "block_att_sync_cast", il, BUF(outSliceBuf),
                pointerBatchedSliceConfig(SRC_PIPE, zSyncPipeIndex), size0(), NnCastOpCodeConfig{});
            att.addSync(zSyncPipeIndex, SYNC_NODE_SLICES_REDUCE);
            nodeBuilder.addSegment(att.build());

            // FFN / MoE segment
            NnSegmentConfigBuilder ff;
            // Fused slice sum + attention mHC post-update
            ff.addOp(OP_DSV4_HC_POST, "block_hc_attn_post", il, PIPE(zSyncPipeIndex), BUF(hcResBuf),
                size0(), NnDsv4HcPostOpConfig{ hcResBuf, attnMixBuf, hc });

            // Fused FFN mHC mixes (flat RMSNorm + Q80x8/F32 hc_fn + Sinkhorn-20)
            ff.addOp(OP_DSV4_HC_MIXES, "block_hc_ffn_mixes", il, BUF(hcResBuf), BUF(ffnMixBuf),
                g.hcMixesWeightSize, NnDsv4HcMixesOpConfig{ hc, h->hcSinkhornIters, h->normEpsilon, h->hcEpsilon });

            const bool routerQ80 = (std::getenv("DLLAMA_ROUTER_Q80") != nullptr && std::getenv("DLLAMA_ROUTER_Q80")[0] == '1');
            // Fused FFN pre-collapse + RMSNorm + Q80 cast (skips F32 curBuf write when DLLAMA_ROUTER_Q80=1)
            ff.addOp(OP_DSV4_HC_PRE_NORM_CAST, "block_ffn_norm", il, BUF(hcResBuf), BUF(curQBuf),
                g.rmsNormSize, NnDsv4HcPreNormCastOpConfig{ attnMixBuf, routerQ80 ? ~0u : curBuf, hc, 0u, h->normEpsilon });

            // Router (Q80x8 repacked AVX2 MultiPre when DLLAMA_ROUTER_Q80=1, else F32)
            ff.addOp(OP_MATMUL, "block_moe_gate", il, routerQ80 ? BUF(curQBuf) : BUF(curBuf), BUF(moeLogitsBuf), g.moeGateSize, plainMatmul);
            ff.addOp(OP_DSV4_MOE_GATE, "block_moe_bias", il, BUF(moeLogitsBuf), BUF(moeWeightBuf),
                g.moeBiasSize, NnDsv4MoeGateOpConfig{ h->nActiveExperts, moeIdxBuf, 1u, h->routedScale, h->normEpsilon, il, h->nLayers });

            // Routed experts (MXFP4) — executor fuses [w1, w3, SWIGLU_CLAMP_Q80] into 1 L1-hot pass!
            const NnMatmulOpConfig moeMatmul{ h->nExperts, h->nActiveExperts, moeIdxBuf, BATCH_MODE_ALL };
            ff.addOp(OP_MATMUL, "block_moe_w1", il, BUF(curQBuf), BUF(moeDBuf),
                size3D(et, h->nExperts, g.moeW1Slice.n, g.moeW1Slice.d0), moeMatmul);
            ff.addOp(OP_MATMUL, "block_moe_w3", il, BUF(curQBuf), BUF(moeLBuf),
                size3D(et, h->nExperts, g.moeW3Slice.n, g.moeW3Slice.d0), moeMatmul);
            ff.addOp(OP_DSV4_SWIGLU_CLAMP, "block_moe_act", il, BUF(moeDBuf), BUF(moeDQBuf),
                size0(), NnDsv4SwigluClampOpConfig{ moeLBuf, h->swigluLimit });
            // Shared expert [w1, w3, act] placed before moe_w2 so [moe_w2, sh_w2, moe_sum, sh_add, cast, SYNC]
            // are strictly consecutive for L1-hot fused W2+Cast + split-half compute-comm overlap!
            ff.addOp(OP_MATMUL, "block_sh_w1", il, BUF(curQBuf), BUF(shDBuf),
                size2D(g.mainDenseWt, g.mainShW1Slice.n, g.mainShW1Slice.d0), plainMatmul);
            ff.addOp(OP_MATMUL, "block_sh_w3", il, BUF(curQBuf), BUF(shLBuf),
                size2D(g.mainDenseWt, g.mainShW3Slice.n, g.mainShW3Slice.d0), plainMatmul);
            ff.addOp(OP_DSV4_SWIGLU_CLAMP, "block_sh_act", il, BUF(shDBuf), BUF(shDQBuf),
                size0(), NnDsv4SwigluClampOpConfig{ shLBuf, h->swigluLimit });

            ff.addOp(OP_MATMUL, "block_moe_w2", il, BUF(moeDQBuf), BUF(moeOutBuf),
                size3D(et, h->nExperts, g.moeW2Slice.n0, g.moeW2Slice.d), moeMatmul);
            ff.addOp(OP_MATMUL, "block_sh_w2", il, BUF(shDQBuf), BUF(shOutBuf),
                size2D(g.mainDenseWt, g.mainShW2Slice.n0, g.mainShW2Slice.d), plainMatmul);

            // Combine routed (weighted) + shared partial sum -> sync
            ff.addOp(OP_MERGE_SUM, "block_moe_sum", il, BUF(moeOutBuf), BUF(outSliceBuf),
                size0(), NnMergeSumOpCodeConfig{ moeWeightBuf + 1u });
            ff.addOp(OP_MERGE_ADD, "block_sh_add", il, BUF(shOutBuf), BUF(outSliceBuf),
                size0(), NnMergeAddOpCodeConfig{});
            ff.addOp(OP_CAST, "block_ffn_sync_cast", il, BUF(outSliceBuf),
                pointerBatchedSliceConfig(SRC_PIPE, zSyncPipeIndex), size0(), NnCastOpCodeConfig{});
            ff.addSync(zSyncPipeIndex, SYNC_NODE_SLICES_REDUCE);
            nodeBuilder.addSegment(ff.build());
        }

        // DSpark Program 0 tail: project captured target features -> main_x (allgather across nodes)
        if (useDspark) {
            const NnFloatType dwt = h->dsparkWeightType;
            NnSegmentConfigBuilder fcSeg;
            fcSeg.addOp(OP_CAST, "dspark_feat_cast", 0u, BUF(dsparkFeatBuf), BUF(dsparkFeatQBuf), size0(), NnCastOpCodeConfig{});
            fcSeg.addOp(OP_MATMUL, "dspark_fc", 0u, BUF(dsparkFeatQBuf), BUF(dsparkFcSliceBuf),
                size2D(g.dsparkDenseWt, g.dsparkFcQSlice.n, g.dsparkFcQSlice.d0), plainMatmul);
            fcSeg.addOp(OP_CAST, "dspark_fc_sync_cast", 0u, BUF(dsparkFcSliceBuf),
                pointerBatchedSliceConfig(SRC_PIPE, dsparkMainXPipeIndex), size0(), NnCastOpCodeConfig{});
            fcSeg.addSync(dsparkMainXPipeIndex, SYNC_NODE_SLICES);
            nodeBuilder.addSegment(fcSeg.build());
        }

        // Final segment of Program 0: DSpark main KV inject (if enabled) + main final logits
        NnSegmentConfigBuilder end;
        if (useDspark) {
            const NnFloatType dwt = h->dsparkWeightType;
            const NnUint rotaryOff = h->headDim - h->rotaryDim;
            end.addOp(OP_INV_RMS, "dspark_enc_inv_rms", 0u, PIPE(dsparkMainXPipeIndex), BUF(invRmsBuf),
                size0(), NnInvRmsOpConfig{ h->normEpsilon, 1u });
            end.addOp(OP_RMS_NORM, "dspark_enc_norm", 0u, PIPE(dsparkMainXPipeIndex), BUF(curBuf),
                g.rmsNormSize, NnRmsNormOpConfig{ invRmsBuf, 1u });
            end.addOp(OP_CAST, "dspark_enc_cast", 0u, BUF(curBuf), BUF(curQBuf), size0(), NnCastOpCodeConfig{});
            for (NnUint dl = 0u; dl < h->dsparkNLayers; dl++) {
                end.addOp(OP_MATMUL, "dspark_wkv", dl, BUF(curQBuf), BUF(kvBuf),
                    size2D(dwt, h->dim, h->headDim), plainMatmul);
                end.addOp(OP_INV_RMS, "dspark_main_kv_inv_rms", dl, BUF(kvBuf), BUF(invRmsBuf),
                    size0(), NnInvRmsOpConfig{ h->normEpsilon, 1u });
                end.addOp(OP_RMS_NORM, "dspark_attn_kv_norm", dl, BUF(kvBuf), BUF(kvBuf),
                    g.kvNormSize, NnRmsNormOpConfig{ invRmsBuf, 1u });
                end.addOp(OP_DSV4_ROPE, "dspark_main_kv_rope", dl, BUF(kvBuf), BUF(kvBuf), size0(),
                    NnDsv4RopeOpConfig{ g.positionPipeIndex, plainRopeCacheBuf, 1u, h->headDim, h->rotaryDim, rotaryOff,
                        h->seqLen, h->dsparkRopeTheta, 0u, 1.0f, 32.0f, 1.0f, 0u });
                end.addOp(OP_DSV4_KV_WRITE, "dspark_main_kv_write", dl, BUF(kvBuf),
                    pointerRawConfig(SRC_BUFFER, dsparkKvCacheBufs[dl]), size0(),
                    NnDsv4KvWriteOpConfig{ g.positionPipeIndex, h->dsparkSlidingWindow, dsparkRingCap });
            }
        }
        end.addOp(OP_DSV4_HC_POST, "block_hc_ffn_post", h->nLayers - 1u, PIPE(zSyncPipeIndex), BUF(hcResBuf),
            size0(), NnDsv4HcPostOpConfig{ hcResBuf, ffnMixBuf, hc });
        end.addOp(OP_DSV4_HC_PRE_NORM_CAST, "final_norm", 0u, BUF(hcResBuf), BUF(curQBuf),
            g.rmsNormSize, NnDsv4HcPreNormCastOpConfig{ ffnMixBuf, ~0u, hc, 0u, h->normEpsilon });
        const NnMatmulOpConfig logitsMatmul{ 0u, 0u, 0u, BATCH_MODE_SPEC_OR_LAST };
        end.addOp(OP_MATMUL, "final_logits", 0u, BUF(curQBuf), BUF(logitsSliceBuf),
            size2D(g.mainLogitsWt, g.mainWclsSlice.n, g.mainWclsSlice.d0), logitsMatmul);
        end.addOp(OP_CAST, "final_cast_logits", 0u, BUF(logitsSliceBuf),
            pointerBatchedSliceConfig(SRC_PIPE, g.outputPipeIndex), size0(), NnCastOpCodeConfig{});
        end.addSync(g.outputPipeIndex, SYNC_NODE_SLICES_EXCEPT_ROOT);
        nodeBuilder.addSegment(end.build());

        // DSpark Program 1 (3-layer parallel block forward) + Program 2 (1-step Markov + Confidence)
        if (useDspark) {
            const NnFloatType dwt = h->dsparkWeightType;
            const NnFloatType det = h->dsparkExpertType;
            const NnUint rotaryOff = h->headDim - h->rotaryDim;
            nodeBuilder.endMainProgram();

            // Program 1, Segment 0: shared token embedding for [anchor, noise, ..., noise] -> broadcast
            NnSegmentConfigBuilder dStart;
            if (nodeIndex == 0u) {
                dStart.addOp(OP_EMBEDDING, "embedding", 0u, PIPE(g.tokenPipeIndex), PIPE(g.xPipeIndex),
                    g.tokenEmbeddingSize, NnEmbeddingOpConfig{});
            }
            dStart.addSync(g.xPipeIndex, SYNC_WITH_ROOT);
            nodeBuilder.addSegment(dStart.build());

            for (NnUint dl = 0u; dl < h->dsparkNLayers; dl++) {
                NnSegmentConfigBuilder dAtt;
                if (dl == 0u) {
                    dAtt.addOp(OP_HC_COMBINE, "dspark_hc_init", 0u, PIPE(g.xPipeIndex), BUF(hcResBuf),
                        size0(), NnHcCombineOpConfig{ 0u, hc, 0.0f, 1u });
                } else {
                    dAtt.addOp(OP_DSV4_HC_POST, "dspark_hc_ffn_post", dl - 1u, PIPE(zSyncPipeIndex), BUF(hcResBuf),
                        size0(), NnDsv4HcPostOpConfig{ hcResBuf, ffnMixBuf, hc });
                }
                dAtt.addOp(OP_DSV4_HC_MIXES, "dspark_hc_attn_mixes", dl, BUF(hcResBuf), BUF(attnMixBuf),
                    g.hcMixesWeightSize, NnDsv4HcMixesOpConfig{ hc, h->hcSinkhornIters, h->normEpsilon, h->hcEpsilon });
                dAtt.addOp(OP_DSV4_HC_PRE_NORM_CAST, "dspark_attn_norm", dl, BUF(hcResBuf), BUF(curQBuf),
                    g.rmsNormSize, NnDsv4HcPreNormCastOpConfig{ ffnMixBuf, ~0u, hc, (dl == 0u) ? 1u : 0u, h->normEpsilon });

                // Fused [dspark_wq_a, dspark_wkv] group sharing curQBuf (mixed Q40/Q80 supported)
                dAtt.addOp(OP_MATMUL, "dspark_wq_a", dl, BUF(curQBuf), BUF(qrBuf),
                    size2D(g.dsparkDenseWt, h->dim, h->qLoraRank), plainMatmul);
                dAtt.addOp(OP_MATMUL, "dspark_wkv", dl, BUF(curQBuf), BUF(kvBuf),
                    size2D(dwt, h->dim, h->headDim), plainMatmul);
                dAtt.addOp(OP_INV_RMS, "dspark_qa_inv_rms", dl, BUF(qrBuf), BUF(invRmsBuf),
                    size0(), NnInvRmsOpConfig{ h->normEpsilon, 1u });
                dAtt.addOp(OP_RMS_NORM, "dspark_attn_q_a_norm", dl, BUF(qrBuf), BUF(qrBuf),
                    g.qANormSize, NnRmsNormOpConfig{ invRmsBuf, 1u });
                dAtt.addOp(OP_CAST, "dspark_qa_cast", dl, BUF(qrBuf), BUF(qrQBuf), size0(), NnCastOpCodeConfig{});
                dAtt.addOp(OP_MATMUL, "dspark_wq_b", dl, BUF(qrQBuf), BUF(qBuf),
                    size2D(g.dsparkDenseWt, g.dsparkWqbSlice.n, g.dsparkWqbSlice.d0), plainMatmul);
                dAtt.addOp(OP_DSV4_ROPE, "dspark_q_rope", dl, BUF(qBuf), BUF(qBuf), size0(),
                    NnDsv4RopeOpConfig{ g.positionPipeIndex, plainRopeCacheBuf, localHeads, h->headDim, h->rotaryDim, rotaryOff,
                        h->seqLen, h->dsparkRopeTheta, 0u, 1.0f, 32.0f, 1.0f, 0u });
                dAtt.addOp(OP_INV_RMS, "dspark_blk_kv_inv_rms", dl, BUF(kvBuf), BUF(invRmsBuf),
                    size0(), NnInvRmsOpConfig{ h->normEpsilon, 1u });
                dAtt.addOp(OP_RMS_NORM, "dspark_attn_kv_norm", dl, BUF(kvBuf), BUF(kvBuf),
                    g.kvNormSize, NnRmsNormOpConfig{ invRmsBuf, 1u });
                dAtt.addOp(OP_DSV4_ROPE, "dspark_blk_kv_rope", dl, BUF(kvBuf), BUF(kvBuf), size0(),
                    NnDsv4RopeOpConfig{ g.positionPipeIndex, plainRopeCacheBuf, 1u, h->headDim, h->rotaryDim, rotaryOff,
                        h->seqLen, h->dsparkRopeTheta, 0u, 1.0f, 32.0f, 1.0f, 0u });

                dAtt.addOp(OP_DSV4_DSPARK_ATT, "dspark_attn_sinks", dl, BUF(qBuf), BUF(attOutQBuf),
                    size1D(F_32, localHeads),
                    NnDsv4DsparkAttOpConfig{ g.positionPipeIndex, dsparkKvCacheBufs[dl], kvBuf, localHeads, h->headDim,
                        h->dsparkSlidingWindow, dsparkRingCap, kqScale, plainRopeCacheBuf, h->rotaryDim, rotaryOff, h->seqLen });
                dAtt.addOp(OP_DSV4_GROUP_MATMUL, "dspark_wo_a", dl, BUF(attOutQBuf), BUF(oaBuf),
                    size3D(g.dsparkDenseWt, g.localGroups, g.groupIn, h->oLoraRank),
                    NnDsv4GroupMatmulOpConfig{ g.localGroups, g.groupIn, h->oLoraRank });
                dAtt.addOp(OP_CAST, "dspark_oa_cast", dl, BUF(oaBuf), BUF(oaQBuf), size0(), NnCastOpCodeConfig{});
                dAtt.addOp(OP_MATMUL, "dspark_wo_b", dl, BUF(oaQBuf), BUF(outSliceBuf),
                    size2D(g.dsparkDenseWt, g.dsparkWobSlice.n0, g.dsparkWobSlice.d), plainMatmul);
                dAtt.addOp(OP_CAST, "dspark_att_sync_cast", dl, BUF(outSliceBuf),
                    pointerBatchedSliceConfig(SRC_PIPE, zSyncPipeIndex), size0(), NnCastOpCodeConfig{});
                dAtt.addSync(zSyncPipeIndex, SYNC_NODE_SLICES_REDUCE);
                nodeBuilder.addSegment(dAtt.build());

                NnSegmentConfigBuilder dFf;
                dFf.addOp(OP_DSV4_HC_POST, "dspark_hc_attn_post", dl, PIPE(zSyncPipeIndex), BUF(hcResBuf),
                    size0(), NnDsv4HcPostOpConfig{ hcResBuf, attnMixBuf, hc });
                dFf.addOp(OP_DSV4_HC_MIXES, "dspark_hc_ffn_mixes", dl, BUF(hcResBuf), BUF(ffnMixBuf),
                    g.hcMixesWeightSize, NnDsv4HcMixesOpConfig{ hc, h->hcSinkhornIters, h->normEpsilon, h->hcEpsilon });
                const bool dRouterQ80 = (std::getenv("DLLAMA_ROUTER_Q80") != nullptr && std::getenv("DLLAMA_ROUTER_Q80")[0] == '1');
                dFf.addOp(OP_DSV4_HC_PRE_NORM_CAST, "dspark_ffn_norm", dl, BUF(hcResBuf), BUF(curQBuf),
                    g.rmsNormSize, NnDsv4HcPreNormCastOpConfig{ attnMixBuf, dRouterQ80 ? ~0u : curBuf, hc, 0u, h->normEpsilon });

                dFf.addOp(OP_MATMUL, "dspark_moe_gate", dl, dRouterQ80 ? BUF(curQBuf) : BUF(curBuf), BUF(dsparkMoeLogitsBuf), g.dsparkMoeGateSize, plainMatmul);
                dFf.addOp(OP_DSV4_MOE_GATE, "dspark_moe_bias", dl, BUF(dsparkMoeLogitsBuf), BUF(dsparkMoeWeightBuf),
                    g.dsparkMoeBiasSize, NnDsv4MoeGateOpConfig{ h->dsparkNActiveExperts, dsparkMoeIdxBuf, 1u, h->dsparkRoutedScale, h->normEpsilon, ~0u, 0u });

                const NnMatmulOpConfig dMoeMatmul{ h->dsparkNExperts, h->dsparkNActiveExperts, dsparkMoeIdxBuf, BATCH_MODE_ALL };
                dFf.addOp(OP_MATMUL, "dspark_moe_w1", dl, BUF(curQBuf), BUF(dsparkMoeDBuf),
                    size3D(det, h->dsparkNExperts, g.dsparkMoeW1Slice.n, g.dsparkMoeW1Slice.d0), dMoeMatmul);
                dFf.addOp(OP_MATMUL, "dspark_moe_w3", dl, BUF(curQBuf), BUF(dsparkMoeLBuf),
                    size3D(det, h->dsparkNExperts, g.dsparkMoeW3Slice.n, g.dsparkMoeW3Slice.d0), dMoeMatmul);
                dFf.addOp(OP_DSV4_SWIGLU_CLAMP, "dspark_moe_act", dl, BUF(dsparkMoeDBuf), BUF(dsparkMoeDQBuf),
                    size0(), NnDsv4SwigluClampOpConfig{ dsparkMoeLBuf, h->dsparkSwigluLimit });
                dFf.addOp(OP_MATMUL, "dspark_moe_w2", dl, BUF(dsparkMoeDQBuf), BUF(dsparkMoeOutBuf),
                    size3D(det, h->dsparkNExperts, g.dsparkMoeW2Slice.n0, g.dsparkMoeW2Slice.d), dMoeMatmul);

                dFf.addOp(OP_MATMUL, "dspark_sh_w1", dl, BUF(curQBuf), BUF(dsparkShDBuf),
                    size2D(g.dsparkDenseWt, g.dsparkShW1QSlice.n, g.dsparkShW1QSlice.d0), plainMatmul);
                dFf.addOp(OP_MATMUL, "dspark_sh_w3", dl, BUF(curQBuf), BUF(dsparkShLBuf),
                    size2D(g.dsparkDenseWt, g.dsparkShW3QSlice.n, g.dsparkShW3QSlice.d0), plainMatmul);
                dFf.addOp(OP_DSV4_SWIGLU_CLAMP, "dspark_sh_act", dl, BUF(dsparkShDBuf), BUF(dsparkShDQBuf),
                    size0(), NnDsv4SwigluClampOpConfig{ dsparkShLBuf, h->dsparkSwigluLimit });
                dFf.addOp(OP_MATMUL, "dspark_sh_w2", dl, BUF(dsparkShDQBuf), BUF(dsparkShOutBuf),
                    size2D(g.dsparkDenseWt, g.dsparkShW2QSlice.n0, g.dsparkShW2QSlice.d), plainMatmul);

                dFf.addOp(OP_MERGE_SUM, "dspark_moe_sum", dl, BUF(dsparkMoeOutBuf), BUF(outSliceBuf),
                    size0(), NnMergeSumOpCodeConfig{ dsparkMoeWeightBuf + 1u });
                dFf.addOp(OP_MERGE_ADD, "dspark_sh_add", dl, BUF(dsparkShOutBuf), BUF(outSliceBuf),
                    size0(), NnMergeAddOpCodeConfig{});
                dFf.addOp(OP_CAST, "dspark_ffn_sync_cast", dl, BUF(outSliceBuf),
                    pointerBatchedSliceConfig(SRC_PIPE, zSyncPipeIndex), size0(), NnCastOpCodeConfig{});
                dFf.addSync(zSyncPipeIndex, SYNC_NODE_SLICES_REDUCE);
                nodeBuilder.addSegment(dFf.build());
            }

            // End of Program 1: collapse hcRes -> un-normed dsparkXPreBuf -> output_norm -> local base logits (NO sync!)
            NnSegmentConfigBuilder dHead;
            dHead.addOp(OP_DSV4_HC_POST, "dspark_hc_ffn_post", h->dsparkNLayers - 1u, PIPE(zSyncPipeIndex), BUF(hcResBuf),
                size0(), NnDsv4HcPostOpConfig{ hcResBuf, ffnMixBuf, hc });
            dHead.addOp(OP_DSV4_HC_PRE, "dspark_final_hc_pre", 0u, BUF(hcResBuf), BUF(dsparkXPreBuf),
                size0(), NnDsv4HcPreOpConfig{ ffnMixBuf, hc, 0u });
            dHead.addOp(OP_INV_RMS, "dspark_final_inv_rms", 0u, BUF(dsparkXPreBuf), BUF(invRmsBuf),
                size0(), NnInvRmsOpConfig{ h->normEpsilon, 1u });
            dHead.addOp(OP_RMS_NORM, "dspark_output_norm", 0u, BUF(dsparkXPreBuf), BUF(curBuf),
                g.rmsNormSize, NnRmsNormOpConfig{ invRmsBuf, 1u });
            dHead.addOp(OP_CAST, "dspark_final_cast", 0u, BUF(curBuf), BUF(curQBuf), size0(), NnCastOpCodeConfig{});
            const bool separateDsparkHead = (g.dsparkLogitsWt != g.mainLogitsWt);
            dHead.addOp(OP_MATMUL, separateDsparkHead ? "dspark_final_logits" : "final_logits", 0u,
                BUF(curQBuf), BUF(dsparkBaseLogitsBuf),
                separateDsparkHead
                    ? size2D(g.dsparkLogitsWt, g.dsparkWclsSlice.n, g.dsparkWclsSlice.d0)
                    : size2D(g.mainLogitsWt, g.mainWclsSlice.n, g.mainWclsSlice.d0),
                plainMatmul);
            nodeBuilder.addSegment(dHead.build());

            // Program 2: 1-step Markov head + Confidence head (batchSize=1, position=step_i, token0=prev_tok)
            nodeBuilder.startProgram2();
            NnSegmentConfigBuilder dMarkov;
            dMarkov.addOp(OP_DSV4_DSPARK_MARKOV_EMBED, "dspark_markov_w1", 0u,
                PIPE(g.tokenPipeIndex), BUF(dsparkMarkovEmbBuf), g.dsparkMarkovW1Size,
                NnDsv4DsparkMarkovEmbedOpConfig{ dsparkMarkovEmbQBuf, h->vocabSize, h->dsparkMarkovRank });
            dMarkov.addOp(OP_MATMUL, "dspark_markov_w2", 0u,
                BUF(dsparkMarkovEmbQBuf), BUF(dsparkMarkovBiasBuf),
                size2D(g.dsparkDenseWt, g.dsparkMarkovW2QSlice.n, g.dsparkMarkovW2QSlice.d0), plainMatmul);
            dMarkov.addOp(OP_DSV4_DSPARK_ADD_CONF, "dspark_conf_proj", 0u,
                BUF(dsparkMarkovBiasBuf), pointerBatchedSliceConfig(SRC_PIPE, g.outputPipeIndex),
                g.dsparkConfProjSize,
                NnDsv4DsparkAddConfOpConfig{ g.positionPipeIndex, dsparkBaseLogitsBuf, dsparkXPreBuf,
                    dsparkMarkovEmbBuf, g.dsparkConfPipeIndex, h->dim, h->dsparkMarkovRank,
                    (nodeIndex == 0u) ? 1u : 0u });
            dMarkov.addSync(g.outputPipeIndex, SYNC_NODE_SLICES_EXCEPT_ROOT);
            nodeBuilder.addSegment(dMarkov.build());
        }

        g.nodeConfigs[nodeIndex] = nodeBuilder.build();
    }

    return std::unique_ptr<LlmGraph>(gPtr.release());
}

#ifndef _WIN32
static void seqPreadRange(int fd, NnByte *dst, NnSize fileOff, NnSize nBytes) {
    const NnSize chunk = (NnSize)16u << 20;
    NnSize done = 0u;
    while (done < nBytes) {
        const NnSize want = std::min(chunk, nBytes - done);
        const ssize_t r = ::pread(fd, dst + done, want, (off_t)(fileOff + done));
        if (r <= 0)
            throw std::runtime_error("pread failed at byte " + std::to_string(fileOff + done));
        done += (NnSize)r;
    }
}

static void seqPreadAll(int fd, NnByte *dst, NnSize fileOff, NnSize nBytes) {
    if (nBytes >= (64u << 20)) {
        const NnUint nReaders = 4u;
        const NnSize align = (NnSize)1u << 20;
        std::atomic<bool> failed(false);
        std::vector<std::thread> ts;
        ts.reserve(nReaders);
        for (NnUint t = 0u; t < nReaders; t++) {
            const NnSize s0 = (t == 0u) ? 0u : (((nBytes * t / nReaders) + align - 1u) & ~(align - 1u));
            const NnSize s1 = (t + 1u == nReaders) ? nBytes : (((nBytes * (t + 1u) / nReaders) + align - 1u) & ~(align - 1u));
            if (s0 >= s1 || s0 >= nBytes) continue;
            const NnSize len = std::min(s1, nBytes) - s0;
            ts.emplace_back([&, s0, len]() {
                try {
                    seqPreadRange(fd, dst + s0, fileOff + s0, len);
                } catch (...) {
                    failed.store(true, std::memory_order_relaxed);
                }
            });
        }
        for (auto &th : ts) th.join();
        if (failed.load(std::memory_order_relaxed))
            throw std::runtime_error("parallel pread failed at byte " + std::to_string(fileOff));
    } else {
        seqPreadRange(fd, dst, fileOff, nBytes);
    }
    ::posix_fadvise(fd, (off_t)fileOff, (off_t)nBytes, POSIX_FADV_DONTNEED);
}
#endif

void Dsv41LlmModel::loadGraph(const char *path, LlmGraph *baseGraph, NnRootWeightLoader *loader) const {
    Dsv41LlmGraph *g = static_cast<Dsv41LlmGraph *>(baseGraph);
    const Dsv41LlmHeader *h = static_cast<const Dsv41LlmHeader *>(g->header);
    const NnUint nNodes = g->netConfig.nNodes;

    // Resolve external Engram table shard path + byte offset from <path>.json (or env override)
    std::string engramPath;
    std::uint64_t engramOffset = 0u;
    parseEngramFromManifest(path, engramPath, engramOffset);
    if (const char *envPath = std::getenv("DLLAMA_ENGRAM_FILE"))
        if (envPath[0] != 0) engramPath = envPath;
    if (const char *envOff = std::getenv("DLLAMA_ENGRAM_OFFSET"))
        if (envOff[0] != 0) engramOffset = std::strtoull(envOff, nullptr, 10);
    for (NnUint e = 0u; e < h->engramNLayers; e++) {
        if (g->engramOpConfigs[e] != nullptr) {
            g->engramOpConfigs[e]->tableFileOffset = engramOffset;
            std::strncpy(g->engramOpConfigs[e]->tableFilePath, engramPath.c_str(), NN_DSV4_ENGRAM_MAX_PATH - 1);
            g->engramOpConfigs[e]->tableFilePath[NN_DSV4_ENGRAM_MAX_PATH - 1] = 0;
        }
    }

    const NnSize woATotalBytes = (NnSize)h->oGroups * g->woAGroupBytes;
    const auto computeLayerBytes = [&](NnUint il) -> NnSize {
        NnSize b = 0u;
        if (findEngramIndex(h, il) >= 0) {
            b += g->engramKvSlice.size.nBytes;
            b += g->engramGateSize.nBytes;
        }
        b += g->hcMixesWeightSize.nBytes;
        b += g->rmsNormSize.nBytes + g->wqaSize.nBytes + g->qANormSize.nBytes + g->wqbSlice.size.nBytes;
        b += g->wkvSize.nBytes + g->kvNormSize.nBytes + g->sinksSlice.size.nBytes;
        b += woATotalBytes + g->wobSlice.size.nBytes;
        b += g->hcMixesWeightSize.nBytes;
        b += g->rmsNormSize.nBytes + g->moeGateSize.nBytes + g->moeBiasSize.nBytes;
        b += (NnSize)h->nExperts * g->moeW1Slice.size.nBytes;
        b += (NnSize)h->nExperts * g->moeW3Slice.size.nBytes;
        b += (NnSize)h->nExperts * g->moeW2Slice.size.nBytes;
        b += g->shW1Slice.size.nBytes + g->shW3Slice.size.nBytes + g->shW2Slice.size.nBytes;
        return b;
    };

    std::vector<NnByte> q4Tmp;
    const auto sendWoABytes = [&](const char *opName, NnUint layer, NnByte *woAData, NnSize groupBytes) {
        const NnSize nodeBytes = (NnSize)g->localGroups * groupBytes;
        if (nNodes > 1u && nodeBytes >= (512u << 10)) {
            std::vector<std::thread> ts;
            ts.reserve(nNodes);
            for (NnUint nodeIndex = 0u; nodeIndex < nNodes; nodeIndex++) {
                ts.emplace_back([&, nodeIndex]() {
                    NnByte *src = woAData + (NnSize)nodeIndex * nodeBytes;
                    if (nodeIndex == 0u)
                        loader->loadRoot(opName, layer, nodeBytes, src);
                    else
                        loader->writeWeight(nodeIndex, opName, layer, 0u, nodeBytes, src);
                });
            }
            for (auto &t : ts) t.join();
        } else {
            loader->loadRoot(opName, layer, nodeBytes, woAData);
            for (NnUint nodeIndex = 1u; nodeIndex < nNodes; nodeIndex++)
                loader->writeWeight(nodeIndex, opName, layer, 0u, nodeBytes, woAData + (NnSize)nodeIndex * nodeBytes);
        }
    };
    const auto sendWoA = [&](const char *opName, NnUint layer, NnByte *woAData) {
        sendWoABytes(opName, layer, woAData, g->woAGroupBytes);
    };
    const auto sendMainWoA = [&](const char *opName, NnUint layer, NnByte *woAData) {
        if (g->mainDenseWt != h->weightType) {
            convertQ80ToQ40(woAData, q4Tmp, woATotalBytes);
            sendWoABytes(opName, layer, q4Tmp.data(), g->mainWoAGroupBytes);
        } else {
            sendWoABytes(opName, layer, woAData, g->woAGroupBytes);
        }
    };

    Dsv4AbliterateEdit ablit;
    ablit.loadFromEnv(h->nLayers, h->dim);
    NnUint ablitApplied = 0u;
    double ablitSec = 0.0;

    printf("💿 Loading DeepSeek-V4.1 weights...\n");
    NnSize offset = h->headerSize;
    std::vector<NnByte> engramWeightBuf;

#ifndef _WIN32
    int fd = ::open(path, O_RDONLY);
    if (fd < 0)
        throw std::runtime_error(std::string("Cannot open DeepSeek-V4.1 weight file: ") + path);
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    struct FdGuard { int fd; ~FdGuard() { if (fd >= 0) ::close(fd); } } fdGuard{fd};

    // 1. Embedding + Engram metadata + compress_ratios (sequential pread)
    const NnSize headSectionBytes = g->tokenEmbeddingSize.nBytes
        + (NnSize)h->engramHashCount * sizeof(std::int64_t)
        + g->engramTokenMapSize.nBytes
        + (NnSize)h->nLayers * sizeof(std::int32_t);
    {
        if (offset > h->fileSize || headSectionBytes > h->fileSize - offset)
            throw std::runtime_error("Truncated DeepSeek-V4.1 weight file in header section");
        std::vector<NnByte> headBuf(headSectionBytes);
        seqPreadAll(fd, headBuf.data(), offset, headSectionBytes);
        NnSize ho = 0u;
        loader->loadRoot("embedding", 0u, g->tokenEmbeddingSize.nBytes, headBuf.data() + ho);
        ho += g->tokenEmbeddingSize.nBytes;
        ho += (NnSize)h->engramHashCount * sizeof(std::int64_t);
        NnByte *tokenMap = headBuf.data() + ho;
        ho += g->engramTokenMapSize.nBytes;
        if (g->engramRamNodes.empty()) {
            for (NnUint e = 0u; e < h->engramNLayers; e++)
                loader->loadRoot("engram_embed", e, g->engramTokenMapSize.nBytes, tokenMap);
        } else {
            engramWeightBuf.resize(g->engramTokenMapWeightSize.nBytes, 0u);
            std::memcpy(engramWeightBuf.data(), tokenMap, g->engramTokenMapSize.nBytes);
            NnByte *meta = engramWeightBuf.data() + g->engramTokenMapSize.nBytes;
            std::memcpy(meta, &engramOffset, sizeof(engramOffset));
            std::strncpy((char *)(meta + sizeof(engramOffset)), engramPath.c_str(), 503u);
        }
        ho += (NnSize)h->nLayers * sizeof(std::int32_t);
        assert(ho == headSectionBytes);
        offset += headSectionBytes;
    }

    // 2. Layers 0..nLayers-1: double-buffered sequential 16 MB pread overlapped with 8-thread slicing/streaming!
    std::vector<NnSize> layerOffsets(h->nLayers), layerSizes(h->nLayers);
    for (NnUint il = 0u; il < h->nLayers; il++) {
        layerOffsets[il] = offset;
        layerSizes[il] = computeLayerBytes(il);
        if (offset > h->fileSize || layerSizes[il] > h->fileSize - offset)
            throw std::runtime_error("Truncated DeepSeek-V4.1 weight file at layer " + std::to_string(il));
        offset += layerSizes[il];
    }
    std::vector<NnByte> layerBuf[2];
    if (h->nLayers > 0u) {
        layerBuf[0].resize(layerSizes[0]);
        seqPreadAll(fd, layerBuf[0].data(), layerOffsets[0], layerSizes[0]);
    }
    for (NnUint il = 0u; il < h->nLayers; il++) {
        std::thread prefetcher;
        if (il + 1u < h->nLayers) {
            const NnUint nextIl = il + 1u;
            const NnUint nextSlot = nextIl & 1u;
            prefetcher = std::thread([&, nextIl, nextSlot]() {
                layerBuf[nextSlot].resize(layerSizes[nextIl]);
                seqPreadAll(fd, layerBuf[nextSlot].data(), layerOffsets[nextIl], layerSizes[nextIl]);
            });
        }

        NnByte *base = layerBuf[il & 1u].data();
        NnSize lo = 0u;
        const auto take = [&](NnSize nBytes) -> NnByte * {
            NnByte *w = base + lo;
            lo += nBytes;
            return w;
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
        const auto rowConv = [&](const char *name, NnUint layer, NnRowMatmulSlice &fileSlice, NnRowMatmulSlice &dstSlice) {
            NnByte *raw = take(fileSlice.size.nBytes);
            if (dstSlice.size.floatType != h->weightType) {
                convertQ80ToQ40(raw, q4Tmp, fileSlice.size.nBytes);
                loader->loadRowMatmulSlices(name, layer, 0u, &dstSlice, q4Tmp.data());
            } else {
                loader->loadRowMatmulSlices(name, layer, 0u, &fileSlice, raw);
            }
        };
        const auto colConv = [&](const char *name, NnUint layer, NnColMatmulSlice &fileSlice, NnColMatmulSlice &dstSlice) {
            NnByte *raw = take(fileSlice.size.nBytes);
            float sEff = 0.0f;
            const float *basisPtr = nullptr;
            if (ablit.lookup(name, layer, sEff, basisPtr)) {
                if (h->weightType != F_Q80)
                    throw std::runtime_error("On-the-fly abliteration requires F_Q80 source weights");
                const bool logParity = (layer == 0u && std::strcmp(name, "block_wo_b") == 0)
                    || (layer == 10u && std::strcmp(name, "block_sh_w2") == 0);
                double projRatio = 0.0;
                const auto t0 = std::chrono::steady_clock::now();
                projectAndQuantizeColWeight(raw, q4Tmp, fileSlice.d, fileSlice.n, dstSlice.size.floatType,
                    basisPtr, ablit.rank, sEff, logParity ? &projRatio : nullptr);
                ablitSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                ablitApplied++;
                if (logParity) {
                    printf("🔓 Abliterate L%u %s (s=%.4f): proj_ratio=%.4f\n", layer, name, sEff, projRatio);
                    fflush(stdout);
                }
                loader->loadColMatmulSlices(name, layer, 0u, &dstSlice, q4Tmp.data());
            } else if (dstSlice.size.floatType != h->weightType) {
                convertQ80ToQ40(raw, q4Tmp, fileSlice.size.nBytes);
                loader->loadColMatmulSlices(name, layer, 0u, &dstSlice, q4Tmp.data());
            } else {
                loader->loadColMatmulSlices(name, layer, 0u, &fileSlice, raw);
            }
        };
        const auto allConv = [&](const char *name, NnUint layer, NnSize fileBytes, NnSize dstBytes, bool convQ40) {
            NnByte *raw = take(fileBytes);
            if (convQ40) {
                convertQ80ToQ40(raw, q4Tmp, fileBytes);
                loader->loadAll(name, layer, dstBytes, q4Tmp.data());
            } else {
                loader->loadAll(name, layer, fileBytes, raw);
            }
        };

        if (findEngramIndex(h, il) >= 0) {
            row("block_engram_kv", il, g->engramKvSlice);
            all("block_engram_gate", il, g->engramGateSize.nBytes);
        }
        all("block_hc_attn_mixes", il, g->hcMixesWeightSize.nBytes);
        all("block_attn_norm", il, g->rmsNormSize.nBytes);
        allConv("block_wq_a", il, g->wqaSize.nBytes, g->mainWqaSize.nBytes, g->mainWqaWt != h->weightType);
        all("block_attn_q_a_norm", il, g->qANormSize.nBytes);
        rowConv("block_wq_b", il, g->wqbSlice, g->mainWqbSlice);
        all("block_wkv", il, g->wkvSize.nBytes);
        all("block_attn_kv_norm", il, g->kvNormSize.nBytes);
        row("block_attn_sinks", il, g->sinksSlice);
        sendMainWoA("block_wo_a", il, take(woATotalBytes));
        colConv("block_wo_b", il, g->wobSlice, g->mainWobSlice);
        all("block_hc_ffn_mixes", il, g->hcMixesWeightSize.nBytes);
        all("block_ffn_norm", il, g->rmsNormSize.nBytes);
        all("block_moe_gate", il, g->moeGateSize.nBytes);
        all("block_moe_bias", il, g->moeBiasSize.nBytes);
        loader->loadRowMatmulExpertBatch("block_moe_w1", il, h->nExperts, &g->moeW1Slice, take((NnSize)h->nExperts * g->moeW1Slice.size.nBytes));
        loader->loadRowMatmulExpertBatch("block_moe_w3", il, h->nExperts, &g->moeW3Slice, take((NnSize)h->nExperts * g->moeW3Slice.size.nBytes));
        loader->loadColMatmulExpertBatch("block_moe_w2", il, h->nExperts, &g->moeW2Slice, take((NnSize)h->nExperts * g->moeW2Slice.size.nBytes));
        rowConv("block_sh_w1", il, g->shW1Slice, g->mainShW1Slice);
        rowConv("block_sh_w3", il, g->shW3Slice, g->mainShW3Slice);
        colConv("block_sh_w2", il, g->shW2Slice, g->mainShW2Slice);
        assert(lo == layerSizes[il]);

        if ((il + 1u) % 5u == 0u || il + 1u == h->nLayers) {
            printf("💿 Loaded DeepSeek-V4.1 layer %u/%u (%.1f GB)\n", il + 1u, h->nLayers, (double)(layerOffsets[il] + layerSizes[il]) / 1e9);
            fflush(stdout);
        }
        if (prefetcher.joinable()) prefetcher.join();
    }
    std::vector<NnByte>().swap(layerBuf[0]);
    std::vector<NnByte>().swap(layerBuf[1]);

    // 3. Final output
    const NnSize tailBytes = g->rmsNormSize.nBytes + g->wclsSlice.size.nBytes;
    {
        if (offset > h->fileSize || tailBytes > h->fileSize - offset)
            throw std::runtime_error("Truncated DeepSeek-V4.1 weight file at final output");
        std::vector<NnByte> tailBuf(tailBytes);
        seqPreadAll(fd, tailBuf.data(), offset, tailBytes);
        loader->loadAll("final_norm", 0u, g->rmsNormSize.nBytes, tailBuf.data());
        if (g->mainLogitsWt != h->weightType) {
            convertQ80ToQ40(tailBuf.data() + g->rmsNormSize.nBytes, q4Tmp, g->wclsSlice.size.nBytes);
            loader->loadRowMatmulSlices("final_logits", 0u, 0u, &g->mainWclsSlice, q4Tmp.data());
        } else {
            loader->loadRowMatmulSlices("final_logits", 0u, 0u, &g->wclsSlice, tailBuf.data() + g->rmsNormSize.nBytes);
            if (g->useDspark && g->dsparkLogitsWt != g->mainLogitsWt) {
                convertQ80ToQ40(tailBuf.data() + g->rmsNormSize.nBytes, q4Tmp, g->wclsSlice.size.nBytes);
                loader->loadRowMatmulSlices("dspark_final_logits", 0u, 0u, &g->dsparkWclsSlice, q4Tmp.data());
            }
        }
        offset += tailBytes;
    }
#else
    MmapFile file;
    openMmapFile(&file, path, h->fileSize);
    std::unique_ptr<MmapFile, void(*)(MmapFile *)> fdPtr(&file, closeMmapFile);
    const auto take = [&](NnSize nBytes) -> NnByte * {
        if (offset > h->fileSize || nBytes > h->fileSize - offset)
            throw std::runtime_error("Truncated DeepSeek-V4.1 weight file at byte " + std::to_string(offset));
        NnByte *w = static_cast<NnByte *>(file.data) + offset;
        offset += nBytes;
        return w;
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
    loader->loadRoot("embedding", 0u, g->tokenEmbeddingSize.nBytes, take(g->tokenEmbeddingSize.nBytes));
    take((NnSize)h->engramHashCount * sizeof(std::int64_t));
    NnByte *tokenMap = take(g->engramTokenMapSize.nBytes);
    if (g->engramRamNodes.empty()) {
        for (NnUint e = 0u; e < h->engramNLayers; e++)
            loader->loadRoot("engram_embed", e, g->engramTokenMapSize.nBytes, tokenMap);
    } else {
        engramWeightBuf.resize(g->engramTokenMapWeightSize.nBytes, 0u);
        std::memcpy(engramWeightBuf.data(), tokenMap, g->engramTokenMapSize.nBytes);
        NnByte *meta = engramWeightBuf.data() + g->engramTokenMapSize.nBytes;
        std::memcpy(meta, &engramOffset, sizeof(engramOffset));
        std::strncpy((char *)(meta + sizeof(engramOffset)), engramPath.c_str(), 503u);
    }
    take((NnSize)h->nLayers * sizeof(std::int32_t));
    const auto rowConvM = [&](const char *name, NnUint layer, NnRowMatmulSlice &fileSlice, NnRowMatmulSlice &dstSlice) {
        NnByte *raw = take(fileSlice.size.nBytes);
        if (dstSlice.size.floatType != h->weightType) {
            convertQ80ToQ40(raw, q4Tmp, fileSlice.size.nBytes);
            loader->loadRowMatmulSlices(name, layer, 0u, &dstSlice, q4Tmp.data());
        } else {
            loader->loadRowMatmulSlices(name, layer, 0u, &fileSlice, raw);
        }
    };
    const auto colConvM = [&](const char *name, NnUint layer, NnColMatmulSlice &fileSlice, NnColMatmulSlice &dstSlice) {
        NnByte *raw = take(fileSlice.size.nBytes);
        float sEff = 0.0f;
        const float *basisPtr = nullptr;
        if (ablit.lookup(name, layer, sEff, basisPtr)) {
            if (h->weightType != F_Q80)
                throw std::runtime_error("On-the-fly abliteration requires F_Q80 source weights");
            const bool logParity = (layer == 0u && std::strcmp(name, "block_wo_b") == 0)
                || (layer == 10u && std::strcmp(name, "block_sh_w2") == 0);
            double projRatio = 0.0;
            const auto t0 = std::chrono::steady_clock::now();
            projectAndQuantizeColWeight(raw, q4Tmp, fileSlice.d, fileSlice.n, dstSlice.size.floatType,
                basisPtr, ablit.rank, sEff, logParity ? &projRatio : nullptr);
            ablitSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ablitApplied++;
            if (logParity) {
                printf("🔓 Abliterate L%u %s (s=%.4f): proj_ratio=%.4f\n", layer, name, sEff, projRatio);
                fflush(stdout);
            }
            loader->loadColMatmulSlices(name, layer, 0u, &dstSlice, q4Tmp.data());
        } else if (dstSlice.size.floatType != h->weightType) {
            convertQ80ToQ40(raw, q4Tmp, fileSlice.size.nBytes);
            loader->loadColMatmulSlices(name, layer, 0u, &dstSlice, q4Tmp.data());
        } else {
            loader->loadColMatmulSlices(name, layer, 0u, &fileSlice, raw);
        }
    };
    const auto allConvM = [&](const char *name, NnUint layer, NnSize fileBytes, NnSize dstBytes, bool convQ40) {
        NnByte *raw = take(fileBytes);
        if (convQ40) {
            convertQ80ToQ40(raw, q4Tmp, fileBytes);
            loader->loadAll(name, layer, dstBytes, q4Tmp.data());
        } else {
            loader->loadAll(name, layer, fileBytes, raw);
        }
    };
    for (NnUint il = 0u; il < h->nLayers; il++) {
        if (findEngramIndex(h, il) >= 0) {
            row("block_engram_kv", il, g->engramKvSlice);
            all("block_engram_gate", il, g->engramGateSize.nBytes);
        }
        all("block_hc_attn_mixes", il, g->hcMixesWeightSize.nBytes);
        all("block_attn_norm", il, g->rmsNormSize.nBytes);
        allConvM("block_wq_a", il, g->wqaSize.nBytes, g->mainWqaSize.nBytes, g->mainWqaWt != h->weightType);
        all("block_attn_q_a_norm", il, g->qANormSize.nBytes);
        rowConvM("block_wq_b", il, g->wqbSlice, g->mainWqbSlice);
        all("block_wkv", il, g->wkvSize.nBytes);
        all("block_attn_kv_norm", il, g->kvNormSize.nBytes);
        row("block_attn_sinks", il, g->sinksSlice);
        sendMainWoA("block_wo_a", il, take(woATotalBytes));
        colConvM("block_wo_b", il, g->wobSlice, g->mainWobSlice);
        all("block_hc_ffn_mixes", il, g->hcMixesWeightSize.nBytes);
        all("block_ffn_norm", il, g->rmsNormSize.nBytes);
        all("block_moe_gate", il, g->moeGateSize.nBytes);
        all("block_moe_bias", il, g->moeBiasSize.nBytes);
        loader->loadRowMatmulExpertBatch("block_moe_w1", il, h->nExperts, &g->moeW1Slice, take((NnSize)h->nExperts * g->moeW1Slice.size.nBytes));
        loader->loadRowMatmulExpertBatch("block_moe_w3", il, h->nExperts, &g->moeW3Slice, take((NnSize)h->nExperts * g->moeW3Slice.size.nBytes));
        loader->loadColMatmulExpertBatch("block_moe_w2", il, h->nExperts, &g->moeW2Slice, take((NnSize)h->nExperts * g->moeW2Slice.size.nBytes));
        rowConvM("block_sh_w1", il, g->shW1Slice, g->mainShW1Slice);
        rowConvM("block_sh_w3", il, g->shW3Slice, g->mainShW3Slice);
        colConvM("block_sh_w2", il, g->shW2Slice, g->mainShW2Slice);
    }
    all("final_norm", 0u, g->rmsNormSize.nBytes);
    {
        NnByte *rawCls = take(g->wclsSlice.size.nBytes);
        if (g->mainWclsSlice.size.floatType != g->wclsSlice.size.floatType) {
            convertQ80ToQ40(rawCls, q4TmpM, g->wclsSlice.size.nBytes);
            loader->loadRowMatmulSlices("final_logits", 0u, 0u, &g->mainWclsSlice, q4TmpM.data());
        } else {
            loader->loadRowMatmulSlices("final_logits", 0u, 0u, &g->wclsSlice, rawCls);
            if (g->useDspark && g->dsparkLogitsWt != g->mainLogitsWt) {
                convertQ80ToQ40(rawCls, q4TmpM, g->wclsSlice.size.nBytes);
                loader->loadRowMatmulSlices("dspark_final_logits", 0u, 0u, &g->dsparkWclsSlice, q4TmpM.data());
            }
        }
    }
#endif

    printf("💿 DeepSeek-V4.1 weights loaded (%zu of %zu bytes used)\n", (size_t)offset, (size_t)h->fileSize);
    if (!g->engramRamNodes.empty()) {
        printf("🧠 Preloading split Engram RAM shards across %zu sockets in parallel...\n", g->engramRamNodes.size());
        fflush(stdout);
        std::map<NnUint, std::vector<NnUint>> byNode;
        for (NnUint idx = 0u; idx < (NnUint)g->engramRamNodes.size(); idx++)
            byNode[g->engramRamNodes[idx]].push_back(idx);
        // Send tiny 517 KB trigger weights to remote owner nodes first so they start preloading immediately,
        // while root loads its own RAM shard(s) concurrently!
        std::vector<std::thread> threads;
        for (const auto &kv : byNode) {
            const NnUint owner = kv.first;
            const std::vector<NnUint> opIdxs = kv.second;
            threads.emplace_back([&, owner, opIdxs]() {
                for (NnUint opIdx : opIdxs) {
                    if (owner == 0u)
                        loader->loadRoot("engram_embed", opIdx, engramWeightBuf.size(), engramWeightBuf.data());
                    else
                        loader->writeWeight(owner, "engram_embed", opIdx, 0u, engramWeightBuf.size(), engramWeightBuf.data());
                }
            });
        }
        for (auto &t : threads) t.join();
    }
    if (g->useDsa) {
        printf("💿 Loading DSA Compressed KV + Indexer sideband (%s, %.2f MB)...\n",
            h->dsaPath.c_str(), (double)h->dsaFileSize / 1e6);
        fflush(stdout);
        MmapFile afile;
        openMmapFile(&afile, h->dsaPath.c_str(), h->dsaFileSize);
        std::unique_ptr<MmapFile, void(*)(MmapFile *)> afdPtr(&afile, closeMmapFile);
        NnSize aoff = h->dsaHeaderSize;
        const auto atake = [&](NnSize nBytes) -> NnByte * {
            if (aoff > h->dsaFileSize || nBytes > h->dsaFileSize - aoff)
                throw std::runtime_error("Truncated DSA sideband file at byte " + std::to_string(aoff));
            NnByte *w = static_cast<NnByte *>(afile.data) + aoff;
            aoff += nBytes;
            return w;
        };
        const auto aall = [&](const char *name, NnUint layer, NnSize nBytes) {
            loader->loadAll(name, layer, nBytes, atake(nBytes));
        };
        for (NnUint il = 0u; il < h->nLayers; il++) {
            if (findDsaKvSource(h, il) >= 0) {
                aall("dsa_comp_kv", il, g->dsaCompKvSize.nBytes);
                if (h->compressRatios[il] > 1)
                    aall("dsa_comp_gate", il, g->dsaCompGateSize.nBytes);
                aall("dsa_comp_norm", il, g->dsaCompNormSize.nBytes);
                aall("dsa_idx_k", il, g->dsaIdxKSize.nBytes);
                aall("dsa_idx_k_norm", il, g->dsaIdxKNormSize.nBytes);
            }
            if (isDsaIdxSource(h, il)) {
                aall("dsa_idx_qb", il, g->dsaIdxQbSize.nBytes);
                aall("dsa_idx_proj", il, g->dsaIdxProjSize.nBytes);
            }
        }
        printf("💿 DSA sideband loaded (%zu of %zu bytes used)\n", (size_t)aoff, (size_t)h->dsaFileSize);
        fflush(stdout);
    }
    if (g->useDspark) {
        printf("💿 Loading DSpark 3-layer draft model (%s, %.2f GB)...\n",
            h->dsparkPath.c_str(), (double)h->dsparkFileSize / 1e9);
        fflush(stdout);
#ifndef _WIN32
        const NnSize dPayloadBytes = h->dsparkFileSize - h->dsparkHeaderSize;
        std::vector<NnByte> dBuf(dPayloadBytes);
        {
            int dfd = ::open(h->dsparkPath.c_str(), O_RDONLY);
            if (dfd < 0)
                throw std::runtime_error(std::string("Cannot open DSpark weight file: ") + h->dsparkPath);
            ::posix_fadvise(dfd, 0, 0, POSIX_FADV_SEQUENTIAL);
            seqPreadAll(dfd, dBuf.data(), h->dsparkHeaderSize, dPayloadBytes);
            ::close(dfd);
        }
        NnSize doff = h->dsparkHeaderSize;
        const auto dtake = [&](NnSize nBytes) -> NnByte * {
            if (doff > h->dsparkFileSize || nBytes > h->dsparkFileSize - doff)
                throw std::runtime_error("Truncated DSpark weight file at byte " + std::to_string(doff));
            NnByte *w = dBuf.data() + (doff - h->dsparkHeaderSize);
            doff += nBytes;
            return w;
        };
#else
        MmapFile dfile;
        openMmapFile(&dfile, h->dsparkPath.c_str(), h->dsparkFileSize);
        std::unique_ptr<MmapFile, void(*)(MmapFile *)> dfdPtr(&dfile, closeMmapFile);
        NnSize doff = h->dsparkHeaderSize;
        const auto dtake = [&](NnSize nBytes) -> NnByte * {
            if (doff > h->dsparkFileSize || nBytes > h->dsparkFileSize - doff)
                throw std::runtime_error("Truncated DSpark weight file at byte " + std::to_string(doff));
            NnByte *w = static_cast<NnByte *>(dfile.data) + doff;
            doff += nBytes;
            return w;
        };
#endif
        std::vector<NnByte> dq4Tmp;
        const bool dConv = (g->dsparkDenseWt != h->dsparkWeightType);
        const auto drow = [&](const char *name, NnUint layer, NnRowMatmulSlice &slice) {
            loader->loadRowMatmulSlices(name, layer, 0u, &slice, dtake(slice.size.nBytes));
        };
        const auto drowConv = [&](const char *name, NnUint layer, NnRowMatmulSlice &fSlice, NnRowMatmulSlice &tSlice) {
            NnByte *raw = dtake(fSlice.size.nBytes);
            if (dConv && tSlice.size.floatType != fSlice.size.floatType) {
                convertQ80ToQ40(raw, dq4Tmp, fSlice.size.nBytes);
                loader->loadRowMatmulSlices(name, layer, 0u, &tSlice, dq4Tmp.data());
            } else {
                loader->loadRowMatmulSlices(name, layer, 0u, &fSlice, raw);
            }
        };
        const auto dcolConv = [&](const char *name, NnUint layer, NnColMatmulSlice &fSlice, NnColMatmulSlice &tSlice) {
            NnByte *raw = dtake(fSlice.size.nBytes);
            if (dConv && tSlice.size.floatType != fSlice.size.floatType) {
                convertQ80ToQ40(raw, dq4Tmp, fSlice.size.nBytes);
                loader->loadColMatmulSlices(name, layer, 0u, &tSlice, dq4Tmp.data());
            } else {
                loader->loadColMatmulSlices(name, layer, 0u, &fSlice, raw);
            }
        };
        const auto dall = [&](const char *name, NnUint layer, NnSize nBytes) {
            loader->loadAll(name, layer, nBytes, dtake(nBytes));
        };
        const auto dallConv = [&](const char *name, NnUint layer, NnSize fBytes, NnSize tBytes) {
            NnByte *raw = dtake(fBytes);
            if (dConv && tBytes != fBytes) {
                convertQ80ToQ40(raw, dq4Tmp, fBytes);
                loader->loadAll(name, layer, tBytes, dq4Tmp.data());
            } else {
                loader->loadAll(name, layer, fBytes, raw);
            }
        };
        const auto sendDsparkWoA = [&](const char *name, NnUint layer, NnByte *raw) {
            if (dConv && g->dsparkWoAGroupBytes != g->woAGroupBytes) {
                convertQ80ToQ40(raw, dq4Tmp, woATotalBytes);
                sendWoABytes(name, layer, dq4Tmp.data(), g->dsparkWoAGroupBytes);
            } else {
                sendWoA(name, layer, raw);
            }
        };
        drowConv("dspark_fc", 0u, g->dsparkFcSlice, g->dsparkFcQSlice);
        dall("dspark_enc_norm", 0u, g->rmsNormSize.nBytes);
        for (NnUint dl = 0u; dl < h->dsparkNLayers; dl++) {
            dall("dspark_hc_attn_mixes", dl, g->hcMixesWeightSize.nBytes);
            dall("dspark_attn_norm", dl, g->rmsNormSize.nBytes);
            dallConv("dspark_wq_a", dl, g->wqaSize.nBytes, g->dsparkWqaSize.nBytes);
            dall("dspark_attn_q_a_norm", dl, g->qANormSize.nBytes);
            drowConv("dspark_wq_b", dl, g->wqbSlice, g->dsparkWqbSlice);
            dall("dspark_wkv", dl, g->wkvSize.nBytes);
            dall("dspark_attn_kv_norm", dl, g->kvNormSize.nBytes);
            drow("dspark_attn_sinks", dl, g->sinksSlice);
            sendDsparkWoA("dspark_wo_a", dl, dtake(woATotalBytes));
            dcolConv("dspark_wo_b", dl, g->wobSlice, g->dsparkWobSlice);
            dall("dspark_hc_ffn_mixes", dl, g->hcMixesWeightSize.nBytes);
            dall("dspark_ffn_norm", dl, g->rmsNormSize.nBytes);
            dall("dspark_moe_gate", dl, g->dsparkMoeGateSize.nBytes);
            dall("dspark_moe_bias", dl, g->dsparkMoeBiasSize.nBytes);
            loader->loadRowMatmulExpertBatch("dspark_moe_w1", dl, h->dsparkNExperts, &g->dsparkMoeW1Slice,
                dtake((NnSize)h->dsparkNExperts * g->dsparkMoeW1Slice.size.nBytes));
            loader->loadRowMatmulExpertBatch("dspark_moe_w3", dl, h->dsparkNExperts, &g->dsparkMoeW3Slice,
                dtake((NnSize)h->dsparkNExperts * g->dsparkMoeW3Slice.size.nBytes));
            loader->loadColMatmulExpertBatch("dspark_moe_w2", dl, h->dsparkNExperts, &g->dsparkMoeW2Slice,
                dtake((NnSize)h->dsparkNExperts * g->dsparkMoeW2Slice.size.nBytes));
            drowConv("dspark_sh_w1", dl, g->dsparkShW1Slice, g->dsparkShW1QSlice);
            drowConv("dspark_sh_w3", dl, g->dsparkShW3Slice, g->dsparkShW3QSlice);
            dcolConv("dspark_sh_w2", dl, g->dsparkShW2Slice, g->dsparkShW2QSlice);
        }
        dall("dspark_output_norm", 0u, g->rmsNormSize.nBytes);
        dall("dspark_markov_w1", 0u, g->dsparkMarkovW1Size.nBytes);
        drowConv("dspark_markov_w2", 0u, g->dsparkMarkovW2Slice, g->dsparkMarkovW2QSlice);
        dall("dspark_conf_proj", 0u, g->dsparkConfProjSize.nBytes);
        printf("💿 DSpark weights loaded (%zu of %zu bytes used)\n", (size_t)doff, (size_t)h->dsparkFileSize);
        fflush(stdout);
    }
    if (ablit.active) {
        printf("🔓 Applied on-the-fly abliteration to %u tensors in %.2fs\n", ablitApplied, ablitSec);
        fflush(stdout);
    }
    loader->finish();
}

static const LlmModel &getDsv41LlmModel() {
    static Dsv41LlmModel model;
    return model;
}
static LlmModelRegistrar sDsv41ModelRegistrar(&getDsv41LlmModel());
