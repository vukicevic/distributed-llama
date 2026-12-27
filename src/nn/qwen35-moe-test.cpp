#include "../models/qwen35/qwen35-graph.hpp"
#include "../graphs/graph.hpp"
#include "nn-cpu.hpp"
#include "nn-executor.hpp"
#include "nn-quants.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

static void fillDet(std::vector<float> &v, unsigned int seed, float scale) {
    unsigned int x = seed * 1664525u + 1013904223u;
    for (size_t i = 0; i < v.size(); i++) {
        x = x * 1664525u + 1013904223u;
        float u = ((float)(x >> 8) / (float)(1u << 24)) * 2.0f - 1.0f;
        v[i] = u * scale;
    }
}

static void writeQ80Mat(FILE *f, NnUint rows, NnUint cols, unsigned int seed, float scale) {
    assert(cols % Q80_BLOCK_SIZE == 0u);
    std::vector<float> tmp((size_t)rows * cols);
    fillDet(tmp, seed, scale);
    std::vector<NnBlockQ80> q((size_t)rows * (cols / Q80_BLOCK_SIZE));
    quantizeF32toQ80(tmp.data(), q.data(), (NnUint)tmp.size(), 1u, 0u);
    assert(fwrite(q.data(), sizeof(NnBlockQ80), q.size(), f) == q.size());
}

static void writeQ40Mat(FILE *f, NnUint rows, NnUint cols, unsigned int seed, float scale) {
    assert(cols % Q40_BLOCK_SIZE == 0u);
    std::vector<float> tmp((size_t)rows * cols);
    fillDet(tmp, seed, scale);
    std::vector<NnBlockQ40> q((size_t)rows * (cols / Q40_BLOCK_SIZE));
    quantizeF32toQ40(tmp.data(), q.data(), (NnUint)tmp.size(), 1u, 0u);
    assert(fwrite(q.data(), sizeof(NnBlockQ40), q.size(), f) == q.size());
}

static void writeF32Vec(FILE *f, const std::vector<float> &v) {
    assert(fwrite(v.data(), sizeof(float), v.size(), f) == v.size());
}

static void writeSyntheticQwen35Moe(const char *path) {
    const NnUint dim = 128u;
    const NnUint nLayers = 4u; // 3 linear GDN + 1 full attention
    const NnUint nHeads = 8u;
    const NnUint nKvHeads = 2u;
    const NnUint headDim = 32u;
    const NnUint rotaryDim = 8u;
    const NnUint vocabSize = 64u;
    const NnUint seqLen = 32u;
    const NnUint interval = 4u;
    const NnUint convK = 4u;
    const NnUint kDim = 32u;
    const NnUint vDim = 32u;
    const NnUint nKeyHeads = 8u;
    const NnUint nValHeads = 16u;
    const NnUint nExperts = 16u;
    const NnUint nActive = 4u;
    const NnUint moeHidden = 64u;
    const NnUint shHidden = 64u;

    const int kvPairs[] = {
        QWEN35_VERSION, 0,
        QWEN35_ARCH_TYPE, (int)QWEN35_MOE,
        QWEN35_DIM, (int)dim,
        QWEN35_HIDDEN_DIM, 0,
        QWEN35_N_LAYERS, (int)nLayers,
        QWEN35_N_HEADS, (int)nHeads,
        QWEN35_N_KV_HEADS, (int)nKvHeads,
        QWEN35_VOCAB_SIZE, (int)vocabSize,
        QWEN35_SEQ_LEN, (int)seqLen,
        QWEN35_ROPE_THETA, 10000000,
        QWEN35_WEIGHT_FLOAT_TYPE, (int)F_Q80,
        QWEN35_HEAD_DIM, (int)headDim,
        QWEN35_ROTARY_DIM, (int)rotaryDim,
        QWEN35_NORM_EPSILON, 6,
        QWEN35_FULL_ATTENTION_INTERVAL, (int)interval,
        QWEN35_LINEAR_CONV_KERNEL_DIM, (int)convK,
        QWEN35_LINEAR_KEY_HEAD_DIM, (int)kDim,
        QWEN35_LINEAR_VALUE_HEAD_DIM, (int)vDim,
        QWEN35_LINEAR_N_KEY_HEADS, (int)nKeyHeads,
        QWEN35_LINEAR_N_VALUE_HEADS, (int)nValHeads,
        QWEN35_EXPERT_FLOAT_TYPE, (int)F_Q40,
        QWEN35_N_EXPERTS, (int)nExperts,
        QWEN35_N_ACTIVE_EXPERTS, (int)nActive,
        QWEN35_MOE_HIDDEN_DIM, (int)moeHidden,
        QWEN35_SHARED_HIDDEN_DIM, (int)shHidden,
    };
    const int nInts = (int)(sizeof(kvPairs) / sizeof(kvPairs[0]));
    const int headerSize = (2 + nInts) * (int)sizeof(int);
    const int magic = LLM_MAGIC_QWEN35;

    FILE *f = fopen(path, "wb");
    assert(f != nullptr);
    assert(fwrite(&magic, sizeof(int), 1, f) == 1);
    assert(fwrite(&headerSize, sizeof(int), 1, f) == 1);
    assert(fwrite(kvPairs, sizeof(int), (size_t)nInts, f) == (size_t)nInts);

    unsigned int seed = 100u;
    const NnUint qDim = nHeads * headDim;
    const NnUint kvDim = nKvHeads * headDim;
    const NnUint linKey = nKeyHeads * kDim;
    const NnUint linVal = nValHeads * vDim;

    writeQ80Mat(f, vocabSize, dim, seed++, 0.1f); // embedding
    for (NnUint il = 0u; il < nLayers; il++) {
        if ((il + 1u) % interval == 0u) {
            writeQ80Mat(f, qDim, dim, seed++, 0.05f);
            writeQ80Mat(f, qDim, dim, seed++, 0.05f);
            writeQ80Mat(f, kvDim, dim, seed++, 0.05f);
            writeQ80Mat(f, kvDim, dim, seed++, 0.05f);
            writeQ80Mat(f, dim, qDim, seed++, 0.05f);
            std::vector<float> qn(headDim, 1.0f), kn(headDim, 1.0f);
            writeF32Vec(f, qn);
            writeF32Vec(f, kn);
        } else {
            writeQ80Mat(f, linKey, dim, seed++, 0.05f);
            writeQ80Mat(f, linKey, dim, seed++, 0.05f);
            writeQ80Mat(f, linVal, dim, seed++, 0.05f);
            writeQ80Mat(f, linVal, dim, seed++, 0.05f);
            writeQ80Mat(f, nValHeads, dim, seed++, 0.05f);
            writeQ80Mat(f, nValHeads, dim, seed++, 0.05f);
            std::vector<float> cq(linKey * convK), ck(linKey * convK), cv(linVal * convK);
            fillDet(cq, seed++, 0.1f); fillDet(ck, seed++, 0.1f); fillDet(cv, seed++, 0.1f);
            writeF32Vec(f, cq); writeF32Vec(f, ck); writeF32Vec(f, cv);
            std::vector<float> delta(2u * nValHeads);
            for (NnUint i = 0u; i < nValHeads; i++) { delta[i] = -1.5f; delta[nValHeads + i] = -2.0f; }
            writeF32Vec(f, delta);
            std::vector<float> ln(vDim, 0.85f);
            writeF32Vec(f, ln);
            writeQ80Mat(f, dim, linVal, seed++, 0.05f);
        }
        std::vector<float> mg(nExperts * dim);
        fillDet(mg, seed++, 0.1f);
        writeF32Vec(f, mg);
        for (NnUint e = 0u; e < nExperts; e++) writeQ40Mat(f, moeHidden, dim, seed++, 0.05f);
        for (NnUint e = 0u; e < nExperts; e++) writeQ40Mat(f, moeHidden, dim, seed++, 0.05f);
        for (NnUint e = 0u; e < nExperts; e++) writeQ40Mat(f, dim, moeHidden, seed++, 0.05f);
        writeQ80Mat(f, shHidden, dim, seed++, 0.05f);
        writeQ80Mat(f, shHidden, dim, seed++, 0.05f);
        writeQ80Mat(f, dim, shHidden, seed++, 0.05f);
        std::vector<float> sg(dim);
        fillDet(sg, seed++, 0.1f);
        writeF32Vec(f, sg);
        std::vector<float> n0(dim, 1.0f), n1(dim, 1.0f);
        writeF32Vec(f, n0);
        writeF32Vec(f, n1);
    }
    std::vector<float> fn(dim, 1.0f);
    writeF32Vec(f, fn);
    writeQ80Mat(f, vocabSize, dim, seed++, 0.05f);
    fclose(f);
}

int main() {
    initQuants();
    const char *path = "/tmp/test_qwen35_moe.m";
    writeSyntheticQwen35Moe(path);

    int magic = loadLlmMagic(path);
    assert(magic == LLM_MAGIC_QWEN35);
    const LlmModel &model = resolveLlmModel(magic);

    // 1. Verify 8-node graph build with nKvHeads=2 < nNodes=8
    {
        std::unique_ptr<LlmHeader> hdr8 = loadLlmHeader(model, magic, path, 32u, F_Q80);
        model.printHeader(hdr8.get());
        std::unique_ptr<LlmGraph> g8 = model.buildGraph(hdr8.get(), 8u, 4u);
        assert(g8->netConfig.nNodes == 8u);
        printf("[PASS] 8-node Qwen3.5-MoE graph build succeeded (nKvHeads=2 replicated across 8 nodes, %u segments/node)\n",
            g8->nodeConfigs[0].nSegments);
    }

    // 2. End-to-end 1-node token-by-token vs batch=4 prefill parity
    const int toks[8] = {3, 17, 5, 42, 9, 61, 12, 28};
    std::vector<float> refLogits(64u), batchLogits(64u);

    auto runSeq = [&](bool useBatch4, std::vector<float> &lastOut) {
        std::unique_ptr<LlmHeader> hdr1 = loadLlmHeader(model, magic, path, 32u, F_Q80);
        std::unique_ptr<LlmGraph> g = model.buildGraph(hdr1.get(), 1u, 4u);
        NnNetExecution exec(4u, &g->netConfig);
        std::vector<NnExecutorDevice> devs;
        devs.push_back(NnExecutorDevice(new NnCpuDevice(&g->netConfig, &g->nodeConfigs[0], &exec), -1, -1));
        NnFakeNodeSynchronizer fakeSync;
        NnExecutor executor(&g->netConfig, &g->nodeConfigs[0], &devs, &exec, &fakeSync, false);
        NnRootWeightLoader loader(&executor, nullptr, 1u);
        model.loadGraph(path, g.get(), &loader);

        float *posPipe = (float *)exec.pipes[g->positionPipeIndex];
        float *tokPipe = (float *)exec.pipes[g->tokenPipeIndex];
        float *outPipe = (float *)exec.pipes[g->outputPipeIndex];

        if (!useBatch4) {
            exec.setBatchSize(1u);
            for (int p = 0; p < 8; p++) {
                posPipe[0] = (float)p;
                tokPipe[0] = (float)toks[p];
                executor.forward();
            }
            std::memcpy(lastOut.data(), outPipe, 64u * sizeof(float));
        } else {
            exec.setBatchSize(4u);
            for (int b = 0; b < 4; b++) { posPipe[b] = (float)b; tokPipe[b] = (float)toks[b]; }
            executor.forward();
            for (int b = 0; b < 4; b++) { posPipe[b] = (float)(4 + b); tokPipe[b] = (float)toks[4 + b]; }
            executor.forward();
            std::memcpy(lastOut.data(), outPipe + 3u * 64u, 64u * sizeof(float));
        }
    };

    runSeq(false, refLogits);
    runSeq(true, batchLogits);

    float maxDiff = 0.0f;
    float maxAbs = 0.0f;
    for (size_t i = 0; i < 64u; i++) {
        assert(std::isfinite(refLogits[i]) && std::isfinite(batchLogits[i]));
        float d = std::fabs(refLogits[i] - batchLogits[i]);
        if (d > maxDiff) maxDiff = d;
        if (std::fabs(refLogits[i]) > maxAbs) maxAbs = std::fabs(refLogits[i]);
    }
    assert(maxAbs > 1e-4f);
    assert(maxDiff < 1e-4f);
    printf("[PASS] End-to-end Qwen3.5-MoE (3 GDN + 1 FullAttn + 16-expert Q4_0 MoE + Q8_0 dense/embed): maxAbs=%.4f, batch4 maxDiff=%.2e\n",
        maxAbs, maxDiff);
    printf("ALL QWEN3.5-MOE TESTS PASSED!\n");
    return 0;
}
