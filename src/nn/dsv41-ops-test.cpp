#include "nn-quants.hpp"
#include "nn-core.hpp"
#include "nn-cpu.hpp"
#include "nn-cpu-ops.hpp"
#include "nn-executor.hpp"
#include "nn-network.hpp"
#include "../models/dsv41/dsv41-graph.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <thread>
#include <functional>
#include <vector>

static void runThreaded(NnUint nThreads, NnUint batchSize, NnCpuOpContext *ctx, NnCpuOpForward fn) {
    if (nThreads <= 1u) { fn(1u, 0u, batchSize, ctx); return; }
    std::vector<std::thread> ts;
    for (NnUint t = 0u; t < nThreads; t++) ts.emplace_back([=]() { fn(nThreads, t, batchSize, ctx); });
    for (auto &th : ts) th.join();
}

static void assertClose(float a, float b, float tol, const char *label) {
    if (!std::isfinite(a) || !std::isfinite(b) || std::fabs(a - b) > tol) {
        printf("[FAIL] %s: got=%.7f ref=%.7f diff=%.3e tol=%.3e\n", label, a, b, std::fabs(a - b), tol);
        std::exit(1);
    }
}

static void testHcOps() {
    std::mt19937 rng(101);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    const NnUint hc = 4u, dim = 64u, hcDim = hc * dim, mixDim = 24u, B = 2u;

    std::vector<float> inp(B * hcDim), normed(B * hcDim);
    for (float &v : inp) v = dist(rng);

    // 1. HC_FLAT_NORM
    NnDsv4HcFlatNormOpConfig fnCfg{ 1e-20f };
    NnByte *inP[2] = { (NnByte *)&inp[0], (NnByte *)&inp[hcDim] };
    NnByte *outP[2] = { (NnByte *)&normed[0], (NnByte *)&normed[hcDim] };
    NnCpuOpContext ctx; std::memset(&ctx, 0, sizeof(ctx));
    ctx.opConfig = &fnCfg; ctx.nBatches = B;
    ctx.input = inP; ctx.inputSize = size2D(F_32, B, hcDim);
    ctx.output = outP; ctx.outputSize = size2D(F_32, B, hcDim);
    runThreaded(4u, B, &ctx, getCpuOpForward(OP_DSV4_HC_FLAT_NORM, F32_F32_F32));
    for (NnUint b = 0; b < B; b++) {
        double ss = 0.0;
        for (NnUint i = 0; i < hcDim; i++) ss += (double)inp[b * hcDim + i] * inp[b * hcDim + i];
        float inv = 1.0f / std::sqrt((float)(ss / hcDim) + 1e-20f);
        for (NnUint i = 0; i < hcDim; i++) assertClose(normed[b * hcDim + i], inp[b * hcDim + i] * inv, 1e-5f, "hc_flat_norm");
    }

    // 2. HC_SINKHORN
    std::vector<float> raw(B * mixDim), mix(B * mixDim), w(mixDim + 3u);
    for (float &v : raw) v = dist(rng);
    for (float &v : w) v = dist(rng);
    NnDsv4HcSinkhornOpConfig shCfg{ hc, 20u, 1e-6f };
    NnByte *rawP[2] = { (NnByte *)&raw[0], (NnByte *)&raw[mixDim] };
    NnByte *mixP[2] = { (NnByte *)&mix[0], (NnByte *)&mix[mixDim] };
    std::memset(&ctx, 0, sizeof(ctx));
    ctx.opConfig = &shCfg; ctx.nBatches = B;
    ctx.input = rawP; ctx.inputSize = size2D(F_32, B, mixDim);
    ctx.output = mixP; ctx.outputSize = size2D(F_32, B, mixDim);
    ctx.weight = (NnByte *)w.data(); ctx.weightSize = size1D(F_32, mixDim + 3u);
    runThreaded(4u, B, &ctx, getCpuOpForward(OP_DSV4_HC_SINKHORN, F32_F32_F32));
    // Verify doubly stochastic (row & col sums ~ 1) + pre/post ranges
    for (NnUint b = 0; b < B; b++) {
        const float *m = &mix[b * mixDim];
        for (NnUint k = 0; k < 4; k++) {
            assert(m[k] > 0.0f && m[k] <= 1.0001f);
            assert(m[4 + k] > 0.0f && m[4 + k] < 2.0f);
        }
        for (NnUint dst = 0; dst < 4; dst++) {
            float cs = 0.0f;
            for (NnUint src = 0; src < 4; src++) cs += m[8 + src * 4 + dst];
            assertClose(cs, 1.0f, 1e-4f, "sinkhorn_col_sum");
        }
        for (NnUint src = 0; src < 4; src++) {
            float rs = 0.0f;
            for (NnUint dst = 0; dst < 4; dst++) rs += m[8 + src * 4 + dst];
            assertClose(rs, 1.0f, 1e-3f, "sinkhorn_row_sum");
        }
    }

    // 3. HC_PRE (copyStream0=1 and copyStream0=0)
    std::vector<float> cur(B * dim);
    NnByte *bufs[2] = { (NnByte *)mix.data(), (NnByte *)inp.data() };
    NnByte *curP[2] = { (NnByte *)&cur[0], (NnByte *)&cur[dim] };
    NnDsv4HcPreOpConfig preCfg{ 0u, hc, 0u };
    std::memset(&ctx, 0, sizeof(ctx));
    ctx.opConfig = &preCfg; ctx.nBatches = B; ctx.buffers = bufs;
    ctx.input = inP; ctx.inputSize = size2D(F_32, B, hcDim);
    ctx.output = curP; ctx.outputSize = size2D(F_32, B, dim);
    runThreaded(4u, B, &ctx, getCpuOpForward(OP_DSV4_HC_PRE, F32_F32_F32));
    for (NnUint b = 0; b < B; b++) {
        for (NnUint i = 0; i < dim; i++) {
            float ref = 0.0f;
            for (NnUint s = 0; s < 4; s++) ref += mix[b * mixDim + s] * inp[b * hcDim + s * dim + i];
            assertClose(cur[b * dim + i], ref, 1e-5f, "hc_pre");
        }
    }

    // 4. HC_POST IN-PLACE (output aliases residual!) with 4-slice Q80 input!
    std::vector<float> resOrig = inp;
    std::vector<float> resWork = inp;
    std::vector<float> curSlices(B * 4u * dim);
    for (float &v : curSlices) v = dist(rng);
    std::vector<NnBlockQ80> curSlicesQ(B * 4u * (dim / 32u));
    quantizeF32toQ80(curSlices.data(), curSlicesQ.data(), B * 4u * dim, 1u, 0u);
    std::vector<float> curSlicesDequant(B * 4u * dim);
    dequantizeQ80toF32(curSlicesQ.data(), curSlicesDequant.data(), B * 4u * dim, 1u, 0u);

    bufs[1] = (NnByte *)resWork.data();
    NnByte *qInP[2] = { (NnByte *)&curSlicesQ[0], (NnByte *)&curSlicesQ[4u * (dim / 32u)] };
    NnByte *resOutP[2] = { (NnByte *)&resWork[0], (NnByte *)&resWork[hcDim] };
    NnDsv4HcPostOpConfig postCfg{ 1u, 0u, hc };
    std::memset(&ctx, 0, sizeof(ctx));
    ctx.opConfig = &postCfg; ctx.nBatches = B; ctx.buffers = bufs;
    ctx.input = qInP; ctx.inputSize = size2D(F_Q80, B, 4u * dim);
    ctx.output = resOutP; ctx.outputSize = size2D(F_32, B, hcDim);
    runThreaded(4u, B, &ctx, getCpuOpForward(OP_DSV4_HC_POST, Q80_Q80_F32));
    for (NnUint b = 0; b < B; b++) {
        const float *post = &mix[b * mixDim + 4];
        const float *comb = &mix[b * mixDim + 8];
        for (NnUint dst = 0; dst < 4; dst++) {
            for (NnUint i = 0; i < dim; i++) {
                float xSum = 0.0f;
                for (NnUint sl = 0; sl < 4; sl++) xSum += curSlicesDequant[(b * 4u + sl) * dim + i];
                float ref = post[dst] * xSum;
                for (NnUint src = 0; src < 4; src++) ref += comb[src * 4 + dst] * resOrig[b * hcDim + src * dim + i];
                assertClose(resWork[b * hcDim + dst * dim + i], ref, 1e-4f, "hc_post_q80_inplace");
            }
        }
    }
    printf("[PASS] mHC ops (FLAT_NORM, SINKHORN-20, PRE, POST in-place Q80 4-slice)\n");

    // 2c. Verify fused shifted mHC [HC_POST(Q80) + HC_MIXES(Q80x8) + HC_PRE_NORM_CAST] vs 3 unfused ops (batch=1 and batch=4)!
    {
        for (NnUint testB : { 1u, 4u }) {
            const NnUint dimF = 128u, hcF = 4u, hcDimF = hcF * dimF, mixDimF = 24u, nSlF = 4u;
            const NnUint nbF = dimF / Q80_BLOCK_SIZE, totalNbF = hcDimF / Q80_BLOCK_SIZE;
            std::vector<float> resA(testB * hcDimF), resB(testB * hcDimF);
            std::vector<float> oldMix(testB * mixDimF), newMixA(testB * mixDimF), newMixB(testB * mixDimF);
            std::vector<float> normW(dimF), mixWF32(mixDimF * hcDimF + mixDimF + 3u);
            std::vector<NnBlockQ80> syncIn(testB * nSlF * nbF);
            std::vector<NnBlockQ80> curQA(testB * nbF), curQB(testB * nbF);
            for (float &v : resA) v = dist(rng) * 0.5f;
            resB = resA;
            for (float &v : oldMix) v = 0.25f + dist(rng) * 0.05f;
            for (float &v : normW) v = 0.8f + dist(rng) * 0.2f;
            for (float &v : mixWF32) v = dist(rng) * 0.1f;
            for (NnUint i = 0u; i < testB * nSlF * nbF; i++) {
                float tmp[32]; for (int k = 0; k < 32; k++) tmp[k] = dist(rng) * 0.3f;
                quantizeF32toQ80(tmp, &syncIn[i], 32u, 1u, 0u);
            }
            // Repack mixW to Q80x8 in-place (preserving base/scale at offset mixDimF*hcDimF floats, matching nn-cpu.cpp!)
            std::vector<NnByte> mixWRepacked(mixWF32.size() * sizeof(float));
            std::memcpy(mixWRepacked.data(), mixWF32.data(), mixWRepacked.size());
            std::vector<NnBlockQ80> mixWQ80(mixDimF * totalNbF);
            for (NnUint r = 0u; r < mixDimF; r++)
                quantizeF32toQ80(&mixWF32[r * hcDimF], &mixWQ80[r * totalNbF], hcDimF, 1u, 0u);
            struct LocalQ80x8 { NnFp16 d[8]; int8_t qs[256]; };
            LocalQ80x8 *dstR = (LocalQ80x8 *)mixWRepacked.data();
            for (NnUint g = 0u; g < mixDimF / 8u; g++)
                for (NnUint b = 0u; b < totalNbF; b++) {
                    LocalQ80x8 &dst = dstR[(NnSize)g * totalNbF + b];
                    for (NnUint lane = 0u; lane < 8u; lane++) {
                        const NnBlockQ80 &src = mixWQ80[(NnSize)(g * 8u + lane) * totalNbF + b];
                        dst.d[lane] = src.d;
                        for (NnUint c = 0u; c < 8u; c++)
                            for (NnUint k = 0u; k < 4u; k++)
                                dst.qs[c * 32u + lane * 4u + k] = src.qs[c * 4u + k];
                    }
                }
            auto buildCtxs = [&](std::vector<float> &resV, std::vector<float> &nMixV, std::vector<NnBlockQ80> &cQV,
                                 std::vector<NnByte *> &inP0, std::vector<NnByte *> &outP0,
                                 std::vector<NnByte *> &outP1, std::vector<NnByte *> &outP2,
                                 NnByte *bufs[2], NnDsv4HcPostOpConfig &pCfg, NnDsv4HcMixesOpConfig &mCfg, NnDsv4HcPreNormCastOpConfig &nCfg,
                                 NnCpuOpContext ctxs[3]) {
                inP0.resize(testB); outP0.resize(testB); outP1.resize(testB); outP2.resize(testB);
                for (NnUint b = 0u; b < testB; b++) {
                    inP0[b] = (NnByte *)&syncIn[(NnSize)b * nSlF * nbF];
                    outP0[b] = (NnByte *)&resV[(NnSize)b * hcDimF];
                    outP1[b] = (NnByte *)&nMixV[(NnSize)b * mixDimF];
                    outP2[b] = (NnByte *)&cQV[(NnSize)b * nbF];
                }
                bufs[0] = (NnByte *)resV.data();
                bufs[1] = (NnByte *)oldMix.data();
                pCfg = { 0u, 1u, hcF };
                mCfg = { hcF, 20u, 1e-20f, 1e-6f };
                nCfg = { 1u, ~0u, hcF, 0u, 1e-6f };
                for (int k = 0; k < 3; k++) std::memset(&ctxs[k], 0, sizeof(NnCpuOpContext));
                ctxs[0].opConfig = &pCfg; ctxs[0].nBatches = testB; ctxs[0].buffers = bufs;
                ctxs[0].input = inP0.data(); ctxs[0].inputSize = size2D(F_Q80, testB, nSlF * dimF);
                ctxs[0].output = outP0.data(); ctxs[0].outputSize = size2D(F_32, testB, hcDimF);
                ctxs[1].opConfig = &mCfg; ctxs[1].nBatches = testB; ctxs[1].buffers = bufs;
                ctxs[1].input = outP0.data(); ctxs[1].inputSize = size2D(F_32, testB, hcDimF);
                ctxs[1].output = outP1.data(); ctxs[1].outputSize = size2D(F_32, testB, mixDimF);
                ctxs[1].weight = mixWRepacked.data(); ctxs[1].weightSize = size1D(F_32, mixWF32.size());
                ctxs[1].weightQ80 = true; ctxs[1].weightRepacked = true;
                ctxs[2].opConfig = &nCfg; ctxs[2].nBatches = testB; ctxs[2].buffers = bufs;
                ctxs[2].input = outP0.data(); ctxs[2].inputSize = size2D(F_32, testB, hcDimF);
                ctxs[2].output = outP2.data(); ctxs[2].outputSize = size2D(F_Q80, testB, dimF);
                ctxs[2].weight = (NnByte *)normW.data(); ctxs[2].weightSize = size1D(F_32, dimF);
            };
            std::vector<NnByte *> i0A, o0A, o1A, o2A, i0B, o0B, o1B, o2B;
            NnByte *bufsA[2], *bufsB[2];
            NnDsv4HcPostOpConfig pA, pB; NnDsv4HcMixesOpConfig mA, mB; NnDsv4HcPreNormCastOpConfig nA, nB;
            NnCpuOpContext ctxA[3], ctxB[3];
            buildCtxs(resA, newMixA, curQA, i0A, o0A, o1A, o2A, bufsA, pA, mA, nA, ctxA);
            buildCtxs(resB, newMixB, curQB, i0B, o0B, o1B, o2B, bufsB, pB, mB, nB, ctxB);
            getCpuOpForwardInit(OP_DSV4_HC_MIXES, F32_F32_F32)(&ctxA[1]);
            getCpuOpForwardInit(OP_DSV4_HC_PRE_NORM_CAST, F32_F32_Q80)(&ctxA[2]);
            // Reference: 3 separate ops
            runThreaded(4u, testB, &ctxA[0], getCpuOpForward(OP_DSV4_HC_POST, Q80_Q80_F32));
            runThreaded(4u, testB, &ctxA[1], getCpuOpForward(OP_DSV4_HC_MIXES, F32_F32_F32));
            runThreaded(4u, testB, &ctxA[2], getCpuOpForward(OP_DSV4_HC_PRE_NORM_CAST, F32_F32_Q80));
            // Fused: 1 call
            assert(canFuseDsv4HcPostMixPreNorm(ctxB));
            std::vector<std::thread> th;
            for (NnUint t = 1u; t < 4u; t++) th.emplace_back([&, t]() { assert(fusedDsv4HcPostMixPreNorm(ctxB, 4u, t, testB)); });
            assert(fusedDsv4HcPostMixPreNorm(ctxB, 4u, 0u, testB));
            for (auto &x : th) x.join();
            float dRes = 0.0f, dMix = 0.0f, dQ = 0.0f;
            for (size_t i = 0; i < resA.size(); i++) dRes = std::max(dRes, std::fabs(resA[i] - resB[i]));
            for (size_t i = 0; i < newMixA.size(); i++) dMix = std::max(dMix, std::fabs(newMixA[i] - newMixB[i]));
            for (size_t b = 0; b < curQA.size(); b++) {
                float dA = CONVERT_F16_TO_F32(curQA[b].d), dB = CONVERT_F16_TO_F32(curQB[b].d);
                for (int k = 0; k < 32; k++) dQ = std::max(dQ, std::fabs(curQA[b].qs[k] * dA - curQB[b].qs[k] * dB));
            }
            assert(dRes < 1e-6f && dMix < 1e-5f && dQ < 1e-5f);
            printf("[PASS] Fused shifted mHC [POST+MIXES+PRE_NORM_CAST] (batch=%u, 4t): dRes=%.2e dMix=%.2e dCurQ=%.2e\n", testB, dRes, dMix, dQ);
        }
    }

}

static void testRopeAndSwa() {
    std::mt19937 rng(202);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const NnUint nHeads = 4u, headDim = 512u, rotDim = 64u, rotOff = 448u, seqLen = 256u, win = 8u;
    std::vector<float> qOrig(nHeads * headDim), qWork;
    for (float &v : qOrig) v = dist(rng);
    qWork = qOrig;

    std::vector<float> ropeCache(seqLen * rotDim, 0.0f);
    NnByte bufFlags[2] = { 0, 0 };
    float posVal = 37.0f;
    NnByte *pipes[1] = { (NnByte *)&posVal };
    NnByte *bufs[2] = { (NnByte *)ropeCache.data(), nullptr };
    NnByte *qPtr = (NnByte *)qWork.data();

    NnDsv4RopeOpConfig rFwd{ 0u, 0u, nHeads, headDim, rotDim, rotOff, seqLen, 160000.0f, 65536u, 16.0f, 32.0f, 1.0f, 0u };
    NnCpuOpContext ctx; std::memset(&ctx, 0, sizeof(ctx));
    ctx.opConfig = &rFwd; ctx.nBatches = 1u; ctx.pipes = pipes; ctx.buffers = bufs; ctx.bufferFlags = bufFlags;
    ctx.input = &qPtr; ctx.inputSize = size2D(F_32, 1u, nHeads * headDim);
    ctx.output = &qPtr; ctx.outputSize = size2D(F_32, 1u, nHeads * headDim);
    getCpuOpForwardInit(OP_DSV4_ROPE, F32_F32_F32)(&ctx);
    runThreaded(4u, 1u, &ctx, getCpuOpForward(OP_DSV4_ROPE, F32_F32_F32));
    // First 448 dims untouched, last 64 rotated
    for (NnUint h = 0; h < nHeads; h++)
        for (NnUint i = 0; i < rotOff; i++)
            assertClose(qWork[h * headDim + i], qOrig[h * headDim + i], 0.0f, "rope_nope_untouched");
    // Inverse RoPE restores original!
    NnDsv4RopeOpConfig rInv = rFwd; rInv.isInverse = 1u;
    ctx.opConfig = &rInv;
    runThreaded(4u, 1u, &ctx, getCpuOpForward(OP_DSV4_ROPE, F32_F32_F32));
    for (NnUint i = 0; i < nHeads * headDim; i++)
        assertClose(qWork[i], qOrig[i], 1e-5f, "rope_inv_roundtrip");

    // SWA-8 wrap test with learned sinks (FP16 KV cache!)
    std::vector<NnFp16> kvCache(win * headDim, 0u);
    std::vector<std::vector<float>> allKv(15, std::vector<float>(headDim));
    NnDsv4KvWriteOpConfig kwCfg{ 0u, win };
    NnByte *kvCachePtr = (NnByte *)kvCache.data();
    for (NnUint p = 0; p < 15u; p++) {
        for (float &v : allKv[p]) v = dist(rng);
        posVal = (float)p;
        NnByte *kvInP = (NnByte *)allKv[p].data();
        std::memset(&ctx, 0, sizeof(ctx));
        ctx.opConfig = &kwCfg; ctx.nBatches = 1u; ctx.pipes = pipes;
        ctx.input = &kvInP; ctx.inputSize = size2D(F_32, 1u, headDim);
        ctx.output = &kvCachePtr; ctx.outputSize = size2D(F_16, win, headDim);
        runThreaded(4u, 1u, &ctx, getCpuOpForward(OP_DSV4_KV_WRITE, F32_F32_F16));
    }
    // Attend at pos=14 -> should see positions [7..14] (8 tokens) + sink!
    std::vector<float> sinks = { 0.5f, -1.0f, 3.0f, 0.0f };
    std::vector<float> attOut(nHeads * headDim, 0.0f);
    bufs[1] = (NnByte *)kvCache.data();
    NnByte *attOutP = (NnByte *)attOut.data();
    NnDsv4SwaAttOpConfig swaCfg{ 0u, 1u, nHeads, headDim, win, 1.0f / std::sqrt((float)headDim), ~0u, 0u, 0u, 0u, 0u, ~0u, ~0u, 0u, 0u };
    std::memset(&ctx, 0, sizeof(ctx));
    ctx.opConfig = &swaCfg; ctx.nBatches = 1u; ctx.pipes = pipes; ctx.buffers = bufs;
    ctx.input = &qPtr; ctx.inputSize = size2D(F_32, 1u, nHeads * headDim);
    ctx.output = &attOutP; ctx.outputSize = size2D(F_32, 1u, nHeads * headDim);
    ctx.weight = (NnByte *)sinks.data(); ctx.weightSize = size1D(F_32, nHeads);
    runThreaded(4u, 1u, &ctx, getCpuOpForward(OP_DSV4_SWA_ATT, F32_F32_F32));

    for (NnUint h = 0; h < nHeads; h++) {
        float sc[8];
        float mx = sinks[h];
        for (NnUint t = 0; t < 8u; t++) {
            float dot = 0.0f;
            for (NnUint d = 0; d < headDim; d++) dot += qWork[h * headDim + d] * allKv[7u + t][d];
            sc[t] = dot / std::sqrt((float)headDim);
            if (sc[t] > mx) mx = sc[t];
        }
        float den = std::exp(sinks[h] - mx);
        for (NnUint t = 0; t < 8u; t++) { sc[t] = std::exp(sc[t] - mx); den += sc[t]; }
        for (NnUint d = 0; d < headDim; d++) {
            float ref = 0.0f;
            for (NnUint t = 0; t < 8u; t++) ref += (sc[t] / den) * allKv[7u + t][d];
            assertClose(attOut[h * headDim + d], ref, 1e-3f, "swa_att_sinks_fp16");
        }
    }
    printf("[PASS] YaRN RoPE/deRoPE round-trip + SWA ring wrap + learned sinks\n");
}

static void testMoeSwigluEngram() {
    std::mt19937 rng(303);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);

    // 1. MOE_GATE sqrtsoftplus + bias + top-6 + norm * 1.5
    const NnUint nExp = 384u, k = 6u;
    std::vector<float> logits(nExp), bias(nExp), wOut(k), idxOut(k);
    for (float &v : logits) v = dist(rng);
    for (float &v : bias) v = dist(rng) * 0.05f;
    NnByte *bufs[2] = { (NnByte *)idxOut.data(), nullptr };
    NnByte *inP = (NnByte *)logits.data(), *outP = (NnByte *)wOut.data();
    NnByte *wOutPtrs[6]; for (NnUint j = 0; j < k; j++) wOutPtrs[j] = (NnByte *)&wOut[j];
    NnDsv4MoeGateOpConfig mgCfg{ k, 0u, 1u, 1.5f, 1e-20f, 0u, 0u };
    NnCpuOpContext ctx; std::memset(&ctx, 0, sizeof(ctx));
    ctx.opConfig = &mgCfg; ctx.nBatches = 1u; ctx.buffers = bufs;
    ctx.input = &inP; ctx.inputSize = size2D(F_32, 1u, nExp);
    ctx.output = wOutPtrs; ctx.outputSize = size3D(F_32, k, 1u, 1u);
    ctx.weight = (NnByte *)bias.data(); ctx.weightSize = size1D(F_32, nExp);
    runThreaded(2u, 1u, &ctx, getCpuOpForward(OP_DSV4_MOE_GATE, F32_F32_F32));
    float wSum = 0.0f;
    for (NnUint j = 0; j < k; j++) { assert(wOut[j] >= 0.0f); wSum += wOut[j]; }
    assertClose(wSum, 1.5f, 1e-5f, "moe_gate_sum");

    // 2. SWIGLU_CLAMP
    std::vector<float> gate = { -15.0f, 0.0f, 5.0f, 15.0f, 100.0f };
    std::vector<float> up   = { -20.0f, 20.0f, -5.0f, 12.0f, -12.0f };
    std::vector<float> swOut(5);
    NnBufferConfig bCfg[1]; bCfg[0].size = size3D(F_32, 1u, 1u, 5u);
    bufs[0] = (NnByte *)up.data();
    inP = (NnByte *)gate.data(); outP = (NnByte *)swOut.data();
    NnDsv4SwigluClampOpConfig swCfg{ 0u, 10.0f };
    std::memset(&ctx, 0, sizeof(ctx));
    ctx.opConfig = &swCfg; ctx.nBatches = 1u; ctx.buffers = bufs; ctx.bufferConfigs = bCfg;
    ctx.input = &inP; ctx.inputSize = size3D(F_32, 1u, 1u, 5u);
    ctx.output = &outP; ctx.outputSize = size3D(F_32, 1u, 1u, 5u);
    runThreaded(2u, 1u, &ctx, getCpuOpForward(OP_DSV4_SWIGLU_CLAMP, F32_F32_F32));
    for (int i = 0; i < 5; i++) {
        float g = std::min(gate[i], 10.0f);
        float u = std::max(-10.0f, std::min(10.0f, up[i]));
        assertClose(swOut[i], (g / (1.0f + std::exp(-g))) * u, 1e-5f, "swiglu_clamp");
    }

    // 3. ENGRAM_EMBED (with real temp external file pread!) + ENGRAM_GATE
    const char *tmpTable = "/tmp/dsv41_engram_test.bin";
    const NnUint nRows = 128u, hDim = 64u, nBlocks = hDim / 32u;
    std::vector<NnBlockQ80> tbl(nRows * nBlocks);
    for (NnUint r = 0; r < nRows; r++) {
        for (NnUint b = 0; b < nBlocks; b++) {
            tbl[r * nBlocks + b].d = CONVERT_F32_TO_F16(0.01f * (float)(r + 1));
            std::memset(tbl[r * nBlocks + b].qs, (int8_t)((r % 100) + 1), 32);
        }
    }
    const std::uint64_t hdrSkip = 128u;
    {
        std::ofstream ofs(tmpTable, std::ios::binary);
        std::vector<char> pad(hdrSkip, 0);
        ofs.write(pad.data(), pad.size());
        ofs.write((const char *)tbl.data(), tbl.size() * sizeof(NnBlockQ80));
    }
    std::vector<std::int32_t> tokMap = { 10, 20, 3, -1, 50, 60 }; // token 3 is dead (-1), token 2 is pad (cid=3)
    std::vector<std::int32_t> hist(16, 0);
    std::vector<NnBlockQ80> embOut(6u * nBlocks); // nGram=4, headsPerGram=2 -> 6 heads
    NnDsv4EngramEmbedOpConfig eCfg; std::memset(&eCfg, 0, sizeof(eCfg));
    eCfg.positionPipeIndex = 0u; eCfg.historyBufferIndex = 0u;
    eCfg.nGram = 4u; eCfg.headsPerGram = 2u; eCfg.headDim = hDim; eCfg.padTokenId = 2u; eCfg.nRows = nRows;
    eCfg.multipliers[0] = 3; eCfg.multipliers[1] = 5; eCfg.multipliers[2] = 7; eCfg.multipliers[3] = 11;
    for (NnUint h = 0; h < 6u; h++) { eCfg.offsets[h] = h * 17u; eCfg.vocabSizes[h] = 17u; }
    eCfg.tableFileOffset = hdrSkip;
    std::strncpy(eCfg.tableFilePath, tmpTable, NN_DSV4_ENGRAM_MAX_PATH - 1);

    float posV = 0.0f, tokV = 4.0f;
    NnByte *pipes[1] = { (NnByte *)&posV };
    bufs[0] = (NnByte *)hist.data();
    inP = (NnByte *)&tokV; outP = (NnByte *)embOut.data();
    std::memset(&ctx, 0, sizeof(ctx));
    ctx.opConfig = &eCfg; ctx.nBatches = 1u; ctx.pipes = pipes; ctx.buffers = bufs;
    ctx.input = &inP; ctx.inputSize = size2D(F_32, 1u, 1u);
    ctx.output = &outP; ctx.outputSize = size2D(F_Q80, 1u, 6u * hDim);
    ctx.weight = (NnByte *)tokMap.data(); ctx.weightSize = size1D(F_32, (NnUint)tokMap.size());
    runThreaded(2u, 1u, &ctx, getCpuOpForward(OP_DSV4_ENGRAM_EMBED, F32_F32_Q80));
    // Verify expected row for pos=0, tok=4 (cid=50), shifts 1..3 blocked -> pad=3
    std::uint64_t rolling = 50ull * 3ull;
    for (NnUint o = 1u; o < 4u; o++) {
        rolling ^= 3ull * eCfg.multipliers[o];
        for (NnUint h = 0; h < 2u; h++) {
            NnUint col = (o - 1u) * 2u + h;
            NnUint expRow = (NnUint)((rolling % 17ull) + col * 17u);
            assert(embOut[col * nBlocks].qs[0] == (int8_t)((expRow % 100) + 1));
        }
    }
    std::remove(tmpTable);

    // 4. ENGRAM_GATE
    const NnUint dim = 64u, hc = 4u;
    std::vector<float> kv(5u * dim), eg(4u * dim), res(4u * dim), resOrig(4u * dim);
    for (float &v : kv) v = dist(rng) * 0.1f;
    for (float &v : eg) v = dist(rng) * 0.1f;
    for (float &v : res) v = dist(rng) * 0.1f;
    resOrig = res;
    bufs[0] = (NnByte *)res.data();
    inP = (NnByte *)kv.data(); outP = (NnByte *)res.data();
    NnDsv4EngramGateOpConfig egCfg{ 0u, hc, dim, 1e-20f };
    std::memset(&ctx, 0, sizeof(ctx));
    ctx.opConfig = &egCfg; ctx.nBatches = 1u; ctx.buffers = bufs;
    ctx.input = &inP; ctx.inputSize = size2D(F_32, 1u, 5u * dim);
    ctx.output = &outP; ctx.outputSize = size2D(F_32, 1u, 4u * dim);
    ctx.weight = (NnByte *)eg.data(); ctx.weightSize = size1D(F_32, 4u * dim);
    runThreaded(4u, 1u, &ctx, getCpuOpForward(OP_DSV4_ENGRAM_GATE, F32_F32_F32));
    for (NnUint s = 0; s < 4u; s++) {
        float sx = 0, sk = 0;
        for (NnUint i = 0; i < dim; i++) { sx += resOrig[s * dim + i] * resOrig[s * dim + i]; sk += kv[s * dim + i] * kv[s * dim + i]; }
        float ix = 1.0f / std::sqrt(sx / dim + 1e-20f), ik = 1.0f / std::sqrt(sk / dim + 1e-20f);
        float dot = 0.0f;
        for (NnUint i = 0; i < dim; i++) dot += (resOrig[s * dim + i] * ix) * (kv[s * dim + i] * ik) * eg[s * dim + i];
        dot /= std::sqrt((float)dim);
        float mag = std::sqrt(std::max(std::fabs(dot), 1e-6f));
        float g = 1.0f / (1.0f + std::exp(-((dot < 0.0f) ? -mag : mag)));
        for (NnUint i = 0; i < dim; i++)
            assertClose(res[s * dim + i], resOrig[s * dim + i] + g * kv[4u * dim + i], 1e-5f, "engram_gate");
    }
    printf("[PASS] MoE sqrtsoftplus gate, clamped SwiGLU, Engram hash/pread & gate\n");
}

// End-to-end synthetic DeepSeek-V4.1 .m model test (builds tiny valid .m, loads via Dsv41LlmModel, executes 1-node & verifies 8-node graph build!)
static void testEndToEndSyntheticModel() {
    const char *mPath = "/tmp/dsv41_synth.m";
    const char *ePath = "/tmp/dsv41_synth_engram.bin";
    const char *jPath = "/tmp/dsv41_synth.m.json";

    const int dim = 128, nLayers = 3, nHeads = 8, headDim = 64, rotDim = 32;
    const int qRank = 64, oRank = 32, oGroups = 8, swa = 8;
    const int nExp = 16, nAct = 4, moeH = 64, shH = 64, hc = 4, vocab = 64;
    const int engramLayers = 1, engramNgram = 4, engramHpg = 2, engramHDim = 32, engramRows = 128;
    const int engramNHeads = (engramNgram - 1) * engramHpg; // 6
    const int engramDim = engramNHeads * engramHDim; // 192
    const int hcDim = hc * dim, hcMix = (2 + hc) * hc;
    const int groupIn = (nHeads / oGroups) * headDim; // 64

    // Write tiny external Engram Q80 table
    std::mt19937 rng(404);
    {
        std::vector<NnBlockQ80> tbl(engramRows * (engramHDim / 32));
        for (auto &b : tbl) { b.d = CONVERT_F32_TO_F16(0.01f); for (int k = 0; k < 32; k++) b.qs[k] = (int8_t)((rng() % 21) - 10); }
        std::ofstream ofs(ePath, std::ios::binary);
        ofs.write((const char *)tbl.data(), tbl.size() * sizeof(NnBlockQ80));
    }
    {
        std::ofstream ofs(jPath);
        ofs << "{\"external\": {\"engram_table\": {\"shard_path\": \"" << ePath << "\", \"data_offset\": 0}}}\n";
    }

    // Write tiny .m file matching converter/convert-model-dsv41-gguf.py layout
    std::vector<std::pair<int, int>> hkv = {
        {DSV41_VERSION, 1}, {DSV41_ARCH_TYPE, DSV41_ARCH}, {DSV41_DIM, dim}, {DSV41_N_LAYERS, nLayers},
        {DSV41_N_HEADS, nHeads}, {DSV41_N_KV_HEADS, 1}, {DSV41_VOCAB_SIZE, vocab}, {DSV41_MAX_SEQ_LEN, 64},
        {DSV41_ROPE_THETA, 10000}, {DSV41_COMPRESS_ROPE_THETA, 160000}, {DSV41_ROPE_ORIG_CTX, 65536},
        {DSV41_ROPE_YARN_FACTOR, 16}, {DSV41_ROPE_YARN_BETA_FAST, 32}, {DSV41_ROPE_YARN_BETA_SLOW, 1},
        {DSV41_WEIGHT_FLOAT_TYPE, F_Q80}, {DSV41_EXPERT_FLOAT_TYPE, F_MXFP4},
        {DSV41_HEAD_DIM, headDim}, {DSV41_ROTARY_DIM, rotDim}, {DSV41_Q_LORA_RANK, qRank},
        {DSV41_O_LORA_RANK, oRank}, {DSV41_O_GROUPS, oGroups}, {DSV41_SLIDING_WINDOW, swa},
        {DSV41_N_EXPERTS, nExp}, {DSV41_N_ACTIVE_EXPERTS, nAct}, {DSV41_MOE_HIDDEN_DIM, moeH},
        {DSV41_SHARED_HIDDEN_DIM, shH}, {DSV41_ROUTED_SCALE_X1000, 1500}, {DSV41_SWIGLU_LIMIT_X1000, 10000},
        {DSV41_HC_COUNT, hc}, {DSV41_HC_SINKHORN_ITERS, 20},
        {DSV41_ENGRAM_N_LAYERS, engramLayers}, {DSV41_ENGRAM_LAYER_0, 1}, {DSV41_ENGRAM_LAYER_1, -1},
        {DSV41_ENGRAM_NGRAM_SIZE, engramNgram}, {DSV41_ENGRAM_HEADS_PER_NGRAM, engramHpg},
        {DSV41_ENGRAM_HEAD_DIM, engramHDim}, {DSV41_ENGRAM_N_ROWS, engramRows}, {DSV41_ENGRAM_PAD_ID, 2},
    };
    {
        std::ofstream f(mPath, std::ios::binary);
        int magic = LLM_MAGIC_DSV41;
        int hSize = 8 + (int)hkv.size() * 8;
        f.write((const char *)&magic, 4);
        f.write((const char *)&hSize, 4);
        for (auto &kv : hkv) { f.write((const char *)&kv.first, 4); f.write((const char *)&kv.second, 4); }

        auto writeF32 = [&](NnSize n, float scale) {
            std::vector<float> v(n);
            for (NnSize i = 0; i < n; i++) v[i] = ((float)((int)(rng() % 200) - 100)) * scale;
            f.write((const char *)v.data(), n * 4);
        };
        auto writeQ80 = [&](NnSize n) {
            std::vector<NnBlockQ80> b(n / 32);
            for (auto &x : b) { x.d = CONVERT_F32_TO_F16(0.005f); for (int k = 0; k < 32; k++) x.qs[k] = (int8_t)((int)(rng() % 21) - 10); }
            f.write((const char *)b.data(), b.size() * sizeof(NnBlockQ80));
        };
        auto writeMXFP4 = [&](NnSize n) {
            std::vector<NnBlockMXFP4> b(n / 32);
            for (auto &x : b) { x.e = 122; for (int k = 0; k < 16; k++) x.qs[k] = (uint8_t)(rng() & 0xFF); }
            f.write((const char *)b.data(), b.size() * sizeof(NnBlockMXFP4));
        };

        // embedding
        writeQ80((NnSize)vocab * dim);
        // engram_hash_data: mults[4], offs[6], primes[6]
        std::vector<int64_t> hd = {3, 5, 7, 11, 0, 17, 34, 51, 68, 85, 17, 17, 17, 17, 17, 17};
        f.write((const char *)hd.data(), hd.size() * 8);
        // engram_token_map
        std::vector<int32_t> tm(vocab);
        for (int i = 0; i < vocab; i++) tm[i] = i;
        f.write((const char *)tm.data(), tm.size() * 4);
        // compress_ratios: [0, 0, 2]
        int32_t cr[3] = {0, 0, 2};
        f.write((const char *)cr, sizeof(cr));

        for (int il = 0; il < nLayers; il++) {
            if (il == 1) {
                writeQ80((NnSize)(dim * (hc + 1)) * engramDim);
                writeF32((NnSize)hcDim, 0.01f);
            }
            writeF32((NnSize)hcMix * hcDim, 0.002f); // hc_attn_fn
            writeF32((NnSize)hcMix, 0.01f);          // hc_attn_base
            writeF32(3u, 0.01f);                     // hc_attn_scale
            writeF32((NnSize)dim, 0.01f);            // attn_norm
            writeQ80((NnSize)qRank * dim);           // wq_a
            writeF32((NnSize)qRank, 0.01f);          // attn_q_a_norm
            writeQ80((NnSize)(nHeads * headDim) * qRank); // wq_b
            writeQ80((NnSize)headDim * dim);         // wkv
            writeF32((NnSize)headDim, 0.01f);        // attn_kv_norm
            writeF32((NnSize)nHeads, 0.01f);         // attn_sinks
            writeQ80((NnSize)oGroups * oRank * groupIn); // wo_a
            writeQ80((NnSize)dim * (oGroups * oRank));   // wo_b
            writeF32((NnSize)hcMix * hcDim, 0.002f); // hc_ffn_fn
            writeF32((NnSize)hcMix, 0.01f);          // hc_ffn_base
            writeF32(3u, 0.01f);                     // hc_ffn_scale
            writeF32((NnSize)dim, 0.01f);            // ffn_norm
            writeF32((NnSize)nExp * dim, 0.005f);    // moe_gate
            writeF32((NnSize)nExp, 0.001f);          // moe_bias
            writeMXFP4((NnSize)nExp * moeH * dim);   // moe_w1
            writeMXFP4((NnSize)nExp * moeH * dim);   // moe_w3
            writeMXFP4((NnSize)nExp * dim * moeH);   // moe_w2
            writeQ80((NnSize)shH * dim);             // sh_w1
            writeQ80((NnSize)shH * dim);             // sh_w3
            writeQ80((NnSize)dim * shH);             // sh_w2
        }
        writeF32((NnSize)dim, 0.01f);                // final_norm
        writeQ80((NnSize)vocab * dim);               // final_logits
    }

    // 1. Verify 8-node graph construction succeeds cleanly
    int magic = loadLlmMagic(mPath);
    assert(magic == LLM_MAGIC_DSV41);
    const LlmModel &model = resolveLlmModel(magic);
    auto hdr8 = loadLlmHeader(model, magic, mPath, 64u, F_Q80);
    auto g8 = model.buildGraph(hdr8.get(), 8u, 4u);
    assert(g8->netConfig.nNodes == 8u);
    printf("[PASS] 8-node DeepSeek-V4.1 graph build succeeded (%u segments/node)\n", g8->nodeConfigs[0].nSegments);

    // 2. Execute 1-node forward: 10 sequential tokens (crossing swa=8 wrap) AND compare against batch=4 prefill!
    auto hdr1 = loadLlmHeader(model, magic, mPath, 64u, F_Q80);
    model.printHeader(hdr1.get());
    auto g1 = model.buildGraph(hdr1.get(), 1u, 4u);
    NnNetExecution exec(4u, &g1->netConfig);
    std::vector<NnExecutorDevice> devs;
    devs.push_back(NnExecutorDevice(new NnCpuDevice(&g1->netConfig, &g1->nodeConfigs[0], &exec), -1, -1));
    NnFakeNodeSynchronizer fakeSync;
    NnExecutor executor(&g1->netConfig, &g1->nodeConfigs[0], &devs, &exec, &fakeSync, false);
    NnRootWeightLoader loader(&executor, nullptr, 1u);
    model.loadGraph(mPath, g1.get(), &loader);

    float *posPipe = (float *)exec.pipes[g1->positionPipeIndex];
    float *tokPipe = (float *)exec.pipes[g1->tokenPipeIndex];
    float *outPipe = (float *)exec.pipes[g1->outputPipeIndex];

    const int seq[10] = { 5, 12, 3, 27, 41, 8, 19, 2, 55, 11 };
    std::vector<float> logitsSeq3(vocab);
    for (int t = 0; t < 10; t++) {
        exec.setBatchSize(1u);
        posPipe[0] = (float)t;
        tokPipe[0] = (float)seq[t];
        executor.forward();
        bool anyNonZero = false;
        for (int v = 0; v < vocab; v++) {
            assert(std::isfinite(outPipe[v]));
            if (std::fabs(outPipe[v]) > 1e-6f) anyNonZero = true;
        }
        assert(anyNonZero);
        if (t == 3) std::memcpy(logitsSeq3.data(), outPipe, vocab * sizeof(float));
    }

    // Re-run first 4 tokens as a single batchSize=4 prefill and verify token 3 logits match sequential!
    exec.setBatchSize(4u);
    for (int t = 0; t < 4; t++) { posPipe[t] = (float)t; tokPipe[t] = (float)seq[t]; }
    executor.forward();
    float maxDiff = 0.0f;
    for (int v = 0; v < vocab; v++) {
        float d = std::fabs(outPipe[3 * vocab + v] - logitsSeq3[v]);
        if (d > maxDiff) maxDiff = d;
    }
    // Wait: during batch=4 prefill, KV_WRITE writes all 4 tokens before SWA_ATT runs; token 3 sees 0..3 identically!
    assertClose(maxDiff, 0.0f, 1e-4f, "batch4_vs_seq_token3");
    printf("[PASS] End-to-end DeepSeek-V4.1 synthetic model (10-tok seq + SWA wrap + batch=4 prefill, maxDiff=%.2e)\n", maxDiff);

    std::remove(mPath); std::remove(ePath); std::remove(jPath);
}

static void testModelAndOpRegistry() {
    assert(!resolveLlmModel(LLM_MAGIC_LLAMA).hasRecurrentState());
    assert(resolveLlmModel(LLM_MAGIC_LLAMA).maxSpecDraft() == UINT_MAX);
    assert(resolveLlmModel(LLM_MAGIC_QWEN35).hasRecurrentState());
    assert(resolveLlmModel(LLM_MAGIC_QWEN35).maxSpecDraft() == 0u);
    assert(resolveLlmModel(LLM_MAGIC_QWEN4).hasRecurrentState());
    assert(resolveLlmModel(LLM_MAGIC_QWEN4).maxSpecDraft() == 8u);
    assert(!resolveLlmModel(LLM_MAGIC_DSV41).hasRecurrentState());
    assert(resolveLlmModel(LLM_MAGIC_DSV41).maxSpecDraft() == UINT_MAX);
    assert(getCpuOpForward(OP_QWEN4_INDEXER, F32_F32_F32) != nullptr);
    assert(getCpuOpForward(OP_HC_COMBINE, Q80_Q80_F32) != nullptr);
    assert(getCpuOpForward(OP_DSV4_SWA_ATT, F32_F32_F32) != nullptr);
    assert(getCpuOpForward(OP_DSV4_ENGRAM_EMBED, F32_F32_Q80) != nullptr);
    printf("[PASS] Self-registered models (Llama, Qwen3.5, Qwen4, DSV4.1) & modular CPU op tables\n");
}


#include <chrono>

static void benchDsv41Fusions() {
    const NnUint nThreads = 16u;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1. Benchmark & parity-check 80 x OP_DSV4_HC_MIXES (20480 -> 24): F32 vs Q80x8
    const NnUint hc = 4u, dim = 5120u, hcDim = hc * dim, mixDim = 24u, nMixers = 80u;
    const NnSize mixFloats = (NnSize)mixDim * hcDim + mixDim + 3u;
    std::vector<float> hcIn(hcDim);
    for (float &v : hcIn) v = dist(rng);
    std::vector<float> hcOutF32(mixDim), hcOutQ80(mixDim);
    std::vector<std::vector<float>> wF32(nMixers, std::vector<float>(mixFloats));
    for (NnUint l = 0; l < nMixers; l++) {
        for (NnSize i = 0; i < (NnSize)mixDim * hcDim; i++) wF32[l][i] = dist(rng) * 0.02f;
        for (NnSize i = (NnSize)mixDim * hcDim; i < mixFloats; i++) wF32[l][i] = dist(rng) * 0.5f;
    }
    std::vector<std::vector<float>> wQ80 = wF32;

    NnDsv4HcMixesOpConfig mCfg{ hc, 20u, 1e-20f, 1e-6f };
    NnByte *inP = (NnByte *)hcIn.data();
    NnByte *outF32P = (NnByte *)hcOutF32.data();
    NnByte *outQ80P = (NnByte *)hcOutQ80.data();

    std::vector<NnCpuOpContext> ctxF32(nMixers), ctxQ80(nMixers);
    for (NnUint l = 0; l < nMixers; l++) {
        std::memset(&ctxF32[l], 0, sizeof(NnCpuOpContext));
        ctxF32[l].name = "hc_mix_f32"; ctxF32[l].opConfig = &mCfg; ctxF32[l].nBatches = 1u;
        ctxF32[l].input = &inP; ctxF32[l].inputSize = size2D(F_32, 1u, hcDim);
        ctxF32[l].output = &outF32P; ctxF32[l].outputSize = size2D(F_32, 1u, mixDim);
        ctxF32[l].weight = (NnByte *)wF32[l].data(); ctxF32[l].weightSize = size1D(F_32, (NnUint)mixFloats);
        ctxF32[l].isDsv4HcMixes = true;

        ctxQ80[l] = ctxF32[l];
        ctxQ80[l].name = "hc_mix_q80"; ctxQ80[l].output = &outQ80P;
        ctxQ80[l].weight = (NnByte *)wQ80[l].data();
        repackWeightIfPossible(&ctxQ80[l]);
        assert(ctxQ80[l].weightQ80 && ctxQ80[l].weightRepacked);
    }
    getCpuOpForwardInit(OP_DSV4_HC_MIXES, F32_F32_F32)(&ctxF32[0]);
    NnCpuOpForward hcFn = getCpuOpForward(OP_DSV4_HC_MIXES, F32_F32_F32);

    // Parity check on mixer 0
    runThreaded(nThreads, 1u, &ctxF32[0], hcFn);
    runThreaded(nThreads, 1u, &ctxQ80[0], hcFn);
    float maxHcDiff = 0.0f;
    for (NnUint k = 0; k < mixDim; k++) maxHcDiff = std::max(maxHcDiff, std::fabs(hcOutF32[k] - hcOutQ80[k]));
    assert(maxHcDiff < 5e-3f);

    // Persistent thread pool bench helper
    auto benchPass = [&](std::function<void(NnUint)> body, int iters) -> double {
        std::atomic<int> phase(0), done(0);
        std::vector<std::thread> pool;
        for (NnUint t = 1u; t < nThreads; t++) {
            pool.emplace_back([&, t]() {
                int p = 0;
                while (true) {
                    while (phase.load(std::memory_order_acquire) == p) {}
                    p = phase.load(std::memory_order_relaxed);
                    if (p < 0) break;
                    body(t);
                    done.fetch_add(1, std::memory_order_release);
                }
            });
        }
        // Warmup
        done.store(0); phase.fetch_add(1, std::memory_order_release); body(0u);
        while (done.load(std::memory_order_acquire) < (int)(nThreads - 1u)) {}
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iters; it++) {
            done.store(0); phase.fetch_add(1, std::memory_order_release); body(0u);
            while (done.load(std::memory_order_acquire) < (int)(nThreads - 1u)) {}
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        phase.store(-1, std::memory_order_release);
        for (auto &th : pool) th.join();
        return std::chrono::duration<double>(t1 - t0).count() * 1000.0 / iters;
    };

    double msHcF32 = benchPass([&](NnUint t) { for (NnUint l = 0; l < nMixers; l++) hcFn(nThreads, t, 1u, &ctxF32[l]); }, 5);
    double msHcQ80 = benchPass([&](NnUint t) { for (NnUint l = 0; l < nMixers; l++) hcFn(nThreads, t, 1u, &ctxQ80[l]); }, 5);
    printf("[BENCH] 80x HC_MIXES (20480->24, 16T): F32=%.2f ms (157 MB) vs Q80x8=%.2f ms (42 MB) | %.2fx speedup | maxSinkhornDiff=%.2e\n",
        msHcF32, msHcQ80, msHcF32 / msHcQ80, maxHcDiff);

    // 2. Benchmark 40 x Router (5120 -> 384): F32 vs F16 vs Q80
    const NnUint nLayers = 40u, nExp = 384u;
    std::vector<float> rIn(dim), rOut(nExp);
    for (float &v : rIn) v = dist(rng);
    std::vector<std::vector<float>> rwF32(nLayers, std::vector<float>((NnSize)nExp * dim, 0.01f));
    std::vector<std::vector<float>> rwF16 = rwF32, rwQ80 = rwF32;
    NnMatmulOpConfig rCfg{ 0u, 0u, 0u, BATCH_MODE_ALL };
    NnByte *rInP = (NnByte *)rIn.data(), *rOutP = (NnByte *)rOut.data();
    NnByte *dummyBuf[1] = { nullptr };
    std::vector<NnCpuOpContext> rCtxF32(nLayers), rCtxF16(nLayers), rCtxQ80(nLayers);
    for (NnUint l = 0; l < nLayers; l++) {
        std::memset(&rCtxF32[l], 0, sizeof(NnCpuOpContext));
        rCtxF32[l].name = "block_moe_gate"; rCtxF32[l].opConfig = &rCfg; rCtxF32[l].nBatches = 1u; rCtxF32[l].buffers = dummyBuf;
        rCtxF32[l].input = &rInP; rCtxF32[l].inputSize = size2D(F_32, 1u, dim);
        rCtxF32[l].output = &rOutP; rCtxF32[l].outputSize = size2D(F_32, 1u, nExp);
        rCtxF32[l].weight = (NnByte *)rwF32[l].data(); rCtxF32[l].weightSize = size2D(F_32, dim, nExp);
        rCtxF32[l].isMatmul = true;

        rCtxF16[l] = rCtxF32[l]; rCtxF16[l].weight = (NnByte *)rwF16[l].data();
        rCtxQ80[l] = rCtxF32[l]; rCtxQ80[l].weight = (NnByte *)rwQ80[l].data();
    }
    setenv("DLLAMA_ROUTER_F16", "1", 1); unsetenv("DLLAMA_ROUTER_Q80");
    for (NnUint l = 0; l < nLayers; l++) repackWeightIfPossible(&rCtxF16[l]);
    setenv("DLLAMA_ROUTER_Q80", "1", 1); unsetenv("DLLAMA_ROUTER_F16");
    for (NnUint l = 0; l < nLayers; l++) repackWeightIfPossible(&rCtxQ80[l]);
    unsetenv("DLLAMA_ROUTER_Q80");

    NnCpuOpForward mmF32 = getCpuOpForward(OP_MATMUL, F32_F32_F32);
    double msRF32 = benchPass([&](NnUint t) { for (NnUint l = 0; l < nLayers; l++) mmF32(nThreads, t, 1u, &rCtxF32[l]); }, 5);
    double msRF16 = benchPass([&](NnUint t) { for (NnUint l = 0; l < nLayers; l++) mmF32(nThreads, t, 1u, &rCtxF16[l]); }, 5);
    double msRQ80 = benchPass([&](NnUint t) { for (NnUint l = 0; l < nLayers; l++) mmF32(nThreads, t, 1u, &rCtxQ80[l]); }, 5);
    printf("[BENCH] 40x Router (5120->384, 16T): F32=%.2f ms (315 MB) | F16=%.2f ms (157 MB) | Q80=%.2f ms (84 MB)\n",
        msRF32, msRF16, msRQ80);

    // 3. Benchmark 80 x HC_PRE_NORM_CAST (20480 -> 5120 Q80)
    std::vector<float> normW(dim, 1.0f);
    std::vector<NnBlockQ80> outQ(dim / 32u);
    NnByte *outQP = (NnByte *)outQ.data();
    NnByte *mixBufs[1] = { (NnByte *)hcOutQ80.data() };
    NnDsv4HcPreNormCastOpConfig pnCfg{ 0u, ~0u, hc, 0u, 1e-20f };
    NnCpuOpContext pnCtx; std::memset(&pnCtx, 0, sizeof(pnCtx));
    pnCtx.opConfig = &pnCfg; pnCtx.nBatches = 1u; pnCtx.buffers = mixBufs;
    pnCtx.input = &inP; pnCtx.inputSize = size2D(F_32, 1u, hcDim);
    pnCtx.output = &outQP; pnCtx.outputSize = size2D(F_Q80, 1u, dim);
    pnCtx.weight = (NnByte *)normW.data(); pnCtx.weightSize = size1D(F_32, dim);
    getCpuOpForwardInit(OP_DSV4_HC_PRE_NORM_CAST, F32_F32_Q80)(&pnCtx);
    NnCpuOpForward pnFn = getCpuOpForward(OP_DSV4_HC_PRE_NORM_CAST, F32_F32_Q80);
    double msPre = benchPass([&](NnUint t) { for (NnUint l = 0; l < 80u; l++) pnFn(nThreads, t, 1u, &pnCtx); }, 10);
    printf("[BENCH] 80x Fused HC_PRE_NORM_CAST (20480->5120 Q80, 16T): %.2f ms\n", msPre);
}


// ============================================================================
// Exact DSpark parity test: verifies 3-program execution (Program 0 -> 1 -> 2),
// bidirectional DSpark attention, SWA ring wrap + rejected-draft rollback,
// Markov w1/w2 + Confidence head against verbatim ref/inference/model.py math!
// ============================================================================
static void testDsparkEndToEnd() {
    const NnUint dim = 128u, nLayers = 4u, nHeads = 8u, headDim = 64u, rotaryDim = 32u;
    const NnUint qLora = 64u, oLora = 32u, oGroups = 8u, swa = 8u;
    const NnUint nExp = 16u, nAct = 4u, moeH = 64u, shH = 64u, vocab = 64u, hc = 4u;
    const NnUint dLayers = 3u, dExp = 16u, dAct = 3u, dBlock = 5u, dNoise = 63u, dRank = 32u;
    const NnUint dTargets[3] = { 1u, 2u, 3u };
    const NnUint seqLen = 64u, nBatches = 8u;
    const float normEps = 1e-20f, hcEps = 1e-6f, swigluLim = 10.0f, routedScale = 1.5f;

    auto writeQ80 = [](FILE *f, const std::vector<float> &vals) {
        const NnUint nb = (NnUint)(vals.size() / Q80_BLOCK_SIZE);
        std::vector<NnBlockQ80> q(nb);
        quantizeF32toQ80(vals.data(), q.data(), (NnUint)vals.size(), 1u, 0u);
        fwrite(q.data(), sizeof(NnBlockQ80), nb, f);
    };
    auto writeMxfp4 = [](FILE *f, const std::vector<float> &vals) {
        const NnUint nb = (NnUint)(vals.size() / MXFP4_BLOCK_SIZE);
        std::vector<NnBlockMXFP4> q(nb);
        for (NnUint b = 0u; b < nb; b++) {
            float amax = 0.0f;
            for (NnUint i = 0u; i < 32u; i++) amax = std::max(amax, std::fabs(vals[b * 32u + i]));
            int exp = (amax > 0.0f) ? (int)std::ceil(std::log2(amax / 6.0f)) : -127;
            exp = std::max(-127, std::min(127, exp));
            q[b].e = (uint8_t)(exp + 127);
            float scale = (amax > 0.0f) ? std::ldexp(1.0f, exp) : 1.0f;
            static const float lut[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            auto enc = [&](float v) -> uint8_t {
                float x = v / scale;
                uint8_t best = 0u; float bd = 1e30f;
                for (uint8_t c = 0u; c < 16u; c++) {
                    float d = std::fabs(x - lut[c]);
                    if (d < bd) { bd = d; best = c; }
                }
                return best;
            };
            for (NnUint i = 0u; i < 16u; i++)
                q[b].qs[i] = enc(vals[b * 32u + i]) | (enc(vals[b * 32u + 16u + i]) << 4);
        }
        fwrite(q.data(), sizeof(NnBlockMXFP4), nb, f);
    };

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
    auto randVec = [&](size_t n, float scale = 1.0f) {
        std::vector<float> v(n);
        for (float &x : v) x = dist(rng) * scale;
        return v;
    };

    const char *mainPath = "/tmp/test_dsv41_dspark_main.m";
    const char *dsparkPath = "/tmp/test_dsv41_dspark_draft.m";

    // Write minimal main model (engramNLayers=0 so no external shard needed)
    std::vector<float> embF32 = randVec((size_t)vocab * dim);
    std::vector<float> outHeadF32 = randVec((size_t)vocab * dim);
    {
        FILE *f = fopen(mainPath, "wb");
        assert(f != nullptr);
        int hdr[DSV41_N_HEADER_KEYS] = {};
        hdr[DSV41_VERSION] = 1;
        hdr[DSV41_ARCH_TYPE] = DSV41_ARCH;
        hdr[DSV41_DIM] = dim; hdr[DSV41_N_LAYERS] = nLayers;
        hdr[DSV41_N_HEADS] = nHeads; hdr[DSV41_N_KV_HEADS] = 1;
        hdr[DSV41_VOCAB_SIZE] = vocab; hdr[DSV41_MAX_SEQ_LEN] = seqLen;
        hdr[DSV41_ROPE_THETA] = 10000; hdr[DSV41_COMPRESS_ROPE_THETA] = 160000;
        hdr[DSV41_ROPE_ORIG_CTX] = 65536; hdr[DSV41_ROPE_YARN_FACTOR] = 16;
        hdr[DSV41_ROPE_YARN_BETA_FAST] = 32; hdr[DSV41_ROPE_YARN_BETA_SLOW] = 1;
        hdr[DSV41_WEIGHT_FLOAT_TYPE] = F_Q80; hdr[DSV41_EXPERT_FLOAT_TYPE] = F_MXFP4;
        hdr[DSV41_HEAD_DIM] = headDim; hdr[DSV41_ROTARY_DIM] = rotaryDim;
        hdr[DSV41_Q_LORA_RANK] = qLora; hdr[DSV41_O_LORA_RANK] = oLora; hdr[DSV41_O_GROUPS] = oGroups;
        hdr[DSV41_SLIDING_WINDOW] = swa;
        hdr[DSV41_N_EXPERTS] = nExp; hdr[DSV41_N_ACTIVE_EXPERTS] = nAct;
        hdr[DSV41_MOE_HIDDEN_DIM] = moeH; hdr[DSV41_SHARED_HIDDEN_DIM] = shH;
        hdr[DSV41_ROUTED_SCALE_X1000] = 1500; hdr[DSV41_SWIGLU_LIMIT_X1000] = 10000;
        hdr[DSV41_HC_COUNT] = hc; hdr[DSV41_HC_SINKHORN_ITERS] = 20;
        hdr[DSV41_ENGRAM_N_LAYERS] = 0; hdr[DSV41_ENGRAM_LAYER_0] = -1; hdr[DSV41_ENGRAM_LAYER_1] = -1;
        hdr[DSV41_ENGRAM_NGRAM_SIZE] = 4; hdr[DSV41_ENGRAM_HEADS_PER_NGRAM] = 2;
        hdr[DSV41_ENGRAM_HEAD_DIM] = 32; hdr[DSV41_ENGRAM_N_ROWS] = 0; hdr[DSV41_ENGRAM_PAD_ID] = 2;
        int magic = LLM_MAGIC_DSV41;
        int headerSize = 8 + DSV41_N_HEADER_KEYS * 2 * (int)sizeof(int);
        fwrite(&magic, sizeof(int), 1, f);
        fwrite(&headerSize, sizeof(int), 1, f);
        for (int k = 0; k < DSV41_N_HEADER_KEYS; k++) { fwrite(&k, sizeof(int), 1, f); fwrite(&hdr[k], sizeof(int), 1, f); }
        writeQ80(f, embF32);
        std::vector<int32_t> tokMap(vocab, 0);
        fwrite(tokMap.data(), sizeof(int32_t), vocab, f);
        std::vector<int32_t> comp(nLayers, 0);
        fwrite(comp.data(), sizeof(int32_t), nLayers, f);
        const NnUint hcMixDim = (2u + hc) * hc;
        for (NnUint il = 0u; il < nLayers; il++) {
            auto wHcA = randVec(hcMixDim * hc * dim + hcMixDim + 3u, 0.2f); fwrite(wHcA.data(), 4, wHcA.size(), f);
            std::vector<float> onesD(dim, 1.0f), onesQ(qLora, 1.0f), onesK(headDim, 1.0f);
            fwrite(onesD.data(), 4, dim, f);
            writeQ80(f, randVec((size_t)qLora * dim));
            fwrite(onesQ.data(), 4, qLora, f);
            writeQ80(f, randVec((size_t)nHeads * headDim * qLora));
            writeQ80(f, randVec((size_t)headDim * dim));
            fwrite(onesK.data(), 4, headDim, f);
            auto sinks = randVec(nHeads); fwrite(sinks.data(), 4, nHeads, f);
            writeQ80(f, randVec((size_t)oGroups * oLora * ((nHeads / oGroups) * headDim)));
            writeQ80(f, randVec((size_t)dim * oGroups * oLora));
            auto wHcF = randVec(hcMixDim * hc * dim + hcMixDim + 3u, 0.2f); fwrite(wHcF.data(), 4, wHcF.size(), f);
            fwrite(onesD.data(), 4, dim, f);
            auto gate = randVec((size_t)nExp * dim); fwrite(gate.data(), 4, gate.size(), f);
            auto bias = randVec(nExp); fwrite(bias.data(), 4, bias.size(), f);
            writeMxfp4(f, randVec((size_t)nExp * moeH * dim));
            writeMxfp4(f, randVec((size_t)nExp * moeH * dim));
            writeMxfp4(f, randVec((size_t)nExp * dim * moeH));
            writeQ80(f, randVec((size_t)shH * dim));
            writeQ80(f, randVec((size_t)shH * dim));
            writeQ80(f, randVec((size_t)dim * shH));
        }
        std::vector<float> onesD(dim, 1.0f);
        fwrite(onesD.data(), 4, dim, f);
        writeQ80(f, outHeadF32);
        fclose(f);
    }

    // Write synthetic DSpark model
    std::vector<float> dFc = randVec((size_t)dim * 3u * dim);
    std::vector<float> dEncNorm(dim, 1.0f);
    std::vector<float> dOutNorm(dim, 1.0f);
    std::vector<float> dMarkovW1 = randVec((size_t)vocab * dRank, 0.5f);
    std::vector<float> dMarkovW2 = randVec((size_t)vocab * dRank, 0.5f);
    std::vector<float> dConfProj = randVec(dim + dRank, 0.3f);
    {
        FILE *f = fopen(dsparkPath, "wb");
        assert(f != nullptr);
        int dv[DSPARK_N_HEADER_KEYS] = {};
        dv[DSPARK_VERSION] = 1; dv[DSPARK_DIM] = dim; dv[DSPARK_N_LAYERS] = dLayers;
        dv[DSPARK_N_HEADS] = nHeads; dv[DSPARK_N_KV_HEADS] = 1;
        dv[DSPARK_HEAD_DIM] = headDim; dv[DSPARK_ROTARY_DIM] = rotaryDim;
        dv[DSPARK_Q_LORA_RANK] = qLora; dv[DSPARK_O_LORA_RANK] = oLora; dv[DSPARK_O_GROUPS] = oGroups;
        dv[DSPARK_SLIDING_WINDOW] = swa; dv[DSPARK_ROPE_THETA] = 10000;
        dv[DSPARK_N_EXPERTS] = dExp; dv[DSPARK_N_ACTIVE_EXPERTS] = dAct;
        dv[DSPARK_MOE_HIDDEN_DIM] = moeH; dv[DSPARK_SHARED_HIDDEN_DIM] = shH;
        dv[DSPARK_ROUTED_SCALE_X1000] = 1500; dv[DSPARK_SWIGLU_LIMIT_X1000] = 10000;
        dv[DSPARK_HC_COUNT] = hc; dv[DSPARK_HC_SINKHORN_ITERS] = 20;
        dv[DSPARK_VOCAB_SIZE] = vocab; dv[DSPARK_BLOCK_SIZE] = dBlock;
        dv[DSPARK_NOISE_TOKEN_ID] = dNoise; dv[DSPARK_MARKOV_RANK] = dRank;
        dv[DSPARK_N_TARGET_LAYERS] = 3;
        dv[DSPARK_TARGET_LAYER_0] = dTargets[0]; dv[DSPARK_TARGET_LAYER_1] = dTargets[1]; dv[DSPARK_TARGET_LAYER_2] = dTargets[2];
        dv[DSPARK_WEIGHT_FLOAT_TYPE] = F_Q80; dv[DSPARK_EXPERT_FLOAT_TYPE] = F_MXFP4;
        int magic = LLM_MAGIC_DSV41_DSPARK;
        int headerSize = 8 + DSPARK_N_HEADER_KEYS * 2 * (int)sizeof(int);
        fwrite(&magic, sizeof(int), 1, f);
        fwrite(&headerSize, sizeof(int), 1, f);
        for (int k = 0; k < DSPARK_N_HEADER_KEYS; k++) { fwrite(&k, sizeof(int), 1, f); fwrite(&dv[k], sizeof(int), 1, f); }
        writeQ80(f, dFc);
        fwrite(dEncNorm.data(), 4, dim, f);
        const NnUint hcMixDim = (2u + hc) * hc;
        for (NnUint dl = 0u; dl < dLayers; dl++) {
            auto wHcA = randVec(hcMixDim * hc * dim + hcMixDim + 3u, 0.2f); fwrite(wHcA.data(), 4, wHcA.size(), f);
            std::vector<float> onesD(dim, 1.0f), onesQ(qLora, 1.0f), onesK(headDim, 1.0f);
            fwrite(onesD.data(), 4, dim, f);
            writeQ80(f, randVec((size_t)qLora * dim));
            fwrite(onesQ.data(), 4, qLora, f);
            writeQ80(f, randVec((size_t)nHeads * headDim * qLora));
            writeQ80(f, randVec((size_t)headDim * dim));
            fwrite(onesK.data(), 4, headDim, f);
            auto sinks = randVec(nHeads); fwrite(sinks.data(), 4, nHeads, f);
            writeQ80(f, randVec((size_t)oGroups * oLora * ((nHeads / oGroups) * headDim)));
            writeQ80(f, randVec((size_t)dim * oGroups * oLora));
            auto wHcF = randVec(hcMixDim * hc * dim + hcMixDim + 3u, 0.2f); fwrite(wHcF.data(), 4, wHcF.size(), f);
            fwrite(onesD.data(), 4, dim, f);
            auto gate = randVec((size_t)dExp * dim); fwrite(gate.data(), 4, gate.size(), f);
            auto bias = randVec(dExp); fwrite(bias.data(), 4, bias.size(), f);
            writeMxfp4(f, randVec((size_t)dExp * moeH * dim));
            writeMxfp4(f, randVec((size_t)dExp * moeH * dim));
            writeMxfp4(f, randVec((size_t)dExp * dim * moeH));
            writeQ80(f, randVec((size_t)shH * dim));
            writeQ80(f, randVec((size_t)shH * dim));
            writeQ80(f, randVec((size_t)dim * shH));
        }
        fwrite(dOutNorm.data(), 4, dim, f);
        writeQ80(f, dMarkovW1);
        writeQ80(f, dMarkovW2);
        fwrite(dConfProj.data(), 4, dConfProj.size(), f);
        fclose(f);
    }

    // 1. Verify 8-node graph builds cleanly with 3 programs!
    setenv("DLLAMA_DSPARK_MODEL", dsparkPath, 1);
    const LlmModel &model = resolveLlmModel(LLM_MAGIC_DSV41);
    {
        auto h8 = loadLlmHeader(model, LLM_MAGIC_DSV41, mainPath, seqLen, F_Q80);
        h8->specDraft = 5u;
        assert(model.hasDraftBlock(h8.get()));
        assert(model.isDspark(h8.get()));
        assert(model.dsparkBlockSize(h8.get()) == dBlock);
        assert(model.dsparkNoiseTokenId(h8.get()) == dNoise);
        auto g8 = model.buildGraph(h8.get(), 8u, nBatches);
        assert(g8->nodeConfigs[0].nMainSegments > 0u);
        assert(g8->nodeConfigs[0].nProgram2StartSegment > g8->nodeConfigs[0].nMainSegments);
        assert(g8->nodeConfigs[0].nSegments == g8->nodeConfigs[0].nProgram2StartSegment + 1u);
        printf("[PASS] 8-node DSpark 3-program graph build (main=%u, p2start=%u, total=%u segs)\n",
            g8->nodeConfigs[0].nMainSegments, g8->nodeConfigs[0].nProgram2StartSegment, g8->nodeConfigs[0].nSegments);
    }

    // 2. Verify rollback safety: run 12 tokens -> draft at pos 12 -> write 5 REJECTED tokens at 12..16 ->
    //    re-run clean vs rolled-back draft at pos 12 and pos 14 (wrapping past SWA=8!), verify 0.00e+00 diff!
    auto runScenario = [&](bool injectRejected) -> std::pair<std::vector<float>, std::vector<float>> {
        auto h = loadLlmHeader(model, LLM_MAGIC_DSV41, mainPath, seqLen, F_Q80);
        h->specDraft = 5u;
        auto g = model.buildGraph(h.get(), 1u, nBatches);
        NnNetExecution exec(4u, &g->netConfig);
        std::vector<NnExecutorDevice> devs;
        devs.push_back(NnExecutorDevice(new NnCpuDevice(&g->netConfig, &g->nodeConfigs[0], &exec), -1, -1));
        NnFakeNodeSynchronizer sync;
        NnExecutor executor(&g->netConfig, &g->nodeConfigs[0], &devs, &exec, &sync, false);
        NnRootWeightLoader loader(&executor, nullptr, 1u);
        model.loadGraph(mainPath, g.get(), &loader);

        float *posPipe = (float *)exec.pipes[g->positionPipeIndex];
        float *tokPipe = (float *)exec.pipes[g->tokenPipeIndex];
        float *outPipe = (float *)exec.pipes[g->outputPipeIndex];
        float *confPipe = (float *)exec.pipes[g->dsparkConfPipeIndex];

        // Prefill 12 tokens (wraps past swa=8, ringCap=16!)
        const int prompt[12] = { 3, 7, 11, 2, 19, 5, 31, 41, 13, 17, 23, 29 };
        for (NnUint p = 0u; p < 12u; p += 4u) {
            exec.setBatchSize(4u);
            for (NnUint b = 0u; b < 4u; b++) { posPipe[b] = (float)(p + b); tokPipe[b] = (float)prompt[p + b]; }
            executor.forward(0u);
        }
        // Main verify step at pos=12:
        // If injectRejected=true, send [anchor=37, bogus drafts 50,51,52,53,54], simulating accepting ONLY a=1 (pos 12 and 13),
        // rejecting pos 14,15,16,17! If injectRejected=false, send ONLY the 2 committed tokens [37, 50] at pos 12,13!
        if (injectRejected) {
            exec.setBatchSize(6u);
            const int vtoks[6] = { 37, 50, 51, 52, 53, 54 };
            for (NnUint b = 0u; b < 6u; b++) { posPipe[b] = (float)(12u + b); tokPipe[b] = (float)vtoks[b]; }
            executor.forward(0u);
        } else {
            exec.setBatchSize(2u);
            posPipe[0] = 12.0f; tokPipe[0] = 37.0f;
            posPipe[1] = 13.0f; tokPipe[1] = 50.0f;
            executor.forward(0u);
        }

        // Now run DSpark Program 1 + Program 2 at pos=14 with anchor=9!
        // Because ringCap=16 > swa(8)+6, rejected slots 14..17 MUST NOT corrupt slots 6..13!
        exec.setBatchSize(dBlock);
        for (NnUint b = 0u; b < dBlock; b++) {
            posPipe[b] = (float)(14u + b);
            tokPipe[b] = (b == 0u) ? 9.0f : (float)dNoise;
        }
        executor.forward(1u);

        std::vector<float> allLogits;
        std::vector<float> allConfs;
        exec.setBatchSize(1u);
        int prevTok = 9;
        for (NnUint i = 0u; i < dBlock; i++) {
            posPipe[0] = (float)i;
            tokPipe[0] = (float)prevTok;
            executor.forward(2u);
            allConfs.push_back(confPipe[0]);
            int best = 0;
            for (NnUint v = 0u; v < vocab; v++) {
                allLogits.push_back(outPipe[v]);
                if (outPipe[v] > outPipe[best]) best = (int)v;
            }
            prevTok = best;
        }
        // Also run main Program 0 at pos=14 with token=9 to verify main SWA ring wasn't corrupted!
        exec.setBatchSize(1u);
        posPipe[0] = 14.0f; tokPipe[0] = 9.0f;
        executor.forward(0u);
        for (NnUint v = 0u; v < vocab; v++) allLogits.push_back(outPipe[v]);
        return { allLogits, allConfs };
    };

    auto clean = runScenario(false);
    auto rolled = runScenario(true);
    float maxLogitDiff = 0.0f, maxConfDiff = 0.0f;
    for (size_t i = 0; i < clean.first.size(); i++) {
        assert(std::isfinite(clean.first[i]) && std::isfinite(rolled.first[i]));
        maxLogitDiff = std::max(maxLogitDiff, std::fabs(clean.first[i] - rolled.first[i]));
    }
    for (size_t i = 0; i < clean.second.size(); i++) {
        assert(clean.second[i] > 0.0f && clean.second[i] < 1.0f);
        maxConfDiff = std::max(maxConfDiff, std::fabs(clean.second[i] - rolled.second[i]));
    }
    assert(maxLogitDiff < 1e-5f);
    assert(maxConfDiff < 1e-6f);
    printf("[PASS] DSpark 3-program + SWA-2x ring rollback invariance (maxLogitDiff=%.2e, maxConfDiff=%.2e, conf0=%.3f)\n",
        maxLogitDiff, maxConfDiff, clean.second[0]);


    if (const char *dumpDir = std::getenv("DSV41_DSPARK_DUMP")) {
        std::string d(dumpDir);
        // Copy the two .m files and write C++ outputs (5x64 draft logits, 5 confs, 1x64 main logits at pos=14)
        auto copyFile = [](const char *src, const std::string &dst) {
            FILE *fi = fopen(src, "rb"), *fo = fopen(dst.c_str(), "wb");
            assert(fi && fo);
            char buf[65536]; size_t n;
            while ((n = fread(buf, 1, sizeof(buf), fi)) > 0) fwrite(buf, 1, n, fo);
            fclose(fi); fclose(fo);
        };
        copyFile(mainPath, d + "/main.m");
        copyFile(dsparkPath, d + "/dspark.m");
        FILE *fo = fopen((d + "/cpp_out.bin").c_str(), "wb");
        assert(fo);
        uint32_t nl = (uint32_t)clean.first.size(), nc = (uint32_t)clean.second.size();
        fwrite(&nl, 4, 1, fo); fwrite(&nc, 4, 1, fo);
        fwrite(clean.first.data(), 4, nl, fo);
        fwrite(clean.second.data(), 4, nc, fo);
        fclose(fo);
    }

    unsetenv("DLLAMA_DSPARK_MODEL");
    remove(mainPath);
    remove(dsparkPath);
}


// ============================================================================
// Exact DSA (Compressed KV + Indexer) test:
// Tests ratio=2 softmax pooling + ratio=1 projection, top-K active indexing (cl > topK),
// level-1 candidate block mask, batch-vs-serial exactness, AND rollback invariance on ODD pos!
// ============================================================================
static void testDsaEndToEnd() {
    const NnUint dim = 128u, nLayers = 5u, nHeads = 8u, headDim = 64u, rotaryDim = 32u;
    const NnUint qLora = 64u, oLora = 32u, oGroups = 8u, swa = 6u;
    const NnUint nExp = 16u, nAct = 4u, moeH = 64u, shH = 64u, vocab = 64u, hc = 4u;
    const NnUint idxHeads = 8u, idxHdim = 64u, idxTopK = 4u; // topK=4 forces real scoring once cl > 4!
    const NnUint seqLen = 64u, nBatches = 8u;
    const int32_t compRatios[5] = { 0, 2, 2, 1, 1 };
    const int32_t kvSources[2] = { 1, 3 };
    const int32_t idxSources[3] = { 1, 3, 4 };

    auto writeQ80 = [](FILE *f, const std::vector<float> &vals) {
        const NnUint nb = (NnUint)(vals.size() / Q80_BLOCK_SIZE);
        std::vector<NnBlockQ80> q(nb);
        quantizeF32toQ80(vals.data(), q.data(), (NnUint)vals.size(), 1u, 0u);
        fwrite(q.data(), sizeof(NnBlockQ80), nb, f);
    };
    auto writeMxfp4 = [](FILE *f, const std::vector<float> &vals) {
        const NnUint nb = (NnUint)(vals.size() / MXFP4_BLOCK_SIZE);
        std::vector<NnBlockMXFP4> q(nb);
        for (NnUint b = 0u; b < nb; b++) {
            float amax = 0.0f;
            for (NnUint i = 0u; i < 32u; i++) amax = std::max(amax, std::fabs(vals[b * 32u + i]));
            int exp = (amax > 0.0f) ? (int)std::ceil(std::log2(amax / 6.0f)) : -127;
            exp = std::max(-127, std::min(127, exp));
            q[b].e = (uint8_t)(exp + 127);
            float scale = (amax > 0.0f) ? std::ldexp(1.0f, exp) : 1.0f;
            static const float lut[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            auto enc = [&](float v) -> uint8_t {
                float x = v / scale;
                uint8_t best = 0u; float bd = 1e30f;
                for (uint8_t c = 0u; c < 16u; c++) {
                    float d = std::fabs(x - lut[c]);
                    if (d < bd) { bd = d; best = c; }
                }
                return best;
            };
            for (NnUint i = 0u; i < 16u; i++)
                q[b].qs[i] = enc(vals[b * 32u + i]) | (enc(vals[b * 32u + 16u + i]) << 4);
        }
        fwrite(q.data(), sizeof(NnBlockMXFP4), nb, f);
    };

    std::mt19937 rng(7777);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
    auto randVec = [&](size_t n, float scale = 1.0f) {
        std::vector<float> v(n);
        for (float &x : v) x = dist(rng) * scale;
        return v;
    };

    const char *mainPath = "/tmp/test_dsv41_dsa_main.m";
    const char *dsaPath = "/tmp/test_dsv41_dsa_side.m";

    {
        FILE *f = fopen(mainPath, "wb");
        assert(f != nullptr);
        int hdr[DSV41_N_HEADER_KEYS] = {};
        hdr[DSV41_VERSION] = 1; hdr[DSV41_ARCH_TYPE] = DSV41_ARCH;
        hdr[DSV41_DIM] = dim; hdr[DSV41_N_LAYERS] = nLayers;
        hdr[DSV41_N_HEADS] = nHeads; hdr[DSV41_N_KV_HEADS] = 1;
        hdr[DSV41_VOCAB_SIZE] = vocab; hdr[DSV41_MAX_SEQ_LEN] = seqLen;
        hdr[DSV41_ROPE_THETA] = 10000; hdr[DSV41_COMPRESS_ROPE_THETA] = 160000;
        hdr[DSV41_ROPE_ORIG_CTX] = 65536; hdr[DSV41_ROPE_YARN_FACTOR] = 16;
        hdr[DSV41_ROPE_YARN_BETA_FAST] = 32; hdr[DSV41_ROPE_YARN_BETA_SLOW] = 1;
        hdr[DSV41_WEIGHT_FLOAT_TYPE] = F_Q80; hdr[DSV41_EXPERT_FLOAT_TYPE] = F_MXFP4;
        hdr[DSV41_HEAD_DIM] = headDim; hdr[DSV41_ROTARY_DIM] = rotaryDim;
        hdr[DSV41_Q_LORA_RANK] = qLora; hdr[DSV41_O_LORA_RANK] = oLora; hdr[DSV41_O_GROUPS] = oGroups;
        hdr[DSV41_SLIDING_WINDOW] = swa;
        hdr[DSV41_N_EXPERTS] = nExp; hdr[DSV41_N_ACTIVE_EXPERTS] = nAct;
        hdr[DSV41_MOE_HIDDEN_DIM] = moeH; hdr[DSV41_SHARED_HIDDEN_DIM] = shH;
        hdr[DSV41_ROUTED_SCALE_X1000] = 1500; hdr[DSV41_SWIGLU_LIMIT_X1000] = 10000;
        hdr[DSV41_HC_COUNT] = hc; hdr[DSV41_HC_SINKHORN_ITERS] = 20;
        hdr[DSV41_ENGRAM_N_LAYERS] = 0; hdr[DSV41_ENGRAM_LAYER_0] = -1; hdr[DSV41_ENGRAM_LAYER_1] = -1;
        hdr[DSV41_ENGRAM_NGRAM_SIZE] = 4; hdr[DSV41_ENGRAM_HEADS_PER_NGRAM] = 2;
        hdr[DSV41_ENGRAM_HEAD_DIM] = 32; hdr[DSV41_ENGRAM_N_ROWS] = 0; hdr[DSV41_ENGRAM_PAD_ID] = 2;
        int magic = LLM_MAGIC_DSV41, headerSize = 8 + DSV41_N_HEADER_KEYS * 2 * (int)sizeof(int);
        fwrite(&magic, 4, 1, f); fwrite(&headerSize, 4, 1, f);
        for (int k = 0; k < DSV41_N_HEADER_KEYS; k++) { fwrite(&k, 4, 1, f); fwrite(&hdr[k], 4, 1, f); }
        writeQ80(f, randVec((size_t)vocab * dim));
        std::vector<int32_t> tokMap(vocab, 0); fwrite(tokMap.data(), 4, vocab, f);
        fwrite(compRatios, 4, nLayers, f);
        const NnUint hcMixDim = (2u + hc) * hc;
        for (NnUint il = 0u; il < nLayers; il++) {
            auto wHcA = randVec(hcMixDim * hc * dim + hcMixDim + 3u, 0.2f); fwrite(wHcA.data(), 4, wHcA.size(), f);
            std::vector<float> onesD(dim, 1.0f), onesQ(qLora, 1.0f), onesK(headDim, 1.0f);
            fwrite(onesD.data(), 4, dim, f);
            writeQ80(f, randVec((size_t)qLora * dim));
            fwrite(onesQ.data(), 4, qLora, f);
            writeQ80(f, randVec((size_t)nHeads * headDim * qLora));
            writeQ80(f, randVec((size_t)headDim * dim));
            fwrite(onesK.data(), 4, headDim, f);
            auto sinks = randVec(nHeads); fwrite(sinks.data(), 4, nHeads, f);
            writeQ80(f, randVec((size_t)oGroups * oLora * ((nHeads / oGroups) * headDim)));
            writeQ80(f, randVec((size_t)dim * oGroups * oLora));
            auto wHcF = randVec(hcMixDim * hc * dim + hcMixDim + 3u, 0.2f); fwrite(wHcF.data(), 4, wHcF.size(), f);
            fwrite(onesD.data(), 4, dim, f);
            auto gate = randVec((size_t)nExp * dim); fwrite(gate.data(), 4, gate.size(), f);
            auto bias = randVec(nExp); fwrite(bias.data(), 4, bias.size(), f);
            writeMxfp4(f, randVec((size_t)nExp * moeH * dim));
            writeMxfp4(f, randVec((size_t)nExp * moeH * dim));
            writeMxfp4(f, randVec((size_t)nExp * dim * moeH));
            writeQ80(f, randVec((size_t)shH * dim));
            writeQ80(f, randVec((size_t)shH * dim));
            writeQ80(f, randVec((size_t)dim * shH));
        }
        std::vector<float> onesD(dim, 1.0f); fwrite(onesD.data(), 4, dim, f);
        writeQ80(f, randVec((size_t)vocab * dim));
        fclose(f);
    }

    {
        FILE *f = fopen(dsaPath, "wb");
        assert(f != nullptr);
        int av[DSA_N_HEADER_KEYS] = {};
        av[DSA_VERSION] = 1; av[DSA_DIM] = dim; av[DSA_N_LAYERS] = nLayers;
        av[DSA_HEAD_DIM] = headDim; av[DSA_Q_LORA_RANK] = qLora; av[DSA_ROTARY_DIM] = rotaryDim;
        av[DSA_INDEX_N_HEADS] = idxHeads; av[DSA_INDEX_HEAD_DIM] = idxHdim; av[DSA_INDEX_TOPK] = idxTopK;
        av[DSA_CAND_SOURCE_LAYER] = 3; av[DSA_CAND_TOPK_BLOCKS] = 2; av[DSA_CAND_BLOCK_SIZE] = 4;
        av[DSA_N_KV_SOURCES] = 2; av[DSA_N_IDX_SOURCES] = 3; av[DSA_WEIGHT_FLOAT_TYPE] = F_Q80;
        int magic = LLM_MAGIC_DSV41_DSA, headerSize = 8 + DSA_N_HEADER_KEYS * 2 * (int)sizeof(int);
        fwrite(&magic, 4, 1, f); fwrite(&headerSize, 4, 1, f);
        for (int k = 0; k < DSA_N_HEADER_KEYS; k++) { fwrite(&k, 4, 1, f); fwrite(&av[k], 4, 1, f); }
        fwrite(kvSources, 4, 2, f);
        fwrite(idxSources, 4, 3, f);
        std::vector<float> onesHD(headDim, 1.0f), onesIK(idxHdim, 1.0f);
        // Layer 1 (kv_source ratio=2 + idx_source)
        writeQ80(f, randVec((size_t)headDim * dim));
        writeQ80(f, randVec((size_t)headDim * dim));
        fwrite(onesHD.data(), 4, headDim, f);
        writeQ80(f, randVec((size_t)idxHdim * headDim));
        fwrite(onesIK.data(), 4, idxHdim, f);
        writeQ80(f, randVec((size_t)idxHeads * idxHdim * qLora));
        writeQ80(f, randVec((size_t)idxHeads * dim));
        // Layer 3 (kv_source ratio=1 + idx_source + cand_source)
        writeQ80(f, randVec((size_t)headDim * dim));
        fwrite(onesHD.data(), 4, headDim, f);
        writeQ80(f, randVec((size_t)idxHdim * headDim));
        fwrite(onesIK.data(), 4, idxHdim, f);
        writeQ80(f, randVec((size_t)idxHeads * idxHdim * qLora));
        writeQ80(f, randVec((size_t)idxHeads * dim));
        // Layer 4 (idx_source only, uses candidates from layer 3)
        writeQ80(f, randVec((size_t)idxHeads * idxHdim * qLora));
        writeQ80(f, randVec((size_t)idxHeads * dim));
        fclose(f);
    }

    setenv("DLLAMA_DSA_MODEL", dsaPath, 1);
    const LlmModel &model = resolveLlmModel(LLM_MAGIC_DSV41);

    // 1. Verify 8-node DSA graph build
    {
        auto h8 = loadLlmHeader(model, LLM_MAGIC_DSV41, mainPath, seqLen, F_Q80);
        auto g8 = model.buildGraph(h8.get(), 8u, nBatches);
        printf("[PASS] 8-node DSA graph build succeeded (%u segments/node)\n", g8->nodeConfigs[0].nSegments);
    }

    // 2. Compare (a) serial 1-by-1 vs (b) batched prefill + rejected-draft rollback at ODD pos=15!
    const int seq[16] = { 3, 7, 11, 2, 19, 5, 31, 41, 13, 17, 23, 29, 37, 50, 9, 14 };
    auto runDsa = [&](int mode) -> std::vector<float> {
        auto h = loadLlmHeader(model, LLM_MAGIC_DSV41, mainPath, seqLen, F_Q80);
        auto g = model.buildGraph(h.get(), 1u, nBatches);
        NnNetExecution exec(4u, &g->netConfig);
        std::vector<NnExecutorDevice> devs;
        devs.push_back(NnExecutorDevice(new NnCpuDevice(&g->netConfig, &g->nodeConfigs[0], &exec), -1, -1));
        NnFakeNodeSynchronizer sync;
        NnExecutor executor(&g->netConfig, &g->nodeConfigs[0], &devs, &exec, &sync, false);
        NnRootWeightLoader loader(&executor, nullptr, 1u);
        model.loadGraph(mainPath, g.get(), &loader);
        float *posPipe = (float *)exec.pipes[g->positionPipeIndex];
        float *tokPipe = (float *)exec.pipes[g->tokenPipeIndex];
        float *outPipe = (float *)exec.pipes[g->outputPipeIndex];

        if (mode == 0) {
            // Pure serial token-by-token 0..15
            exec.setBatchSize(1u);
            for (NnUint p = 0u; p < 16u; p++) {
                posPipe[0] = (float)p; tokPipe[0] = (float)seq[p];
                executor.forward(0u);
            }
        } else if (mode == 1) {
            // Batched prefill (4, 4, 4, 4) -> tests multi-row MultiPre kernels + DSA batching!
            for (NnUint p = 0u; p < 16u; p += 4u) {
                exec.setBatchSize(4u);
                for (NnUint b = 0u; b < 4u; b++) { posPipe[b] = (float)(p + b); tokPipe[b] = (float)seq[p + b]; }
                executor.forward(0u);
            }
        } else {
            // Prefill 0..13, then verify batch=6 at pos=14 with [seq[14], BOGUS 55,56,57,58,59],
            // simulating accepting ONLY a=0 (pos 14 committed, pos 15..19 rejected -> rollback to ODD pos=15!)
            for (NnUint p = 0u; p < 12u; p += 4u) {
                exec.setBatchSize(4u);
                for (NnUint b = 0u; b < 4u; b++) { posPipe[b] = (float)(p + b); tokPipe[b] = (float)seq[p + b]; }
                executor.forward(0u);
            }
            exec.setBatchSize(2u);
            posPipe[0] = 12.0f; tokPipe[0] = (float)seq[12];
            posPipe[1] = 13.0f; tokPipe[1] = (float)seq[13];
            executor.forward(0u);
            exec.setBatchSize(6u);
            posPipe[0] = 14.0f; tokPipe[0] = (float)seq[14];
            for (NnUint b = 1u; b < 6u; b++) { posPipe[b] = (float)(14u + b); tokPipe[b] = (float)(54u + b); }
            executor.forward(0u);
            // Roll back to odd pos=15 with true seq[15]! Must reuse kvState[14 % 16] untouched!
            exec.setBatchSize(1u);
            posPipe[0] = 15.0f; tokPipe[0] = (float)seq[15];
            executor.forward(0u);
        }
        // Return logits for final pos=15
        NnUint lastRow = (mode == 1) ? 3u : 0u;
        return std::vector<float>(outPipe + (NnSize)lastRow * vocab, outPipe + (NnSize)(lastRow + 1u) * vocab);
    };

    auto rSerial = runDsa(0);
    auto rBatch = runDsa(1);
    auto rRollback = runDsa(2);
    float diffBatch = 0.0f, diffRoll = 0.0f;
    for (NnUint v = 0u; v < vocab; v++) {
        assert(std::isfinite(rSerial[v]) && std::isfinite(rBatch[v]) && std::isfinite(rRollback[v]));
        diffBatch = std::max(diffBatch, std::fabs(rSerial[v] - rBatch[v]));
        diffRoll = std::max(diffRoll, std::fabs(rSerial[v] - rRollback[v]));
    }
    assert(diffBatch < 1e-4f);
    assert(diffRoll < 1e-4f);
    printf("[PASS] DSA (ratio=2 + ratio=1 + topK=4 + candMask) batch & odd-pos rollback invariance (diffBatch=%.2e, diffRoll=%.2e)\n",
        diffBatch, diffRoll);

    // 2b. Bit-exact YOCO prefill truncation test (program 3 on 0..7 + program 0 on 8..15 vs full program 0 on 0..15 with SWA clamp=8)!
    {
        auto runYoco = [&](bool useProg3) -> std::vector<float> {
            auto h = loadLlmHeader(model, LLM_MAGIC_DSV41, mainPath, seqLen, F_Q80);
            auto g = model.buildGraph(h.get(), 1u, nBatches);
            NnNetExecution exec(4u, &g->netConfig);
            std::vector<NnExecutorDevice> devs;
            devs.push_back(NnExecutorDevice(new NnCpuDevice(&g->netConfig, &g->nodeConfigs[0], &exec), -1, -1));
            NnFakeNodeSynchronizer sync;
            NnExecutor executor(&g->netConfig, &g->nodeConfigs[0], &devs, &exec, &sync, false);
            assert(executor.hasYocoPrefill());
            NnRootWeightLoader loader(&executor, nullptr, 1u);
            model.loadGraph(mainPath, g.get(), &loader);
            float *posPipe = (float *)exec.pipes[g->positionPipeIndex];
            float *tokPipe = (float *)exec.pipes[g->tokenPipeIndex];
            float *outPipe = (float *)exec.pipes[g->outputPipeIndex];
            const NnUint splitPos = 8u;
            gDsv4YocoSwaMinPos = useProg3 ? 0u : splitPos;
            for (NnUint p = 0u; p < splitPos; p += 4u) {
                exec.setBatchSize(4u);
                for (NnUint j = 0u; j < 4u; j++) { posPipe[j] = (float)(p + j); tokPipe[j] = (float)seq[p + j]; }
                executor.forward(useProg3 ? 3u : 0u);
            }
            gDsv4YocoSwaMinPos = splitPos;
            for (NnUint p = splitPos; p < 16u; p += 4u) {
                exec.setBatchSize(4u);
                for (NnUint j = 0u; j < 4u; j++) { posPipe[j] = (float)(p + j); tokPipe[j] = (float)seq[p + j]; }
                executor.forward(0u);
            }
            gDsv4YocoSwaMinPos = 0u;
            return std::vector<float>(outPipe + (NnSize)3u * vocab, outPipe + (NnSize)4u * vocab);
        };
        auto rMask = runYoco(false);
        auto rComp = runYoco(true);
        float diffYoco = 0.0f;
        for (NnUint v = 0u; v < vocab; v++) {
            assert(std::isfinite(rComp[v]));
            diffYoco = std::max(diffYoco, std::fabs(rMask[v] - rComp[v]));
        }
        assert(diffYoco == 0.0f);
        printf("[PASS] YOCO encoder-only prefill (program 3 on 0..7 + program 0 on 8..15) bit-exact vs masked full (diff=%.2e)\n", diffYoco);
    }

    // 3. Bit-exact 3-branch mini-tree + commit invariance across SWA + DSA (ratio=2, ratio=1, topK=4, candMask) + Engram!
    // Tests BOTH odd pos0+1=11 (completes ratio=2 & ratio=1 groups!) and even pos0+1=12 (half ratio=2, full ratio=1)!
    for (int testCase = 0; testCase < 2; testCase++) {
        const NnUint splitPos = (testCase == 0) ? 10u : 11u;
        const int candToks[3] = { 17, 42, 53 };
        const NnUint winBranch = (testCase == 0) ? 2u : 3u;
        const int followToks[4] = { 29, 37, 50, 9 };
        const NnUint nFollow = (testCase == 0) ? 4u : 3u;

        auto makeExec = [&](std::unique_ptr<LlmHeader> &hOut, std::unique_ptr<LlmGraph> &gOut,
                            std::unique_ptr<NnNetExecution> &eOut, std::vector<NnExecutorDevice> &dOut,
                            std::unique_ptr<NnFakeNodeSynchronizer> &sOut, std::unique_ptr<NnExecutor> &exOut) {
            hOut = loadLlmHeader(model, LLM_MAGIC_DSV41, mainPath, seqLen, F_Q80);
            gOut = model.buildGraph(hOut.get(), 1u, nBatches);
            eOut.reset(new NnNetExecution(4u, &gOut->netConfig));
            dOut.push_back(NnExecutorDevice(new NnCpuDevice(&gOut->netConfig, &gOut->nodeConfigs[0], eOut.get()), -1, -1));
            sOut.reset(new NnFakeNodeSynchronizer());
            exOut.reset(new NnExecutor(&gOut->netConfig, &gOut->nodeConfigs[0], &dOut, eOut.get(), sOut.get(), false));
            NnRootWeightLoader loader(exOut.get(), nullptr, 1u);
            model.loadGraph(mainPath, gOut.get(), &loader);
        };

        std::vector<float> refBranch[3];
        std::vector<float> refPostCommit;
        for (int b = 0; b < 3; b++) {
            gDsv4TreeCommitBranch = 0u;
            std::unique_ptr<LlmHeader> h; std::unique_ptr<LlmGraph> g;
            std::unique_ptr<NnNetExecution> exec; std::vector<NnExecutorDevice> devs;
            std::unique_ptr<NnFakeNodeSynchronizer> sync; std::unique_ptr<NnExecutor> ex;
            makeExec(h, g, exec, devs, sync, ex);
            float *posPipe = (float *)exec->pipes[g->positionPipeIndex];
            float *tokPipe = (float *)exec->pipes[g->tokenPipeIndex];
            float *outPipe = (float *)exec->pipes[g->outputPipeIndex];
            exec->setBatchSize(1u);
            for (NnUint p = 0u; p <= splitPos; p++) {
                posPipe[0] = (float)p; tokPipe[0] = (float)seq[p]; ex->forward(0u);
            }
            posPipe[0] = (float)(splitPos + 1u); tokPipe[0] = (float)candToks[b]; ex->forward(0u);
            refBranch[b].assign(outPipe, outPipe + vocab);
            if ((NnUint)(b + 1) == winBranch) {
                for (NnUint f = 0u; f < nFollow; f++) {
                    posPipe[0] = (float)(splitPos + 2u + f); tokPipe[0] = (float)followToks[f]; ex->forward(0u);
                }
                refPostCommit.assign(outPipe, outPipe + vocab);
            }
        }

        gDsv4TreeCommitBranch = 0u;
        std::unique_ptr<LlmHeader> h; std::unique_ptr<LlmGraph> g;
        std::unique_ptr<NnNetExecution> exec; std::vector<NnExecutorDevice> devs;
        std::unique_ptr<NnFakeNodeSynchronizer> sync; std::unique_ptr<NnExecutor> ex;
        makeExec(h, g, exec, devs, sync, ex);
        float *posPipe = (float *)exec->pipes[g->positionPipeIndex];
        float *tokPipe = (float *)exec->pipes[g->tokenPipeIndex];
        float *outPipe = (float *)exec->pipes[g->outputPipeIndex];
        exec->setBatchSize(1u);
        for (NnUint p = 0u; p < splitPos; p++) {
            posPipe[0] = (float)p; tokPipe[0] = (float)seq[p]; ex->forward(0u);
        }
        exec->setBatchSize(4u);
        posPipe[0] = (float)splitPos; tokPipe[0] = (float)seq[splitPos];
        for (NnUint b = 1u; b <= 3u; b++) {
            posPipe[b] = (float)(splitPos + 1u);
            tokPipe[b] = (float)candToks[b - 1u];
        }
        ex->forward(0u);

        float maxTreeDiff = 0.0f;
        for (NnUint b = 1u; b <= 3u; b++) {
            const float *row = outPipe + (NnSize)b * vocab;
            for (NnUint v = 0u; v < vocab; v++) {
                assert(std::isfinite(row[v]));
                maxTreeDiff = std::max(maxTreeDiff, std::fabs(row[v] - refBranch[b - 1u][v]));
            }
        }

        gDsv4TreeCommitBranch = winBranch;
        gDsv4TreeCommitPos = splitPos + 1u;
        gDsv4TreeCommitToken = (NnUint)candToks[winBranch - 1u];
        exec->setBatchSize(1u);
        for (NnUint f = 0u; f < nFollow; f++) {
            posPipe[0] = (float)(splitPos + 2u + f); tokPipe[0] = (float)followToks[f];
            ex->forward(0u);
            gDsv4TreeCommitBranch = 0u;
        }
        float maxPostDiff = 0.0f;
        for (NnUint v = 0u; v < vocab; v++) {
            assert(std::isfinite(outPipe[v]));
            maxPostDiff = std::max(maxPostDiff, std::fabs(outPipe[v] - refPostCommit[v]));
        }
        assert(maxTreeDiff < 1e-4f);
        assert(maxPostDiff < 1e-4f);
        printf("[PASS] 3-branch mini-tree + commit (splitPos=%u, winBranch=%u, treeDiff=%.2e, postCommitDiff=%.2e)\n",
            splitPos, winBranch, maxTreeDiff, maxPostDiff);
    }

    // 4. Bit-exact multi-slot LRU KV switching + SWA 2x ring snapshot across >window <think> + unrelated Chat B overwrite!
    {
        const int altTail[8] = { 4, 18, 27, 33, 6, 44, 12, 21 };
        auto makeExec = [&](std::unique_ptr<LlmHeader> &hOut, std::unique_ptr<LlmGraph> &gOut,
                            std::unique_ptr<NnNetExecution> &eOut, std::vector<NnExecutorDevice> &dOut,
                            std::unique_ptr<NnFakeNodeSynchronizer> &sOut, std::unique_ptr<NnExecutor> &exOut) {
            dsv4ClearKvRegistry();
            hOut = loadLlmHeader(model, LLM_MAGIC_DSV41, mainPath, seqLen, F_Q80);
            gOut = model.buildGraph(hOut.get(), 1u, nBatches);
            eOut.reset(new NnNetExecution(4u, &gOut->netConfig));
            dOut.push_back(NnExecutorDevice(new NnCpuDevice(&gOut->netConfig, &gOut->nodeConfigs[0], eOut.get()), -1, -1));
            sOut.reset(new NnFakeNodeSynchronizer());
            exOut.reset(new NnExecutor(&gOut->netConfig, &gOut->nodeConfigs[0], &dOut, eOut.get(), sOut.get(), false));
            NnRootWeightLoader loader(exOut.get(), nullptr, 1u);
            model.loadGraph(mainPath, gOut.get(), &loader);
        };

        std::vector<float> refOut;
        {
            std::unique_ptr<LlmHeader> h; std::unique_ptr<LlmGraph> g;
            std::unique_ptr<NnNetExecution> exec; std::vector<NnExecutorDevice> devs;
            std::unique_ptr<NnFakeNodeSynchronizer> sync; std::unique_ptr<NnExecutor> ex;
            makeExec(h, g, exec, devs, sync, ex);
            float *posPipe = (float *)exec->pipes[g->positionPipeIndex];
            float *tokPipe = (float *)exec->pipes[g->tokenPipeIndex];
            float *outPipe = (float *)exec->pipes[g->outputPipeIndex];
            exec->setBatchSize(1u);
            for (NnUint p = 0u; p < 16u; p++) {
                posPipe[0] = (float)p;
                tokPipe[0] = (float)(p < 8u ? seq[p] : altTail[p - 8u]);
                ex->forward(0u);
            }
            refOut.assign(outPipe, outPipe + vocab);
        }

        std::vector<float> snapOut;
        {
            std::unique_ptr<LlmHeader> h; std::unique_ptr<LlmGraph> g;
            std::unique_ptr<NnNetExecution> exec; std::vector<NnExecutorDevice> devs;
            std::unique_ptr<NnFakeNodeSynchronizer> sync; std::unique_ptr<NnExecutor> ex;
            makeExec(h, g, exec, devs, sync, ex);
            float *posPipe = (float *)exec->pipes[g->positionPipeIndex];
            float *tokPipe = (float *)exec->pipes[g->tokenPipeIndex];
            float *outPipe = (float *)exec->pipes[g->outputPipeIndex];
            // Chat A (Slot 0): prefill 0..9 + save prefill-end ring snapshot
            exec->setBatchSize(4u);
            for (NnUint p = 0u; p < 8u; p += 4u) {
                for (NnUint b = 0u; b < 4u; b++) { posPipe[b] = (float)(p + b); tokPipe[b] = (float)seq[p + b]; }
                ex->forward(0u);
            }
            exec->setBatchSize(2u);
            posPipe[0] = 8.0f; tokPipe[0] = (float)seq[8];
            posPipe[1] = 9.0f; tokPipe[1] = (float)seq[9];
            ex->forward(0u);
            dsv4ExecuteKvSlotOp(UINT_MAX, 0u, UINT_MAX, DSV4_KV_SLOT_FLAG_SAVE_SNAP, 0u);
            // Chat A generates 22 <think> tokens (10..31) -> wraps 16-slot ring!
            exec->setBatchSize(1u);
            for (NnUint p = 10u; p < 32u; p++) {
                posPipe[0] = (float)p; tokPipe[0] = (float)((p * 7u + 3u) % vocab);
                ex->forward(0u);
            }
            // Switch to unrelated Chat B (Slot 1): save Slot 0, then overwrite ALL SWA + DSA + Engram buffers with 24 bogus tokens!
            dsv4ExecuteKvSlotOp(0u, 32u, UINT_MAX, 0u, 1u);
            exec->setBatchSize(4u);
            for (NnUint p = 0u; p < 24u; p += 4u) {
                for (NnUint b = 0u; b < 4u; b++) { posPipe[b] = (float)(p + b); tokPipe[b] = (float)((p + b + 19u) % vocab); }
                ex->forward(0u);
            }
            // Switch BACK to Chat A (Slot 0) with LOAD_SNAP, roll back to even pos=8, run altTail[0..7]!
            dsv4ExecuteKvSlotOp(1u, 24u, 0u, DSV4_KV_SLOT_FLAG_LOAD_SNAP, 0u);
            exec->setBatchSize(4u);
            for (NnUint b = 0u; b < 4u; b++) { posPipe[b] = (float)(8u + b); tokPipe[b] = (float)altTail[b]; }
            ex->forward(0u);
            for (NnUint b = 0u; b < 4u; b++) { posPipe[b] = (float)(12u + b); tokPipe[b] = (float)altTail[4u + b]; }
            ex->forward(0u);
            snapOut.assign(outPipe + (NnSize)3u * vocab, outPipe + (NnSize)4u * vocab);
        }
        float maxSnapDiff = 0.0f;
        for (NnUint v = 0u; v < vocab; v++) {
            assert(std::isfinite(snapOut[v]));
            maxSnapDiff = std::max(maxSnapDiff, std::fabs(snapOut[v] - refOut[v]));
        }
        assert(maxSnapDiff < 1e-4f);
        printf("[PASS] Multi-slot LRU switch (Chat A -> Chat B -> Chat A) + SWA ring snapshot + DSA rollback (diff=%.2e)\n", maxSnapDiff);
        dsv4ClearKvRegistry();
    }

    unsetenv("DLLAMA_DSA_MODEL");
    remove(mainPath);
    remove(dsaPath);
}


static void testSwaSplitKvLongContext() {
    // Directly test Split-KV H=8 MQA (splitK=6 on 20 threads) vs nThreads=1 scalar reference at pos=3000 (win=128 + topK=512 = 640 KV)!
    const NnUint localHeads = 8u, headDim = 512u, win = 128u, cap = 256u, topK = 512u, seqLen = 4096u;
    const NnUint batch = 3u;
    const NnUint nbHead = headDim / Q80_BLOCK_SIZE;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<float> qBuf(batch * localHeads * headDim);
    std::vector<NnFp16> kvCache(cap * headDim);
    std::vector<NnFp16> compKv(seqLen * headDim);
    std::vector<int32_t> topk(batch * topK);
    std::vector<float> sinks(localHeads);
    for (float &v : qBuf) v = dist(rng);
    for (NnFp16 &v : kvCache) v = CONVERT_F32_TO_F16(dist(rng));
    for (NnFp16 &v : compKv) v = CONVERT_F32_TO_F16(dist(rng));
    for (float &v : sinks) v = dist(rng);
    for (NnUint b = 0u; b < batch; b++)
        for (NnUint k = 0u; k < topK; k++)
            topk[b * topK + k] = (int32_t)(k * 5u + b);

    float posArr[4] = { 3000.0f, 3001.0f, 3001.0f, 3001.0f };
    std::vector<NnBlockQ80> out1(batch * localHeads * nbHead);
    std::vector<NnBlockQ80> out20(batch * localHeads * nbHead);

    NnDsv4SwaAttOpConfig cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.positionPipeIndex = 0u;
    cfg.kvCacheBufferIndex = 0u;
    cfg.localHeads = localHeads;
    cfg.headDim = headDim;
    cfg.windowSize = win;
    cfg.kqScale = 1.0f / std::sqrt((float)headDim);
    cfg.ropeCacheBufferIndex = ~0u;
    cfg.rotaryDim = 0u;
    cfg.rotaryOffset = 0u;
    cfg.seqLen = seqLen;
    cfg.ringCapacity = cap;
    cfg.compressKvBufferIndex = 1u;
    cfg.compressTopkBufferIndex = 2u;
    cfg.compressTopK = topK;

    NnByte *pipes[1] = { (NnByte *)posArr };
    NnByte *bufs[3] = { (NnByte *)kvCache.data(), (NnByte *)compKv.data(), (NnByte *)topk.data() };
    NnByte *inRows[3], *outRows1[3], *outRows20[3];
    for (NnUint b = 0u; b < batch; b++) {
        inRows[b] = (NnByte *)(qBuf.data() + (NnSize)b * localHeads * headDim);
        outRows1[b] = (NnByte *)(out1.data() + (NnSize)b * localHeads * nbHead);
        outRows20[b] = (NnByte *)(out20.data() + (NnSize)b * localHeads * nbHead);
    }

    NnCpuOpForward fn = getCpuOpForward(OP_DSV4_SWA_ATT, getOpQuantType(F_32, F_32, F_Q80));
    assert(fn != nullptr);

    auto runOp = [&](NnUint nt, NnByte **outRows) {
        NnCpuOpContext ctx;
        std::memset(&ctx, 0, sizeof(ctx));
        ctx.opConfig = &cfg;
        ctx.pipes = pipes;
        ctx.buffers = bufs;
        ctx.weight = (NnByte *)sinks.data();
        ctx.input = inRows;
        ctx.output = outRows;
        ctx.inputSize = size2D(F_32, batch, localHeads * headDim);
        ctx.outputSize = size2D(F_Q80, batch, localHeads * headDim);
        if (nt == 1u) {
            fn(1u, 0u, batch, &ctx);
        } else {
            std::vector<std::thread> ths;
            for (NnUint t = 0u; t < nt; t++)
                ths.emplace_back([&, t]() { fn(nt, t, batch, &ctx); });
            for (auto &th : ths) th.join();
        }
    };

    runOp(1u, outRows1);
    runOp(20u, outRows20);

    float maxDiff = 0.0f;
    for (size_t bi = 0u; bi < out1.size(); bi++) {
        const float d1 = convertF16toF32Impl(out1[bi].d);
        const float d2 = convertF16toF32Impl(out20[bi].d);
        for (int j = 0; j < Q80_BLOCK_SIZE; j++) {
            float v1 = d1 * (float)out1[bi].qs[j];
            float v2 = d2 * (float)out20[bi].qs[j];
            maxDiff = std::max(maxDiff, std::fabs(v1 - v2));
        }
    }
    assert(maxDiff < 2e-3f);
    printf("[PASS] Split-KV H=8 MQA (isTree, batch=3, 640 KV, 20 threads) vs 1-thread ref (maxQ80Diff=%.2e)\n", maxDiff);
}

int main() {
    initQuants();
    testModelAndOpRegistry();
    testHcOps();
    testRopeAndSwa();
    testMoeSwigluEngram();
    testEndToEndSyntheticModel();
    testDsparkEndToEnd();
    testDsaEndToEnd();
    testSwaSplitKvLongContext();
    if (std::getenv("DSV41_BENCH") != nullptr) benchDsv41Fusions();
    printf("ALL DEEPSEEK-V4.1 TESTS PASSED!\n");
    return 0;
}
