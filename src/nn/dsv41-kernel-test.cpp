#include "nn-quants.hpp"
#include "nn-core.hpp"
#include "nn-cpu.hpp"
#include "nn-cpu-ops.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <thread>
#include <chrono>

static void runThreaded(NnUint nThreads, NnUint batchSize, NnCpuOpContext *ctx, NnCpuOpForward fn) {
    if (nThreads == 1u) {
        fn(1u, 0u, batchSize, ctx);
        return;
    }
    std::vector<std::thread> ts;
    for (NnUint t = 0u; t < nThreads; t++) {
        ts.emplace_back([=]() { fn(nThreads, t, batchSize, ctx); });
    }
    for (auto &th : ts) th.join();
}

static void refMatmulMXFP4(float *out, const NnBlockQ80 *x, const NnBlockMXFP4 *w, NnUint n, NnUint d) {
    const NnUint nb = n / MXFP4_BLOCK_SIZE;
    for (NnUint r = 0u; r < d; r++) {
        float acc = 0.0f;
        const NnBlockMXFP4 *row = &w[(NnSize)r * nb];
        for (NnUint j = 0u; j < nb; j++) {
            const float dx = CONVERT_F16_TO_F32(x[j].d);
            const float dw = convertE8M0toF32HalfImpl(row[j].e);
            int32_t s = 0;
            for (NnUint k = 0u; k < 16u; k++) {
                s += (int32_t)x[j].qs[k] * (int32_t)mxfp4Values[row[j].qs[k] & 0x0F];
                s += (int32_t)x[j].qs[k + 16u] * (int32_t)mxfp4Values[row[j].qs[k] >> 4];
            }
            acc = std::fmaf((float)s, dw * dx, acc);
        }
        out[r] = (float)acc;
    }
}

static void refMatmulQ80(float *out, const NnBlockQ80 *x, const NnBlockQ80 *w, NnUint n, NnUint d) {
    const NnUint nb = n / Q80_BLOCK_SIZE;
    for (NnUint r = 0u; r < d; r++) {
        float acc = 0.0f;
        const NnBlockQ80 *row = &w[(NnSize)r * nb];
        for (NnUint j = 0u; j < nb; j++) {
            const float dx = CONVERT_F16_TO_F32(x[j].d);
            const float dw = CONVERT_F16_TO_F32(row[j].d);
            int32_t s = 0;
            for (NnUint k = 0u; k < 32u; k++)
                s += (int32_t)x[j].qs[k] * (int32_t)row[j].qs[k];
            acc = std::fmaf((float)s, dw * dx, acc);
        }
        out[r] = (float)acc;
    }
}

static void testE8M0() {
    for (int e = 0; e < 256; e++) {
        uint32_t expectedBits = (e < 2) ? (0x00200000u << e) : ((uint32_t)(e - 1) << 23);
        float expected;
        std::memcpy(&expected, &expectedBits, 4);
        float got = CONVERT_E8M0_TO_F32_HALF((uint8_t)e);
        uint32_t gotBits;
        std::memcpy(&gotBits, &got, 4);
        assert(gotBits == expectedBits);
    }
    // Check known values: e=127 -> 0.5f, e=128 -> 1.0f, e=129 -> 2.0f
    assert(CONVERT_E8M0_TO_F32_HALF(127) == 0.5f);
    assert(CONVERT_E8M0_TO_F32_HALF(128) == 1.0f);
    assert(CONVERT_E8M0_TO_F32_HALF(129) == 2.0f);
    printf("[PASS] E8M0 lookup (all 256 values bit-exact)\n");
}

static void testMXFP4Matmul(bool repack, NnUint n, NnUint d, NnUint nExperts, NnUint nActive, NnUint batchSize, NnUint nThreads, bool stressOverflow) {
    std::mt19937 rng(42 + n + d + batchSize + (repack ? 1000 : 0) + (stressOverflow ? 5000 : 0));
    const NnUint nb = n / MXFP4_BLOCK_SIZE;
    const NnUint nExpertsOr1 = std::max(nExperts, 1u);
    const NnUint nActiveOr1 = std::max(nActive, 1u);

    std::vector<NnBlockMXFP4> wOrig((NnSize)nExpertsOr1 * d * nb);
    for (NnSize i = 0; i < wOrig.size(); i++) {
        if (stressOverflow) {
            wOrig[i].e = 127;
            for (int k = 0; k < 16; k++) wOrig[i].qs[k] = 0x77; // both nibbles = 7 -> +12 (+24 biased!)
        } else {
            static const uint8_t exps[8] = {0, 1, 2, 120, 125, 127, 128, 132};
            wOrig[i].e = exps[rng() % 8];
            for (int k = 0; k < 16; k++) wOrig[i].qs[k] = (uint8_t)(rng() & 0xFF);
        }
    }
    std::vector<NnBlockMXFP4> wWork = wOrig;

    std::vector<NnBlockQ80> xBuf((NnSize)nActiveOr1 * batchSize * nb);
    for (NnSize i = 0; i < xBuf.size(); i++) {
        if (stressOverflow) {
            xBuf[i].d = CONVERT_F32_TO_F16(1.0f);
            for (int k = 0; k < 32; k++) xBuf[i].qs[k] = (k % 2 == 0) ? -128 : 127;
            // Make half blocks all -128 and half all +127 to hit absolute max int16 sum
            if (i % 2 == 0) std::memset(xBuf[i].qs, (int8_t)-128, 32);
            else std::memset(xBuf[i].qs, (int8_t)127, 32);
        } else {
            float scale = ((float)(rng() % 200) - 100.0f) * 0.001f;
            xBuf[i].d = CONVERT_F32_TO_F16(scale);
            for (int k = 0; k < 32; k++) xBuf[i].qs[k] = (int8_t)((int)(rng() % 255) - 127);
        }
    }

    std::vector<float> activeIdx(batchSize * nActiveOr1, 0.0f);
    for (NnUint b = 0; b < batchSize; b++)
        for (NnUint e = 0; e < nActiveOr1; e++)
            activeIdx[b * nActiveOr1 + e] = (float)((b * 3 + e * 5) % nExpertsOr1);

    std::vector<float> outBuf((NnSize)nActiveOr1 * batchSize * d, 0.0f);
    std::vector<NnByte *> inPtrs(nActiveOr1 * batchSize);
    std::vector<NnByte *> outPtrs(nActiveOr1 * batchSize);
    for (NnUint e = 0; e < nActiveOr1; e++) {
        for (NnUint b = 0; b < batchSize; b++) {
            inPtrs[e * batchSize + b] = (NnByte *)&xBuf[((NnSize)e * batchSize + b) * nb];
            outPtrs[e * batchSize + b] = (NnByte *)&outBuf[((NnSize)e * batchSize + b) * d];
        }
    }

    NnMatmulOpConfig cfg;
    cfg.nExperts = nExperts;
    cfg.nActiveExperts = nActive;
    cfg.activeExpertIndexesBufferIndex = 0u;
    cfg.batchMode = BATCH_MODE_ALL;

    NnByte *buffers[1] = { (NnByte *)activeIdx.data() };
    NnCpuOpContext ctx;
    std::memset(&ctx, 0, sizeof(ctx));
    ctx.name = "test_mxfp4";
    ctx.opConfig = (NnByte *)&cfg;
    ctx.nBatches = batchSize;
    ctx.buffers = buffers;
    ctx.input = inPtrs.data();
    ctx.inputSize = size3D(F_Q80, nActiveOr1, batchSize, n);
    ctx.output = outPtrs.data();
    ctx.outputSize = size3D(F_32, nActiveOr1, batchSize, d);
    ctx.weight = (NnByte *)wWork.data();
    ctx.weightSize = size3D(F_MXFP4, nExpertsOr1, n, d);
    ctx.isMatmul = true;
    ctx.hasInputContinuousMemory = true;
    ctx.hasOutputContinuousMemory = true;

    if (repack) {
        repackWeightIfPossible(&ctx);
        assert(ctx.weightRepacked == (d % 8u == 0u));
    }

    NnCpuOpForward fn = getCpuOpForward(OP_MATMUL, Q80_MXFP4_F32);
    runThreaded(nThreads, batchSize, &ctx, fn);

    std::vector<float> ref(d);
    double maxRelErr = 0.0;
    double maxAbsErr = 0.0;
    for (NnUint b = 0; b < batchSize; b++) {
        for (NnUint e = 0; e < nActiveOr1; e++) {
            NnUint ex = (nActive == 0u) ? 0u : (NnUint)activeIdx[b * nActive + e];
            refMatmulMXFP4(ref.data(), &xBuf[((NnSize)e * batchSize + b) * nb], &wOrig[(NnSize)ex * d * nb], n, d);
            const float *got = &outBuf[((NnSize)e * batchSize + b) * d];
            for (NnUint r = 0; r < d; r++) {
                double err = std::fabs((double)got[r] - (double)ref[r]);
                double denom = std::max(std::fabs((double)ref[r]), 1e-6);
                maxAbsErr = std::max(maxAbsErr, err);
                maxRelErr = std::max(maxRelErr, err / denom);
            }
        }
    }
    if (maxRelErr >= 1e-4) {
        printf("[FAIL] MXFP4 repack=%d n=%u d=%u exp=%u/%u B=%u T=%u stress=%d maxRel=%.3e maxAbs=%.3e\n",
            repack, n, d, nActive, nExperts, batchSize, nThreads, stressOverflow, maxRelErr, maxAbsErr);
        std::exit(1);
    }
    printf("[PASS] MXFP4 repack=%d n=%u d=%u exp=%u/%u B=%u T=%u stress=%d maxRel=%.2e\n",
        repack, n, d, nActive, nExperts, batchSize, nThreads, stressOverflow, maxRelErr);
}

static void testQ80Matmul(bool repack, NnUint n, NnUint d, NnUint nExperts, NnUint nActive, NnUint batchSize, NnUint nThreads) {
    std::mt19937 rng(999 + n + d + batchSize + (repack ? 1000 : 0));
    const NnUint nb = n / Q80_BLOCK_SIZE;
    const NnUint nExpertsOr1 = std::max(nExperts, 1u);
    const NnUint nActiveOr1 = std::max(nActive, 1u);

    std::vector<NnBlockQ80> wOrig((NnSize)nExpertsOr1 * d * nb);
    for (NnSize i = 0; i < wOrig.size(); i++) {
        float scale = ((float)(rng() % 200) - 100.0f) * 0.001f;
        wOrig[i].d = CONVERT_F32_TO_F16(scale);
        for (int k = 0; k < 32; k++)
            wOrig[i].qs[k] = (k == 0 && (i % 7 == 0)) ? (int8_t)-128 : (int8_t)((int)(rng() % 255) - 127);
    }
    std::vector<NnBlockQ80> wWork = wOrig;

    std::vector<NnBlockQ80> xBuf((NnSize)nActiveOr1 * batchSize * nb);
    for (NnSize i = 0; i < xBuf.size(); i++) {
        float scale = ((float)(rng() % 200) - 100.0f) * 0.001f;
        xBuf[i].d = CONVERT_F32_TO_F16(scale);
        for (int k = 0; k < 32; k++)
            xBuf[i].qs[k] = (int8_t)((int)(rng() % 255) - 127); // [-127, 127] as produced by quantizeF32toQ80
    }

    std::vector<float> activeIdx(batchSize * nActiveOr1, 0.0f);
    for (NnUint b = 0; b < batchSize; b++)
        for (NnUint e = 0; e < nActiveOr1; e++)
            activeIdx[b * nActiveOr1 + e] = (float)((b * 3 + e * 5) % nExpertsOr1);

    std::vector<float> outBuf((NnSize)nActiveOr1 * batchSize * d, 0.0f);
    std::vector<NnByte *> inPtrs(nActiveOr1 * batchSize);
    std::vector<NnByte *> outPtrs(nActiveOr1 * batchSize);
    for (NnUint e = 0; e < nActiveOr1; e++) {
        for (NnUint b = 0; b < batchSize; b++) {
            inPtrs[e * batchSize + b] = (NnByte *)&xBuf[((NnSize)e * batchSize + b) * nb];
            outPtrs[e * batchSize + b] = (NnByte *)&outBuf[((NnSize)e * batchSize + b) * d];
        }
    }

    NnMatmulOpConfig cfg;
    cfg.nExperts = nExperts;
    cfg.nActiveExperts = nActive;
    cfg.activeExpertIndexesBufferIndex = 0u;
    cfg.batchMode = BATCH_MODE_ALL;

    NnByte *buffers[1] = { (NnByte *)activeIdx.data() };
    NnCpuOpContext ctx;
    std::memset(&ctx, 0, sizeof(ctx));
    ctx.name = "test_q80";
    ctx.opConfig = (NnByte *)&cfg;
    ctx.nBatches = batchSize;
    ctx.buffers = buffers;
    ctx.input = inPtrs.data();
    ctx.inputSize = size3D(F_Q80, nActiveOr1, batchSize, n);
    ctx.output = outPtrs.data();
    ctx.outputSize = size3D(F_32, nActiveOr1, batchSize, d);
    ctx.weight = (NnByte *)wWork.data();
    ctx.weightSize = size3D(F_Q80, nExpertsOr1, n, d);
    ctx.isMatmul = true;
    ctx.hasInputContinuousMemory = true;
    ctx.hasOutputContinuousMemory = true;

    if (repack) {
        repackWeightIfPossible(&ctx);
        assert(ctx.weightRepacked == (d % 8u == 0u));
    }

    NnCpuOpForward fn = getCpuOpForward(OP_MATMUL, Q80_Q80_F32);
    runThreaded(nThreads, batchSize, &ctx, fn);

    std::vector<float> ref(d);
    double maxRelErr = 0.0;
    for (NnUint b = 0; b < batchSize; b++) {
        for (NnUint e = 0; e < nActiveOr1; e++) {
            NnUint ex = (nActive == 0u) ? 0u : (NnUint)activeIdx[b * nActive + e];
            refMatmulQ80(ref.data(), &xBuf[((NnSize)e * batchSize + b) * nb], &wOrig[(NnSize)ex * d * nb], n, d);
            const float *got = &outBuf[((NnSize)e * batchSize + b) * d];
            for (NnUint r = 0; r < d; r++) {
                double err = std::fabs((double)got[r] - (double)ref[r]);
                double denom = std::max(std::fabs((double)ref[r]), 1e-6);
                maxRelErr = std::max(maxRelErr, err / denom);
            }
        }
    }
    if (maxRelErr >= 1e-4) {
        printf("[FAIL] Q80 repack=%d n=%u d=%u exp=%u/%u B=%u T=%u maxRel=%.3e\n",
            repack, n, d, nActive, nExperts, batchSize, nThreads, maxRelErr);
        std::exit(1);
    }
    printf("[PASS] Q80   repack=%d n=%u d=%u exp=%u/%u B=%u T=%u maxRel=%.2e\n",
        repack, n, d, nActive, nExperts, batchSize, nThreads, maxRelErr);
}

static void benchKernels() {
    // 1-socket realistic DeepSeek-V4.1 expert gate/up slice: 6 active experts x (5120 -> 288) MXFP4x8
    // Use 40 layers worth of distinct weights (~188 MB > L3 cache!) to measure real DDR4 BW
    const NnUint n = 5120u, d = 288u, nLayers = 40u, nActive = 6u;
    const NnUint nb = n / MXFP4_BLOCK_SIZE;
    const NnSize layerBytes = (NnSize)nActive * d * nb * sizeof(NnBlockMXFP4); // 4.70 MB/layer, 188 MB total
    std::vector<NnByte> wAll(layerBytes * nLayers, 0x55);
    std::vector<NnBlockQ80> x(nActive * nb);
    for (auto &b : x) { b.d = CONVERT_F32_TO_F16(0.01f); std::memset(b.qs, 3, 32); }
    std::vector<float> out(nActive * d, 0.0f);
    std::vector<float> activeIdx(nActive);
    for (NnUint e = 0; e < nActive; e++) activeIdx[e] = (float)e;
    std::vector<NnByte *> inPtrs(nActive), outPtrs(nActive);
    for (NnUint e = 0; e < nActive; e++) {
        inPtrs[e] = (NnByte *)&x[e * nb];
        outPtrs[e] = (NnByte *)&out[e * d];
    }
    NnMatmulOpConfig cfg = { nActive, nActive, 0u, BATCH_MODE_ALL };
    NnByte *buffers[1] = { (NnByte *)activeIdx.data() };
    std::vector<NnCpuOpContext> ctxs(nLayers);
    for (NnUint l = 0; l < nLayers; l++) {
        std::memset(&ctxs[l], 0, sizeof(NnCpuOpContext));
        ctxs[l].name = "bench_mxfp4";
        ctxs[l].opConfig = (NnByte *)&cfg;
        ctxs[l].nBatches = 1u;
        ctxs[l].buffers = buffers;
        ctxs[l].input = inPtrs.data();
        ctxs[l].inputSize = size3D(F_Q80, nActive, 1u, n);
        ctxs[l].output = outPtrs.data();
        ctxs[l].outputSize = size3D(F_32, nActive, 1u, d);
        ctxs[l].weight = &wAll[l * layerBytes];
        ctxs[l].weightSize = size3D(F_MXFP4, nActive, n, d);
        ctxs[l].isMatmul = true;
        repackWeightIfPossible(&ctxs[l]);
    }
    NnCpuOpForward fn = getCpuOpForward(OP_MATMUL, Q80_MXFP4_F32);
    const NnUint nThreads = 16u;
    // Warmup
    for (NnUint l = 0; l < nLayers; l++) runThreaded(nThreads, 1u, &ctxs[l], fn);
    // Persistent thread barrier benchmark (no thread spawn overhead!)
    const int iters = 5;
    std::atomic<int> phase(0), doneCount(0);
    std::vector<std::thread> pool;
    for (NnUint t = 1u; t < nThreads; t++) {
        pool.emplace_back([&, t]() {
            int myPhase = 0;
            while (true) {
                while (phase.load(std::memory_order_acquire) == myPhase) {}
                myPhase = phase.load(std::memory_order_relaxed);
                if (myPhase < 0) break;
                for (NnUint l = 0; l < nLayers; l++) fn(nThreads, t, 1u, &ctxs[l]);
                doneCount.fetch_add(1, std::memory_order_release);
            }
        });
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; it++) {
        doneCount.store(0, std::memory_order_relaxed);
        phase.fetch_add(1, std::memory_order_release);
        for (NnUint l = 0; l < nLayers; l++) fn(nThreads, 0u, 1u, &ctxs[l]);
        while (doneCount.load(std::memory_order_acquire) < (int)(nThreads - 1u)) {}
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    phase.store(-1, std::memory_order_release);
    for (auto &th : pool) th.join();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double gb = (double)iters * (double)nLayers * (double)layerBytes / 1e9;
    printf("[BENCH] MXFP4x8 (16T, 40L x 6exp x 5120x288 = %.1f MB): %.2f ms/pass -> %.2f GB/s\n",
        (double)nLayers * layerBytes / 1e6, sec * 1000.0 / iters, gb / sec);

    // Same for Q80x8: 40 layers x (5120 -> 1280) = 278.5 MB
    const NnUint d8 = 1280u;
    const NnSize layerBytes8 = (NnSize)d8 * (n / Q80_BLOCK_SIZE) * sizeof(NnBlockQ80);
    std::vector<NnByte> w8All(layerBytes8 * nLayers, 0x11);
    std::vector<float> out8(d8, 0.0f);
    NnByte *in8Ptr = (NnByte *)x.data();
    NnByte *out8Ptr = (NnByte *)out8.data();
    NnMatmulOpConfig cfg8 = { 0u, 0u, 0u, BATCH_MODE_ALL };
    std::vector<NnCpuOpContext> ctxs8(nLayers);
    for (NnUint l = 0; l < nLayers; l++) {
        std::memset(&ctxs8[l], 0, sizeof(NnCpuOpContext));
        ctxs8[l].name = "bench_q80";
        ctxs8[l].opConfig = (NnByte *)&cfg8;
        ctxs8[l].nBatches = 1u;
        ctxs8[l].buffers = buffers;
        ctxs8[l].input = &in8Ptr;
        ctxs8[l].inputSize = size3D(F_Q80, 1u, 1u, n);
        ctxs8[l].output = &out8Ptr;
        ctxs8[l].outputSize = size3D(F_32, 1u, 1u, d8);
        ctxs8[l].weight = &w8All[l * layerBytes8];
        ctxs8[l].weightSize = size3D(F_Q80, 1u, n, d8);
        ctxs8[l].isMatmul = true;
        repackWeightIfPossible(&ctxs8[l]);
    }
    NnCpuOpForward fn8 = getCpuOpForward(OP_MATMUL, Q80_Q80_F32);
    phase.store(0);
    pool.clear();
    for (NnUint t = 1u; t < nThreads; t++) {
        pool.emplace_back([&, t]() {
            int myPhase = 0;
            while (true) {
                while (phase.load(std::memory_order_acquire) == myPhase) {}
                myPhase = phase.load(std::memory_order_relaxed);
                if (myPhase < 0) break;
                for (NnUint l = 0; l < nLayers; l++) fn8(nThreads, t, 1u, &ctxs8[l]);
                doneCount.fetch_add(1, std::memory_order_release);
            }
        });
    }
    t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; it++) {
        doneCount.store(0, std::memory_order_relaxed);
        phase.fetch_add(1, std::memory_order_release);
        for (NnUint l = 0; l < nLayers; l++) fn8(nThreads, 0u, 1u, &ctxs8[l]);
        while (doneCount.load(std::memory_order_acquire) < (int)(nThreads - 1u)) {}
    }
    t1 = std::chrono::high_resolution_clock::now();
    phase.store(-1, std::memory_order_release);
    for (auto &th : pool) th.join();
    sec = std::chrono::duration<double>(t1 - t0).count();
    gb = (double)iters * (double)nLayers * (double)layerBytes8 / 1e9;
    printf("[BENCH] Q80x8   (16T, 40L x 5120x1280       = %.1f MB): %.2f ms/pass -> %.2f GB/s\n",
        (double)nLayers * layerBytes8 / 1e6, sec * 1000.0 / iters, gb / sec);
}

int main() {
    initQuants();
    testE8M0();
    // MXFP4 plain & repacked, 1-row, 5-row, 16-row, 20-row, dense & MoE, overflow stress
    testMXFP4Matmul(false, 256, 64, 0, 0, 1, 4, false);
    testMXFP4Matmul(true,  256, 64, 0, 0, 1, 4, false);
    testMXFP4Matmul(true,  5120, 288, 0, 0, 1, 16, false);
    testMXFP4Matmul(true,  5120, 288, 0, 0, 5, 8, false);
    testMXFP4Matmul(true,  5120, 288, 0, 0, 16, 8, false);
    testMXFP4Matmul(true,  256, 64, 0, 0, 20, 4, false);
    testMXFP4Matmul(true,  5120, 288, 16, 6, 1, 8, false);
    testMXFP4Matmul(true,  5120, 288, 16, 6, 5, 8, false);
    testMXFP4Matmul(true,  256, 24, 0, 0, 1, 4, true); // overflow stress!
    testMXFP4Matmul(true,  256, 24, 0, 0, 5, 4, true); // overflow stress multi-row!
    // Q80 plain & repacked
    testQ80Matmul(false, 256, 64, 0, 0, 1, 4);
    testQ80Matmul(true,  256, 64, 0, 0, 1, 4);
    testQ80Matmul(true,  5120, 1280, 0, 0, 1, 16);
    testQ80Matmul(true,  5120, 1280, 0, 0, 5, 8);
    testQ80Matmul(true,  5120, 288, 16, 6, 1, 8);
    testQ80Matmul(true,  5120, 288, 16, 6, 5, 8);
    benchKernels();
    return 0;
}
