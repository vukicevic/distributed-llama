#include "../../nn/nn-cpu-ops-internal.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#define horizontalSum_avx2 nnHorizontalSum_avx2
#define horizontalSumI32_avx2 nnHorizontalSumI32_avx2
#define envSet nnEnvSet
#define matmul_Q80_Q80_F32 nnMatmul_Q80_Q80_F32
#define matmul_Q80_Q40_F32 nnMatmul_Q80_Q40_F32
#if defined(__AVX2__) && defined(__F16C__)
#define matmulRepacked_Q80_Q80x8_F32 nnMatmulRepacked_Q80_Q80x8_F32
#define matmulRepacked_Q80_Q40x8_F32 nnMatmulRepacked_Q80_Q40x8_F32
#endif


// ============================================================================
// DeepSeek-V4.1-Flash ops
// ============================================================================

static void initDsv4HcFlatNormForward(NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->nBatches);
    ASSERT_EQ(context->outputSize.y, context->nBatches);
}

static void dsv4HcFlatNormForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4HcFlatNormOpConfig *cfg = (const NnDsv4HcFlatNormOpConfig *)context->opConfig;
    const NnUint dim = context->inputSize.x;
    for (NnUint b = threadIndex; b < batchSize; b += nThreads) {
        const float *in = (const float *)context->input[b];
        float *out = (float *)context->output[b];
        float sumSq = 0.0f;
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        NnUint i = 0u;
        for (; i + 7u < dim; i += 8u) {
            const __m256 v = _mm256_loadu_ps(in + i);
            acc = _mm256_fmadd_ps(v, v, acc);
        }
        sumSq = horizontalSum_avx2(acc);
        for (; i < dim; i++) sumSq += in[i] * in[i];
#else
        for (NnUint i = 0u; i < dim; i++) sumSq += in[i] * in[i];
#endif
        const float invRms = 1.0f / std::sqrt(sumSq / (float)dim + cfg->epsilon);
#if defined(__AVX2__)
        const __m256 s = _mm256_set1_ps(invRms);
        NnUint j = 0u;
        for (; j + 7u < dim; j += 8u)
            _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_loadu_ps(in + j), s));
        for (; j < dim; j++) out[j] = in[j] * invRms;
#else
        for (NnUint j = 0u; j < dim; j++) out[j] = in[j] * invRms;
#endif
    }
}

static void initDsv4HcSinkhornForward(NnCpuOpContext *context) {
    const NnDsv4HcSinkhornOpConfig *cfg = (const NnDsv4HcSinkhornOpConfig *)context->opConfig;
    const NnUint hc = cfg->hcCount;
    const NnUint mixDim = (2u + hc) * hc;
    ASSERT_EQ(context->inputSize.x, mixDim);
    ASSERT_EQ(context->outputSize.x, mixDim);
    ASSERT_EQ(context->weightSize.x, mixDim + 3u);
}

static void dsv4HcSinkhornForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4HcSinkhornOpConfig *cfg = (const NnDsv4HcSinkhornOpConfig *)context->opConfig;
    const NnUint hc = cfg->hcCount;
    const NnUint mixDim = (2u + hc) * hc;
    const float *base = (const float *)context->weight;
    const float *scale = base + mixDim;
    const float eps = cfg->hcEps;

    for (NnUint b = threadIndex; b < batchSize; b += nThreads) {
        const float *m = (const float *)context->input[b];
        float *out = (float *)context->output[b];

        // pre[0..hc-1] = sigmoid(m * scale[0] + base) + eps
        for (NnUint k = 0u; k < hc; k++) {
            const float v = m[k] * scale[0] + base[k];
            out[k] = 1.0f / (1.0f + std::exp(-v)) + eps;
        }
        // post[hc..2*hc-1] = 2 * sigmoid(m * scale[1] + base)
        for (NnUint k = 0u; k < hc; k++) {
            const float v = m[hc + k] * scale[1] + base[hc + k];
            out[hc + k] = 2.0f / (1.0f + std::exp(-v));
        }
        // comb[src*hc + dst]: row softmax over dst + eps, norm_cols, then (iters-1)x (norm_rows, norm_cols)
        float c[NN_HC_MAX_STREAMS * NN_HC_MAX_STREAMS];
        for (NnUint src = 0u; src < hc; src++) {
            float maxv = -INFINITY;
            float z[NN_HC_MAX_STREAMS];
            for (NnUint dst = 0u; dst < hc; dst++) {
                const NnUint idx = 2u * hc + src * hc + dst;
                z[dst] = m[idx] * scale[2] + base[idx];
                if (z[dst] > maxv) maxv = z[dst];
            }
            float sum = 0.0f;
            for (NnUint dst = 0u; dst < hc; dst++) {
                c[src * hc + dst] = std::exp(z[dst] - maxv);
                sum += c[src * hc + dst];
            }
            const float inv = 1.0f / sum;
            for (NnUint dst = 0u; dst < hc; dst++)
                c[src * hc + dst] = c[src * hc + dst] * inv + eps;
        }
        auto normCols = [&]() {
            for (NnUint dst = 0u; dst < hc; dst++) {
                float cs = eps;
                for (NnUint src = 0u; src < hc; src++) cs += c[src * hc + dst];
                const float inv = 1.0f / cs;
                for (NnUint src = 0u; src < hc; src++) c[src * hc + dst] *= inv;
            }
        };
        auto normRows = [&]() {
            for (NnUint src = 0u; src < hc; src++) {
                float rs = eps;
                for (NnUint dst = 0u; dst < hc; dst++) rs += c[src * hc + dst];
                const float inv = 1.0f / rs;
                for (NnUint dst = 0u; dst < hc; dst++) c[src * hc + dst] *= inv;
            }
        };
        normCols();
        for (NnUint it = 1u; it < cfg->sinkhornIters; it++) {
            normRows();
            normCols();
        }
        for (NnUint k = 0u; k < hc * hc; k++)
            out[2u * hc + k] = c[k];
    }
}

static void initDsv4HcPreForward(NnCpuOpContext *context) {
    const NnDsv4HcPreOpConfig *cfg = (const NnDsv4HcPreOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, context->outputSize.x * cfg->hcCount);
    ASSERT_EQ(context->inputSize.y, context->nBatches);
    ASSERT_EQ(context->outputSize.y, context->nBatches);
}

static void dsv4HcPreForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4HcPreOpConfig *cfg = (const NnDsv4HcPreOpConfig *)context->opConfig;
    const NnUint dim = context->outputSize.x;
    const NnUint hc = cfg->hcCount;
    const NnUint mixStride = (2u + hc) * hc;
    const float *mix = cfg->copyStream0 ? nullptr : (const float *)context->buffers[cfg->mixBufferIndex];
    SPLIT_THREADS(start, end, dim, nThreads, threadIndex);
    if (start >= end) return;

    for (NnUint b = 0u; b < batchSize; b++) {
        const float *in = (const float *)context->input[b];
        float *out = (float *)context->output[b];
        if (cfg->copyStream0) {
            std::memcpy(out + start, in + start, (NnSize)(end - start) * sizeof(float));
        } else if (hc == 4u) {
            const float *w = mix + (NnSize)b * mixStride;
            const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
            const float *s0 = in, *s1 = in + dim, *s2 = in + 2u * dim, *s3 = in + 3u * dim;
            NnUint i = start;
#if defined(__AVX2__)
            const __m256 vw0 = _mm256_set1_ps(w0), vw1 = _mm256_set1_ps(w1), vw2 = _mm256_set1_ps(w2), vw3 = _mm256_set1_ps(w3);
            for (; i + 7u < end; i += 8u) {
                __m256 a = _mm256_mul_ps(_mm256_loadu_ps(s0 + i), vw0);
                a = _mm256_fmadd_ps(_mm256_loadu_ps(s1 + i), vw1, a);
                a = _mm256_fmadd_ps(_mm256_loadu_ps(s2 + i), vw2, a);
                a = _mm256_fmadd_ps(_mm256_loadu_ps(s3 + i), vw3, a);
                _mm256_storeu_ps(out + i, a);
            }
#endif
            for (; i < end; i++)
                out[i] = w0 * s0[i] + w1 * s1[i] + w2 * s2[i] + w3 * s3[i];
        } else {
            const float *w = mix + (NnSize)b * mixStride;
            for (NnUint i = start; i < end; i++) {
                float acc = 0.0f;
                for (NnUint s = 0u; s < hc; s++) acc += w[s] * in[s * dim + i];
                out[i] = acc;
            }
        }
    }
}

static void initDsv4HcPostForward(NnCpuOpContext *context) {
    const NnDsv4HcPostOpConfig *cfg = (const NnDsv4HcPostOpConfig *)context->opConfig;
    ASSERT_EQ(context->outputSize.x % cfg->hcCount, 0u);
    const NnUint dim = context->outputSize.x / cfg->hcCount;
    ASSERT_EQ(context->inputSize.x % dim, 0u);
    ASSERT_EQ(context->inputSize.y, context->nBatches);
    ASSERT_EQ(context->outputSize.y, context->nBatches);
}

static inline void dsv4HcPostApplyRange(const float *cur, const float *res, float *out,
    const float *post, const float *comb, NnUint hc, NnUint dim, NnUint start, NnUint end) {
    if (hc == 4u) {
        const float *r0 = res, *r1 = res + dim, *r2 = res + 2u * dim, *r3 = res + 3u * dim;
        float *o0 = out, *o1 = out + dim, *o2 = out + 2u * dim, *o3 = out + 3u * dim;
        NnUint i = start;
#if defined(__AVX2__)
        const __m256 p0 = _mm256_set1_ps(post[0]), p1 = _mm256_set1_ps(post[1]), p2 = _mm256_set1_ps(post[2]), p3 = _mm256_set1_ps(post[3]);
        const __m256 c00 = _mm256_set1_ps(comb[0]),  c10 = _mm256_set1_ps(comb[4]),  c20 = _mm256_set1_ps(comb[8]),  c30 = _mm256_set1_ps(comb[12]);
        const __m256 c01 = _mm256_set1_ps(comb[1]),  c11 = _mm256_set1_ps(comb[5]),  c21 = _mm256_set1_ps(comb[9]),  c31 = _mm256_set1_ps(comb[13]);
        const __m256 c02 = _mm256_set1_ps(comb[2]),  c12 = _mm256_set1_ps(comb[6]),  c22 = _mm256_set1_ps(comb[10]), c32 = _mm256_set1_ps(comb[14]);
        const __m256 c03 = _mm256_set1_ps(comb[3]),  c13 = _mm256_set1_ps(comb[7]),  c23 = _mm256_set1_ps(comb[11]), c33 = _mm256_set1_ps(comb[15]);
        for (; i + 7u < end; i += 8u) {
            const __m256 x = _mm256_loadu_ps(cur + i - start);
            const __m256 v0 = _mm256_loadu_ps(r0 + i);
            const __m256 v1 = _mm256_loadu_ps(r1 + i);
            const __m256 v2 = _mm256_loadu_ps(r2 + i);
            const __m256 v3 = _mm256_loadu_ps(r3 + i);
            __m256 a0 = _mm256_fmadd_ps(v3, c30, _mm256_fmadd_ps(v2, c20, _mm256_fmadd_ps(v1, c10, _mm256_fmadd_ps(v0, c00, _mm256_mul_ps(x, p0)))));
            __m256 a1 = _mm256_fmadd_ps(v3, c31, _mm256_fmadd_ps(v2, c21, _mm256_fmadd_ps(v1, c11, _mm256_fmadd_ps(v0, c01, _mm256_mul_ps(x, p1)))));
            __m256 a2 = _mm256_fmadd_ps(v3, c32, _mm256_fmadd_ps(v2, c22, _mm256_fmadd_ps(v1, c12, _mm256_fmadd_ps(v0, c02, _mm256_mul_ps(x, p2)))));
            __m256 a3 = _mm256_fmadd_ps(v3, c33, _mm256_fmadd_ps(v2, c23, _mm256_fmadd_ps(v1, c13, _mm256_fmadd_ps(v0, c03, _mm256_mul_ps(x, p3)))));
            _mm256_storeu_ps(o0 + i, a0);
            _mm256_storeu_ps(o1 + i, a1);
            _mm256_storeu_ps(o2 + i, a2);
            _mm256_storeu_ps(o3 + i, a3);
        }
#endif
        for (; i < end; i++) {
            const float x = cur[i - start];
            const float v0 = r0[i], v1 = r1[i], v2 = r2[i], v3 = r3[i];
            o0[i] = post[0] * x + comb[0] * v0 + comb[4] * v1 + comb[8]  * v2 + comb[12] * v3;
            o1[i] = post[1] * x + comb[1] * v0 + comb[5] * v1 + comb[9]  * v2 + comb[13] * v3;
            o2[i] = post[2] * x + comb[2] * v0 + comb[6] * v1 + comb[10] * v2 + comb[14] * v3;
            o3[i] = post[3] * x + comb[3] * v0 + comb[7] * v1 + comb[11] * v2 + comb[15] * v3;
        }
    } else {
        for (NnUint i = start; i < end; i++) {
            float rv[NN_HC_MAX_STREAMS];
            for (NnUint src = 0u; src < hc; src++) rv[src] = res[src * dim + i];
            const float x = cur[i - start];
            for (NnUint dst = 0u; dst < hc; dst++) {
                float a = post[dst] * x;
                for (NnUint src = 0u; src < hc; src++) a += comb[src * hc + dst] * rv[src];
                out[dst * dim + i] = a;
            }
        }
    }
}

// Safe even when output aliases residualBufferIndex; also sums nSlices >= 1 F32 input slices into cur on the fly.
static void dsv4HcPostForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4HcPostOpConfig *cfg = (const NnDsv4HcPostOpConfig *)context->opConfig;
    const NnUint hc = cfg->hcCount;
    const NnUint dim = context->outputSize.x / hc;
    const NnUint nSlices = context->inputSize.x / dim;
    const NnUint mixStride = (2u + hc) * hc;
    const float *resAll = (const float *)context->buffers[cfg->residualBufferIndex];
    const float *mixAll = (const float *)context->buffers[cfg->mixBufferIndex];
    SPLIT_THREADS(start, end, dim, nThreads, threadIndex);
    if (start >= end) return;

    std::vector<float> tmp;
    if (nSlices > 1u) tmp.resize(end - start);

    for (NnUint b = 0u; b < batchSize; b++) {
        const float *in = (const float *)context->input[b];
        const float *cur = in + start;
        if (nSlices > 1u) {
            std::memcpy(tmp.data(), in + start, (NnSize)(end - start) * sizeof(float));
            for (NnUint s = 1u; s < nSlices; s++) {
                const float *sl = in + (NnSize)s * dim + start;
                for (NnUint i = 0u; i < end - start; i++) tmp[i] += sl[i];
            }
            cur = tmp.data();
        }
        const float *res = resAll + (NnSize)b * hc * dim;
        float *out = (float *)context->output[b];
        const float *post = mixAll + (NnSize)b * mixStride + hc;
        const float *comb = post + hc;
        dsv4HcPostApplyRange(cur, res, out, post, comb, hc, dim, start, end);
    }
}

// Fused Q80 slice sum + mHC post-update directly from SYNC_NODE_SLICES Q80 pipe.
static void dsv4HcPostForward_Q80_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4HcPostOpConfig *cfg = (const NnDsv4HcPostOpConfig *)context->opConfig;
    const NnUint hc = cfg->hcCount;
    const NnUint dim = context->outputSize.x / hc;
    const NnUint nSlices = context->inputSize.x / dim;
    const NnUint nb = dim / Q80_BLOCK_SIZE;
    const NnUint mixStride = (2u + hc) * hc;
    const float *resAll = (const float *)context->buffers[cfg->residualBufferIndex];
    const float *mixAll = (const float *)context->buffers[cfg->mixBufferIndex];
    SPLIT_THREADS(bStart, bEnd, nb, nThreads, threadIndex);
    if (bStart >= bEnd) return;
    const NnUint start = bStart * Q80_BLOCK_SIZE;
    const NnUint end = bEnd * Q80_BLOCK_SIZE;
    std::vector<float> tmp(end - start);

    for (NnUint b = 0u; b < batchSize; b++) {
        const NnBlockQ80 *in = (const NnBlockQ80 *)context->input[b];
        std::memset(tmp.data(), 0, tmp.size() * sizeof(float));
        for (NnUint s = 0u; s < nSlices; s++) {
            const NnBlockQ80 *sl = in + (NnSize)s * nb;
            for (NnUint bi = bStart; bi < bEnd; bi++) {
                if (sl[bi].d == 0) continue;
                const float d = CONVERT_F16_TO_F32(sl[bi].d);
                float *dst = tmp.data() + (NnSize)(bi - bStart) * Q80_BLOCK_SIZE;
                for (NnUint k = 0u; k < Q80_BLOCK_SIZE; k++)
                    dst[k] += (float)sl[bi].qs[k] * d;
            }
        }
        const float *res = resAll + (NnSize)b * hc * dim;
        float *out = (float *)context->output[b];
        const float *post = mixAll + (NnSize)b * mixStride + hc;
        const float *comb = post + hc;
        dsv4HcPostApplyRange(tmp.data(), res, out, post, comb, hc, dim, start, end);
    }
}

static void initDsv4RopeForward(NnCpuOpContext *context) {
    const NnDsv4RopeOpConfig *cfg = (const NnDsv4RopeOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, cfg->nHeads * cfg->headDim);
    ASSERT_EQ(context->outputSize.x, cfg->nHeads * cfg->headDim);
    if (context->bufferFlags[cfg->ropeCacheBufferIndex] == 1)
        return;
    context->bufferFlags[cfg->ropeCacheBufferIndex] = 1;

    float *cache = (float *)context->buffers[cfg->ropeCacheBufferIndex];
    const NnUint half = cfg->rotaryDim / 2u;
    std::vector<float> freqs(half);
    const double base = (double)cfg->ropeTheta;
    for (NnUint i = 0u; i < half; i++) {
        freqs[i] = (float)(1.0 / std::pow(base, (double)(2u * i) / (double)cfg->rotaryDim));
    }
    if (cfg->ropeOrigCtx > 0u) {
        const double orig = (double)cfg->ropeOrigCtx;
        const double twoPi = 2.0 * 3.14159265358979323846;
        auto corrDim = [&](double rotations) -> double {
            return (double)cfg->rotaryDim * std::log(orig / (rotations * twoPi)) / (2.0 * std::log(base));
        };
        const double low = std::max(std::floor(corrDim((double)cfg->yarnBetaFast)), 0.0);
        const double high = std::min(std::ceil(corrDim((double)cfg->yarnBetaSlow)), (double)(cfg->rotaryDim - 1u));
        const double denom = std::max(high - low, 1e-3);
        for (NnUint i = 0u; i < half; i++) {
            double ramp = ((double)i - low) / denom;
            if (ramp < 0.0) ramp = 0.0;
            if (ramp > 1.0) ramp = 1.0;
            const double smooth = 1.0 - ramp;
            freqs[i] = (float)((freqs[i] / (double)cfg->yarnFactor) * (1.0 - smooth) + freqs[i] * smooth);
        }
    }
    for (NnUint pos = 0u; pos < cfg->seqLen; pos++) {
        float *row = cache + (NnSize)pos * cfg->rotaryDim;
        for (NnUint i = 0u; i < half; i++) {
            const float angle = (float)pos * freqs[i];
            row[2u * i] = std::cos(angle);
            row[2u * i + 1u] = std::sin(angle);
        }
    }
}

static void dsv4RopeForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4RopeOpConfig *cfg = (const NnDsv4RopeOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    const float *cache = (const float *)context->buffers[cfg->ropeCacheBufferIndex];
    const NnUint totalHeads = batchSize * cfg->nHeads;
    const NnUint half = cfg->rotaryDim / 2u;
    const bool inv = cfg->isInverse != 0u;
    SPLIT_THREADS(start, end, totalHeads, nThreads, threadIndex);

    for (NnUint idx = start; idx < end; idx++) {
        const NnUint b = idx / cfg->nHeads;
        const NnUint h = idx % cfg->nHeads;
        const NnUint pos = (NnUint)positions[b];
        assert(pos < cfg->seqLen);
        const float *cs = cache + (NnSize)pos * cfg->rotaryDim;
        const float *inH = (const float *)context->input[b] + (NnSize)h * cfg->headDim;
        float *outH = (float *)context->output[b] + (NnSize)h * cfg->headDim;
        if (outH != inH && cfg->rotaryOffset > 0u)
            std::memcpy(outH, inH, (NnSize)cfg->rotaryOffset * sizeof(float));
        const float *inR = inH + cfg->rotaryOffset;
        float *outR = outH + cfg->rotaryOffset;
        if (!inv) {
            for (NnUint i = 0u; i < half; i++) {
                const float x0 = inR[2u * i], x1 = inR[2u * i + 1u];
                const float c = cs[2u * i], s = cs[2u * i + 1u];
                outR[2u * i] = x0 * c - x1 * s;
                outR[2u * i + 1u] = x0 * s + x1 * c;
            }
        } else {
            for (NnUint i = 0u; i < half; i++) {
                const float x0 = inR[2u * i], x1 = inR[2u * i + 1u];
                const float c = cs[2u * i], s = cs[2u * i + 1u];
                outR[2u * i] = x0 * c + x1 * s;
                outR[2u * i + 1u] = -x0 * s + x1 * c;
            }
        }
    }
}

static void initDsv4KvWriteForward(NnCpuOpContext *context) {
    const NnDsv4KvWriteOpConfig *cfg = (const NnDsv4KvWriteOpConfig *)context->opConfig;
    const NnUint cap = cfg->ringCapacity ? cfg->ringCapacity : cfg->windowSize;
    ASSERT_EQ((NnUint)context->outputSize.length, cap * context->inputSize.x);
}

static void dsv4KvWriteForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4KvWriteOpConfig *cfg = (const NnDsv4KvWriteOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    const NnUint headDim = context->inputSize.x;
    const NnUint cap = cfg->ringCapacity ? cfg->ringCapacity : cfg->windowSize;
    float *cache = (float *)context->output[0];
    SPLIT_THREADS(start, end, headDim, nThreads, threadIndex);
    if (start >= end) return;
    for (NnUint b = 0u; b < batchSize; b++) {
        const NnUint pos = (NnUint)positions[b];
        const NnUint slot = pos % cap;
        const float *src = (const float *)context->input[b];
        std::memcpy(cache + (NnSize)slot * headDim + start, src + start, (NnSize)(end - start) * sizeof(float));
    }
}

static void initDsv4SwaAttForward(NnCpuOpContext *context) {
    const NnDsv4SwaAttOpConfig *cfg = (const NnDsv4SwaAttOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, cfg->localHeads * cfg->headDim);
    ASSERT_EQ(context->outputSize.x, cfg->localHeads * cfg->headDim);
    ASSERT_EQ(context->weightSize.x, cfg->localHeads);
}

static void dsv4SwaAttForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4SwaAttOpConfig *cfg = (const NnDsv4SwaAttOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    const float *kvCache = (const float *)context->buffers[cfg->kvCacheBufferIndex];
    const float *sinks = (const float *)context->weight;
    const NnUint headDim = cfg->headDim;
    const NnUint win = cfg->windowSize;
    const NnUint cap = cfg->ringCapacity ? cfg->ringCapacity : win;
    const NnUint total = batchSize * cfg->localHeads;
    SPLIT_THREADS(start, end, total, nThreads, threadIndex);

    std::vector<float> scores(win);
    for (NnUint idx = start; idx < end; idx++) {
        const NnUint b = idx / cfg->localHeads;
        const NnUint h = idx % cfg->localHeads;
        const NnUint pos = (NnUint)positions[b];
        const NnUint startPos = (pos + 1u > win) ? (pos + 1u - win) : 0u;
        const NnUint nAttend = pos - startPos + 1u;
        const float *q = (const float *)context->input[b] + (NnSize)h * headDim;
        float *out = (float *)context->output[b] + (NnSize)h * headDim;

        float maxScore = sinks[h];
        for (NnUint t = 0u; t < nAttend; t++) {
            const float *k = kvCache + (NnSize)((startPos + t) % cap) * headDim;
            float dot = 0.0f;
#if defined(__AVX2__)
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            NnUint d = 0u;
            for (; d + 15u < headDim; d += 16u) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), _mm256_loadu_ps(k + d), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8u), _mm256_loadu_ps(k + d + 8u), acc1);
            }
            dot = horizontalSum_avx2(_mm256_add_ps(acc0, acc1));
            for (; d < headDim; d++) dot += q[d] * k[d];
#else
            for (NnUint d = 0u; d < headDim; d++) dot += q[d] * k[d];
#endif
            const float s = dot * cfg->kqScale;
            scores[t] = s;
            if (s > maxScore) maxScore = s;
        }
        float denom = std::exp(sinks[h] - maxScore);
        for (NnUint t = 0u; t < nAttend; t++) {
            scores[t] = std::exp(scores[t] - maxScore);
            denom += scores[t];
        }
        const float invDenom = 1.0f / denom;
        std::memset(out, 0, (NnSize)headDim * sizeof(float));
        for (NnUint t = 0u; t < nAttend; t++) {
            const float w = scores[t] * invDenom;
            const float *v = kvCache + (NnSize)((startPos + t) % cap) * headDim;
#if defined(__AVX2__)
            const __m256 vw = _mm256_set1_ps(w);
            NnUint d = 0u;
            for (; d + 7u < headDim; d += 8u) {
                _mm256_storeu_ps(out + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d), _mm256_loadu_ps(out + d)));
            }
            for (; d < headDim; d++) out[d] += w * v[d];
#else
            for (NnUint d = 0u; d < headDim; d++) out[d] += w * v[d];
#endif
        }
    }
}

static void initDsv4GroupMatmulForward(NnCpuOpContext *context) {
    const NnDsv4GroupMatmulOpConfig *cfg = (const NnDsv4GroupMatmulOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, cfg->nGroups * cfg->groupIn);
    ASSERT_EQ(context->outputSize.x, cfg->nGroups * cfg->groupOut);
    ASSERT_EQ(context->weightSize.z, cfg->nGroups);
    ASSERT_EQ(context->weightSize.y, cfg->groupIn);
    ASSERT_EQ(context->weightSize.x, cfg->groupOut);
}

static void dsv4GroupMatmulForward_Q80_Q80_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4GroupMatmulOpConfig *cfg = (const NnDsv4GroupMatmulOpConfig *)context->opConfig;
    const NnUint nbIn = cfg->groupIn / Q80_BLOCK_SIZE;
#if defined(__AVX2__) && defined(__F16C__)
    if (context->weightRepacked) {
        const NnUint nRowGroups = cfg->groupOut / 8u;
        const NnUint totalUnits = cfg->nGroups * nRowGroups;
        SPLIT_THREADS(uStart, uEnd, totalUnits, nThreads, threadIndex);
        for (NnUint b = 0u; b < batchSize; b++) {
            const NnBlockQ80 *inRow = (const NnBlockQ80 *)context->input[b];
            float *outRow = (float *)context->output[b];
            NnUint u = uStart;
            while (u < uEnd) {
                const NnUint grp = u / nRowGroups;
                const NnUint gStart = u % nRowGroups;
                const NnUint gEnd = std::min(nRowGroups, gStart + (uEnd - u));
                matmulRepacked_Q80_Q80x8_F32(
                    outRow + (NnSize)grp * cfg->groupOut,
                    inRow + (NnSize)grp * nbIn,
                    (const NnBlockQ80x8 *)&context->weight[(NnSize)grp * context->weightSize.nBytesXY],
                    cfg->groupIn, gStart, gEnd);
                u += gEnd - gStart;
            }
        }
        return;
    }
#endif
    for (NnUint b = 0u; b < batchSize; b++) {
        const NnBlockQ80 *inRow = (const NnBlockQ80 *)context->input[b];
        float *outRow = (float *)context->output[b];
        for (NnUint grp = 0u; grp < cfg->nGroups; grp++) {
            matmul_Q80_Q80_F32(
                outRow + (NnSize)grp * cfg->groupOut,
                inRow + (NnSize)grp * nbIn,
                (const NnBlockQ80 *)&context->weight[(NnSize)grp * context->weightSize.nBytesXY],
                cfg->groupIn, cfg->groupOut, nThreads, threadIndex);
        }
    }
}

static void dsv4GroupMatmulForward_Q80_Q40_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4GroupMatmulOpConfig *cfg = (const NnDsv4GroupMatmulOpConfig *)context->opConfig;
    const NnUint nbIn = cfg->groupIn / Q80_BLOCK_SIZE;
#if defined(__AVX2__) && defined(__F16C__)
    if (context->weightRepacked) {
        const NnUint nRowGroups = cfg->groupOut / 8u;
        const NnUint totalUnits = cfg->nGroups * nRowGroups;
        SPLIT_THREADS(uStart, uEnd, totalUnits, nThreads, threadIndex);
        for (NnUint b = 0u; b < batchSize; b++) {
            const NnBlockQ80 *inRow = (const NnBlockQ80 *)context->input[b];
            float *outRow = (float *)context->output[b];
            NnUint u = uStart;
            while (u < uEnd) {
                const NnUint grp = u / nRowGroups;
                const NnUint gStart = u % nRowGroups;
                const NnUint gEnd = std::min(nRowGroups, gStart + (uEnd - u));
                matmulRepacked_Q80_Q40x8_F32(
                    outRow + (NnSize)grp * cfg->groupOut,
                    inRow + (NnSize)grp * nbIn,
                    (const NnBlockQ40x8 *)&context->weight[(NnSize)grp * context->weightSize.nBytesXY],
                    cfg->groupIn, gStart, gEnd);
                u += gEnd - gStart;
            }
        }
        return;
    }
#endif
    for (NnUint b = 0u; b < batchSize; b++) {
        const NnBlockQ80 *inRow = (const NnBlockQ80 *)context->input[b];
        float *outRow = (float *)context->output[b];
        for (NnUint grp = 0u; grp < cfg->nGroups; grp++) {
            matmul_Q80_Q40_F32(
                outRow + (NnSize)grp * cfg->groupOut,
                (NnBlockQ80 *)(inRow + (NnSize)grp * nbIn),
                (NnBlockQ40 *)&context->weight[(NnSize)grp * context->weightSize.nBytesXY],
                cfg->groupIn, cfg->groupOut, nThreads, threadIndex);
        }
    }
}

static void initDsv4MoeGateForward(NnCpuOpContext *context) {
    const NnDsv4MoeGateOpConfig *cfg = (const NnDsv4MoeGateOpConfig *)context->opConfig;
    ASSERT_EQ(context->outputSize.z, cfg->k);
    ASSERT_EQ(context->outputSize.y, context->nBatches);
    ASSERT_EQ(context->outputSize.x, 1u);
    ASSERT_EQ(context->weightSize.x, context->inputSize.x);
}

static void dsv4MoeGateForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4MoeGateOpConfig *cfg = (const NnDsv4MoeGateOpConfig *)context->opConfig;
    const NnUint nExperts = context->inputSize.x;
    const float *bias = (const float *)context->weight;
    float *indexes = (float *)context->buffers[cfg->indexesBufferIndex];

    std::vector<float> probs(nExperts);
    std::vector<NnUint> pos(cfg->k);
    std::vector<float> selVal(cfg->k);

    for (NnUint b = threadIndex; b < batchSize; b += nThreads) {
        const float *logits = (const float *)context->input[b];

        NnUint count = 0u;
        for (NnUint i = 0u; i < nExperts; i++) {
            const float x = logits[i];
            const float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
            const float p = std::sqrt(sp);
            probs[i] = p;
            const float s = p + bias[i];
            if (count == cfg->k && !(s > selVal[count - 1u]))
                continue;
            NnUint j = (count < cfg->k) ? count++ : (cfg->k - 1u);
            while (j > 0u && selVal[j - 1u] < s) {
                selVal[j] = selVal[j - 1u];
                pos[j] = pos[j - 1u];
                j--;
            }
            selVal[j] = s;
            pos[j] = i;
        }
        float sum = 0.0f;
        for (NnUint j = 0u; j < cfg->k; j++) {
            indexes[b * cfg->k + j] = (float)pos[j];
            sum += probs[pos[j]];
        }
        const float scale = (cfg->normWeights && cfg->k > 1u)
            ? (cfg->routedScale / (sum + cfg->normEps))
            : cfg->routedScale;
        for (NnUint j = 0u; j < cfg->k; j++)
            *(float *)context->output[j * context->outputSize.y + b] = probs[pos[j]] * scale;
    }
}

static void initDsv4SwigluClampForward(NnCpuOpContext *context) {
    const NnDsv4SwigluClampOpConfig *cfg = (const NnDsv4SwigluClampOpConfig *)context->opConfig;
    const NnBufferConfig *upCfg = &context->bufferConfigs[cfg->upBufferIndex];
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);
    ASSERT_EQ(context->inputSize.z, context->outputSize.z);
    ASSERT_EQ(upCfg->size.x, context->inputSize.x);
    ASSERT_EQ(upCfg->size.y, context->inputSize.y);
    ASSERT_EQ(upCfg->size.z, context->inputSize.z);
}

static void dsv4SwigluClampForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4SwigluClampOpConfig *cfg = (const NnDsv4SwigluClampOpConfig *)context->opConfig;
    const float *upBase = (const float *)context->buffers[cfg->upBufferIndex];
    const float limit = cfg->limit;
    const NnUint len = context->inputSize.x;
    SPLIT_THREADS(start, end, len, nThreads, threadIndex);
    if (start >= end) return;

    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        const NnUint zOff = z * context->inputSize.y;
        for (NnUint b = 0u; b < batchSize; b++) {
            const float *gate = (const float *)context->input[zOff + b];
            const float *up = upBase + (NnSize)(zOff + b) * len;
            float *out = (float *)context->output[zOff + b];
            for (NnUint i = start; i < end; i++) {
                const float g = (gate[i] > limit) ? limit : gate[i];
                float u = up[i];
                if (u > limit) u = limit;
                else if (u < -limit) u = -limit;
                out[i] = (g / (1.0f + std::exp(-g))) * u;
            }
        }
    }
}

static int openEngramTableFd(const NnDsv4EngramEmbedOpConfig *cfg) {
#if !defined(_WIN32)
    static int cachedFd = -2;
    static std::string cachedPath;
    const char *envPath = std::getenv("DLLAMA_ENGRAM_FILE");
    const char *path = (envPath != nullptr && envPath[0] != 0) ? envPath : cfg->tableFilePath;
    if (path == nullptr || path[0] == 0)
        return -1;
    if (cachedFd >= 0 && cachedPath == path)
        return cachedFd;
    int fd = ::open(path, O_RDONLY);
    if (fd >= 0) {
        cachedFd = fd;
        cachedPath = path;
    }
    return fd;
#else
    (void)cfg;
    return -1;
#endif
}

static void initDsv4EngramEmbedForward(NnCpuOpContext *context) {
    const NnDsv4EngramEmbedOpConfig *cfg = (const NnDsv4EngramEmbedOpConfig *)context->opConfig;
    const NnUint nHeads = (cfg->nGram - 1u) * cfg->headsPerGram;
    ASSERT_EQ(context->inputSize.x, 1u);
    ASSERT_EQ(context->outputSize.x, nHeads * cfg->headDim);
}

struct EngramRamShard {
    std::uint64_t rowStart;
    std::uint64_t rowEnd;
    NnByte *data;
};
static std::mutex gEngramRamMu;
static std::unordered_map<const void *, EngramRamShard> gEngramRamMap;

static void dsv4EngramPreloadRam(NnCpuOpContext *context) {
#if !defined(_WIN32)
    const NnDsv4EngramEmbedOpConfig *cfg = (const NnDsv4EngramEmbedOpConfig *)context->opConfig;
    if (cfg == nullptr || cfg->loadToRam == 0u || envSet("DLLAMA_ENGRAM_SKIP"))
        return;
    const NnUint nCols = (cfg->nGram - 1u) * cfg->headsPerGram;
    const NnUint colStart = cfg->colStart;
    const NnUint colCount = (cfg->colCount > 0u) ? cfg->colCount : nCols;
    const NnSize rowBytes = (NnSize)(cfg->headDim / Q80_BLOCK_SIZE) * sizeof(NnBlockQ80);

    // Read 512B trailer (uint64 tableFileOffset + char path[504]) appended to engram_embed weight
    const NnByte *meta = context->weight + (NnSize)(context->weightSize.x - 128u) * sizeof(float);
    std::uint64_t fileBaseOff = 0u;
    std::memcpy(&fileBaseOff, meta, sizeof(fileBaseOff));
    std::string path((const char *)(meta + sizeof(fileBaseOff)));
    if (const char *envPath = std::getenv("DLLAMA_ENGRAM_FILE"))
        if (envPath[0] != 0) path = envPath;
    if (const char *envOff = std::getenv("DLLAMA_ENGRAM_OFFSET"))
        if (envOff[0] != 0) fileBaseOff = std::strtoull(envOff, nullptr, 10);
    if (path.empty()) return;

    std::uint64_t rowStart = UINT64_MAX, rowEnd = 0u;
    for (NnUint c = colStart; c < colStart + colCount; c++) {
        if (cfg->offsets[c] < rowStart) rowStart = cfg->offsets[c];
        const std::uint64_t e = cfg->offsets[c] + cfg->vocabSizes[c];
        if (e > rowEnd) rowEnd = e;
    }
    if (rowEnd <= rowStart) return;
    const NnSize totalBytes = (NnSize)(rowEnd - rowStart) * rowBytes;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "⚠️ Engram RAM preload failed to open %s\n", path.c_str());
        return;
    }
    void *mem = ::mmap(nullptr, totalBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("Engram RAM preload mmap failed");
    }
#if defined(MADV_HUGEPAGE)
    ::madvise(mem, totalBytes, MADV_HUGEPAGE);
#endif
    NnByte *buf = (NnByte *)mem;
    const auto t0 = std::chrono::steady_clock::now();
    const NnSize chunkBytes = 64u * 1024u * 1024u;
    const std::uint64_t startOff = fileBaseOff + rowStart * (std::uint64_t)rowBytes;
    NnSize done = 0u;
    while (done < totalBytes) {
        const NnSize want = std::min(chunkBytes, totalBytes - done);
        ssize_t got = ::pread(fd, buf + done, want, (off_t)(startOff + done));
        if (got <= 0) {
            ::munmap(buf, totalBytes);
            ::close(fd);
            throw std::runtime_error("Engram RAM preload short pread");
        }
#if defined(__linux__)
        ::posix_fadvise(fd, (off_t)(startOff + done), (off_t)got, POSIX_FADV_DONTNEED);
#endif
        done += (NnSize)got;
    }
    ::close(fd);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("🧠 Engram RAM [cols %u..%u]: loaded %.2f GB in %.1fs (%.0f MB/s)\n",
        colStart, colStart + colCount - 1u, (double)totalBytes / 1e9, secs, (double)totalBytes / (secs * 1e6));
    fflush(stdout);
    std::lock_guard<std::mutex> lk(gEngramRamMu);
    gEngramRamMap[context->opConfig] = EngramRamShard{ rowStart, rowEnd, buf };
#else
    (void)context;
#endif
}

static NnSpinBarrier gEngramBar;
static std::vector<std::uint64_t> gEngramRowIdxs;
static int gEngramActiveFd = -1;
static const EngramRamShard *gEngramActiveRam = nullptr;

// Thread 0 updates token history & hashes owned (batch, col) row IDs; all threads copy from RAM (or pread) in parallel.
static void dsv4EngramEmbedForward_F32_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4EngramEmbedOpConfig *cfg = (const NnDsv4EngramEmbedOpConfig *)context->opConfig;
    const NnUint nGram = cfg->nGram;
    const NnUint hpg = cfg->headsPerGram;
    const NnUint nCols = (nGram - 1u) * hpg;
    const NnUint colStart = cfg->colStart;
    const NnUint colCount = (cfg->colCount > 0u) ? cfg->colCount : nCols;
    const NnSize rowBytes = (NnSize)(cfg->headDim / Q80_BLOCK_SIZE) * sizeof(NnBlockQ80);
    const NnUint totalReads = batchSize * colCount;

    if (threadIndex == 0u) {
        const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
        std::int32_t *history = (std::int32_t *)context->buffers[cfg->historyBufferIndex];
        const std::int32_t *tokenMap = (const std::int32_t *)context->weight;
        const NnUint vocabSize = cfg->loadToRam ? (context->weightSize.x - 128u) : context->weightSize.x;
        const std::int64_t pad = (cfg->padTokenId < vocabSize) ? (std::int64_t)tokenMap[cfg->padTokenId] : 0;
        auto cid = [&](std::int32_t t) -> std::int64_t {
            return (t < 0 || (NnUint)t >= vocabSize) ? -1 : (std::int64_t)tokenMap[t];
        };

        gEngramActiveRam = nullptr;
        if (cfg->loadToRam && !envSet("DLLAMA_ENGRAM_SKIP")) {
            auto it = gEngramRamMap.find(context->opConfig);
            if (it != gEngramRamMap.end()) gEngramActiveRam = &it->second;
        }
        gEngramActiveFd = (gEngramActiveRam != nullptr || envSet("DLLAMA_ENGRAM_SKIP")) ? -1 : openEngramTableFd(cfg);
        if (gEngramRowIdxs.size() < totalReads) gEngramRowIdxs.resize(totalReads);

        for (NnUint b = 0u; b < batchSize; b++) {
            const NnUint pos = (NnUint)positions[b];
            const std::int32_t tok = (std::int32_t)(*((const float *)context->input[b]));
            history[pos] = tok;

            if (gEngramActiveRam == nullptr && gEngramActiveFd < 0) continue;

            std::uint64_t toks[NN_NGRAM_MAX_GRAM];
            std::int64_t c = cid(tok);
            bool blocked = (c == -1);
            toks[0] = (std::uint64_t)(blocked ? pad : c);
            for (NnUint s = 1u; s < nGram; s++) {
                c = (pos < s) ? -1 : cid(history[pos - s]);
                blocked = blocked || (c == -1);
                toks[s] = (std::uint64_t)(blocked ? pad : c);
            }
            std::uint64_t rolling = toks[0] * cfg->multipliers[0];
            for (NnUint o = 1u; o < nGram; o++) {
                rolling ^= toks[o] * cfg->multipliers[o];
                for (NnUint h = 0u; h < hpg; h++) {
                    const NnUint col = (o - 1u) * hpg + h;
                    if (col >= colStart && col < colStart + colCount)
                        gEngramRowIdxs[b * colCount + (col - colStart)] = (rolling % cfg->vocabSizes[col]) + cfg->offsets[col];
                }
            }
        }
    }

    gEngramBar.wait(nThreads);

    const EngramRamShard *ram = gEngramActiveRam;
    const int fd = gEngramActiveFd;
    SPLIT_THREADS(rStart, rEnd, totalReads, nThreads, threadIndex);
    for (NnUint r = rStart; r < rEnd; r++) {
        const NnUint b = r / colCount;
        const NnUint col = colStart + (r % colCount);
        NnByte *dst = context->output[b] + (NnSize)col * rowBytes;
        if (ram != nullptr) {
            const std::uint64_t rowIdx = gEngramRowIdxs[r];
            if (rowIdx >= ram->rowStart && rowIdx < ram->rowEnd)
                std::memcpy(dst, ram->data + (NnSize)(rowIdx - ram->rowStart) * rowBytes, rowBytes);
            else
                std::memset(dst, 0, rowBytes);
            continue;
        }
        if (fd < 0) {
            std::memset(dst, 0, rowBytes);
            continue;
        }
        const std::uint64_t rowIdx = gEngramRowIdxs[r];
        const off_t fileOff = (off_t)(cfg->tableFileOffset + rowIdx * (std::uint64_t)rowBytes);
#if !defined(_WIN32)
        ssize_t got = ::pread(fd, dst, rowBytes, fileOff);
        if (got != (ssize_t)rowBytes)
            std::memset(dst, 0, rowBytes);
#else
        (void)fileOff;
        std::memset(dst, 0, rowBytes);
#endif
    }
}

static void initDsv4EngramGateForward(NnCpuOpContext *context) {
    const NnDsv4EngramGateOpConfig *cfg = (const NnDsv4EngramGateOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, (cfg->hcCount + 1u) * cfg->dim);
    ASSERT_EQ(context->outputSize.x, cfg->hcCount * cfg->dim);
    ASSERT_EQ(context->weightSize.x, cfg->hcCount * cfg->dim);
}

static void dsv4EngramGateForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4EngramGateOpConfig *cfg = (const NnDsv4EngramGateOpConfig *)context->opConfig;
    const NnUint hc = cfg->hcCount;
    const NnUint dim = cfg->dim;
    const float *egate = (const float *)context->weight;
    const float invSqrtDim = 1.0f / std::sqrt((float)dim);
    const NnUint total = batchSize * hc;
    SPLIT_THREADS(start, end, total, nThreads, threadIndex);

    for (NnUint idx = start; idx < end; idx++) {
        const NnUint b = idx / hc;
        const NnUint s = idx % hc;
        const float *kv = (const float *)context->input[b];
        const float *key = kv + (NnSize)s * dim;
        const float *val = kv + (NnSize)hc * dim;
        const float *eg = egate + (NnSize)s * dim;
        float *res = (float *)context->buffers[cfg->resBufferIndex] + (NnSize)(b * hc + s) * dim;
        float *out = (float *)context->output[b] + (NnSize)s * dim;

        float sumSqX = 0.0f, sumSqK = 0.0f;
#if defined(__AVX2__)
        __m256 ax = _mm256_setzero_ps(), ak = _mm256_setzero_ps();
        NnUint i = 0u;
        for (; i + 7u < dim; i += 8u) {
            const __m256 vx = _mm256_loadu_ps(res + i);
            const __m256 vk = _mm256_loadu_ps(key + i);
            ax = _mm256_fmadd_ps(vx, vx, ax);
            ak = _mm256_fmadd_ps(vk, vk, ak);
        }
        sumSqX = horizontalSum_avx2(ax);
        sumSqK = horizontalSum_avx2(ak);
        for (; i < dim; i++) { sumSqX += res[i] * res[i]; sumSqK += key[i] * key[i]; }
#else
        for (NnUint i = 0u; i < dim; i++) { sumSqX += res[i] * res[i]; sumSqK += key[i] * key[i]; }
#endif
        const float invRmsX = 1.0f / std::sqrt(sumSqX / (float)dim + cfg->normEps);
        const float invRmsK = 1.0f / std::sqrt(sumSqK / (float)dim + cfg->normEps);
        float dot = 0.0f;
#if defined(__AVX2__)
        __m256 ad = _mm256_setzero_ps();
        NnUint j = 0u;
        for (; j + 7u < dim; j += 8u) {
            const __m256 p = _mm256_mul_ps(_mm256_loadu_ps(res + j), _mm256_loadu_ps(key + j));
            ad = _mm256_fmadd_ps(p, _mm256_loadu_ps(eg + j), ad);
        }
        dot = horizontalSum_avx2(ad);
        for (; j < dim; j++) dot += res[j] * key[j] * eg[j];
#else
        for (NnUint j = 0u; j < dim; j++) dot += res[j] * key[j] * eg[j];
#endif
        dot *= invRmsX * invRmsK * invSqrtDim;
        const float mag = std::sqrt(std::max(std::fabs(dot), 1e-6f));
        const float signedMag = (dot < 0.0f) ? -mag : mag;
        const float gate = 1.0f / (1.0f + std::exp(-signedMag));
#if defined(__AVX2__)
        const __m256 vg = _mm256_set1_ps(gate);
        NnUint k = 0u;
        for (; k + 7u < dim; k += 8u) {
            _mm256_storeu_ps(out + k, _mm256_fmadd_ps(vg, _mm256_loadu_ps(val + k), _mm256_loadu_ps(res + k)));
        }
        for (; k < dim; k++) out[k] = res[k] + gate * val[k];
#else
        for (NnUint k = 0u; k < dim; k++) out[k] = res[k] + gate * val[k];
#endif
    }
}



// ============================================================================
// DeepSeek-V4.1 Fused High-Throughput Ops
// ============================================================================

static inline void dsv4QuantizeBlock32_avx2(const float *vals, NnBlockQ80 *outBlk) {
#if defined(__AVX2__) && defined(__F16C__)
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v0 = _mm256_loadu_ps(vals);
    const __m256 v1 = _mm256_loadu_ps(vals + 8);
    const __m256 v2 = _mm256_loadu_ps(vals + 16);
    const __m256 v3 = _mm256_loadu_ps(vals + 24);
    __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, absMask), _mm256_and_ps(v1, absMask));
    __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, absMask), _mm256_and_ps(v3, absMask));
    __m256 ma = _mm256_max_ps(m01, m23);
    __m128 m128 = _mm_max_ps(_mm256_extractf128_ps(ma, 1), _mm256_castps256_ps128(ma));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(1, 1, 1, 1)));
    const float amax = _mm_cvtss_f32(m128);
    const float d = amax / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    outBlk->d = CONVERT_F32_TO_F16(d);
    const __m256 vid = _mm256_set1_ps(id);
    const __m256i q0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i q1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i q2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i q3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i p01 = _mm256_packs_epi32(q0, q1);
    const __m256i p23 = _mm256_packs_epi32(q2, q3);
    const __m256i p = _mm256_packs_epi16(p01, p23);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    _mm256_storeu_si256((__m256i *)outBlk->qs, _mm256_permutevar8x32_epi32(p, perm));
#else
    quantizeF32toQ80(vals, outBlk, Q80_BLOCK_SIZE, 1u, 0u);
#endif
}

// ---- 1. Fused OP_DSV4_HC_MIXES: flat RMSNorm + hc_fn (Q80x8 or F32) + Sinkhorn-20 ----
static NnSpinBarrier gHcMixBar;
alignas(64) static float gHcSumSq[128];
static std::vector<NnBlockQ80> gHcFlatQ80;
static std::vector<float> gHcFlatXd;
static std::vector<float> gHcFlatF32;
alignas(64) static float gHcPartials[128][32];

static void initDsv4HcMixesForward(NnCpuOpContext *context) {
    const NnDsv4HcMixesOpConfig *cfg = (const NnDsv4HcMixesOpConfig *)context->opConfig;
    const NnUint mixDim = (2u + cfg->hcCount) * cfg->hcCount;
    ASSERT_EQ(context->outputSize.x, mixDim);
    ASSERT_EQ((NnUint)context->weightSize.x, mixDim * context->inputSize.x + mixDim + 3u);
    const NnUint nb = context->inputSize.x / Q80_BLOCK_SIZE;
    if (gHcFlatQ80.size() < nb) gHcFlatQ80.resize(nb);
    if (gHcFlatXd.size() < nb) gHcFlatXd.resize(nb);
    if (gHcFlatF32.size() < context->inputSize.x) gHcFlatF32.resize(context->inputSize.x);
}

static inline void dsv4RunSinkhorn24(const float *m, const float *base, const float *scale,
    float *out, NnUint hc, NnUint sinkhornIters, float eps) {
    for (NnUint k = 0u; k < hc; k++) {
        const float v = m[k] * scale[0] + base[k];
        out[k] = 1.0f / (1.0f + std::exp(-v)) + eps;
    }
    for (NnUint k = 0u; k < hc; k++) {
        const float v = m[hc + k] * scale[1] + base[hc + k];
        out[hc + k] = 2.0f / (1.0f + std::exp(-v));
    }
    float c[NN_HC_MAX_STREAMS * NN_HC_MAX_STREAMS];
    for (NnUint src = 0u; src < hc; src++) {
        float maxv = -INFINITY;
        float z[NN_HC_MAX_STREAMS];
        for (NnUint dst = 0u; dst < hc; dst++) {
            const NnUint idx = 2u * hc + src * hc + dst;
            z[dst] = m[idx] * scale[2] + base[idx];
            if (z[dst] > maxv) maxv = z[dst];
        }
        float sum = 0.0f;
        for (NnUint dst = 0u; dst < hc; dst++) {
            c[src * hc + dst] = std::exp(z[dst] - maxv);
            sum += c[src * hc + dst];
        }
        const float inv = 1.0f / sum;
        for (NnUint dst = 0u; dst < hc; dst++)
            c[src * hc + dst] = c[src * hc + dst] * inv + eps;
    }
    auto normCols = [&]() {
        for (NnUint dst = 0u; dst < hc; dst++) {
            float cs = eps;
            for (NnUint src = 0u; src < hc; src++) cs += c[src * hc + dst];
            const float inv = 1.0f / cs;
            for (NnUint src = 0u; src < hc; src++) c[src * hc + dst] *= inv;
        }
    };
    auto normRows = [&]() {
        for (NnUint src = 0u; src < hc; src++) {
            float rs = eps;
            for (NnUint dst = 0u; dst < hc; dst++) rs += c[src * hc + dst];
            const float inv = 1.0f / rs;
            for (NnUint dst = 0u; dst < hc; dst++) c[src * hc + dst] *= inv;
        }
    };
    normCols();
    for (NnUint it = 1u; it < sinkhornIters; it++) {
        normRows();
        normCols();
    }
    for (NnUint k = 0u; k < hc * hc; k++)
        out[2u * hc + k] = c[k];
}

static void dsv4HcMixesForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4HcMixesOpConfig *cfg = (const NnDsv4HcMixesOpConfig *)context->opConfig;
    const NnUint hc = cfg->hcCount;
    const NnUint mixDim = (2u + hc) * hc; // 24
    const NnUint hcDim = context->inputSize.x; // 20480
    const NnUint nb = hcDim / Q80_BLOCK_SIZE;
    const float *wF32 = (const float *)context->weight;
    const float *base = wF32 + (NnSize)mixDim * hcDim;
    const float *scale = base + mixDim;
    const bool useQ80x8 = context->weightQ80 && context->weightRepacked;

    SPLIT_THREADS(bStart, bEnd, nb, nThreads, threadIndex);
    const NnUint iStart = bStart * Q80_BLOCK_SIZE;
    const NnUint iEnd = bEnd * Q80_BLOCK_SIZE;

    for (NnUint b = 0u; b < batchSize; b++) {
        const float *in = (const float *)context->input[b];

        // Phase A: parallel sum of squares over hcDim
        float ss = 0.0f;
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        for (NnUint i = iStart; i < iEnd; i += 8u) {
            const __m256 v = _mm256_loadu_ps(in + i);
            acc = _mm256_fmadd_ps(v, v, acc);
        }
        ss = horizontalSum_avx2(acc);
#else
        for (NnUint i = iStart; i < iEnd; i++) ss += in[i] * in[i];
#endif
        gHcSumSq[threadIndex] = ss;
        gHcMixBar.wait(nThreads);

        float totalSq = 0.0f;
        for (NnUint t = 0u; t < nThreads; t++) totalSq += gHcSumSq[t];
        const float invRms = 1.0f / std::sqrt(totalSq / (float)hcDim + cfg->normEps);

        // Phase B: scale & quantize slice [bStart..bEnd) into L1-hot Q80 (or F32 fallback), then K-split matmul!
        if (useQ80x8) {
#if defined(__AVX2__) && defined(__F16C__)
            const __m256 vInv = _mm256_set1_ps(invRms);
            float blkTmp[32];
            for (NnUint j = bStart; j < bEnd; j++) {
                const float *p = in + (NnSize)j * 32u;
                _mm256_storeu_ps(blkTmp + 0,  _mm256_mul_ps(_mm256_loadu_ps(p + 0),  vInv));
                _mm256_storeu_ps(blkTmp + 8,  _mm256_mul_ps(_mm256_loadu_ps(p + 8),  vInv));
                _mm256_storeu_ps(blkTmp + 16, _mm256_mul_ps(_mm256_loadu_ps(p + 16), vInv));
                _mm256_storeu_ps(blkTmp + 24, _mm256_mul_ps(_mm256_loadu_ps(p + 24), vInv));
                dsv4QuantizeBlock32_avx2(blkTmp, &gHcFlatQ80[j]);
                gHcFlatXd[j] = CONVERT_F16_TO_F32(gHcFlatQ80[j].d);
            }
            // No barrier needed before K-split! Each thread reads ONLY its own [bStart..bEnd) slice of gHcFlatQ80!
            const NnBlockQ80x8 *wBase = (const NnBlockQ80x8 *)context->weight;
            const NnUint nGroups = mixDim / 8u;
            const __m256i ones16 = _mm256_set1_epi16(1);
            for (NnUint g = 0u; g < nGroups; g++) {
                const NnBlockQ80x8 *wg = wBase + (NnSize)g * nb;
                __m256 gAcc = _mm256_setzero_ps();
                for (NnUint j = bStart; j < bEnd; j++) {
                    const int32_t *x32 = (const int32_t *)gHcFlatQ80[j].qs;
                    __m256i sum32 = _mm256_setzero_si256();
                    for (NnUint c = 0u; c < 8u; c++) {
                        const __m256i wv = _mm256_loadu_si256((const __m256i *)wg[j].qs + c);
                        const __m256i xv = _mm256_set1_epi32(x32[c]);
                        const __m256i aw = _mm256_sign_epi8(wv, wv);
                        const __m256i sx = _mm256_sign_epi8(xv, wv);
                        sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16));
                    }
                    const __m256 cs = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)wg[j].d));
                    gAcc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum32), _mm256_mul_ps(cs, _mm256_set1_ps(gHcFlatXd[j])), gAcc);
                }
                _mm256_storeu_ps(&gHcPartials[threadIndex][g * 8u], gAcc);
            }
#endif
        } else {
            for (NnUint r = 0u; r < mixDim; r++) {
                const float *wr = wF32 + (NnSize)r * hcDim;
                float s = 0.0f;
#if defined(__AVX2__)
                __m256 a = _mm256_setzero_ps();
                for (NnUint i = iStart; i < iEnd; i += 8u)
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(in + i), _mm256_loadu_ps(wr + i), a);
                s = horizontalSum_avx2(a);
#else
                for (NnUint i = iStart; i < iEnd; i++) s += in[i] * wr[i];
#endif
                gHcPartials[threadIndex][r] = s * invRms;
            }
        }

        gHcMixBar.wait(nThreads);

        if (threadIndex == 0u) {
            float m[32];
            for (NnUint r = 0u; r < mixDim; r++) {
                float sum = 0.0f;
                for (NnUint t = 0u; t < nThreads; t++) sum += gHcPartials[t][r];
                m[r] = sum;
            }
            dsv4RunSinkhorn24(m, base, scale, (float *)context->output[b], hc, cfg->sinkhornIters, cfg->hcEps);
        }
        if (b + 1u < batchSize)
            gHcMixBar.wait(nThreads);
    }
}

// ---- 2. Fused OP_DSV4_HC_PRE_NORM_CAST: HC_PRE + INV_RMS + RMS_NORM + Q80 CAST (+ optional F32 cur) ----
static NnSpinBarrier gPreNormBar;
alignas(64) static float gPreNormSumSq[128];
static std::vector<float> gPreNormTmp;

static void initDsv4HcPreNormCastForward(NnCpuOpContext *context) {
    const NnDsv4HcPreNormCastOpConfig *cfg = (const NnDsv4HcPreNormCastOpConfig *)context->opConfig;
    const NnUint dim = context->outputSize.x;
    ASSERT_EQ(context->inputSize.x, dim * cfg->hcCount);
    ASSERT_EQ(context->weightSize.x, dim);
    ASSERT_EQ(dim % Q80_BLOCK_SIZE, 0u);
    if (gPreNormTmp.size() < dim) gPreNormTmp.resize(dim);
}

static void dsv4HcPreNormCastForward_F32_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4HcPreNormCastOpConfig *cfg = (const NnDsv4HcPreNormCastOpConfig *)context->opConfig;
    const NnUint dim = context->outputSize.x;
    const NnUint nb = dim / Q80_BLOCK_SIZE;
    const NnUint hc = cfg->hcCount;
    const NnUint mixStride = (2u + hc) * hc;
    const float *mix = cfg->copyStream0 ? nullptr : (const float *)context->buffers[cfg->mixBufferIndex];
    const float *normW = (const float *)context->weight;
    float *curF32Base = (cfg->curF32BufferIndex != ~0u) ? (float *)context->buffers[cfg->curF32BufferIndex] : nullptr;

    SPLIT_THREADS(bStart, bEnd, nb, nThreads, threadIndex);
    const NnUint start = bStart * Q80_BLOCK_SIZE;
    const NnUint end = bEnd * Q80_BLOCK_SIZE;

    for (NnUint b = 0u; b < batchSize; b++) {
        const float *in = (const float *)context->input[b];
        float ss = 0.0f;
        if (cfg->copyStream0) {
#if defined(__AVX2__)
            __m256 a = _mm256_setzero_ps();
            for (NnUint i = start; i < end; i += 8u) {
                const __m256 v = _mm256_loadu_ps(in + i);
                _mm256_storeu_ps(&gPreNormTmp[i], v);
                a = _mm256_fmadd_ps(v, v, a);
            }
            ss = horizontalSum_avx2(a);
#else
            for (NnUint i = start; i < end; i++) { gPreNormTmp[i] = in[i]; ss += in[i] * in[i]; }
#endif
        } else if (hc == 4u) {
            const float *w = mix + (NnSize)b * mixStride;
            const float *s0 = in, *s1 = in + dim, *s2 = in + 2u * dim, *s3 = in + 3u * dim;
#if defined(__AVX2__)
            const __m256 vw0 = _mm256_set1_ps(w[0]), vw1 = _mm256_set1_ps(w[1]), vw2 = _mm256_set1_ps(w[2]), vw3 = _mm256_set1_ps(w[3]);
            __m256 sq = _mm256_setzero_ps();
            for (NnUint i = start; i < end; i += 8u) {
                __m256 v = _mm256_mul_ps(_mm256_loadu_ps(s0 + i), vw0);
                v = _mm256_fmadd_ps(_mm256_loadu_ps(s1 + i), vw1, v);
                v = _mm256_fmadd_ps(_mm256_loadu_ps(s2 + i), vw2, v);
                v = _mm256_fmadd_ps(_mm256_loadu_ps(s3 + i), vw3, v);
                _mm256_storeu_ps(&gPreNormTmp[i], v);
                sq = _mm256_fmadd_ps(v, v, sq);
            }
            ss = horizontalSum_avx2(sq);
#else
            for (NnUint i = start; i < end; i++) {
                float v = w[0]*s0[i] + w[1]*s1[i] + w[2]*s2[i] + w[3]*s3[i];
                gPreNormTmp[i] = v; ss += v * v;
            }
#endif
        } else {
            const float *w = mix + (NnSize)b * mixStride;
            for (NnUint i = start; i < end; i++) {
                float v = 0.0f;
                for (NnUint s = 0u; s < hc; s++) v += w[s] * in[s * dim + i];
                gPreNormTmp[i] = v; ss += v * v;
            }
        }
        gPreNormSumSq[threadIndex] = ss;
        gPreNormBar.wait(nThreads);

        float totalSq = 0.0f;
        for (NnUint t = 0u; t < nThreads; t++) totalSq += gPreNormSumSq[t];
        const float invRms = 1.0f / std::sqrt(totalSq / (float)dim + cfg->epsilon);
        NnBlockQ80 *outQ = (NnBlockQ80 *)context->output[b];
        float *outF32 = (curF32Base != nullptr) ? (curF32Base + (NnSize)b * dim) : nullptr;

        float blk[32];
        for (NnUint j = bStart; j < bEnd; j++) {
            const NnUint baseIdx = j * 32u;
#if defined(__AVX2__)
            const __m256 vInv = _mm256_set1_ps(invRms);
            for (NnUint k = 0u; k < 32u; k += 8u) {
                const __m256 v = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(&gPreNormTmp[baseIdx + k]), vInv), _mm256_loadu_ps(normW + baseIdx + k));
                _mm256_storeu_ps(blk + k, v);
                if (outF32 != nullptr) _mm256_storeu_ps(outF32 + baseIdx + k, v);
            }
#else
            for (NnUint k = 0u; k < 32u; k++) {
                const float v = gPreNormTmp[baseIdx + k] * invRms * normW[baseIdx + k];
                blk[k] = v;
                if (outF32 != nullptr) outF32[baseIdx + k] = v;
            }
#endif
            dsv4QuantizeBlock32_avx2(blk, &outQ[j]);
        }
        if (b + 1u < batchSize)
            gPreNormBar.wait(nThreads);
    }
}

// ---- 3. Fused OP_DSV4_SWA_ATT -> Q80 (+ inline inverse RoPE in L1!) ----
static void dsv4SwaAttForward_F32_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4SwaAttOpConfig *cfg = (const NnDsv4SwaAttOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    const float *kvCache = (const float *)context->buffers[cfg->kvCacheBufferIndex];
    const float *ropeCache = (cfg->ropeCacheBufferIndex != ~0u) ? (const float *)context->buffers[cfg->ropeCacheBufferIndex] : nullptr;
    const float *sinks = (const float *)context->weight;
    const NnUint headDim = cfg->headDim;
    const NnUint nbHead = headDim / Q80_BLOCK_SIZE;
    const NnUint win = cfg->windowSize;
    const NnUint cap = cfg->ringCapacity ? cfg->ringCapacity : win;
    const NnUint total = batchSize * cfg->localHeads;
    SPLIT_THREADS(start, end, total, nThreads, threadIndex);

    std::vector<float> scores(win);
    std::vector<float> outF32(headDim);
    for (NnUint idx = start; idx < end; idx++) {
        const NnUint b = idx / cfg->localHeads;
        const NnUint h = idx % cfg->localHeads;
        const NnUint pos = (NnUint)positions[b];
        const NnUint startPos = (pos + 1u > win) ? (pos + 1u - win) : 0u;
        const NnUint nAttend = pos - startPos + 1u;
        const float *q = (const float *)context->input[b] + (NnSize)h * headDim;
        float *out = outF32.data();

        float maxScore = sinks[h];
        for (NnUint t = 0u; t < nAttend; t++) {
            const float *k = kvCache + (NnSize)((startPos + t) % cap) * headDim;
            float dot = 0.0f;
#if defined(__AVX2__)
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            NnUint d = 0u;
            for (; d + 15u < headDim; d += 16u) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), _mm256_loadu_ps(k + d), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8u), _mm256_loadu_ps(k + d + 8u), acc1);
            }
            dot = horizontalSum_avx2(_mm256_add_ps(acc0, acc1));
            for (; d < headDim; d++) dot += q[d] * k[d];
#else
            for (NnUint d = 0u; d < headDim; d++) dot += q[d] * k[d];
#endif
            const float s = dot * cfg->kqScale;
            scores[t] = s;
            if (s > maxScore) maxScore = s;
        }
        float denom = std::exp(sinks[h] - maxScore);
        for (NnUint t = 0u; t < nAttend; t++) {
            scores[t] = std::exp(scores[t] - maxScore);
            denom += scores[t];
        }
        const float invDenom = 1.0f / denom;
        std::memset(out, 0, (NnSize)headDim * sizeof(float));
        for (NnUint t = 0u; t < nAttend; t++) {
            const float w = scores[t] * invDenom;
            const float *v = kvCache + (NnSize)((startPos + t) % cap) * headDim;
#if defined(__AVX2__)
            const __m256 vw = _mm256_set1_ps(w);
            NnUint d = 0u;
            for (; d + 7u < headDim; d += 8u)
                _mm256_storeu_ps(out + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d), _mm256_loadu_ps(out + d)));
            for (; d < headDim; d++) out[d] += w * v[d];
#else
            for (NnUint d = 0u; d < headDim; d++) out[d] += w * v[d];
#endif
        }
        // Inline inverse RoPE directly in L1D!
        if (ropeCache != nullptr && cfg->rotaryDim > 0u) {
            assert(pos < cfg->seqLen);
            const float *cs = ropeCache + (NnSize)pos * cfg->rotaryDim;
            float *outR = out + cfg->rotaryOffset;
            const NnUint half = cfg->rotaryDim / 2u;
            for (NnUint i = 0u; i < half; i++) {
                const float x0 = outR[2u * i], x1 = outR[2u * i + 1u];
                const float c = cs[2u * i], s = cs[2u * i + 1u];
                outR[2u * i] = x0 * c + x1 * s;
                outR[2u * i + 1u] = -x0 * s + x1 * c;
            }
        }
        // Quantize head straight from L1D into Q80 output!
        NnBlockQ80 *outQ = (NnBlockQ80 *)context->output[b] + (NnSize)h * nbHead;
        for (NnUint j = 0u; j < nbHead; j++)
            dsv4QuantizeBlock32_avx2(out + j * 32u, &outQ[j]);
    }
}

// ---- 4. Fused OP_DSV4_SWIGLU_CLAMP -> Q80 + Fused [W1, W3, SWIGLU_CLAMP_Q80] ----
static void dsv4SwigluClampForward_F32_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4SwigluClampOpConfig *cfg = (const NnDsv4SwigluClampOpConfig *)context->opConfig;
    const float *upBase = (const float *)context->buffers[cfg->upBufferIndex];
    const float limit = cfg->limit;
    const NnUint len = context->inputSize.x;
    const NnUint nb = len / Q80_BLOCK_SIZE;
    SPLIT_THREADS(bStart, bEnd, nb, nThreads, threadIndex);
    if (bStart >= bEnd) return;

    float blk[32];
    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        const NnUint zOff = z * context->inputSize.y;
        for (NnUint b = 0u; b < batchSize; b++) {
            const float *gate = (const float *)context->input[zOff + b];
            const float *up = upBase + (NnSize)(zOff + b) * len;
            NnBlockQ80 *outQ = (NnBlockQ80 *)context->output[zOff + b];
            for (NnUint j = bStart; j < bEnd; j++) {
                const NnUint base = j * 32u;
                for (NnUint k = 0u; k < 32u; k++) {
                    const float g = (gate[base + k] > limit) ? limit : gate[base + k];
                    float u = up[base + k];
                    if (u > limit) u = limit;
                    else if (u < -limit) u = -limit;
                    blk[k] = (g / (1.0f + std::exp(-g))) * u;
                }
                dsv4QuantizeBlock32_avx2(blk, &outQ[j]);
            }
        }
    }
}

// Fuses [OP_MATMUL(w1), OP_MATMUL(w3), OP_DSV4_SWIGLU_CLAMP(F32->Q80)] for BOTH MXFP4x8 routed MoE AND Q80x8/Q40x8 shared expert!
// Computes 32 output channels (4 repacked 8-row groups) straight into a 256B L1 stack buffer -> clamped SwiGLU -> Q80 block.
static bool dsv4FusedW13ClampQ80(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
#if defined(__AVX2__) && defined(__F16C__)
    if (batchSize == 0u) return false;
    const NnCpuOpContext &cw1 = contexts[0];
    const NnCpuOpContext &cw3 = contexts[1];
    const NnCpuOpContext &cact = contexts[2];
    if (!cw1.isMatmul || !cw1.weightRepacked || !cw3.isMatmul || !cw3.weightRepacked) return false;
    if (cw1.weightSize.floatType != cw3.weightSize.floatType) return false;
    if (cw1.weightSize.x != cw3.weightSize.x || cw1.weightSize.y != cw3.weightSize.y) return false;
    if (cact.outputSize.floatType != F_Q80 || cact.outputSize.x != cw1.weightSize.x) return false;
    const NnFloatType wt = cw1.weightSize.floatType;
    if (wt != F_MXFP4 && wt != F_Q80 && wt != F_Q40) return false;
    const NnUint d = cw1.weightSize.x;
    if (d % 32u != 0u) return false;

    const NnMatmulOpConfig *m1 = (const NnMatmulOpConfig *)cw1.opConfig;
    const NnMatmulOpConfig *m3 = (const NnMatmulOpConfig *)cw3.opConfig;
    if (m1->nExperts != m3->nExperts || m1->nActiveExperts != m3->nActiveExperts) return false;
    const NnDsv4SwigluClampOpConfig *actCfg = (const NnDsv4SwigluClampOpConfig *)cact.opConfig;
    const float limit = actCfg->limit;

    const NnUint nActiveOr1 = std::max(m1->nActiveExperts, 1u);
    const float *activeIdx = (m1->nActiveExperts > 0u) ? (const float *)cw1.buffers[m1->activeExpertIndexesBufferIndex] : nullptr;
    const NnUint nBlocksOut = d / 32u;
    const NnUint nb = cw1.weightSize.y / Q80_BLOCK_SIZE;

    // Precompute x scales & biases once per batch row (all active experts share the identical input row x!)
    const NnUint totalUnits = nActiveOr1 * nBlocksOut;
    SPLIT_THREADS(uStart, uEnd, totalUnits, nThreads, threadIndex);
    if (uStart >= uEnd) return true;

    float xdStack[512];
    int32_t xbStack[512];
    std::vector<float> xdHeap;
    std::vector<int32_t> xbHeap;
    float *xd = xdStack;
    int32_t *xb = xbStack;
    if (nb > 512u) {
        xdHeap.resize(nb); xbHeap.resize(nb);
        xd = xdHeap.data(); xb = xbHeap.data();
    }

    float gBuf[32], uBuf[32], actBuf[32];
    for (NnUint y = 0u; y < batchSize; y++) {
        // Note: input[0 * inputSize.y + y] has the input vector (repeated across z for MoE)
        const NnBlockQ80 *x0 = (const NnBlockQ80 *)cw1.input[y];
        for (NnUint j = 0u; j < nb; j++) {
            xd[j] = CONVERT_F16_TO_F32(x0[j].d);
            if (wt == F_MXFP4) xb[j] = nnQ80BlockSum12_avx2(&x0[j]);
            else if (wt == F_Q40) xb[j] = nnQ80BlockSum8_avx2(&x0[j]);
        }

        for (NnUint u = uStart; u < uEnd; u++) {
            const NnUint e = u / nBlocksOut;
            const NnUint blkOut = u % nBlocksOut;
            const NnUint ex = (m1->nActiveExperts == 0u) ? 0u : (NnUint)activeIdx[y * m1->nActiveExperts + e];
            const NnUint inZ = (cw1.inputSize.z == 1u) ? 0u : e;
            const NnBlockQ80 *x = (const NnBlockQ80 *)cw1.input[inZ * cw1.inputSize.y + y];
            const NnUint g0 = blkOut * 4u;

            if (wt == F_MXFP4) {
                const NnBlockMXFP4x8 *w1 = (const NnBlockMXFP4x8 *)&cw1.weight[(NnSize)ex * cw1.weightSize.nBytesXY];
                const NnBlockMXFP4x8 *w3 = (const NnBlockMXFP4x8 *)&cw3.weight[(NnSize)ex * cw3.weightSize.nBytesXY];
                nnMatmulRepackedCore_Q80_MXFP4x8_F32(gBuf - (NnSize)g0 * 8u, x, xd, xb, w1, nb, g0, g0 + 4u);
                nnMatmulRepackedCore_Q80_MXFP4x8_F32(uBuf - (NnSize)g0 * 8u, x, xd, xb, w3, nb, g0, g0 + 4u);
            } else if (wt == F_Q80) {
                const NnBlockQ80x8 *w1 = (const NnBlockQ80x8 *)&cw1.weight[(NnSize)ex * cw1.weightSize.nBytesXY];
                const NnBlockQ80x8 *w3 = (const NnBlockQ80x8 *)&cw3.weight[(NnSize)ex * cw3.weightSize.nBytesXY];
                nnMatmulRepackedCore_Q80_Q80x8_F32(gBuf - (NnSize)g0 * 8u, x, xd, w1, nb, g0, g0 + 4u);
                nnMatmulRepackedCore_Q80_Q80x8_F32(uBuf - (NnSize)g0 * 8u, x, xd, w3, nb, g0, g0 + 4u);
            } else {
                const NnBlockQ40x8 *w1 = (const NnBlockQ40x8 *)&cw1.weight[(NnSize)ex * cw1.weightSize.nBytesXY];
                const NnBlockQ40x8 *w3 = (const NnBlockQ40x8 *)&cw3.weight[(NnSize)ex * cw3.weightSize.nBytesXY];
                nnMatmulRepackedCore_Q80_Q40x8_F32(gBuf - (NnSize)g0 * 8u, x, xd, xb, w1, nb, g0, g0 + 4u);
                nnMatmulRepackedCore_Q80_Q40x8_F32(uBuf - (NnSize)g0 * 8u, x, xd, xb, w3, nb, g0, g0 + 4u);
            }
            for (NnUint k = 0u; k < 32u; k++) {
                const float g = (gBuf[k] > limit) ? limit : gBuf[k];
                float upv = uBuf[k];
                if (upv > limit) upv = limit;
                else if (upv < -limit) upv = -limit;
                actBuf[k] = (g / (1.0f + std::exp(-g))) * upv;
            }
            NnBlockQ80 *outQ = (NnBlockQ80 *)cact.output[e * cact.outputSize.y + y];
            dsv4QuantizeBlock32_avx2(actBuf, &outQ[blkOut]);
        }
    }
    return true;
#else
    (void)contexts; (void)nThreads; (void)threadIndex; (void)batchSize;
    return false;
#endif
}


// ============================================================================
// DeepSeek-V4.1 DSpark Speculative Decoding Ops
// ============================================================================

static void initDsv4DsparkFeatForward(NnCpuOpContext *context) {
    const NnDsv4DsparkFeatOpConfig *cfg = (const NnDsv4DsparkFeatOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x % cfg->hcCount, 0u);
    const NnUint dim = context->inputSize.x / cfg->hcCount;
    ASSERT_EQ(context->outputSize.x, dim * cfg->nTargetLayers);
    assert(cfg->slotIndex < cfg->nTargetLayers);
}

static void dsv4DsparkFeatForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4DsparkFeatOpConfig *cfg = (const NnDsv4DsparkFeatOpConfig *)context->opConfig;
    const NnUint hc = cfg->hcCount;
    const NnUint dim = context->inputSize.x / hc;
    const NnUint outOff = cfg->slotIndex * dim;
    const float invHc = 1.0f / (float)hc;
    SPLIT_THREADS(start, end, dim, nThreads, threadIndex);
    if (start >= end) return;

    for (NnUint b = 0u; b < batchSize; b++) {
        const float *in = (const float *)context->input[b];
        float *out = (float *)context->output[b] + outOff;
        if (hc == 4u) {
            const float *s0 = in;
            const float *s1 = in + dim;
            const float *s2 = in + 2u * dim;
            const float *s3 = in + 3u * dim;
            NnUint i = start;
#if defined(__AVX2__)
            const __m256 vinv = _mm256_set1_ps(0.25f);
            for (; i + 7u < end; i += 8u) {
                __m256 sum = _mm256_add_ps(_mm256_loadu_ps(s0 + i), _mm256_loadu_ps(s1 + i));
                sum = _mm256_add_ps(sum, _mm256_add_ps(_mm256_loadu_ps(s2 + i), _mm256_loadu_ps(s3 + i)));
                _mm256_storeu_ps(out + i, _mm256_mul_ps(sum, vinv));
            }
#endif
            for (; i < end; i++)
                out[i] = 0.25f * (s0[i] + s1[i] + s2[i] + s3[i]);
        } else {
            for (NnUint i = start; i < end; i++) {
                float acc = 0.0f;
                for (NnUint k = 0u; k < hc; k++) acc += in[k * dim + i];
                out[i] = acc * invHc;
            }
        }
    }
}

static void initDsv4DsparkAttForward(NnCpuOpContext *context) {
    const NnDsv4DsparkAttOpConfig *cfg = (const NnDsv4DsparkAttOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, cfg->localHeads * cfg->headDim);
    ASSERT_EQ(context->outputSize.x, cfg->localHeads * cfg->headDim);
    ASSERT_EQ(context->weightSize.x, cfg->localHeads);
}

static inline void dsv4DsparkAttHeadCore(
    const float *q, const float *kvCache, const float *blockKv,
    NnUint startPos, NnUint nHist, NnUint cap, NnUint batchSize,
    NnUint headDim, float kqScale, float sinkVal,
    float *scores, float *out
) {
    const NnUint nTotal = nHist + batchSize;
    float maxScore = sinkVal;
    for (NnUint t = 0u; t < nTotal; t++) {
        const float *k = (t < nHist)
            ? (kvCache + (NnSize)((startPos + t) % cap) * headDim)
            : (blockKv + (NnSize)(t - nHist) * headDim);
        float dot = 0.0f;
#if defined(__AVX2__)
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        NnUint d = 0u;
        for (; d + 15u < headDim; d += 16u) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), _mm256_loadu_ps(k + d), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8u), _mm256_loadu_ps(k + d + 8u), acc1);
        }
        dot = horizontalSum_avx2(_mm256_add_ps(acc0, acc1));
        for (; d < headDim; d++) dot += q[d] * k[d];
#else
        for (NnUint d = 0u; d < headDim; d++) dot += q[d] * k[d];
#endif
        const float sc = dot * kqScale;
        scores[t] = sc;
        if (sc > maxScore) maxScore = sc;
    }
    float denom = std::exp(sinkVal - maxScore);
    for (NnUint t = 0u; t < nTotal; t++) {
        scores[t] = std::exp(scores[t] - maxScore);
        denom += scores[t];
    }
    const float invDenom = 1.0f / denom;
    std::memset(out, 0, (NnSize)headDim * sizeof(float));
    for (NnUint t = 0u; t < nTotal; t++) {
        const float w = scores[t] * invDenom;
        const float *v = (t < nHist)
            ? (kvCache + (NnSize)((startPos + t) % cap) * headDim)
            : (blockKv + (NnSize)(t - nHist) * headDim);
#if defined(__AVX2__)
        const __m256 vw = _mm256_set1_ps(w);
        NnUint d = 0u;
        for (; d + 7u < headDim; d += 8u)
            _mm256_storeu_ps(out + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d), _mm256_loadu_ps(out + d)));
        for (; d < headDim; d++) out[d] += w * v[d];
#else
        for (NnUint d = 0u; d < headDim; d++) out[d] += w * v[d];
#endif
    }
}

static void dsv4DsparkAttForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4DsparkAttOpConfig *cfg = (const NnDsv4DsparkAttOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    const float *kvCache = (const float *)context->buffers[cfg->kvCacheBufferIndex];
    const float *blockKv = (const float *)context->buffers[cfg->blockKvBufferIndex];
    const float *ropeCache = (cfg->ropeCacheBufferIndex != ~0u) ? (const float *)context->buffers[cfg->ropeCacheBufferIndex] : nullptr;
    const float *sinks = (const float *)context->weight;
    const NnUint headDim = cfg->headDim;
    const NnUint win = cfg->windowSize;
    const NnUint cap = cfg->ringCapacity ? cfg->ringCapacity : win;
    const NnUint basePos = (NnUint)positions[0];
    const NnUint startPos = (basePos > win) ? (basePos - win) : 0u;
    const NnUint nHist = basePos - startPos;
    const NnUint total = batchSize * cfg->localHeads;
    SPLIT_THREADS(start, end, total, nThreads, threadIndex);

    std::vector<float> scores(nHist + batchSize);
    for (NnUint idx = start; idx < end; idx++) {
        const NnUint b = idx / cfg->localHeads;
        const NnUint h = idx % cfg->localHeads;
        const NnUint pos = (NnUint)positions[b];
        const float *q = (const float *)context->input[b] + (NnSize)h * headDim;
        float *out = (float *)context->output[b] + (NnSize)h * headDim;
        dsv4DsparkAttHeadCore(q, kvCache, blockKv, startPos, nHist, cap, batchSize, headDim, cfg->kqScale, sinks[h], scores.data(), out);
        if (ropeCache != nullptr && cfg->rotaryDim > 0u) {
            assert(pos < cfg->seqLen);
            const float *cs = ropeCache + (NnSize)pos * cfg->rotaryDim;
            float *outR = out + cfg->rotaryOffset;
            const NnUint half = cfg->rotaryDim / 2u;
            for (NnUint i = 0u; i < half; i++) {
                const float x0 = outR[2u * i], x1 = outR[2u * i + 1u];
                const float c = cs[2u * i], s = cs[2u * i + 1u];
                outR[2u * i] = x0 * c + x1 * s;
                outR[2u * i + 1u] = -x0 * s + x1 * c;
            }
        }
    }
}

static void dsv4DsparkAttForward_F32_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4DsparkAttOpConfig *cfg = (const NnDsv4DsparkAttOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    const float *kvCache = (const float *)context->buffers[cfg->kvCacheBufferIndex];
    const float *blockKv = (const float *)context->buffers[cfg->blockKvBufferIndex];
    const float *ropeCache = (cfg->ropeCacheBufferIndex != ~0u) ? (const float *)context->buffers[cfg->ropeCacheBufferIndex] : nullptr;
    const float *sinks = (const float *)context->weight;
    const NnUint headDim = cfg->headDim;
    const NnUint win = cfg->windowSize;
    const NnUint cap = cfg->ringCapacity ? cfg->ringCapacity : win;
    const NnUint nbHead = headDim / Q80_BLOCK_SIZE;
    const NnUint basePos = (NnUint)positions[0];
    const NnUint startPos = (basePos > win) ? (basePos - win) : 0u;
    const NnUint nHist = basePos - startPos;
    const NnUint total = batchSize * cfg->localHeads;
    SPLIT_THREADS(start, end, total, nThreads, threadIndex);

    float scoresStack[256];
    std::vector<float> scoresHeap;
    float *scores = scoresStack;
    if (nHist + batchSize > 256u) {
        scoresHeap.resize(nHist + batchSize);
        scores = scoresHeap.data();
    }
    alignas(32) float outBuf[512];
    std::vector<float> outHeap;
    float *out = outBuf;
    if (headDim > 512u) {
        outHeap.resize(headDim);
        out = outHeap.data();
    }

    for (NnUint idx = start; idx < end; idx++) {
        const NnUint b = idx / cfg->localHeads;
        const NnUint h = idx % cfg->localHeads;
        const NnUint pos = (NnUint)positions[b];
        const float *q = (const float *)context->input[b] + (NnSize)h * headDim;
        dsv4DsparkAttHeadCore(q, kvCache, blockKv, startPos, nHist, cap, batchSize, headDim, cfg->kqScale, sinks[h], scores, out);
        if (ropeCache != nullptr && cfg->rotaryDim > 0u) {
            assert(pos < cfg->seqLen);
            const float *cs = ropeCache + (NnSize)pos * cfg->rotaryDim;
            float *outR = out + cfg->rotaryOffset;
            const NnUint half = cfg->rotaryDim / 2u;
            for (NnUint i = 0u; i < half; i++) {
                const float x0 = outR[2u * i], x1 = outR[2u * i + 1u];
                const float c = cs[2u * i], s = cs[2u * i + 1u];
                outR[2u * i] = x0 * c + x1 * s;
                outR[2u * i + 1u] = -x0 * s + x1 * c;
            }
        }
        NnBlockQ80 *outQ = (NnBlockQ80 *)context->output[b] + (NnSize)h * nbHead;
        for (NnUint j = 0u; j < nbHead; j++)
            dsv4QuantizeBlock32_avx2(out + j * 32u, &outQ[j]);
    }
}

static void initDsv4DsparkMarkovEmbedForward(NnCpuOpContext *context) {
    const NnDsv4DsparkMarkovEmbedOpConfig *cfg = (const NnDsv4DsparkMarkovEmbedOpConfig *)context->opConfig;
    ASSERT_EQ(context->outputSize.x, cfg->markovRank);
    ASSERT_EQ(context->weightSize.x, cfg->markovRank);
    ASSERT_EQ(context->weightSize.y, cfg->vocabSize);
}

static void dsv4DsparkMarkovEmbedForward_F32_Q80_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    (void)nThreads;
    if (threadIndex != 0u) return;
    const NnDsv4DsparkMarkovEmbedOpConfig *cfg = (const NnDsv4DsparkMarkovEmbedOpConfig *)context->opConfig;
    const NnUint rank = cfg->markovRank;
    const NnUint nb = rank / Q80_BLOCK_SIZE;
    const NnBlockQ80 *table = (const NnBlockQ80 *)context->weight;
    NnBlockQ80 *q80OutBase = (cfg->q80BufferIndex != ~0u) ? (NnBlockQ80 *)context->buffers[cfg->q80BufferIndex] : nullptr;

    for (NnUint b = 0u; b < batchSize; b++) {
        const NnUint tok = (NnUint)(*((const float *)context->input[b]));
        assert(tok < cfg->vocabSize);
        const NnBlockQ80 *srcRow = table + (NnSize)tok * nb;
        float *dstF32 = (float *)context->output[b];
        for (NnUint j = 0u; j < nb; j++) {
            const float d = CONVERT_F16_TO_F32(srcRow[j].d);
            for (NnUint k = 0u; k < Q80_BLOCK_SIZE; k++)
                dstF32[j * Q80_BLOCK_SIZE + k] = d * (float)srcRow[j].qs[k];
        }
        if (q80OutBase != nullptr)
            std::memcpy(q80OutBase + (NnSize)b * nb, srcRow, (NnSize)nb * sizeof(NnBlockQ80));
    }
}

static void dsv4DsparkMarkovEmbedForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    (void)nThreads;
    if (threadIndex != 0u) return;
    const NnDsv4DsparkMarkovEmbedOpConfig *cfg = (const NnDsv4DsparkMarkovEmbedOpConfig *)context->opConfig;
    const NnUint rank = cfg->markovRank;
    const NnUint nb = rank / Q80_BLOCK_SIZE;
    const float *table = (const float *)context->weight;
    NnBlockQ80 *q80OutBase = (cfg->q80BufferIndex != ~0u) ? (NnBlockQ80 *)context->buffers[cfg->q80BufferIndex] : nullptr;

    for (NnUint b = 0u; b < batchSize; b++) {
        const NnUint tok = (NnUint)(*((const float *)context->input[b]));
        assert(tok < cfg->vocabSize);
        const float *srcRow = table + (NnSize)tok * rank;
        float *dstF32 = (float *)context->output[b];
        std::memcpy(dstF32, srcRow, (NnSize)rank * sizeof(float));
        if (q80OutBase != nullptr) {
            NnBlockQ80 *qRow = q80OutBase + (NnSize)b * nb;
            for (NnUint j = 0u; j < nb; j++)
                dsv4QuantizeBlock32_avx2(srcRow + j * Q80_BLOCK_SIZE, &qRow[j]);
        }
    }
}

static void initDsv4DsparkAddConfForward(NnCpuOpContext *context) {
    const NnDsv4DsparkAddConfOpConfig *cfg = (const NnDsv4DsparkAddConfOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->weightSize.x, cfg->dim + cfg->markovRank);
}

static void dsv4DsparkAddConfForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4DsparkAddConfOpConfig *cfg = (const NnDsv4DsparkAddConfOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    const float *baseLogitsAll = (const float *)context->buffers[cfg->baseLogitsBufferIndex];
    const NnUint localVocab = context->inputSize.x;

    SPLIT_THREADS(start, end, localVocab, nThreads, threadIndex);
    if (start < end) {
        for (NnUint b = 0u; b < batchSize; b++) {
            const NnUint stepIdx = (NnUint)positions[b];
            const float *baseRow = baseLogitsAll + (NnSize)stepIdx * localVocab;
            const float *biasRow = (const float *)context->input[b];
            float *outRow = (float *)context->output[b];
            NnUint j = start;
#if defined(__AVX2__)
            for (; j + 7u < end; j += 8u)
                _mm256_storeu_ps(outRow + j, _mm256_add_ps(_mm256_loadu_ps(baseRow + j), _mm256_loadu_ps(biasRow + j)));
#endif
            for (; j < end; j++)
                outRow[j] = baseRow[j] + biasRow[j];
        }
    }

    if (cfg->computeConf && threadIndex == 0u && cfg->confPipeIndex != ~0u) {
        const float *xPreAll = (const float *)context->buffers[cfg->xPreBufferIndex];
        const float *mEmbAll = (const float *)context->buffers[cfg->markovEmbBufferIndex];
        const float *w = (const float *)context->weight;
        float *confOut = (float *)context->pipes[cfg->confPipeIndex];
        for (NnUint b = 0u; b < batchSize; b++) {
            const NnUint stepIdx = (NnUint)positions[b];
            const float *xPre = xPreAll + (NnSize)stepIdx * cfg->dim;
            const float *mEmb = mEmbAll + (NnSize)b * cfg->markovRank;
            float dot = 0.0f;
#if defined(__AVX2__)
            __m256 acc = _mm256_setzero_ps();
            NnUint i = 0u;
            for (; i + 7u < cfg->dim; i += 8u)
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(xPre + i), acc);
            dot += horizontalSum_avx2(acc);
            for (; i < cfg->dim; i++) dot += w[i] * xPre[i];
            __m256 acc2 = _mm256_setzero_ps();
            const float *w2 = w + cfg->dim;
            NnUint j = 0u;
            for (; j + 7u < cfg->markovRank; j += 8u)
                acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + j), _mm256_loadu_ps(mEmb + j), acc2);
            dot += horizontalSum_avx2(acc2);
            for (; j < cfg->markovRank; j++) dot += w2[j] * mEmb[j];
#else
            for (NnUint i = 0u; i < cfg->dim; i++) dot += w[i] * xPre[i];
            for (NnUint j = 0u; j < cfg->markovRank; j++) dot += w[cfg->dim + j] * mEmb[j];
#endif
            confOut[b] = 1.0f / (1.0f + std::exp(-dot));
        }
    }
}

namespace {
struct Dsv41OpsRegistrar {
    Dsv41OpsRegistrar() {
        registerCpuOp(OP_DSV4_HC_FLAT_NORM, F32_F32_F32, initDsv4HcFlatNormForward, dsv4HcFlatNormForward_F32_F32);
        registerCpuOp(OP_DSV4_HC_SINKHORN, F32_F32_F32, initDsv4HcSinkhornForward, dsv4HcSinkhornForward_F32_F32_F32);
        registerCpuOp(OP_DSV4_HC_PRE, F32_F32_F32, initDsv4HcPreForward, dsv4HcPreForward_F32_F32);
        registerCpuOp(OP_DSV4_HC_POST, F32_F32_F32, initDsv4HcPostForward, dsv4HcPostForward_F32_F32);
        registerCpuOp(OP_DSV4_HC_POST, Q80_Q80_F32, initDsv4HcPostForward, dsv4HcPostForward_Q80_F32);
        registerCpuOp(OP_DSV4_ROPE, F32_F32_F32, initDsv4RopeForward, dsv4RopeForward_F32_F32);
        registerCpuOp(OP_DSV4_KV_WRITE, F32_F32_F32, initDsv4KvWriteForward, dsv4KvWriteForward_F32_F32);
        registerCpuOp(OP_DSV4_SWA_ATT, F32_F32_F32, initDsv4SwaAttForward, dsv4SwaAttForward_F32_F32_F32);
        registerCpuOp(OP_DSV4_SWA_ATT, F32_F32_Q80, initDsv4SwaAttForward, dsv4SwaAttForward_F32_F32_Q80);
        registerCpuOp(OP_DSV4_GROUP_MATMUL, Q80_Q80_F32, initDsv4GroupMatmulForward, dsv4GroupMatmulForward_Q80_Q80_F32);
        registerCpuOp(OP_DSV4_GROUP_MATMUL, Q80_Q40_F32, initDsv4GroupMatmulForward, dsv4GroupMatmulForward_Q80_Q40_F32);
        registerCpuOp(OP_DSV4_MOE_GATE, F32_F32_F32, initDsv4MoeGateForward, dsv4MoeGateForward_F32_F32_F32);
        registerCpuOp(OP_DSV4_SWIGLU_CLAMP, F32_F32_F32, initDsv4SwigluClampForward, dsv4SwigluClampForward_F32_F32);
        registerCpuOp(OP_DSV4_SWIGLU_CLAMP, F32_F32_Q80, initDsv4SwigluClampForward, dsv4SwigluClampForward_F32_F32_Q80);
        registerCpuOp(OP_DSV4_ENGRAM_EMBED, F32_F32_Q80, initDsv4EngramEmbedForward, dsv4EngramEmbedForward_F32_F32_Q80);
        registerCpuOp(OP_DSV4_ENGRAM_GATE, F32_F32_F32, initDsv4EngramGateForward, dsv4EngramGateForward_F32_F32_F32);
        registerCpuOp(OP_DSV4_HC_MIXES, F32_F32_F32, initDsv4HcMixesForward, dsv4HcMixesForward_F32_F32_F32);
        registerCpuOp(OP_DSV4_HC_PRE_NORM_CAST, F32_F32_Q80, initDsv4HcPreNormCastForward, dsv4HcPreNormCastForward_F32_F32_Q80);
        registerCpuOp(OP_DSV4_DSPARK_FEAT, F32_F32_F32, initDsv4DsparkFeatForward, dsv4DsparkFeatForward_F32_F32);
        registerCpuOp(OP_DSV4_DSPARK_ATT, F32_F32_F32, initDsv4DsparkAttForward, dsv4DsparkAttForward_F32_F32_F32);
        registerCpuOp(OP_DSV4_DSPARK_ATT, F32_F32_Q80, initDsv4DsparkAttForward, dsv4DsparkAttForward_F32_F32_Q80);
        registerCpuOp(OP_DSV4_DSPARK_MARKOV_EMBED, F32_Q80_F32, initDsv4DsparkMarkovEmbedForward, dsv4DsparkMarkovEmbedForward_F32_Q80_F32);
        registerCpuOp(OP_DSV4_DSPARK_MARKOV_EMBED, F32_F32_F32, initDsv4DsparkMarkovEmbedForward, dsv4DsparkMarkovEmbedForward_F32_F32_F32);
        registerCpuOp(OP_DSV4_DSPARK_ADD_CONF, F32_F32_F32, initDsv4DsparkAddConfForward, dsv4DsparkAddConfForward_F32_F32_F32);
        registerCpuFusionDsv4W13ClampQ80(dsv4FusedW13ClampQ80);
        registerCpuDsv4EngramPreload(dsv4EngramPreloadRam);
    }
};
static Dsv41OpsRegistrar sDsv41OpsRegistrar;
}
