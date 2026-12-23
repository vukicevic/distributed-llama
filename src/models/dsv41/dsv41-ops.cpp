#include "../../nn/nn-cpu-ops-internal.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <fcntl.h>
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
    ASSERT_EQ((NnUint)context->outputSize.length, cfg->windowSize * context->inputSize.x);
}

static void dsv4KvWriteForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4KvWriteOpConfig *cfg = (const NnDsv4KvWriteOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    const NnUint headDim = context->inputSize.x;
    float *cache = (float *)context->output[0];
    SPLIT_THREADS(start, end, headDim, nThreads, threadIndex);
    if (start >= end) return;
    for (NnUint b = 0u; b < batchSize; b++) {
        const NnUint pos = (NnUint)positions[b];
        const NnUint slot = pos % cfg->windowSize;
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
            const float *k = kvCache + (NnSize)((startPos + t) % win) * headDim;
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
            const float *v = kvCache + (NnSize)((startPos + t) % win) * headDim;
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

static void dsv4EngramEmbedForward_F32_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    if (threadIndex != 0u) return; // root-only tiny 48-row pread (~13 KB/token)
    (void)nThreads;
    const NnDsv4EngramEmbedOpConfig *cfg = (const NnDsv4EngramEmbedOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    std::int32_t *history = (std::int32_t *)context->buffers[cfg->historyBufferIndex];
    const std::int32_t *tokenMap = (const std::int32_t *)context->weight;
    const NnUint vocabSize = context->weightSize.x;
    const NnUint nGram = cfg->nGram;
    const NnUint hpg = cfg->headsPerGram;
    const NnUint nCols = (nGram - 1u) * hpg;
    const NnSize rowBytes = (NnSize)(cfg->headDim / Q80_BLOCK_SIZE) * sizeof(NnBlockQ80);
    const std::int64_t pad = (cfg->padTokenId < vocabSize) ? (std::int64_t)tokenMap[cfg->padTokenId] : 0;

    auto cid = [&](std::int32_t t) -> std::int64_t {
        return (t < 0 || (NnUint)t >= vocabSize) ? -1 : (std::int64_t)tokenMap[t];
    };

    const bool skipTable = envSet("DLLAMA_ENGRAM_SKIP");
    const int fd = skipTable ? -1 : openEngramTableFd(cfg);

    for (NnUint b = 0u; b < batchSize; b++) {
        const NnUint pos = (NnUint)positions[b];
        const std::int32_t tok = (std::int32_t)(*((const float *)context->input[b]));
        history[pos] = tok;

        std::uint64_t toks[NN_NGRAM_MAX_GRAM];
        std::int64_t c = cid(tok);
        bool blocked = (c == -1);
        toks[0] = (std::uint64_t)(blocked ? pad : c);
        for (NnUint s = 1u; s < nGram; s++) {
            c = (pos < s) ? -1 : cid(history[pos - s]);
            blocked = blocked || (c == -1);
            toks[s] = (std::uint64_t)(blocked ? pad : c);
        }

        NnByte *outRow = context->output[b];
        if (fd < 0) {
            std::memset(outRow, 0, (NnSize)nCols * rowBytes);
            continue;
        }
        std::uint64_t rolling = toks[0] * cfg->multipliers[0];
        for (NnUint o = 1u; o < nGram; o++) {
            rolling ^= toks[o] * cfg->multipliers[o];
            for (NnUint h = 0u; h < hpg; h++) {
                const NnUint col = (o - 1u) * hpg + h;
                const std::uint64_t rowIdx = (rolling % cfg->vocabSizes[col]) + cfg->offsets[col];
                const off_t fileOff = (off_t)(cfg->tableFileOffset + rowIdx * (std::uint64_t)rowBytes);
                NnByte *dst = outRow + (NnSize)col * rowBytes;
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
        registerCpuOp(OP_DSV4_GROUP_MATMUL, Q80_Q80_F32, initDsv4GroupMatmulForward, dsv4GroupMatmulForward_Q80_Q80_F32);
        registerCpuOp(OP_DSV4_GROUP_MATMUL, Q80_Q40_F32, initDsv4GroupMatmulForward, dsv4GroupMatmulForward_Q80_Q40_F32);
        registerCpuOp(OP_DSV4_MOE_GATE, F32_F32_F32, initDsv4MoeGateForward, dsv4MoeGateForward_F32_F32_F32);
        registerCpuOp(OP_DSV4_SWIGLU_CLAMP, F32_F32_F32, initDsv4SwigluClampForward, dsv4SwigluClampForward_F32_F32);
        registerCpuOp(OP_DSV4_ENGRAM_EMBED, F32_F32_Q80, initDsv4EngramEmbedForward, dsv4EngramEmbedForward_F32_F32_Q80);
        registerCpuOp(OP_DSV4_ENGRAM_GATE, F32_F32_F32, initDsv4EngramGateForward, dsv4EngramGateForward_F32_F32_F32);
    }
};
static Dsv41OpsRegistrar sDsv41OpsRegistrar;
}
