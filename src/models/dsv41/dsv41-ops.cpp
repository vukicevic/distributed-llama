#include "../../nn/nn-cpu-ops-internal.hpp"
#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <thread>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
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
    const NnUint len = end - start;
    float tmpStack[512];
    std::vector<float> tmpHeap;
    float *tmp = tmpStack;
    if (len > 512u) { tmpHeap.resize(len); tmp = tmpHeap.data(); }

    for (NnUint b = 0u; b < batchSize; b++) {
        const NnBlockQ80 *in = (const NnBlockQ80 *)context->input[b];
        std::memset(tmp, 0, (NnSize)len * sizeof(float));
        for (NnUint s = 0u; s < nSlices; s++) {
            const NnBlockQ80 *sl = in + (NnSize)s * nb;
            for (NnUint bi = bStart; bi < bEnd; bi++) {
                if (sl[bi].d == 0) continue;
                const float d = CONVERT_F16_TO_F32(sl[bi].d);
                float *dst = tmp + (NnSize)(bi - bStart) * Q80_BLOCK_SIZE;
#if defined(__AVX2__) && defined(__F16C__)
                const __m256 dv = _mm256_set1_ps(d);
                const __m128i qLo = _mm_loadu_si128((const __m128i *)sl[bi].qs);
                const __m128i qHi = _mm_loadu_si128((const __m128i *)(sl[bi].qs + 16));
                _mm256_storeu_ps(dst + 0,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qLo)), dv, _mm256_loadu_ps(dst + 0)));
                _mm256_storeu_ps(dst + 8,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qLo, 8))), dv, _mm256_loadu_ps(dst + 8)));
                _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qHi)), dv, _mm256_loadu_ps(dst + 16)));
                _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qHi, 8))), dv, _mm256_loadu_ps(dst + 24)));
#else
                for (NnUint k = 0u; k < Q80_BLOCK_SIZE; k++)
                    dst[k] += (float)sl[bi].qs[k] * d;
#endif
            }
        }
        const float *res = resAll + (NnSize)b * hc * dim;
        float *out = (float *)context->output[b];
        const float *post = mixAll + (NnSize)b * mixStride + hc;
        const float *comb = post + hc;
        dsv4HcPostApplyRange(tmp, res, out, post, comb, hc, dim, start, end);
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

enum Dsv4KvBufKind {
    DSV4_KV_BUF_RING = 0,       // SWA / DSpark 2x ring [cap, width] F16 (also snapshotted on prefill-end)
    DSV4_KV_BUF_FULL_F32 = 1,   // DSA partial-group state [cap, width] F32
    DSV4_KV_BUF_LINEAR_F16 = 2, // DSA compKv / idxK [maxSlots, width] F16 (save only up to ceil(len/ratio))
    DSV4_KV_BUF_LINEAR_I32 = 3, // Engram history [seqLen] int32 (save only up to len)
    DSV4_KV_BUF_LINEAR_Q80 = 4, // DSA Q80 idxK [maxSlots, width] Q80 (save only up to ceil(len/ratio))
};

static inline void dsv4StoreF16(NnFp16 *dst, const float *src, NnUint n) {
    NnUint i = 0u;
#if defined(__AVX2__) && defined(__F16C__)
    for (; i + 7u < n; i += 8u) {
        __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(dst + i), h);
    }
#endif
    for (; i < n; i++) dst[i] = CONVERT_F32_TO_F16(src[i]);
}

static inline float dsv4DotF32F16(const float *a, const NnFp16 *b, NnUint n) {
    float dot = 0.0f;
#if defined(__AVX2__) && defined(__F16C__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    NnUint d = 0u;
    for (; d + 15u < n; d += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b + d))), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8u), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b + d + 8u))), acc1);
    }
    dot = horizontalSum_avx2(_mm256_add_ps(acc0, acc1));
    for (; d < n; d++) dot += a[d] * CONVERT_F16_TO_F32(b[d]);
#else
    for (NnUint d = 0u; d < n; d++) dot += a[d] * CONVERT_F16_TO_F32(b[d]);
#endif
    return dot;
}

static inline void dsv4AxpyF32F16(float *out, const NnFp16 *v, float w, NnUint n) {
#if defined(__AVX2__) && defined(__F16C__)
    const __m256 vw = _mm256_set1_ps(w);
    NnUint d = 0u;
    for (; d + 7u < n; d += 8u) {
        __m256 fv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + d)));
        _mm256_storeu_ps(out + d, _mm256_fmadd_ps(vw, fv, _mm256_loadu_ps(out + d)));
    }
    for (; d < n; d++) out[d] += w * CONVERT_F16_TO_F32(v[d]);
#else
    for (NnUint d = 0u; d < n; d++) out[d] += w * CONVERT_F16_TO_F32(v[d]);
#endif
}

struct Dsv4KvBufDesc {
    Dsv4KvBufKind kind;
    void *ptr;
    NnUint maxSlots;
    NnUint width;
    NnUint ratio;
};

struct Dsv4KvSlotStorage {
    std::vector<std::vector<NnByte>> data;     // indexed parallel to gDsv4KvRegistry
    std::vector<std::vector<NnByte>> ringSnap; // indexed parallel to gDsv4KvRegistry (populated for RING entries)
};

static std::mutex gDsv4KvRegMu;
static std::vector<Dsv4KvBufDesc> gDsv4KvRegistry;
static std::unordered_map<NnUint, Dsv4KvSlotStorage> gDsv4KvSlots;

static void dsv4KvRegisterBuffer(Dsv4KvBufKind kind, void *ptr, NnUint maxSlots, NnUint width, NnUint ratio) {
    if (ptr == nullptr) return;
    std::lock_guard<std::mutex> lk(gDsv4KvRegMu);
    for (const auto &d : gDsv4KvRegistry) {
        if (d.ptr == ptr) return;
    }
    gDsv4KvRegistry.push_back(Dsv4KvBufDesc{ kind, ptr, maxSlots, width, ratio });
}

static void dsv4ResetDsaRefreshCache();

void dsv4ClearKvRegistry() {
    std::lock_guard<std::mutex> lk(gDsv4KvRegMu);
    gDsv4KvRegistry.clear();
    gDsv4KvSlots.clear();
    dsv4ResetDsaRefreshCache();
}

void dsv4ExecuteKvSlotOp(NnUint saveSlot, NnUint saveLen, NnUint loadSlot, NnUint flags, NnUint snapSlot) {
    std::lock_guard<std::mutex> lk(gDsv4KvRegMu);
    if (loadSlot != UINT_MAX || (flags & DSV4_KV_SLOT_FLAG_LOAD_SNAP) != 0u)
        dsv4ResetDsaRefreshCache();
    const size_t nBufs = gDsv4KvRegistry.size();
    if (nBufs == 0u) return;

    // 1. Save full active state into saveSlot (scales linearly with saveLen, NOT full seqLen!)
    if (saveSlot != UINT_MAX) {
        Dsv4KvSlotStorage &st = gDsv4KvSlots[saveSlot];
        if (st.data.size() < nBufs) st.data.resize(nBufs);
        for (size_t i = 0u; i < nBufs; i++) {
            const Dsv4KvBufDesc &d = gDsv4KvRegistry[i];
            NnSize bytes = 0u;
            if (d.kind == DSV4_KV_BUF_RING) {
                bytes = (NnSize)d.maxSlots * d.width * sizeof(NnFp16);
            } else if (d.kind == DSV4_KV_BUF_FULL_F32) {
                bytes = (NnSize)d.maxSlots * d.width * sizeof(float);
            } else if (d.kind == DSV4_KV_BUF_LINEAR_F16) {
                const NnUint r = d.ratio > 0u ? d.ratio : 1u;
                const NnUint used = std::min(d.maxSlots, (saveLen + r - 1u) / r);
                bytes = (NnSize)used * d.width * sizeof(NnFp16);
            } else if (d.kind == DSV4_KV_BUF_LINEAR_I32) {
                const NnUint used = std::min(d.maxSlots, saveLen);
                bytes = (NnSize)used * sizeof(std::int32_t);
            } else if (d.kind == DSV4_KV_BUF_LINEAR_Q80) {
                const NnUint r = d.ratio > 0u ? d.ratio : 1u;
                const NnUint used = std::min(d.maxSlots, (saveLen + r - 1u) / r);
                bytes = (NnSize)used * (d.width / Q80_BLOCK_SIZE) * sizeof(NnBlockQ80);
            }
            st.data[i].resize(bytes);
            if (bytes > 0u)
                std::memcpy(st.data[i].data(), d.ptr, bytes);
        }
    }

    // 2. Save prefill-end 2x ring snapshot into snapSlot (for <think>-stripped multi-turn reuse)
    if ((flags & DSV4_KV_SLOT_FLAG_SAVE_SNAP) != 0u && snapSlot != UINT_MAX) {
        Dsv4KvSlotStorage &st = gDsv4KvSlots[snapSlot];
        if (st.ringSnap.size() < nBufs) st.ringSnap.resize(nBufs);
        for (size_t i = 0u; i < nBufs; i++) {
            const Dsv4KvBufDesc &d = gDsv4KvRegistry[i];
            if (d.kind != DSV4_KV_BUF_RING) continue;
            const NnSize bytes = (NnSize)d.maxSlots * d.width * sizeof(NnFp16);
            st.ringSnap[i].resize(bytes);
            std::memcpy(st.ringSnap[i].data(), d.ptr, bytes);
        }
    }

    // 3. Load full slot (or ring-only snapshot restore when loadSlot == UINT_MAX && LOAD_SNAP)
    const bool loadSnap = (flags & DSV4_KV_SLOT_FLAG_LOAD_SNAP) != 0u;
    if (loadSlot != UINT_MAX) {
        auto it = gDsv4KvSlots.find(loadSlot);
        if (it != gDsv4KvSlots.end()) {
            const Dsv4KvSlotStorage &st = it->second;
            for (size_t i = 0u; i < nBufs; i++) {
                const Dsv4KvBufDesc &d = gDsv4KvRegistry[i];
                if (d.kind == DSV4_KV_BUF_RING && loadSnap && i < st.ringSnap.size() && !st.ringSnap[i].empty()) {
                    std::memcpy(d.ptr, st.ringSnap[i].data(), st.ringSnap[i].size());
                } else if (i < st.data.size() && !st.data[i].empty()) {
                    std::memcpy(d.ptr, st.data[i].data(), st.data[i].size());
                }
            }
        }
    } else if (loadSnap && snapSlot != UINT_MAX) {
        auto it = gDsv4KvSlots.find(snapSlot);
        if (it != gDsv4KvSlots.end()) {
            const Dsv4KvSlotStorage &st = it->second;
            for (size_t i = 0u; i < nBufs; i++) {
                const Dsv4KvBufDesc &d = gDsv4KvRegistry[i];
                if (d.kind == DSV4_KV_BUF_RING && i < st.ringSnap.size() && !st.ringSnap[i].empty())
                    std::memcpy(d.ptr, st.ringSnap[i].data(), st.ringSnap[i].size());
            }
        }
    }
}

static void initDsv4KvWriteForward(NnCpuOpContext *context) {
    const NnDsv4KvWriteOpConfig *cfg = (const NnDsv4KvWriteOpConfig *)context->opConfig;
    const NnUint cap = cfg->ringCapacity ? cfg->ringCapacity : cfg->windowSize;
    ASSERT_EQ((NnUint)context->outputSize.length, cap * context->inputSize.x);
    dsv4KvRegisterBuffer(DSV4_KV_BUF_RING, context->output[0], cap, context->inputSize.x, 1u);
}

static void dsv4KvWriteForward_F32_F16(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4KvWriteOpConfig *cfg = (const NnDsv4KvWriteOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    const NnUint headDim = context->inputSize.x;
    const NnUint cap = cfg->ringCapacity ? cfg->ringCapacity : cfg->windowSize;
    NnFp16 *cache = (NnFp16 *)context->output[0];
    SPLIT_THREADS(start, end, headDim, nThreads, threadIndex);
    if (start >= end) return;
    if (gDsv4TreeCommitBranch > 1u) {
        const NnUint dstSlot = gDsv4TreeCommitPos % cap;
        const NnUint srcSlot = (gDsv4TreeCommitPos + gDsv4TreeCommitBranch - 1u) % cap;
        std::memcpy(cache + (NnSize)dstSlot * headDim + start,
                    cache + (NnSize)srcSlot * headDim + start,
                    (NnSize)(end - start) * sizeof(NnFp16));
    }
    const bool isTree = (batchSize >= 3u && positions[1] == positions[2]);
    const NnUint pos0 = (NnUint)positions[0];
    for (NnUint b = 0u; b < batchSize; b++) {
        const NnUint pos = (NnUint)positions[b];
        const NnUint slot = (isTree && b >= 1u) ? ((pos0 + b) % cap) : (pos % cap);
        const float *src = (const float *)context->input[b];
        dsv4StoreF16(cache + (NnSize)slot * headDim + start, src + start, end - start);
    }
}

static void initDsv4SwaAttForward(NnCpuOpContext *context) {
    const NnDsv4SwaAttOpConfig *cfg = (const NnDsv4SwaAttOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, cfg->localHeads * cfg->headDim);
    ASSERT_EQ(context->outputSize.x, cfg->localHeads * cfg->headDim);
    ASSERT_EQ(context->weightSize.x, cfg->localHeads);
}

static inline float dsv4DotF32(const float *a, const float *b, NnUint n) {
    float dot = 0.0f;
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    NnUint d = 0u;
    for (; d + 15u < n; d += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8u), _mm256_loadu_ps(b + d + 8u), acc1);
    }
    dot = horizontalSum_avx2(_mm256_add_ps(acc0, acc1));
    for (; d < n; d++) dot += a[d] * b[d];
#else
    for (NnUint d = 0u; d < n; d++) dot += a[d] * b[d];
#endif
    return dot;
}

static inline void dsv4AxpyF32(float *out, const float *v, float w, NnUint n) {
#if defined(__AVX2__)
    const __m256 vw = _mm256_set1_ps(w);
    NnUint d = 0u;
    for (; d + 7u < n; d += 8u)
        _mm256_storeu_ps(out + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d), _mm256_loadu_ps(out + d)));
    for (; d < n; d++) out[d] += w * v[d];
#else
    for (NnUint d = 0u; d < n; d++) out[d] += w * v[d];
#endif
}

struct Dsv4TreeDsaCompSave {
    NnUint pos;
    NnUint nBranches;
    NnUint compGroupIdx;
    std::vector<float> kv[3];
    std::vector<float> gate[3];
    std::vector<NnFp16> compLat[3];
    Dsv4TreeDsaCompSave() : pos(UINT_MAX), nBranches(0u), compGroupIdx(UINT_MAX) {}
};
static std::unordered_map<const NnFp16 *, Dsv4TreeDsaCompSave> gTreeDsaCompSave;

static inline void dsv4SwaDsaHeadCore(
    const float *q, const NnFp16 *kvCache, const NnFp16 *compressKv, const int32_t *topkRow,
    NnUint startPos, NnUint nAttend, NnUint cap, NnUint compressTopK,
    NnUint headDim, float kqScale, float sinkVal,
    float *scores, int32_t *validComp, float *out, NnUint selfSlot = UINT_MAX,
    NnUint treeCompGroup = UINT_MAX, const NnFp16 *treeCompSelf = nullptr
) {
    float maxScore = sinkVal;
    for (NnUint t = 0u; t < nAttend; t++) {
        const NnFp16 *k = kvCache + (NnSize)((startPos + t) % cap) * headDim;
        const float sc = dsv4DotF32F16(q, k, headDim) * kqScale;
        scores[t] = sc;
        if (sc > maxScore) maxScore = sc;
    }
    NnUint nSwa = nAttend;
    if (selfSlot != UINT_MAX) {
        const NnFp16 *ks = kvCache + (NnSize)selfSlot * headDim;
        const float sc = dsv4DotF32F16(q, ks, headDim) * kqScale;
        scores[nSwa++] = sc;
        if (sc > maxScore) maxScore = sc;
    }
    NnUint nComp = 0u;
    if (compressKv != nullptr && topkRow != nullptr && compressTopK > 0u) {
        for (NnUint k = 0u; k < compressTopK; k++) {
            const int32_t ci = topkRow[k];
            if (ci < 0) break;
            validComp[nComp] = ci;
            const NnFp16 *ck = ((NnUint)ci == treeCompGroup && treeCompSelf != nullptr) ? treeCompSelf : (compressKv + (NnSize)ci * headDim);
            const float sc = dsv4DotF32F16(q, ck, headDim) * kqScale;
            scores[nSwa + nComp] = sc;
            if (sc > maxScore) maxScore = sc;
            nComp++;
        }
    }
    const NnUint nTotal = nSwa + nComp;
    float denom = std::exp(sinkVal - maxScore);
    NnUint t = 0u;
#if defined(__AVX2__)
    const __m256 vMax = _mm256_set1_ps(maxScore);
    __m256 vDenom = _mm256_setzero_ps();
    for (; t + 7u < nTotal; t += 8u) {
        const __m256 e = nnExpf_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + t), vMax));
        _mm256_storeu_ps(scores + t, e);
        vDenom = _mm256_add_ps(vDenom, e);
    }
    denom += horizontalSum_avx2(vDenom);
#endif
    for (; t < nTotal; t++) {
        scores[t] = std::exp(scores[t] - maxScore);
        denom += scores[t];
    }
    const float invDenom = 1.0f / denom;
    std::memset(out, 0, (NnSize)headDim * sizeof(float));
    for (NnUint j = 0u; j < nAttend; j++)
        dsv4AxpyF32F16(out, kvCache + (NnSize)((startPos + j) % cap) * headDim, scores[j] * invDenom, headDim);
    if (selfSlot != UINT_MAX)
        dsv4AxpyF32F16(out, kvCache + (NnSize)selfSlot * headDim, scores[nAttend] * invDenom, headDim);
    for (NnUint k = 0u; k < nComp; k++) {
        const NnFp16 *ck = ((NnUint)validComp[k] == treeCompGroup && treeCompSelf != nullptr) ? treeCompSelf : (compressKv + (NnSize)validComp[k] * headDim);
        dsv4AxpyF32F16(out, ck, scores[nSwa + k] * invDenom, headDim);
    }
}

// MQA multi-head tiled SWA+DSA attention: loads each KV vector ONCE into L1 and computes H Q-heads simultaneously!
template<NnUint H>
static inline void dsv4SwaDsaMultiHeadCore(
    const float *qBase, const NnFp16 *kvCache, const NnFp16 *compressKv, const int32_t *topkRow,
    NnUint startPos, NnUint nAttend, NnUint cap, NnUint compressTopK,
    NnUint headDim, float kqScale, const float *sinksH,
    float *scoresStride, NnUint scoreCap, int32_t *validComp, float *outBase
) {
    float maxScore[H];
    for (NnUint h = 0u; h < H; h++) maxScore[h] = sinksH[h];

    for (NnUint t = 0u; t < nAttend; t++) {
        const NnFp16 *k = kvCache + (NnSize)((startPos + t) % cap) * headDim;
#if defined(__AVX2__) && defined(__F16C__)
        __m256 acc[H];
        for (NnUint h = 0u; h < H; h++) acc[h] = _mm256_setzero_ps();
        NnUint d = 0u;
        for (; d + 7u < headDim; d += 8u) {
            const __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d)));
            for (NnUint h = 0u; h < H; h++)
                acc[h] = _mm256_fmadd_ps(_mm256_loadu_ps(qBase + (NnSize)h * headDim + d), kv, acc[h]);
        }
        for (NnUint h = 0u; h < H; h++) {
            float dot = horizontalSum_avx2(acc[h]);
            for (NnUint dd = d; dd < headDim; dd++) dot += qBase[(NnSize)h * headDim + dd] * CONVERT_F16_TO_F32(k[dd]);
            const float sc = dot * kqScale;
            scoresStride[(NnSize)h * scoreCap + t] = sc;
            if (sc > maxScore[h]) maxScore[h] = sc;
        }
#else
        for (NnUint h = 0u; h < H; h++) {
            const float sc = dsv4DotF32F16(qBase + (NnSize)h * headDim, k, headDim) * kqScale;
            scoresStride[(NnSize)h * scoreCap + t] = sc;
            if (sc > maxScore[h]) maxScore[h] = sc;
        }
#endif
    }

    NnUint nComp = 0u;
    if (compressKv != nullptr && topkRow != nullptr && compressTopK > 0u) {
        for (NnUint ciIdx = 0u; ciIdx < compressTopK; ciIdx++) {
            const int32_t ci = topkRow[ciIdx];
            if (ci < 0) break;
            validComp[nComp] = ci;
            const NnFp16 *ck = compressKv + (NnSize)ci * headDim;
#if defined(__AVX2__) && defined(__F16C__)
            __m256 acc[H];
            for (NnUint h = 0u; h < H; h++) acc[h] = _mm256_setzero_ps();
            NnUint d = 0u;
            for (; d + 7u < headDim; d += 8u) {
                const __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(ck + d)));
                for (NnUint h = 0u; h < H; h++)
                    acc[h] = _mm256_fmadd_ps(_mm256_loadu_ps(qBase + (NnSize)h * headDim + d), kv, acc[h]);
            }
            for (NnUint h = 0u; h < H; h++) {
                float dot = horizontalSum_avx2(acc[h]);
                for (NnUint dd = d; dd < headDim; dd++) dot += qBase[(NnSize)h * headDim + dd] * CONVERT_F16_TO_F32(ck[dd]);
                const float sc = dot * kqScale;
                scoresStride[(NnSize)h * scoreCap + nAttend + nComp] = sc;
                if (sc > maxScore[h]) maxScore[h] = sc;
            }
#else
            for (NnUint h = 0u; h < H; h++) {
                const float sc = dsv4DotF32F16(qBase + (NnSize)h * headDim, ck, headDim) * kqScale;
                scoresStride[(NnSize)h * scoreCap + nAttend + nComp] = sc;
                if (sc > maxScore[h]) maxScore[h] = sc;
            }
#endif
            nComp++;
        }
    }

    const NnUint nTotal = nAttend + nComp;
    float invDenom[H];
    for (NnUint h = 0u; h < H; h++) {
        float *sc = scoresStride + (NnSize)h * scoreCap;
        float denom = std::exp(sinksH[h] - maxScore[h]);
        NnUint t = 0u;
#if defined(__AVX2__)
        const __m256 vMax = _mm256_set1_ps(maxScore[h]);
        __m256 vDenom = _mm256_setzero_ps();
        for (; t + 7u < nTotal; t += 8u) {
            const __m256 e = nnExpf_avx2(_mm256_sub_ps(_mm256_loadu_ps(sc + t), vMax));
            _mm256_storeu_ps(sc + t, e);
            vDenom = _mm256_add_ps(vDenom, e);
        }
        denom += horizontalSum_avx2(vDenom);
#endif
        for (; t < nTotal; t++) {
            sc[t] = std::exp(sc[t] - maxScore[h]);
            denom += sc[t];
        }
        invDenom[h] = 1.0f / denom;
        std::memset(outBase + (NnSize)h * headDim, 0, (NnSize)headDim * sizeof(float));
    }

    for (NnUint t = 0u; t < nAttend; t++) {
        const NnFp16 *v = kvCache + (NnSize)((startPos + t) % cap) * headDim;
#if defined(__AVX2__) && defined(__F16C__)
        __m256 vw[H];
        for (NnUint h = 0u; h < H; h++) vw[h] = _mm256_set1_ps(scoresStride[(NnSize)h * scoreCap + t] * invDenom[h]);
        NnUint d = 0u;
        for (; d + 7u < headDim; d += 8u) {
            const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + d)));
            for (NnUint h = 0u; h < H; h++) {
                float *oh = outBase + (NnSize)h * headDim + d;
                _mm256_storeu_ps(oh, _mm256_fmadd_ps(vw[h], vv, _mm256_loadu_ps(oh)));
            }
        }
        for (NnUint h = 0u; h < H; h++) {
            const float w = scoresStride[(NnSize)h * scoreCap + t] * invDenom[h];
            for (NnUint dd = d; dd < headDim; dd++) outBase[(NnSize)h * headDim + dd] += w * CONVERT_F16_TO_F32(v[dd]);
        }
#else
        for (NnUint h = 0u; h < H; h++)
            dsv4AxpyF32F16(outBase + (NnSize)h * headDim, v, scoresStride[(NnSize)h * scoreCap + t] * invDenom[h], headDim);
#endif
    }
    for (NnUint k = 0u; k < nComp; k++) {
        const NnFp16 *cv = compressKv + (NnSize)validComp[k] * headDim;
#if defined(__AVX2__) && defined(__F16C__)
        __m256 vw[H];
        for (NnUint h = 0u; h < H; h++) vw[h] = _mm256_set1_ps(scoresStride[(NnSize)h * scoreCap + nAttend + k] * invDenom[h]);
        NnUint d = 0u;
        for (; d + 7u < headDim; d += 8u) {
            const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(cv + d)));
            for (NnUint h = 0u; h < H; h++) {
                float *oh = outBase + (NnSize)h * headDim + d;
                _mm256_storeu_ps(oh, _mm256_fmadd_ps(vw[h], vv, _mm256_loadu_ps(oh)));
            }
        }
        for (NnUint h = 0u; h < H; h++) {
            const float w = scoresStride[(NnSize)h * scoreCap + nAttend + k] * invDenom[h];
            for (NnUint dd = d; dd < headDim; dd++) outBase[(NnSize)h * headDim + dd] += w * CONVERT_F16_TO_F32(cv[dd]);
        }
#else
        for (NnUint h = 0u; h < H; h++)
            dsv4AxpyF32F16(outBase + (NnSize)h * headDim, cv, scoresStride[(NnSize)h * scoreCap + nAttend + k] * invDenom[h], headDim);
#endif
    }
}

static void dsv4SwaAttForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4SwaAttOpConfig *cfg = (const NnDsv4SwaAttOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    const NnFp16 *kvCache = (const NnFp16 *)context->buffers[cfg->kvCacheBufferIndex];
    const NnFp16 *compressKv = (cfg->compressTopK > 0u && cfg->compressKvBufferIndex != ~0u)
        ? (const NnFp16 *)context->buffers[cfg->compressKvBufferIndex] : nullptr;
    const int32_t *compressTopk = (compressKv != nullptr && cfg->compressTopkBufferIndex != ~0u)
        ? (const int32_t *)context->buffers[cfg->compressTopkBufferIndex] : nullptr;
    const float *sinks = (const float *)context->weight;
    const NnUint headDim = cfg->headDim;
    const NnUint win = cfg->windowSize;
    const NnUint cap = cfg->ringCapacity ? cfg->ringCapacity : win;
    const NnUint total = batchSize * cfg->localHeads;
    SPLIT_THREADS(start, end, total, nThreads, threadIndex);

    float scoresStack[768];
    int32_t compStack[512];
    std::vector<float> scoresHeap;
    std::vector<int32_t> compHeap;
    float *scores = scoresStack;
    int32_t *validComp = compStack;
    if (win + cfg->compressTopK > 768u) { scoresHeap.resize(win + cfg->compressTopK); scores = scoresHeap.data(); }
    if (cfg->compressTopK > 512u) { compHeap.resize(cfg->compressTopK); validComp = compHeap.data(); }

    const bool isTree = (batchSize >= 3u && positions[1] == positions[2]);
    const NnUint pos0 = (NnUint)positions[0];
    NnUint treeCompGroup = UINT_MAX;
    const NnFp16 *treeCompVec[3] = { nullptr, nullptr, nullptr };
    if (isTree && compressKv != nullptr) {
        auto it = gTreeDsaCompSave.find(compressKv);
        if (it != gTreeDsaCompSave.end() && it->second.pos == (NnUint)positions[1] && it->second.compGroupIdx != UINT_MAX) {
            treeCompGroup = it->second.compGroupIdx;
            for (NnUint k = 0u; k < 3u && k < it->second.nBranches; k++)
                treeCompVec[k] = it->second.compLat[k].data();
        }
    }
    for (NnUint idx = start; idx < end; idx++) {
        const NnUint b = idx / cfg->localHeads;
        const NnUint h = idx % cfg->localHeads;
        const NnUint pos = (NnUint)positions[b];
        NnUint startPos = (pos + 1u > win) ? (pos + 1u - win) : 0u;
        if (cfg->isYocoConsumer != 0u && gDsv4YocoSwaMinPos > startPos)
            startPos = (gDsv4YocoSwaMinPos <= pos) ? gDsv4YocoSwaMinPos : pos;
        const NnUint nAttend = (isTree && b >= 1u) ? (pos0 - startPos + 1u) : (pos - startPos + 1u);
        const NnUint selfSlot = (isTree && b >= 1u) ? ((pos0 + b) % cap) : UINT_MAX;
        const NnFp16 *treeSelfComp = (isTree && b >= 1u && b <= 3u) ? treeCompVec[b - 1u] : nullptr;
        const float *q = (const float *)context->input[b] + (NnSize)h * headDim;
        float *out = (float *)context->output[b] + (NnSize)h * headDim;
        const int32_t *topkRow = (compressTopk != nullptr) ? (compressTopk + (NnSize)b * cfg->compressTopK) : nullptr;
        dsv4SwaDsaHeadCore(q, kvCache, compressKv, topkRow, startPos, nAttend, cap, cfg->compressTopK,
            headDim, cfg->kqScale, sinks[h], scores, validComp, out, selfSlot,
            treeSelfComp != nullptr ? treeCompGroup : UINT_MAX, treeSelfComp);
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
        if (uStart >= uEnd) return;
        if (batchSize > 1u) {
            // Process in chunks of up to 16 rows so wo_a weights are read ONCE from DRAM across the whole batch!
            float xdBuf[16 * 256];
            std::vector<float> xdVec;
            float *xdMem = xdBuf;
            if (nbIn > 256u) { xdVec.resize((NnSize)16u * nbIn); xdMem = xdVec.data(); }
            const NnBlockQ80 *xs[16];
            const float *xds[16];
            float *outs[16];
            for (NnUint b0 = 0u; b0 < batchSize; b0 += 16u) {
                const NnUint M = std::min(16u, batchSize - b0);
                NnUint u = uStart;
                while (u < uEnd) {
                    const NnUint grp = u / nRowGroups;
                    const NnUint gStart = u % nRowGroups;
                    const NnUint gEnd = std::min(nRowGroups, gStart + (uEnd - u));
                    for (NnUint m = 0u; m < M; m++) {
                        xs[m] = (const NnBlockQ80 *)context->input[b0 + m] + (NnSize)grp * nbIn;
                        float *d = xdMem + (NnSize)m * nbIn;
                        for (NnUint j = 0u; j < nbIn; j++) d[j] = CONVERT_F16_TO_F32(xs[m][j].d);
                        xds[m] = d;
                    }
                    const NnBlockQ80x8 *wBase = (const NnBlockQ80x8 *)&context->weight[(NnSize)grp * context->weightSize.nBytesXY];
                    for (NnUint g = gStart; g < gEnd; g++) {
                        for (NnUint m = 0u; m < M; m++)
                            outs[m] = (float *)context->output[b0 + m] + (NnSize)grp * cfg->groupOut + (NnSize)g * 8u;
                        nnMatmulRepackedMultiPre_Q80_Q80x8_F32(wBase + (NnSize)g * nbIn, nbIn, xs, xds, outs, M);
                    }
                    u += gEnd - gStart;
                }
            }
            return;
        }
        const NnBlockQ80 *inRow = (const NnBlockQ80 *)context->input[0];
        float *outRow = (float *)context->output[0];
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
        if (uStart >= uEnd) return;
        if (batchSize > 1u) {
            float xdBuf[16 * 256];
            int32_t xbBuf[16 * 256];
            std::vector<float> xdVec;
            std::vector<int32_t> xbVec;
            float *xdMem = xdBuf;
            int32_t *xbMem = xbBuf;
            if (nbIn > 256u) {
                xdVec.resize((NnSize)16u * nbIn); xdMem = xdVec.data();
                xbVec.resize((NnSize)16u * nbIn); xbMem = xbVec.data();
            }
            const NnBlockQ80 *xs[16];
            const float *xds[16];
            const int32_t *xbs[16];
            float *outs[16];
            for (NnUint b0 = 0u; b0 < batchSize; b0 += 16u) {
                const NnUint M = std::min(16u, batchSize - b0);
                NnUint u = uStart;
                while (u < uEnd) {
                    const NnUint grp = u / nRowGroups;
                    const NnUint gStart = u % nRowGroups;
                    const NnUint gEnd = std::min(nRowGroups, gStart + (uEnd - u));
                    for (NnUint m = 0u; m < M; m++) {
                        xs[m] = (const NnBlockQ80 *)context->input[b0 + m] + (NnSize)grp * nbIn;
                        float *d = xdMem + (NnSize)m * nbIn;
                        int32_t *xb = xbMem + (NnSize)m * nbIn;
                        for (NnUint j = 0u; j < nbIn; j++) {
                            d[j] = CONVERT_F16_TO_F32(xs[m][j].d);
                            xb[j] = nnQ80BlockSum8_avx2(&xs[m][j]);
                        }
                        xds[m] = d;
                        xbs[m] = xb;
                    }
                    const NnBlockQ40x8 *wBase = (const NnBlockQ40x8 *)&context->weight[(NnSize)grp * context->weightSize.nBytesXY];
                    for (NnUint g = gStart; g < gEnd; g++) {
                        for (NnUint m = 0u; m < M; m++)
                            outs[m] = (float *)context->output[b0 + m] + (NnSize)grp * cfg->groupOut + (NnSize)g * 8u;
                        nnMatmulRepackedMultiPre_Q80_Q40x8_F32(wBase + (NnSize)g * nbIn, nbIn, xs, xds, xbs, outs, M);
                    }
                    u += gEnd - gStart;
                }
            }
            return;
        }
        const NnBlockQ80 *inRow = (const NnBlockQ80 *)context->input[0];
        float *outRow = (float *)context->output[0];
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

    // MoE-Spec (arXiv:2602.16052): Verification-time per-layer unique expert budgeting.
    // Keeps row 0 (guaranteed next token) 100% exact (all K=6 experts), and caps the union of
    // additional experts loaded across speculative rows 1..batchSize-1 to gDsv4MoeSpecBudget.
    const bool isMainMoeOuter = (cfg->nLayers > 0u && cfg->k >= 6u);
    const NnUint specBudget = gDsv4MoeSpecBudget;
    if (isMainMoeOuter && specBudget >= cfg->k && batchSize >= 2u && batchSize <= 8u && nExperts <= 512u && cfg->k <= 16u) {
        if (threadIndex != 0u) return;
        NnUint bPos[8][16];
        float bProb[8][16];
        uint8_t active[512];
        float aggScore[512];
        std::memset(active, 0, nExperts);
        std::memset(aggScore, 0, nExperts * sizeof(float));

        const float rowDecays[8] = { 1.0f, 1.0f, 0.85f, 0.72f, 0.61f, 0.52f, 0.44f, 0.37f };
        for (NnUint b = 0u; b < batchSize; b++) {
            const float *logits = (const float *)context->input[b];
            float probs[512];
            float selVal[16];
            NnUint count = 0u;
            for (NnUint i = 0u; i < nExperts; i++) {
                const float x = logits[i];
                const float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
                const float p = std::sqrt(sp);
                probs[i] = p;
                const float sc = p + bias[i];
                if (count == cfg->k && !(sc > selVal[count - 1u]))
                    continue;
                NnUint j = (count < cfg->k) ? count++ : (cfg->k - 1u);
                while (j > 0u && selVal[j - 1u] < sc) {
                    selVal[j] = selVal[j - 1u];
                    bPos[b][j] = bPos[b][j - 1u];
                    j--;
                }
                selVal[j] = sc;
                bPos[b][j] = i;
            }
            for (NnUint j = 0u; j < cfg->k; j++)
                bProb[b][j] = probs[bPos[b][j]];
            if (b == 0u) {
                for (NnUint j = 0u; j < cfg->k; j++)
                    active[bPos[0][j]] = 1u;
            } else {
                const float rw = rowDecays[b];
                for (NnUint j = 0u; j < cfg->k; j++) {
                    const NnUint e = bPos[b][j];
                    if (!active[e]) aggScore[e] += rw * bProb[b][j];
                }
            }
        }
        // Select up to (specBudget - cfg->k) highest-scoring non-pinned experts
        NnUint rem = (specBudget > cfg->k) ? (specBudget - cfg->k) : 0u;
        while (rem > 0u) {
            NnUint bestE = UINT_MAX;
            float bestS = 0.0f;
            for (NnUint e = 0u; e < nExperts; e++) {
                if (!active[e] && aggScore[e] > bestS) {
                    bestS = aggScore[e];
                    bestE = e;
                }
            }
            if (bestE == UINT_MAX) break;
            active[bestE] = 1u;
            rem--;
        }
        // Emit row 0 (100% exact) and budgeted speculative rows 1..batchSize-1
        for (NnUint b = 0u; b < batchSize; b++) {
            NnUint keptPos[16];
            float keptProb[16];
            NnUint kept = 0u;
            float keptSum = 0.0f;
            for (NnUint j = 0u; j < cfg->k; j++) {
                const NnUint e = bPos[b][j];
                if (b == 0u || active[e]) {
                    keptPos[kept] = e;
                    keptProb[kept] = bProb[b][j];
                    keptSum += bProb[b][j];
                    kept++;
                }
            }
            if (kept == 0u) {
                // Safety fallback: never zero out a speculative row; keep its #1 highest-affinity expert
                NnUint bestJ = 0u;
                for (NnUint j = 1u; j < cfg->k; j++)
                    if (bProb[b][j] > bProb[b][bestJ]) bestJ = j;
                keptPos[0] = bPos[b][bestJ];
                keptProb[0] = bProb[b][bestJ];
                keptSum = keptProb[0];
                kept = 1u;
            }
            dsv4RecordMoeKept(cfg->layerIdx, kept);
            const float scale = (cfg->normWeights && cfg->k > 1u)
                ? (cfg->routedScale / (keptSum + cfg->normEps))
                : cfg->routedScale;
            for (NnUint j = 0u; j < kept; j++) {
                indexes[b * cfg->k + j] = (float)keptPos[j];
                *(float *)context->output[j * context->outputSize.y + b] = keptProb[j] * scale;
            }
            for (NnUint j = kept; j < cfg->k; j++) {
                indexes[b * cfg->k + j] = -1.0f;
                *(float *)context->output[j * context->outputSize.y + b] = 0.0f;
            }
        }
        return;
    }

    float probsStack[512];
    NnUint posStack[32];
    float selValStack[32];
    std::vector<float> probsHeap, selValHeap;
    std::vector<NnUint> posHeap;
    float *probs = probsStack;
    NnUint *pos = posStack;
    float *selVal = selValStack;
    if (nExperts > 512u) { probsHeap.resize(nExperts); probs = probsHeap.data(); }
    if (cfg->k > 32u) { posHeap.resize(cfg->k); selValHeap.resize(cfg->k); pos = posHeap.data(); selVal = selValHeap.data(); }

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
        float fullSum = 0.0f;
        for (NnUint j = 0u; j < cfg->k; j++) fullSum += probs[pos[j]];

        NnUint kept = cfg->k;
        float keptSum = fullSum;
        const float topP = gDsv4MoeTopP;
        const bool isMainMoe = (cfg->nLayers > 0u && cfg->k >= 6u);
        const NnUint ep = gDsv4MoeEdgeProtect;
        const bool isEdgeProtected = isMainMoe && ep > 0u && cfg->nLayers > 2u * ep &&
            (cfg->layerIdx < ep || cfg->layerIdx >= cfg->nLayers - ep);
        if (isMainMoe && !isEdgeProtected && topP < 0.9999f) {
            // Sort top-k by raw affinity probs descending so pruning always drops the lowest-weight tail
            for (NnUint j = 1u; j < cfg->k; j++) {
                const NnUint kp = pos[j];
                const float kv = probs[kp];
                NnUint m = j;
                while (m > 0u && probs[pos[m - 1u]] < kv) {
                    pos[m] = pos[m - 1u];
                    m--;
                }
                pos[m] = kp;
            }
            const NnUint minK = std::max<NnUint>(1u, std::min<NnUint>(gDsv4MoeMinK, cfg->k));
            const float target = topP * fullSum;
            kept = 0u;
            keptSum = 0.0f;
            while (kept < cfg->k) {
                keptSum += probs[pos[kept]];
                kept++;
                if (kept >= minK && keptSum >= target) break;
            }
        }
        if (isMainMoe) dsv4RecordMoeKept(cfg->layerIdx, kept);

        const float scale = (cfg->normWeights && cfg->k > 1u)
            ? (cfg->routedScale / (keptSum + cfg->normEps))
            : cfg->routedScale;
        for (NnUint j = 0u; j < kept; j++) {
            indexes[b * cfg->k + j] = (float)pos[j];
            *(float *)context->output[j * context->outputSize.y + b] = probs[pos[j]] * scale;
        }
        for (NnUint j = kept; j < cfg->k; j++) {
            indexes[b * cfg->k + j] = -1.0f;
            *(float *)context->output[j * context->outputSize.y + b] = 0.0f;
        }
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
    if (cfg->historyBufferIndex != ~0u)
        dsv4KvRegisterBuffer(DSV4_KV_BUF_LINEAR_I32, context->buffers[cfg->historyBufferIndex], UINT_MAX, 1u, 1u);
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
    struct stat srcSt{};
    const bool haveSrcStat = (::stat(path.c_str(), &srcSt) == 0);
    const char *wcEnv = std::getenv("DLLAMA_WEIGHT_CACHE");
    const bool useShmCache = (wcEnv != nullptr && wcEnv[0] == '1' && haveSrcStat);

    struct EngramShmMeta {
        std::uint32_t magic;      // 0x444C454E "DLEN"
        std::uint32_t complete;
        std::uint64_t srcSize;
        std::int64_t srcMtime;
        std::uint64_t fileBaseOff;
        std::uint64_t rowStart;
        std::uint64_t rowEnd;
        std::uint64_t totalBytes;
    };

    std::string shmBinPath, shmMetaPath;
    if (useShmCache) {
        shmBinPath = "/dev/shm/dllama_engram_r" + std::to_string(rowStart) + "_" + std::to_string(rowEnd) + ".bin";
        shmMetaPath = shmBinPath + ".meta";
        FILE *mf = std::fopen(shmMetaPath.c_str(), "rb");
        if (mf != nullptr) {
            EngramShmMeta m{};
            const bool mOk = (std::fread(&m, sizeof(m), 1, mf) == 1 &&
                              m.magic == 0x444C454Eu && m.complete == 1u &&
                              m.srcSize == (std::uint64_t)srcSt.st_size &&
                              m.srcMtime == (std::int64_t)srcSt.st_mtime &&
                              m.fileBaseOff == fileBaseOff &&
                              m.rowStart == rowStart && m.rowEnd == rowEnd &&
                              m.totalBytes == (std::uint64_t)totalBytes);
            std::fclose(mf);
            if (mOk) {
                struct stat bst{};
                if (::stat(shmBinPath.c_str(), &bst) == 0 && (NnSize)bst.st_size == totalBytes) {
                    int bfd = ::open(shmBinPath.c_str(), O_RDONLY);
                    if (bfd >= 0) {
                        void *mem = ::mmap(nullptr, totalBytes, PROT_READ, MAP_SHARED, bfd, 0);
                        ::close(bfd);
                        if (mem != MAP_FAILED) {
#if defined(MADV_HUGEPAGE)
                            ::madvise(mem, totalBytes, MADV_HUGEPAGE);
#endif
                            printf("⚡ Engram RAM [cols %u..%u]: /dev/shm cache HIT (%.2f GB in 0.00s)\n",
                                colStart, colStart + colCount - 1u, (double)totalBytes / 1e9);
                            fflush(stdout);
                            std::lock_guard<std::mutex> lk(gEngramRamMu);
                            gEngramRamMap[context->opConfig] = EngramRamShard{ rowStart, rowEnd, (NnByte *)mem };
                            return;
                        }
                    }
                }
            }
            ::unlink(shmMetaPath.c_str());
        }
    }

    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "⚠️ Engram RAM preload failed to open %s\n", path.c_str());
        return;
    }
    void *mem = MAP_FAILED;
    bool mappedShm = false;
    if (useShmCache) {
        ::unlink(shmMetaPath.c_str());
        ::unlink(shmBinPath.c_str());
        int bfd = ::open(shmBinPath.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0666);
        if (bfd >= 0) {
            if (::ftruncate(bfd, (off_t)totalBytes) == 0) {
                mem = ::mmap(nullptr, totalBytes, PROT_READ | PROT_WRITE, MAP_SHARED, bfd, 0);
                if (mem != MAP_FAILED) mappedShm = true;
            }
            ::close(bfd);
            if (!mappedShm) ::unlink(shmBinPath.c_str());
        }
    }
    if (mem == MAP_FAILED)
        mem = ::mmap(nullptr, totalBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("Engram RAM preload mmap failed");
    }
#if defined(MADV_HUGEPAGE)
    ::madvise(mem, totalBytes, MADV_HUGEPAGE);
#endif
    NnByte *buf = (NnByte *)mem;
    const auto t0 = std::chrono::steady_clock::now();
    const NnSize chunkBytes = 16u * 1024u * 1024u;
    const std::uint64_t startOff = fileBaseOff + rowStart * (std::uint64_t)rowBytes;
    const NnUint nReaders = (totalBytes >= (256u << 20)) ? 4u : 1u;
    const NnSize align = (NnSize)1u << 20;
    std::atomic<bool> failed(false);
    std::vector<std::thread> rThreads;
    rThreads.reserve(nReaders);
    for (NnUint ti = 0u; ti < nReaders; ti++) {
        const NnSize s0 = (ti == 0u) ? 0u : (((totalBytes * ti / nReaders) + align - 1u) & ~(align - 1u));
        const NnSize s1 = (ti + 1u == nReaders) ? totalBytes : (((totalBytes * (ti + 1u) / nReaders) + align - 1u) & ~(align - 1u));
        if (s0 >= s1 || s0 >= totalBytes) continue;
        const NnSize endOff = std::min(s1, totalBytes);
        rThreads.emplace_back([&, s0, endOff]() {
            NnSize cur = s0;
            while (cur < endOff && !failed.load(std::memory_order_relaxed)) {
                const NnSize want = std::min(chunkBytes, endOff - cur);
                ssize_t got = ::pread(fd, buf + cur, want, (off_t)(startOff + cur));
                if (got <= 0) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
#if defined(__linux__)
                ::posix_fadvise(fd, (off_t)(startOff + cur), (off_t)got, POSIX_FADV_DONTNEED);
#endif
                cur += (NnSize)got;
            }
        });
    }
    for (auto &th : rThreads) th.join();
    if (failed.load(std::memory_order_relaxed)) {
        ::munmap(buf, totalBytes);
        ::close(fd);
        throw std::runtime_error("Engram RAM preload short pread");
    }
    ::close(fd);
    if (mappedShm) {
        EngramShmMeta m{};
        m.magic = 0x444C454Eu;
        m.complete = 1u;
        m.srcSize = (std::uint64_t)srcSt.st_size;
        m.srcMtime = (std::int64_t)srcSt.st_mtime;
        m.fileBaseOff = fileBaseOff;
        m.rowStart = rowStart;
        m.rowEnd = rowEnd;
        m.totalBytes = (std::uint64_t)totalBytes;
        const std::string tmpMeta = shmMetaPath + ".tmp";
        FILE *mf = std::fopen(tmpMeta.c_str(), "wb");
        if (mf != nullptr) {
            const bool ok = (std::fwrite(&m, sizeof(m), 1, mf) == 1);
            if (std::fclose(mf) == 0 && ok)
                ::rename(tmpMeta.c_str(), shmMetaPath.c_str());
            else
                ::unlink(tmpMeta.c_str());
        }
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("🧠 Engram RAM [cols %u..%u]: loaded %.2f GB in %.1fs (%.0f MB/s)%s\n",
        colStart, colStart + colCount - 1u, (double)totalBytes / 1e9, secs, (double)totalBytes / (secs * 1e6),
        mappedShm ? " [cached in /dev/shm]" : "");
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

        if (gDsv4TreeCommitBranch > 0u)
            history[gDsv4TreeCommitPos] = (std::int32_t)gDsv4TreeCommitToken;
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

#if defined(__AVX2__) && defined(__F16C__)
    if (batchSize > 1u && useQ80x8) {
        static float gHcBatchSumSq[128][16];
        static float gHcBatchPartials[128][16][32];
        const NnUint sliceNb = bEnd - bStart;
        const NnUint nGroups = mixDim / 8u;
        const NnBlockQ80x8 *wBase = (const NnBlockQ80x8 *)context->weight;
        static thread_local std::vector<NnBlockQ80> localQ80;
        static thread_local std::vector<float> localXd;
        if (localQ80.size() < (NnSize)16u * sliceNb) localQ80.resize((NnSize)16u * sliceNb);
        if (localXd.size() < (NnSize)16u * sliceNb) localXd.resize((NnSize)16u * sliceNb);
        for (NnUint b0 = 0u; b0 < batchSize; b0 += 16u) {
            const NnUint M = std::min(16u, batchSize - b0);
            for (NnUint m = 0u; m < M; m++) {
                const float *in = (const float *)context->input[b0 + m];
                __m256 acc = _mm256_setzero_ps();
                for (NnUint i = iStart; i < iEnd; i += 8u) {
                    const __m256 v = _mm256_loadu_ps(in + i);
                    acc = _mm256_fmadd_ps(v, v, acc);
                }
                gHcBatchSumSq[threadIndex][m] = horizontalSum_avx2(acc);
            }
            gHcMixBar.wait(nThreads);
            const NnBlockQ80 *xs[16];
            const float *xds[16];
            float *outs[16];
            for (NnUint m = 0u; m < M; m++) {
                float totalSq = 0.0f;
                for (NnUint t = 0u; t < nThreads; t++) totalSq += gHcBatchSumSq[t][m];
                const float invRms = 1.0f / std::sqrt(totalSq / (float)hcDim + cfg->normEps);
                const __m256 vInv = _mm256_set1_ps(invRms);
                const float *in = (const float *)context->input[b0 + m];
                NnBlockQ80 *dstQ = localQ80.data() + (NnSize)m * sliceNb;
                float *dstD = localXd.data() + (NnSize)m * sliceNb;
                float blkTmp[32];
                for (NnUint k = 0u; k < sliceNb; k++) {
                    const float *p = in + (NnSize)(bStart + k) * 32u;
                    _mm256_storeu_ps(blkTmp + 0,  _mm256_mul_ps(_mm256_loadu_ps(p + 0),  vInv));
                    _mm256_storeu_ps(blkTmp + 8,  _mm256_mul_ps(_mm256_loadu_ps(p + 8),  vInv));
                    _mm256_storeu_ps(blkTmp + 16, _mm256_mul_ps(_mm256_loadu_ps(p + 16), vInv));
                    _mm256_storeu_ps(blkTmp + 24, _mm256_mul_ps(_mm256_loadu_ps(p + 24), vInv));
                    dsv4QuantizeBlock32_avx2(blkTmp, &dstQ[k]);
                    dstD[k] = CONVERT_F16_TO_F32(dstQ[k].d);
                }
                xs[m] = dstQ;
                xds[m] = dstD;
            }
            for (NnUint g = 0u; g < nGroups; g++) {
                if (sliceNb > 0u) {
                    for (NnUint m = 0u; m < M; m++) outs[m] = &gHcBatchPartials[threadIndex][m][g * 8u];
                    nnMatmulRepackedMultiPre_Q80_Q80x8_F32(wBase + (NnSize)g * nb + bStart, sliceNb, xs, xds, outs, M);
                } else {
                    for (NnUint m = 0u; m < M; m++) std::memset(&gHcBatchPartials[threadIndex][m][g * 8u], 0, 8u * sizeof(float));
                }
            }
            gHcMixBar.wait(nThreads);
            for (NnUint m = threadIndex; m < M; m += nThreads) {
                float mv[32];
                for (NnUint r = 0u; r < mixDim; r++) {
                    float sum = 0.0f;
                    for (NnUint t = 0u; t < nThreads; t++) sum += gHcBatchPartials[t][m][r];
                    mv[r] = sum;
                }
                dsv4RunSinkhorn24(mv, base, scale, (float *)context->output[b0 + m], hc, cfg->sinkhornIters, cfg->hcEps);
            }
            if (b0 + 16u < batchSize) gHcMixBar.wait(nThreads);
        }
        return;
    }
#endif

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
static NnSpinBarrier gSwaSplitBar;
static std::vector<float> gSwaSplitMax;
static std::vector<float> gSwaSplitSum;
static std::vector<float> gSwaSplitOut;

static void dsv4SwaAttForward_F32_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4SwaAttOpConfig *cfg = (const NnDsv4SwaAttOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    const NnFp16 *kvCache = (const NnFp16 *)context->buffers[cfg->kvCacheBufferIndex];
    const NnFp16 *compressKv = (cfg->compressTopK > 0u && cfg->compressKvBufferIndex != ~0u)
        ? (const NnFp16 *)context->buffers[cfg->compressKvBufferIndex] : nullptr;
    const int32_t *compressTopk = (compressKv != nullptr && cfg->compressTopkBufferIndex != ~0u)
        ? (const int32_t *)context->buffers[cfg->compressTopkBufferIndex] : nullptr;
    const float *ropeCache = (cfg->ropeCacheBufferIndex != ~0u) ? (const float *)context->buffers[cfg->ropeCacheBufferIndex] : nullptr;
    const float *sinks = (const float *)context->weight;
    const NnUint headDim = cfg->headDim;
    const NnUint nbHead = headDim / Q80_BLOCK_SIZE;
    const NnUint win = cfg->windowSize;
    const NnUint cap = cfg->ringCapacity ? cfg->ringCapacity : win;
    const bool isTree = (batchSize >= 3u && positions[1] == positions[2]);
    const NnUint pos0 = (NnUint)positions[0];
    NnUint treeCompGroup = UINT_MAX;
    const NnFp16 *treeCompVec[3] = { nullptr, nullptr, nullptr };
    if (isTree && compressKv != nullptr) {
        auto it = gTreeDsaCompSave.find(compressKv);
        if (it != gTreeDsaCompSave.end() && it->second.pos == (NnUint)positions[1] && it->second.compGroupIdx != UINT_MAX) {
            treeCompGroup = it->second.compGroupIdx;
            for (NnUint k = 0u; k < 3u && k < it->second.nBranches; k++)
                treeCompVec[k] = it->second.compLat[k].data();
        }
    }

    // Split-KV H=8 MQA Tiled Flash-Attention path for decode batches (rows=1..16, localHeads=8, BOTH linear & isTree!):
    // Loads every SWA + DSA compressed KV vector ONCE across all 8 Q-heads (8x less KV DRAM traffic!) while utilizing all threads!
    if (cfg->localHeads == 8u && batchSize <= 16u && nThreads > 1u) {
        NnUint maxPos = 0u;
        for (NnUint b = 0u; b < batchSize; b++) {
            const NnUint pb = (NnUint)positions[b];
            if (pb > maxPos) maxPos = pb;
        }
        const NnUint estKv = std::min(win, maxPos + 1u) + (compressKv != nullptr ? std::min(cfg->compressTopK, maxPos + 1u) : 0u);
        const NnUint splitK = (estKv >= 64u) ? std::max(1u, std::min(16u, nThreads / batchSize)) : 1u;
        const NnUint nChunks = batchSize * splitK;
        if (threadIndex == 0u) {
            const NnSize needMeta = (NnSize)nChunks * 8u;
            const NnSize needOut = needMeta * headDim;
            if (gSwaSplitMax.size() < needMeta) gSwaSplitMax.resize(needMeta);
            if (gSwaSplitSum.size() < needMeta) gSwaSplitSum.resize(needMeta);
            if (gSwaSplitOut.size() < needOut) gSwaSplitOut.resize(needOut);
        }
        gSwaSplitBar.wait(nThreads);

        static thread_local std::vector<float> chunkScores;
        static thread_local std::vector<const NnFp16 *> kvPtrs;
        {
        SPLIT_THREADS(cStart, cEnd, nChunks, nThreads, threadIndex);
        for (NnUint cIdx = cStart; cIdx < cEnd; cIdx++) {
            const NnUint b = cIdx / splitK;
            const NnUint c = cIdx % splitK;
            const NnUint pos = (NnUint)positions[b];
            NnUint startPos = (pos + 1u > win) ? (pos + 1u - win) : 0u;
            if (cfg->isYocoConsumer != 0u && gDsv4YocoSwaMinPos > startPos)
                startPos = (gDsv4YocoSwaMinPos <= pos) ? gDsv4YocoSwaMinPos : pos;
            const NnUint nAttend = (isTree && b >= 1u) ? (pos0 - startPos + 1u) : (pos - startPos + 1u);
            const NnUint selfSlot = (isTree && b >= 1u) ? ((pos0 + b) % cap) : UINT_MAX;
            const NnUint nSwa = nAttend + (selfSlot != UINT_MAX ? 1u : 0u);
            const int32_t *topkRow = (compressTopk != nullptr) ? (compressTopk + (NnSize)b * cfg->compressTopK) : nullptr;
            NnUint nComp = 0u;
            if (compressKv != nullptr && topkRow != nullptr && cfg->compressTopK > 0u) {
                while (nComp < cfg->compressTopK && topkRow[nComp] >= 0) nComp++;
            }
            const NnUint nTotal = nSwa + nComp;
            const NnUint kStart = (nTotal * c) / splitK;
            const NnUint kEnd = (nTotal * (c + 1u)) / splitK;
            const NnUint kLen = (kEnd > kStart) ? (kEnd - kStart) : 0u;

            float *dstMax = gSwaSplitMax.data() + (NnSize)cIdx * 8u;
            float *dstSum = gSwaSplitSum.data() + (NnSize)cIdx * 8u;
            float *dstOut = gSwaSplitOut.data() + (NnSize)cIdx * 8u * headDim;
            if (kLen == 0u) {
                for (NnUint h = 0u; h < 8u; h++) { dstMax[h] = -1e30f; dstSum[h] = 0.0f; }
                continue;
            }

            if (chunkScores.size() < (NnSize)8u * kLen) chunkScores.resize((NnSize)8u * kLen);
            if (kvPtrs.size() < (NnSize)kLen) kvPtrs.resize((NnSize)kLen);
            const NnFp16 *treeSelfComp = (isTree && b >= 1u && b <= 3u) ? treeCompVec[b - 1u] : nullptr;
            for (NnUint kk = 0u; kk < kLen; kk++) {
                const NnUint g = kStart + kk;
                if (g < nAttend) {
                    kvPtrs[kk] = kvCache + (NnSize)((startPos + g) % cap) * headDim;
                } else if (g < nSwa) {
                    kvPtrs[kk] = kvCache + (NnSize)selfSlot * headDim;
                } else {
                    const int32_t ci = topkRow[g - nSwa];
                    kvPtrs[kk] = ((NnUint)ci == treeCompGroup && treeSelfComp != nullptr)
                        ? treeSelfComp
                        : (compressKv + (NnSize)ci * headDim);
                }
            }

            const float *qBase = (const float *)context->input[b];
            float localMax[8];
            for (NnUint h = 0u; h < 8u; h++) localMax[h] = -1e30f;

            // Pass 1: Load each FP16 KV vector ONCE (2x less DRAM!) via F16C and compute Q.K for all 8 heads simultaneously!
            for (NnUint kk = 0u; kk < kLen; kk++) {
                const NnFp16 *kv = kvPtrs[kk];
#if defined(__AVX2__) && defined(__F16C__)
                __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
                __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps();
                __m256 acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();
                const float *q0 = qBase, *q1 = qBase + headDim, *q2 = qBase + 2u * headDim, *q3 = qBase + 3u * headDim;
                const float *q4 = qBase + 4u * headDim, *q5 = qBase + 5u * headDim, *q6 = qBase + 6u * headDim, *q7 = qBase + 7u * headDim;
                NnUint d = 0u;
                for (; d + 7u < headDim; d += 8u) {
                    const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kv + d)));
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), v, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), v, acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), v, acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), v, acc3);
                    acc4 = _mm256_fmadd_ps(_mm256_loadu_ps(q4 + d), v, acc4);
                    acc5 = _mm256_fmadd_ps(_mm256_loadu_ps(q5 + d), v, acc5);
                    acc6 = _mm256_fmadd_ps(_mm256_loadu_ps(q6 + d), v, acc6);
                    acc7 = _mm256_fmadd_ps(_mm256_loadu_ps(q7 + d), v, acc7);
                }
                const float dots[8] = {
                    horizontalSum_avx2(acc0), horizontalSum_avx2(acc1), horizontalSum_avx2(acc2), horizontalSum_avx2(acc3),
                    horizontalSum_avx2(acc4), horizontalSum_avx2(acc5), horizontalSum_avx2(acc6), horizontalSum_avx2(acc7)
                };
                for (NnUint h = 0u; h < 8u; h++) {
                    float dot = dots[h];
                    for (NnUint dd = d; dd < headDim; dd++) dot += qBase[(NnSize)h * headDim + dd] * CONVERT_F16_TO_F32(kv[dd]);
                    const float sc = dot * cfg->kqScale;
                    chunkScores[(NnSize)h * kLen + kk] = sc;
                    if (sc > localMax[h]) localMax[h] = sc;
                }
#else
                for (NnUint h = 0u; h < 8u; h++) {
                    const float sc = dsv4DotF32F16(qBase + (NnSize)h * headDim, kv, headDim) * cfg->kqScale;
                    chunkScores[(NnSize)h * kLen + kk] = sc;
                    if (sc > localMax[h]) localMax[h] = sc;
                }
#endif
            }

            // Local exp + sum per head
            for (NnUint h = 0u; h < 8u; h++) {
                float *sc = chunkScores.data() + (NnSize)h * kLen;
                const float mx = localMax[h];
                float sm = 0.0f;
                NnUint kk = 0u;
#if defined(__AVX2__)
                const __m256 vMx = _mm256_set1_ps(mx);
                __m256 vSm = _mm256_setzero_ps();
                for (; kk + 7u < kLen; kk += 8u) {
                    const __m256 e = nnExpf_avx2(_mm256_sub_ps(_mm256_loadu_ps(sc + kk), vMx));
                    _mm256_storeu_ps(sc + kk, e);
                    vSm = _mm256_add_ps(vSm, e);
                }
                sm += horizontalSum_avx2(vSm);
#endif
                for (; kk < kLen; kk++) {
                    sc[kk] = std::exp(sc[kk] - mx);
                    sm += sc[kk];
                }
                dstMax[h] = mx;
                dstSum[h] = sm;
                std::memset(dstOut + (NnSize)h * headDim, 0, (NnSize)headDim * sizeof(float));
            }

            // Pass 2: Load each FP16 KV vector ONCE (L1/L2 hot!) via F16C and accumulate weighted V across all 8 heads!
            for (NnUint kk = 0u; kk < kLen; kk++) {
                const NnFp16 *kv = kvPtrs[kk];
#if defined(__AVX2__) && defined(__F16C__)
                const __m256 w0 = _mm256_set1_ps(chunkScores[0u * kLen + kk]);
                const __m256 w1 = _mm256_set1_ps(chunkScores[1u * kLen + kk]);
                const __m256 w2 = _mm256_set1_ps(chunkScores[2u * kLen + kk]);
                const __m256 w3 = _mm256_set1_ps(chunkScores[3u * kLen + kk]);
                const __m256 w4 = _mm256_set1_ps(chunkScores[4u * kLen + kk]);
                const __m256 w5 = _mm256_set1_ps(chunkScores[5u * kLen + kk]);
                const __m256 w6 = _mm256_set1_ps(chunkScores[6u * kLen + kk]);
                const __m256 w7 = _mm256_set1_ps(chunkScores[7u * kLen + kk]);
                float *o0 = dstOut, *o1 = dstOut + headDim, *o2 = dstOut + 2u * headDim, *o3 = dstOut + 3u * headDim;
                float *o4 = dstOut + 4u * headDim, *o5 = dstOut + 5u * headDim, *o6 = dstOut + 6u * headDim, *o7 = dstOut + 7u * headDim;
                NnUint d = 0u;
                for (; d + 7u < headDim; d += 8u) {
                    const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kv + d)));
                    _mm256_storeu_ps(o0 + d, _mm256_fmadd_ps(w0, vv, _mm256_loadu_ps(o0 + d)));
                    _mm256_storeu_ps(o1 + d, _mm256_fmadd_ps(w1, vv, _mm256_loadu_ps(o1 + d)));
                    _mm256_storeu_ps(o2 + d, _mm256_fmadd_ps(w2, vv, _mm256_loadu_ps(o2 + d)));
                    _mm256_storeu_ps(o3 + d, _mm256_fmadd_ps(w3, vv, _mm256_loadu_ps(o3 + d)));
                    _mm256_storeu_ps(o4 + d, _mm256_fmadd_ps(w4, vv, _mm256_loadu_ps(o4 + d)));
                    _mm256_storeu_ps(o5 + d, _mm256_fmadd_ps(w5, vv, _mm256_loadu_ps(o5 + d)));
                    _mm256_storeu_ps(o6 + d, _mm256_fmadd_ps(w6, vv, _mm256_loadu_ps(o6 + d)));
                    _mm256_storeu_ps(o7 + d, _mm256_fmadd_ps(w7, vv, _mm256_loadu_ps(o7 + d)));
                }
                for (NnUint h = 0u; h < 8u; h++) {
                    const float w = chunkScores[(NnSize)h * kLen + kk];
                    for (NnUint dd = d; dd < headDim; dd++) dstOut[(NnSize)h * headDim + dd] += w * CONVERT_F16_TO_F32(kv[dd]);
                }
#else
                for (NnUint h = 0u; h < 8u; h++)
                    dsv4AxpyF32F16(dstOut + (NnSize)h * headDim, kv, chunkScores[(NnSize)h * kLen + kk], headDim);
#endif
            }
        }
        }
        gSwaSplitBar.wait(nThreads);

        // Merge splitK chunks + learned sink + inline inverse RoPE + Q80 quantize across (batchSize * 8) heads!
        {
        const NnUint totalHeads = batchSize * 8u;
        SPLIT_THREADS(hStart, hEnd, totalHeads, nThreads, threadIndex);
        static thread_local std::vector<float> mergeOut;
        if (mergeOut.size() < headDim) mergeOut.resize(headDim);
        for (NnUint hi = hStart; hi < hEnd; hi++) {
            const NnUint b = hi / 8u;
            const NnUint h = hi % 8u;
            const NnUint pos = (NnUint)positions[b];
            float gMax = sinks[h];
            for (NnUint c = 0u; c < splitK; c++) {
                const NnUint cIdx = b * splitK + c;
                if (gSwaSplitSum[(NnSize)cIdx * 8u + h] > 0.0f) {
                    const float mx = gSwaSplitMax[(NnSize)cIdx * 8u + h];
                    if (mx > gMax) gMax = mx;
                }
            }
            float denom = std::exp(sinks[h] - gMax);
            float *outH = mergeOut.data();
            std::memset(outH, 0, (NnSize)headDim * sizeof(float));
            for (NnUint c = 0u; c < splitK; c++) {
                const NnUint cIdx = b * splitK + c;
                const float sm = gSwaSplitSum[(NnSize)cIdx * 8u + h];
                if (sm <= 0.0f) continue;
                const float scale = std::exp(gSwaSplitMax[(NnSize)cIdx * 8u + h] - gMax);
                denom += sm * scale;
                const float *cOut = gSwaSplitOut.data() + ((NnSize)cIdx * 8u + h) * headDim;
                dsv4AxpyF32(outH, cOut, scale, headDim);
            }
            const float invD = 1.0f / denom;
#if defined(__AVX2__)
            const __m256 vInv = _mm256_set1_ps(invD);
            NnUint d = 0u;
            for (; d + 7u < headDim; d += 8u)
                _mm256_storeu_ps(outH + d, _mm256_mul_ps(_mm256_loadu_ps(outH + d), vInv));
            for (; d < headDim; d++) outH[d] *= invD;
#else
            for (NnUint d = 0u; d < headDim; d++) outH[d] *= invD;
#endif
            if (ropeCache != nullptr && cfg->rotaryDim > 0u) {
                assert(pos < cfg->seqLen);
                const float *cs = ropeCache + (NnSize)pos * cfg->rotaryDim;
                float *outR = outH + cfg->rotaryOffset;
                const NnUint half = cfg->rotaryDim / 2u;
                for (NnUint i = 0u; i < half; i++) {
                    const float x0 = outR[2u * i], x1 = outR[2u * i + 1u];
                    const float c = cs[2u * i], sv = cs[2u * i + 1u];
                    outR[2u * i] = x0 * c + x1 * sv;
                    outR[2u * i + 1u] = -x0 * sv + x1 * c;
                }
            }
            NnBlockQ80 *dstQ = (NnBlockQ80 *)context->output[b] + (NnSize)h * nbHead;
            for (NnUint j = 0u; j < nbHead; j++)
                dsv4QuantizeBlock32_avx2(outH + j * 32u, &dstQ[j]);
        }
        }
        return;
    }

    NnUint hTile = 1u;
    if (!isTree) {
        if (cfg->localHeads % 8u == 0u && batchSize * (cfg->localHeads / 8u) >= nThreads) hTile = 8u;
        else if (cfg->localHeads % 4u == 0u && batchSize * (cfg->localHeads / 4u) >= nThreads) hTile = 4u;
        else if (cfg->localHeads % 2u == 0u && batchSize * (cfg->localHeads / 2u) >= nThreads) hTile = 2u;
    }

    const NnUint tilesPerRow = cfg->localHeads / hTile;
    const NnUint totalTiles = batchSize * tilesPerRow;
    SPLIT_THREADS(start, end, totalTiles, nThreads, threadIndex);
    if (start >= end) return;

    const NnUint scoreCap = win + cfg->compressTopK;
    static thread_local std::vector<float> scoresBuf;
    static thread_local std::vector<int32_t> compBuf;
    static thread_local std::vector<float> outBuf;
    if (scoresBuf.size() < (NnSize)hTile * scoreCap) scoresBuf.resize((NnSize)hTile * scoreCap);
    if (compBuf.size() < (NnSize)std::max(cfg->compressTopK, 1u)) compBuf.resize((NnSize)std::max(cfg->compressTopK, 1u));
    if (outBuf.size() < (NnSize)hTile * headDim) outBuf.resize((NnSize)hTile * headDim);

    float *scores = scoresBuf.data();
    int32_t *validComp = compBuf.data();
    float *out = outBuf.data();

    for (NnUint idx = start; idx < end; idx++) {
        const NnUint b = idx / tilesPerRow;
        const NnUint h0 = (idx % tilesPerRow) * hTile;
        const NnUint pos = (NnUint)positions[b];
        NnUint startPos = (pos + 1u > win) ? (pos + 1u - win) : 0u;
        if (cfg->isYocoConsumer != 0u && gDsv4YocoSwaMinPos > startPos)
            startPos = (gDsv4YocoSwaMinPos <= pos) ? gDsv4YocoSwaMinPos : pos;
        const NnUint nAttend = (isTree && b >= 1u) ? (pos0 - startPos + 1u) : (pos - startPos + 1u);
        const NnUint selfSlot = (isTree && b >= 1u) ? ((pos0 + b) % cap) : UINT_MAX;
        const float *qBase = (const float *)context->input[b] + (NnSize)h0 * headDim;
        const int32_t *topkRow = (compressTopk != nullptr) ? (compressTopk + (NnSize)b * cfg->compressTopK) : nullptr;

        if (hTile == 8u)
            dsv4SwaDsaMultiHeadCore<8u>(qBase, kvCache, compressKv, topkRow, startPos, nAttend, cap, cfg->compressTopK,
                headDim, cfg->kqScale, &sinks[h0], scores, scoreCap, validComp, out);
        else if (hTile == 4u)
            dsv4SwaDsaMultiHeadCore<4u>(qBase, kvCache, compressKv, topkRow, startPos, nAttend, cap, cfg->compressTopK,
                headDim, cfg->kqScale, &sinks[h0], scores, scoreCap, validComp, out);
        else if (hTile == 2u)
            dsv4SwaDsaMultiHeadCore<2u>(qBase, kvCache, compressKv, topkRow, startPos, nAttend, cap, cfg->compressTopK,
                headDim, cfg->kqScale, &sinks[h0], scores, scoreCap, validComp, out);
        else {
            const NnFp16 *treeSelfComp = (isTree && b >= 1u && b <= 3u) ? treeCompVec[b - 1u] : nullptr;
            dsv4SwaDsaHeadCore(qBase, kvCache, compressKv, topkRow, startPos, nAttend, cap, cfg->compressTopK,
                headDim, cfg->kqScale, sinks[h0], scores, validComp, out, selfSlot,
                treeSelfComp != nullptr ? treeCompGroup : UINT_MAX, treeSelfComp);
        }

        for (NnUint hh = 0u; hh < hTile; hh++) {
            float *outH = out + (NnSize)hh * headDim;
            if (ropeCache != nullptr && cfg->rotaryDim > 0u) {
                assert(pos < cfg->seqLen);
                const float *cs = ropeCache + (NnSize)pos * cfg->rotaryDim;
                float *outR = outH + cfg->rotaryOffset;
                const NnUint half = cfg->rotaryDim / 2u;
                for (NnUint i = 0u; i < half; i++) {
                    const float x0 = outR[2u * i], x1 = outR[2u * i + 1u];
                    const float c = cs[2u * i], sv = cs[2u * i + 1u];
                    outR[2u * i] = x0 * c + x1 * sv;
                    outR[2u * i + 1u] = -x0 * sv + x1 * c;
                }
            }
            NnBlockQ80 *outQ = (NnBlockQ80 *)context->output[b] + (NnSize)(h0 + hh) * nbHead;
            for (NnUint j = 0u; j < nbHead; j++)
                dsv4QuantizeBlock32_avx2(outH + j * 32u, &outQ[j]);
        }
    }
}

// ---- 4. Fused OP_DSV4_SWIGLU_CLAMP -> Q80 + Fused [W1, W3, SWIGLU_CLAMP_Q80] ----

#if defined(__AVX2__) && defined(__F16C__)
static inline void dsv4SwigluClampQuant32_avx2(const float *gBuf, const float *uBuf, float limit, NnBlockQ80 *dst) {
    const __m256 vLim = _mm256_set1_ps(limit);
    const __m256 vNegLim = _mm256_set1_ps(-limit);
    const __m256 vOne = _mm256_set1_ps(1.0f);
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 signBit = _mm256_castsi256_ps(_mm256_set1_epi32(0x80000000));
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    auto swiglu8 = [&](int off) -> __m256 {
        const __m256 g = _mm256_min_ps(_mm256_loadu_ps(gBuf + off), vLim);
        const __m256 u = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(uBuf + off), vNegLim), vLim);
        const __m256 negG = _mm256_xor_ps(g, signBit);
        const __m256 sig = _mm256_div_ps(g, _mm256_add_ps(vOne, nnExpf_avx2(negG)));
        return _mm256_mul_ps(sig, u);
    };
    const __m256 v0 = swiglu8(0);
    const __m256 v1 = swiglu8(8);
    const __m256 v2 = swiglu8(16);
    const __m256 v3 = swiglu8(24);
    const __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, absMask), _mm256_and_ps(v1, absMask));
    const __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, absMask), _mm256_and_ps(v3, absMask));
    const __m256 maxAbs = _mm256_max_ps(m01, m23);
    __m128 m128 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(1, 1, 1, 1)));
    const float amax = _mm_cvtss_f32(m128);
    const float d = amax / 127.0f;
    const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
    dst->d = CONVERT_F32_TO_F16(d);
    const __m256 idVec = _mm256_set1_ps(id);
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i p01 = _mm256_packs_epi32(i0, i1);
    const __m256i p23 = _mm256_packs_epi32(i2, i3);
    _mm256_storeu_si256((__m256i *)dst->qs, _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm));
}
#endif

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
#if defined(__AVX2__) && defined(__F16C__)
                dsv4SwigluClampQuant32_avx2(gate + base, up + base, limit, &outQ[j]);
#else
                for (NnUint k = 0u; k < 32u; k++) {
                    const float g = (gate[base + k] > limit) ? limit : gate[base + k];
                    float u = up[base + k];
                    if (u > limit) u = limit;
                    else if (u < -limit) u = -limit;
                    blk[k] = (g / (1.0f + std::exp(-g))) * u;
                }
                dsv4QuantizeBlock32_avx2(blk, &outQ[j]);
#endif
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

    // Fast batched path (batchSize > 1): group identical experts across batch rows so each weight block
    // is read ONCE from DRAM across all rows sharing that expert, and balance work across nUniqueExperts * nBlocksOut!
    if (batchSize > 1u) {
        struct Item { NnUint ex; NnUint y; NnUint e; const NnBlockQ80 *x; NnBlockQ80 *outQ; };
        static thread_local std::vector<Item> items;
        static thread_local std::vector<NnUint> segStart;
        items.clear();
        for (NnUint y = 0u; y < batchSize; y++) {
            for (NnUint e = 0u; e < nActiveOr1; e++) {
                if (m1->nActiveExperts > 0u && activeIdx[y * m1->nActiveExperts + e] < 0.0f) continue;
                const NnUint ex = (m1->nActiveExperts == 0u) ? 0u : (NnUint)activeIdx[y * m1->nActiveExperts + e];
                const NnUint inZ = (cw1.inputSize.z == 1u) ? 0u : e;
                items.push_back(Item{
                    ex, y, e,
                    (const NnBlockQ80 *)cw1.input[inZ * cw1.inputSize.y + y],
                    (NnBlockQ80 *)cact.output[e * cact.outputSize.y + y]
                });
            }
        }
        if (m1->nActiveExperts > 0u) {
            for (size_t i = 1; i < items.size(); i++) {
                const Item key = items[i];
                size_t j = i;
                while (j > 0 && key.ex < items[j - 1].ex) { items[j] = items[j - 1]; j--; }
                items[j] = key;
            }
        }
        segStart.clear();
        for (NnUint i = 0u; i < (NnUint)items.size(); i++) {
            if (i == 0u || items[i].ex != items[i - 1u].ex) segStart.push_back(i);
        }
        const NnUint nSegs = (NnUint)segStart.size();
        const NnUint totalUnits = nSegs * nBlocksOut;
        SPLIT_THREADS(uStart, uEnd, totalUnits, nThreads, threadIndex);
        if (uStart >= uEnd) return true;

        // Precompute xd/xb once per batch row y (all active experts for row y share the identical input vector!)
        static thread_local std::vector<float> rowXd;
        static thread_local std::vector<int32_t> rowXb;
        if (rowXd.size() < (NnSize)batchSize * nb) rowXd.resize((NnSize)batchSize * nb);
        if ((wt == F_MXFP4 || wt == F_Q40) && rowXb.size() < (NnSize)batchSize * nb) rowXb.resize((NnSize)batchSize * nb);
        for (NnUint y = 0u; y < batchSize; y++) {
            const NnBlockQ80 *x0 = (const NnBlockQ80 *)cw1.input[y];
            float *xd = rowXd.data() + (NnSize)y * nb;
            int32_t *xb = (wt == F_MXFP4 || wt == F_Q40) ? (rowXb.data() + (NnSize)y * nb) : nullptr;
            for (NnUint j = 0u; j < nb; j++) {
                xd[j] = CONVERT_F16_TO_F32(x0[j].d);
                if (wt == F_MXFP4) xb[j] = nnQ80BlockSum12_avx2(&x0[j]);
                else if (wt == F_Q40) xb[j] = nnQ80BlockSum8_avx2(&x0[j]);
            }
        }

        float gBuf[16][32], uBuf[16][32];
        const NnBlockQ80 *xs[16];
        const float *xds[16];
        const int32_t *xbs[16];
        float *gOuts[16], *uOuts[16];

        for (NnUint u = uStart; u < uEnd; u++) {
            const NnUint sIdx = u / nBlocksOut;
            const NnUint blkOut = u % nBlocksOut;
            const NnUint g0 = blkOut * 4u;
            const NnUint beg = segStart[sIdx];
            const NnUint end = (sIdx + 1u < nSegs) ? segStart[sIdx + 1u] : (NnUint)items.size();
            const NnUint ex = items[beg].ex;

            for (NnUint p = beg; p < end; p += 16u) {
                const NnUint M = std::min(16u, end - p);
                for (NnUint m = 0u; m < M; m++) {
                    xs[m] = items[p + m].x;
                    xds[m] = rowXd.data() + (NnSize)items[p + m].y * nb;
                    if (wt == F_MXFP4 || wt == F_Q40)
                        xbs[m] = rowXb.data() + (NnSize)items[p + m].y * nb;
                }
                if (wt == F_MXFP4) {
                    const NnBlockMXFP4x8 *w1 = (const NnBlockMXFP4x8 *)&cw1.weight[(NnSize)ex * cw1.weightSize.nBytesXY];
                    const NnBlockMXFP4x8 *w3 = (const NnBlockMXFP4x8 *)&cw3.weight[(NnSize)ex * cw3.weightSize.nBytesXY];
                    for (NnUint gg = 0u; gg < 4u; gg++) {
                        for (NnUint m = 0u; m < M; m++) { gOuts[m] = &gBuf[m][gg * 8u]; uOuts[m] = &uBuf[m][gg * 8u]; }
                        nnMatmulRepackedMultiPre_Q80_MXFP4x8_F32(w1 + (NnSize)(g0 + gg) * nb, nb, xs, xds, xbs, gOuts, M);
                        nnMatmulRepackedMultiPre_Q80_MXFP4x8_F32(w3 + (NnSize)(g0 + gg) * nb, nb, xs, xds, xbs, uOuts, M);
                    }
                } else if (wt == F_Q80) {
                    const NnBlockQ80x8 *w1 = (const NnBlockQ80x8 *)&cw1.weight[(NnSize)ex * cw1.weightSize.nBytesXY];
                    const NnBlockQ80x8 *w3 = (const NnBlockQ80x8 *)&cw3.weight[(NnSize)ex * cw3.weightSize.nBytesXY];
                    for (NnUint gg = 0u; gg < 4u; gg++) {
                        for (NnUint m = 0u; m < M; m++) { gOuts[m] = &gBuf[m][gg * 8u]; uOuts[m] = &uBuf[m][gg * 8u]; }
                        nnMatmulRepackedMultiPre_Q80_Q80x8_F32(w1 + (NnSize)(g0 + gg) * nb, nb, xs, xds, gOuts, M);
                        nnMatmulRepackedMultiPre_Q80_Q80x8_F32(w3 + (NnSize)(g0 + gg) * nb, nb, xs, xds, uOuts, M);
                    }
                } else {
                    const NnBlockQ40x8 *w1 = (const NnBlockQ40x8 *)&cw1.weight[(NnSize)ex * cw1.weightSize.nBytesXY];
                    const NnBlockQ40x8 *w3 = (const NnBlockQ40x8 *)&cw3.weight[(NnSize)ex * cw3.weightSize.nBytesXY];
                    for (NnUint gg = 0u; gg < 4u; gg++) {
                        for (NnUint m = 0u; m < M; m++) { gOuts[m] = &gBuf[m][gg * 8u]; uOuts[m] = &uBuf[m][gg * 8u]; }
                        nnMatmulRepackedMultiPre_Q80_Q40x8_F32(w1 + (NnSize)(g0 + gg) * nb, nb, xs, xds, xbs, gOuts, M);
                        nnMatmulRepackedMultiPre_Q80_Q40x8_F32(w3 + (NnSize)(g0 + gg) * nb, nb, xs, xds, xbs, uOuts, M);
                    }
                }
                for (NnUint m = 0u; m < M; m++)
                    dsv4SwigluClampQuant32_avx2(gBuf[m], uBuf[m], limit, &items[p + m].outQ[blkOut]);
            }
        }
        return true;
    }

    // batchSize == 1 fast path
    NnUint validSlots[32];
    NnUint nValid = 0u;
    if (m1->nActiveExperts == 0u) {
        validSlots[nValid++] = 0u;
    } else {
        for (NnUint e = 0u; e < nActiveOr1 && nValid < 32u; e++) {
            if (activeIdx[e] >= 0.0f) validSlots[nValid++] = e;
        }
    }
    const NnUint totalUnits = nValid * nBlocksOut;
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

    float gBuf[32], uBuf[32];
    const NnBlockQ80 *x0 = (const NnBlockQ80 *)cw1.input[0];
    for (NnUint j = 0u; j < nb; j++) {
        xd[j] = CONVERT_F16_TO_F32(x0[j].d);
        if (wt == F_MXFP4) xb[j] = nnQ80BlockSum12_avx2(&x0[j]);
        else if (wt == F_Q40) xb[j] = nnQ80BlockSum8_avx2(&x0[j]);
    }
    for (NnUint u = uStart; u < uEnd; u++) {
        const NnUint e = validSlots[u / nBlocksOut];
        const NnUint blkOut = u % nBlocksOut;
        const NnUint ex = (m1->nActiveExperts == 0u) ? 0u : (NnUint)activeIdx[e];
        const NnUint inZ = (cw1.inputSize.z == 1u) ? 0u : e;
        const NnBlockQ80 *x = (const NnBlockQ80 *)cw1.input[inZ * cw1.inputSize.y];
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
        NnBlockQ80 *outQ = (NnBlockQ80 *)cact.output[e * cact.outputSize.y];
        dsv4SwigluClampQuant32_avx2(gBuf, uBuf, limit, &outQ[blkOut]);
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
    const float *q, const NnFp16 *kvCache, const float *blockKv,
    NnUint startPos, NnUint nHist, NnUint cap, NnUint batchSize,
    NnUint headDim, float kqScale, float sinkVal,
    float *scores, float *out
) {
    const NnUint nTotal = nHist + batchSize;
    float maxScore = sinkVal;
    for (NnUint t = 0u; t < nTotal; t++) {
        const float dot = (t < nHist)
            ? dsv4DotF32F16(q, kvCache + (NnSize)((startPos + t) % cap) * headDim, headDim)
            : dsv4DotF32(q, blockKv + (NnSize)(t - nHist) * headDim, headDim);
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
        if (t < nHist)
            dsv4AxpyF32F16(out, kvCache + (NnSize)((startPos + t) % cap) * headDim, w, headDim);
        else
            dsv4AxpyF32(out, blockKv + (NnSize)(t - nHist) * headDim, w, headDim);
    }
}

static NnSpinBarrier gDsparkTreeCommitBar;

static void dsv4DsparkAttForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4DsparkAttOpConfig *cfg = (const NnDsv4DsparkAttOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    NnFp16 *kvCacheMut = (NnFp16 *)context->buffers[cfg->kvCacheBufferIndex];
    if (gDsv4TreeCommitBranch > 1u) {
        const NnUint capC = cfg->ringCapacity ? cfg->ringCapacity : cfg->windowSize;
        if (threadIndex == 0u) {
            const NnUint dstSlot = gDsv4TreeCommitPos % capC;
            const NnUint srcSlot = (gDsv4TreeCommitPos + gDsv4TreeCommitBranch - 1u) % capC;
            std::memcpy(kvCacheMut + (NnSize)dstSlot * cfg->headDim,
                        kvCacheMut + (NnSize)srcSlot * cfg->headDim,
                        (NnSize)cfg->headDim * sizeof(NnFp16));
        }
        gDsparkTreeCommitBar.wait(nThreads);
    }
    const NnFp16 *kvCache = kvCacheMut;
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

    float scoresStack[512];
    std::vector<float> scoresHeap;
    float *scores = scoresStack;
    if (nHist + batchSize > 512u) { scoresHeap.resize(nHist + batchSize); scores = scoresHeap.data(); }
    for (NnUint idx = start; idx < end; idx++) {
        const NnUint b = idx / cfg->localHeads;
        const NnUint h = idx % cfg->localHeads;
        const NnUint pos = (NnUint)positions[b];
        const float *q = (const float *)context->input[b] + (NnSize)h * headDim;
        float *out = (float *)context->output[b] + (NnSize)h * headDim;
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
    }
}

static void dsv4DsparkAttForward_F32_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4DsparkAttOpConfig *cfg = (const NnDsv4DsparkAttOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    NnFp16 *kvCacheMut = (NnFp16 *)context->buffers[cfg->kvCacheBufferIndex];
    if (gDsv4TreeCommitBranch > 1u) {
        const NnUint capC = cfg->ringCapacity ? cfg->ringCapacity : cfg->windowSize;
        if (threadIndex == 0u) {
            const NnUint dstSlot = gDsv4TreeCommitPos % capC;
            const NnUint srcSlot = (gDsv4TreeCommitPos + gDsv4TreeCommitBranch - 1u) % capC;
            std::memcpy(kvCacheMut + (NnSize)dstSlot * cfg->headDim,
                        kvCacheMut + (NnSize)srcSlot * cfg->headDim,
                        (NnSize)cfg->headDim * sizeof(NnFp16));
        }
        gDsparkTreeCommitBar.wait(nThreads);
    }
    const NnFp16 *kvCache = kvCacheMut;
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


// ============================================================================
// DeepSeek-V4.1 DSA (Compressed KV + Indexer) Ops
// ============================================================================

static inline void dsv4ApplyRope1(float *vec, const float *ropeCache, NnUint pos, NnUint rotaryDim, NnUint rotaryOffset) {
    const float *cs = ropeCache + (NnSize)pos * rotaryDim;
    float *r = vec + rotaryOffset;
    const NnUint half = rotaryDim / 2u;
    for (NnUint i = 0u; i < half; i++) {
        const float x0 = r[2u * i], x1 = r[2u * i + 1u];
        const float c = cs[2u * i], s = cs[2u * i + 1u];
        r[2u * i] = x0 * c - x1 * s;
        r[2u * i + 1u] = x0 * s + x1 * c;
    }
}

static void initDsv4DsaCompressForward(NnCpuOpContext *context) {
    const NnDsv4DsaCompressOpConfig *cfg = (const NnDsv4DsaCompressOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, cfg->headDim);
    ASSERT_EQ(context->outputSize.x, cfg->headDim);
    ASSERT_EQ(context->weightSize.x, cfg->headDim);
    const NnUint ratio = cfg->compressRatio > 0u ? cfg->compressRatio : 1u;
    const NnUint maxSlots = std::max(1u, (cfg->seqLen + ratio - 1u) / ratio);
    dsv4KvRegisterBuffer(DSV4_KV_BUF_LINEAR_F16, context->buffers[cfg->compressKvCacheBufferIndex], maxSlots, cfg->headDim, ratio);
    if (ratio > 1u && cfg->kvStateBufferIndex != ~0u)
        dsv4KvRegisterBuffer(DSV4_KV_BUF_FULL_F32, context->buffers[cfg->kvStateBufferIndex], cfg->stateRingCap, cfg->headDim, 1u);
    if (ratio > 1u && cfg->scoreStateBufferIndex != ~0u)
        dsv4KvRegisterBuffer(DSV4_KV_BUF_FULL_F32, context->buffers[cfg->scoreStateBufferIndex], cfg->stateRingCap, cfg->headDim, 1u);
}

static void dsv4DsaCompressForward_F32_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    (void)nThreads;
    if (threadIndex != 0u) return;
    const NnDsv4DsaCompressOpConfig *cfg = (const NnDsv4DsaCompressOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    const float *wNorm = (const float *)context->weight;
    const float *ropeCache = (const float *)context->buffers[cfg->ropeCacheBufferIndex];
    NnFp16 *compKvCache = (NnFp16 *)context->buffers[cfg->compressKvCacheBufferIndex];
    const float *gateBuf = (cfg->compressRatio > 1u && cfg->gateBufferIndex != ~0u)
        ? (const float *)context->buffers[cfg->gateBufferIndex] : nullptr;
    float *kvState = (cfg->compressRatio > 1u && cfg->kvStateBufferIndex != ~0u)
        ? (float *)context->buffers[cfg->kvStateBufferIndex] : nullptr;
    float *scoreState = (cfg->compressRatio > 1u && cfg->scoreStateBufferIndex != ~0u)
        ? (float *)context->buffers[cfg->scoreStateBufferIndex] : nullptr;

    const NnUint hd = cfg->headDim;
    const NnUint nb = hd / Q80_BLOCK_SIZE;
    const NnUint ratio = cfg->compressRatio;
    const NnUint cap = cfg->stateRingCap ? cfg->stateRingCap : 16u;
    alignas(32) float tmp[512];
    std::vector<float> tmpHeap;
    float *lat = tmp;
    if (hd > 512u) { tmpHeap.resize(hd); lat = tmpHeap.data(); }

    auto applyOne = [&](NnUint pos, const float *kvIn, const float *gateIn, NnBlockQ80 *outQ, bool writeState, std::vector<NnFp16> *saveCompLat) {
        if (ratio == 1u) {
            float sumSq = 0.0f;
            for (NnUint d = 0u; d < hd; d++) sumSq += kvIn[d] * kvIn[d];
            const float invRms = 1.0f / std::sqrt(sumSq / (float)hd + cfg->normEps);
            for (NnUint d = 0u; d < hd; d++) lat[d] = kvIn[d] * invRms * wNorm[d];
            if (outQ != nullptr)
                for (NnUint j = 0u; j < nb; j++) dsv4QuantizeBlock32_avx2(lat + j * 32u, &outQ[j]);
            if (writeState || saveCompLat != nullptr) {
                assert(pos < cfg->seqLen);
                dsv4ApplyRope1(lat, ropeCache, pos, cfg->rotaryDim, cfg->rotaryOffset);
                if (writeState)
                    dsv4StoreF16(compKvCache + (NnSize)pos * hd, lat, hd);
                else {
                    saveCompLat->resize(hd);
                    dsv4StoreF16(saveCompLat->data(), lat, hd);
                }
            }
        } else {
            const NnUint slot = pos % cap;
            if (writeState) {
                std::memcpy(kvState + (NnSize)slot * hd, kvIn, (NnSize)hd * sizeof(float));
                std::memcpy(scoreState + (NnSize)slot * hd, gateIn, (NnSize)hd * sizeof(float));
            }
            if ((pos + 1u) % ratio == 0u) {
                const NnUint groupIdx = pos / ratio;
                const NnUint firstPos = pos + 1u - ratio;
                if (ratio == 2u) {
                    const float *k0 = kvState + (NnSize)(firstPos % cap) * hd;
                    const float *k1 = writeState ? (kvState + (NnSize)slot * hd) : kvIn;
                    const float *s0 = scoreState + (NnSize)(firstPos % cap) * hd;
                    const float *s1 = writeState ? (scoreState + (NnSize)slot * hd) : gateIn;
                    float sumSq = 0.0f;
                    for (NnUint d = 0u; d < hd; d++) {
                        const float m = (s0[d] > s1[d]) ? s0[d] : s1[d];
                        const float e0 = std::exp(s0[d] - m);
                        const float e1 = std::exp(s1[d] - m);
                        const float inv = 1.0f / (e0 + e1);
                        const float v = (e0 * k0[d] + e1 * k1[d]) * inv;
                        lat[d] = v;
                        sumSq += v * v;
                    }
                    const float invRms = 1.0f / std::sqrt(sumSq / (float)hd + cfg->normEps);
                    for (NnUint d = 0u; d < hd; d++) lat[d] = lat[d] * invRms * wNorm[d];
                } else {
                    float sumSq = 0.0f;
                    for (NnUint d = 0u; d < hd; d++) {
                        float m = -1e30f;
                        for (NnUint r = 0u; r < ratio; r++) {
                            const float sv = (!writeState && r + 1u == ratio) ? gateIn[d] : scoreState[(NnSize)((firstPos + r) % cap) * hd + d];
                            if (sv > m) m = sv;
                        }
                        float den = 0.0f, acc = 0.0f;
                        for (NnUint r = 0u; r < ratio; r++) {
                            const float sv = (!writeState && r + 1u == ratio) ? gateIn[d] : scoreState[(NnSize)((firstPos + r) % cap) * hd + d];
                            const float kv = (!writeState && r + 1u == ratio) ? kvIn[d] : kvState[(NnSize)((firstPos + r) % cap) * hd + d];
                            const float w = std::exp(sv - m);
                            den += w;
                            acc += w * kv;
                        }
                        const float v = acc / den;
                        lat[d] = v;
                        sumSq += v * v;
                    }
                    const float invRms = 1.0f / std::sqrt(sumSq / (float)hd + cfg->normEps);
                    for (NnUint d = 0u; d < hd; d++) lat[d] = lat[d] * invRms * wNorm[d];
                }
                if (outQ != nullptr)
                    for (NnUint j = 0u; j < nb; j++) dsv4QuantizeBlock32_avx2(lat + j * 32u, &outQ[j]);
                if (writeState || saveCompLat != nullptr) {
                    const NnUint ropePos = groupIdx * ratio;
                    assert(ropePos < cfg->seqLen);
                    dsv4ApplyRope1(lat, ropeCache, ropePos, cfg->rotaryDim, cfg->rotaryOffset);
                    if (writeState)
                        dsv4StoreF16(compKvCache + (NnSize)groupIdx * hd, lat, hd);
                    else {
                        saveCompLat->resize(hd);
                        dsv4StoreF16(saveCompLat->data(), lat, hd);
                    }
                }
            } else if (outQ != nullptr) {
                std::memset(outQ, 0, (NnSize)nb * sizeof(NnBlockQ80));
            }
        }
    };

    // Commit winning branch from previous tree forward before processing new batch!
    if (gDsv4TreeCommitBranch > 0u) {
        auto it = gTreeDsaCompSave.find(compKvCache);
        if (it != gTreeDsaCompSave.end() && it->second.pos == gDsv4TreeCommitPos && gDsv4TreeCommitBranch <= it->second.nBranches) {
            const NnUint bi = gDsv4TreeCommitBranch - 1u;
            applyOne(gDsv4TreeCommitPos, it->second.kv[bi].data(),
                (ratio > 1u) ? it->second.gate[bi].data() : nullptr, nullptr, true, nullptr);
            it->second.pos = UINT_MAX;
        }
    }

    const bool isTree = (batchSize >= 3u && positions[1] == positions[2]);
    for (NnUint b = 0u; b < batchSize; b++) {
        const NnUint pos = (NnUint)positions[b];
        const float *kvIn = (const float *)context->input[b];
        const float *gateIn = (ratio > 1u) ? (gateBuf + (NnSize)b * hd) : nullptr;
        NnBlockQ80 *outQ = (NnBlockQ80 *)context->output[b];
        if (isTree && b >= 1u) {
            Dsv4TreeDsaCompSave &sv = gTreeDsaCompSave[compKvCache];
            if (b == 1u) {
                sv.pos = pos;
                sv.nBranches = 0u;
                sv.compGroupIdx = ((pos + 1u) % ratio == 0u) ? (pos / ratio) : UINT_MAX;
            }
            std::vector<NnFp16> *latDst = nullptr;
            if (b <= 3u) {
                sv.nBranches = b;
                sv.kv[b - 1u].assign(kvIn, kvIn + hd);
                if (ratio > 1u) sv.gate[b - 1u].assign(gateIn, gateIn + hd);
                if (sv.compGroupIdx != UINT_MAX) latDst = &sv.compLat[b - 1u];
            }
            applyOne(pos, kvIn, gateIn, outQ, false, latDst);
        } else {
            applyOne(pos, kvIn, gateIn, outQ, true, nullptr);
        }
    }
}

static inline void dsv4QuantizeRowQ80(const float *x, NnBlockQ80 *dst, NnUint n) {
    const NnUint nBlk = n / Q80_BLOCK_SIZE;
#if defined(__AVX2__) && defined(__F16C__)
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (NnUint b = 0u; b < nBlk; b++) {
        const float *xb = x + (NnSize)b * Q80_BLOCK_SIZE;
        const __m256 v0 = _mm256_loadu_ps(xb + 0);
        const __m256 v1 = _mm256_loadu_ps(xb + 8);
        const __m256 v2 = _mm256_loadu_ps(xb + 16);
        const __m256 v3 = _mm256_loadu_ps(xb + 24);
        const __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, absMask), _mm256_and_ps(v1, absMask));
        const __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, absMask), _mm256_and_ps(v3, absMask));
        const __m256 maxAbs = _mm256_max_ps(m01, m23);
        __m128 m128 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(1, 1, 1, 1)));
        const float amax = _mm_cvtss_f32(m128);
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        dst[b].d = CONVERT_F32_TO_F16(d);
        const __m256 idVec = _mm256_set1_ps(id);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i p01 = _mm256_packs_epi32(i0, i1);
        const __m256i p23 = _mm256_packs_epi32(i2, i3);
        _mm256_storeu_si256((__m256i *)dst[b].qs, _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm));
    }
#else
    for (NnUint b = 0u; b < nBlk; b++) {
        const float *xb = x + (NnSize)b * Q80_BLOCK_SIZE;
        float amax = 0.0f;
        for (NnUint k = 0u; k < Q80_BLOCK_SIZE; k++) {
            float av = xb[k] < 0.0f ? -xb[k] : xb[k];
            if (av > amax) amax = av;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        dst[b].d = CONVERT_F32_TO_F16(d);
        for (NnUint k = 0u; k < Q80_BLOCK_SIZE; k++) {
            int q = (int)std::round(xb[k] * id);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            dst[b].qs[k] = (int8_t)q;
        }
    }
#endif
}

static void initDsv4DsaIndexKWriteForward(NnCpuOpContext *context) {
    const NnDsv4DsaIndexKWriteOpConfig *cfg = (const NnDsv4DsaIndexKWriteOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, cfg->indexHeadDim);
    ASSERT_EQ(context->weightSize.x, cfg->indexHeadDim);
    const NnUint ratio = cfg->compressRatio > 0u ? cfg->compressRatio : 1u;
    const NnUint maxSlots = std::max(1u, (cfg->seqLen + ratio - 1u) / ratio);
    const bool isQ80 = (context->bufferConfigs[cfg->indexKCacheBufferIndex].size.floatType == F_Q80);
    dsv4KvRegisterBuffer(isQ80 ? DSV4_KV_BUF_LINEAR_Q80 : DSV4_KV_BUF_LINEAR_F16,
        context->buffers[cfg->indexKCacheBufferIndex], maxSlots, cfg->indexHeadDim, ratio);
}

struct Dsv4TreeDsaIdxSave {
    NnUint pos;
    NnUint nBranches;
    NnUint idxGroupIdx;
    bool isQ80;
    std::vector<NnFp16> idxK[3];
    std::vector<NnBlockQ80> idxKQ80[3];
    Dsv4TreeDsaIdxSave() : pos(UINT_MAX), nBranches(0u), idxGroupIdx(UINT_MAX), isQ80(false) {}
};
static std::unordered_map<const void *, Dsv4TreeDsaIdxSave> gTreeDsaIdxSave;

static void dsv4DsaIndexKWriteForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    (void)nThreads;
    if (threadIndex != 0u) return;
    const NnDsv4DsaIndexKWriteOpConfig *cfg = (const NnDsv4DsaIndexKWriteOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    const float *wNorm = (const float *)context->weight;
    const float *ropeCache = (const float *)context->buffers[cfg->ropeCacheBufferIndex];
    void *idxKCacheRaw = context->buffers[cfg->indexKCacheBufferIndex];
    const bool isQ80 = (context->bufferConfigs[cfg->indexKCacheBufferIndex].size.floatType == F_Q80);
    const NnUint d = cfg->indexHeadDim;
    const NnUint nBlk = d / Q80_BLOCK_SIZE;
    const NnUint ratio = cfg->compressRatio;

    float tmpStack[256];
    std::vector<float> tmpHeap;
    float *tmp = tmpStack;
    if (d > 256u) { tmpHeap.resize(d); tmp = tmpHeap.data(); }

    auto computeFloat = [&](NnUint pos, const float *in) {
        const NnUint groupIdx = pos / ratio;
        const NnUint ropePos = groupIdx * ratio;
        float sumSq = 0.0f;
        for (NnUint i = 0u; i < d; i++) sumSq += in[i] * in[i];
        const float invRms = 1.0f / std::sqrt(sumSq / (float)d + cfg->normEps);
        for (NnUint i = 0u; i < d; i++) tmp[i] = in[i] * invRms * wNorm[i];
        assert(ropePos < cfg->seqLen);
        dsv4ApplyRope1(tmp, ropeCache, ropePos, cfg->rotaryDim, cfg->rotaryOffset);
    };

    if (gDsv4TreeCommitBranch > 0u) {
        auto it = gTreeDsaIdxSave.find(idxKCacheRaw);
        if (it != gTreeDsaIdxSave.end() && it->second.pos == gDsv4TreeCommitPos && gDsv4TreeCommitBranch <= it->second.nBranches) {
            if (it->second.idxGroupIdx != UINT_MAX) {
                const NnUint bi = gDsv4TreeCommitBranch - 1u;
                if (isQ80) {
                    NnBlockQ80 *dst = (NnBlockQ80 *)idxKCacheRaw + (NnSize)it->second.idxGroupIdx * nBlk;
                    std::memcpy(dst, it->second.idxKQ80[bi].data(), (NnSize)nBlk * sizeof(NnBlockQ80));
                } else {
                    NnFp16 *dst = (NnFp16 *)idxKCacheRaw + (NnSize)it->second.idxGroupIdx * d;
                    std::memcpy(dst, it->second.idxK[bi].data(), (NnSize)d * sizeof(NnFp16));
                }
            }
            it->second.pos = UINT_MAX;
        }
    }

    const bool isTree = (batchSize >= 3u && positions[1] == positions[2]);
    for (NnUint b = 0u; b < batchSize; b++) {
        const NnUint pos = (NnUint)positions[b];
        const float *in = (const float *)context->input[b];
        if (isTree && b >= 1u) {
            Dsv4TreeDsaIdxSave &sv = gTreeDsaIdxSave[idxKCacheRaw];
            if (b == 1u) {
                sv.pos = pos;
                sv.nBranches = 0u;
                sv.isQ80 = isQ80;
                sv.idxGroupIdx = ((pos + 1u) % ratio == 0u) ? (pos / ratio) : UINT_MAX;
            }
            if (b <= 3u) {
                sv.nBranches = b;
                if (sv.idxGroupIdx != UINT_MAX) {
                    computeFloat(pos, in);
                    if (isQ80) {
                        sv.idxKQ80[b - 1u].resize(nBlk);
                        dsv4QuantizeRowQ80(tmp, sv.idxKQ80[b - 1u].data(), d);
                    } else {
                        sv.idxK[b - 1u].resize(d);
                        dsv4StoreF16(sv.idxK[b - 1u].data(), tmp, d);
                    }
                }
            }
        } else if ((pos + 1u) % ratio == 0u) {
            const NnUint groupIdx = pos / ratio;
            computeFloat(pos, in);
            if (isQ80) {
                NnBlockQ80 *dst = (NnBlockQ80 *)idxKCacheRaw + (NnSize)groupIdx * nBlk;
                dsv4QuantizeRowQ80(tmp, dst, d);
            } else {
                NnFp16 *dst = (NnFp16 *)idxKCacheRaw + (NnSize)groupIdx * d;
                dsv4StoreF16(dst, tmp, d);
            }
        }
    }
}

static void initDsv4DsaIndexForward(NnCpuOpContext *context) {
    const NnDsv4DsaIndexOpConfig *cfg = (const NnDsv4DsaIndexOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, cfg->indexNHeads * cfg->indexHeadDim);
    ASSERT_EQ(context->outputSize.x, cfg->topK);
}

static NnSpinBarrier gDsaIdxBar;
static std::vector<float> gDsaScores;
static std::vector<NnBlockQ80> gDsaQ80;
static std::vector<float> gDsaQ80Scales;

// HKV-style decode working-set cache per DSA indexer op (active when gDsv4DsaRefreshInterval > 1)
struct Dsv4DsaRefreshEntry {
    NnUint lastPos0;
    NnUint cachedCl;
    NnUint stepsSinceFull;
    std::vector<int32_t> topk;
    std::vector<uint8_t> candMask;
    Dsv4DsaRefreshEntry() : lastPos0(UINT_MAX), cachedCl(0u), stepsSinceFull(0u) {}
};
static std::unordered_map<const void *, Dsv4DsaRefreshEntry> gDsaRefreshMap;
static std::atomic<bool> gDsaRefreshHitFlag{false};

static void dsv4ResetDsaRefreshCache() {
    gDsaRefreshMap.clear();
}

static void dsv4DsaIndexForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDsv4DsaIndexOpConfig *cfg = (const NnDsv4DsaIndexOpConfig *)context->opConfig;
    const float *positions = (const float *)context->pipes[cfg->positionPipeIndex];
    const float *idxWeightsAll = (const float *)context->buffers[cfg->weightsBufferIndex];
    const void *idxKCacheRaw = context->buffers[cfg->indexKCacheBufferIndex];
    const bool isQ80 = (context->bufferConfigs[cfg->indexKCacheBufferIndex].size.floatType == F_Q80);
    const float *ropeCache = (const float *)context->buffers[cfg->ropeCacheBufferIndex];
    uint8_t *candMaskAll = (cfg->candMaskBufferIndex != ~0u) ? (uint8_t *)context->buffers[cfg->candMaskBufferIndex] : nullptr;

    const NnUint ratio = cfg->compressRatio;
    const NnUint nH = cfg->indexNHeads;
    const NnUint hd = cfg->indexHeadDim;
    const NnUint nBlk = hd / Q80_BLOCK_SIZE;
    const NnUint topK = cfg->topK;
    const NnUint maxCompPos = cfg->seqLen / ratio;
    const NnUint candCap = cfg->candTopKBlocks * cfg->candBlockSize;
    const float wScale = 1.0f / std::sqrt((float)hd * (float)nH);

    // Check max compressLen across the batch
    NnUint maxLen = 0u;
    for (NnUint b = 0u; b < batchSize; b++) {
        const NnUint cl = ((NnUint)positions[b] + 1u) / ratio;
        if (cl > maxLen) maxLen = cl;
    }

    // Exact fast path: when every query in the batch has compressLen <= topK
    if (maxLen <= topK && (!cfg->isCandidateSource || maxLen <= candCap)) {
        if (threadIndex == 0u) {
            for (NnUint b = 0u; b < batchSize; b++) {
                const NnUint cl = ((NnUint)positions[b] + 1u) / ratio;
                int32_t *out = (int32_t *)context->output[b];
                for (NnUint t = 0u; t < cl; t++) out[t] = (int32_t)t;
                if (cl < topK) out[cl] = -1;
                if (cfg->isCandidateSource && candMaskAll != nullptr)
                    std::memset(candMaskAll + (NnSize)b * maxCompPos, 1, cl);
            }
        }
        return;
    }

    const bool isTree = (batchSize >= 3u && positions[1] == positions[2]);
    const NnUint refInt = gDsv4DsaRefreshInterval;
    if (refInt > 1u && batchSize <= 8u && !isTree) {
        if (threadIndex == 0u) {
            bool hit = false;
            Dsv4DsaRefreshEntry &ce = gDsaRefreshMap[cfg];
            const NnUint pos0 = (NnUint)positions[0];
            if (ce.lastPos0 != UINT_MAX && pos0 > ce.lastPos0 && (pos0 - ce.lastPos0) <= 16u &&
                ce.stepsSinceFull + 1u < refInt && ce.topk.size() == topK && ce.cachedCl <= maxLen) {
                ce.stepsSinceFull++;
                ce.lastPos0 = pos0;
                for (NnUint b = 0u; b < batchSize; b++) {
                    const NnUint cl = ((NnUint)positions[b] + 1u) / ratio;
                    int32_t *out = (int32_t *)context->output[b];
                    const NnUint nNew = (cl > ce.cachedCl) ? std::min<NnUint>(cl - ce.cachedCl, topK) : 0u;
                    const NnUint keepOld = topK - nNew;
                    for (NnUint k = 0u; k < keepOld; k++) out[k] = ce.topk[k];
                    for (NnUint k = 0u; k < nNew; k++) out[keepOld + k] = (int32_t)(ce.cachedCl + k);
                    std::sort(out, out + topK);
                    if (cfg->isCandidateSource && candMaskAll != nullptr) {
                        uint8_t *mask = candMaskAll + (NnSize)b * maxCompPos;
                        if (ce.candMask.size() >= ce.cachedCl)
                            std::memcpy(mask, ce.candMask.data(), ce.cachedCl);
                        if (cl > ce.cachedCl)
                            std::memset(mask + ce.cachedCl, 1, cl - ce.cachedCl);
                    }
                }
                hit = true;
            }
            gDsaRefreshHitFlag.store(hit, std::memory_order_release);
        }
        if (nThreads > 1u) gDsaIdxBar.wait(nThreads);
        if (gDsaRefreshHitFlag.load(std::memory_order_acquire)) return;
    }

    if (threadIndex == 0u) {
        if (gDsaScores.size() < (NnSize)batchSize * maxLen)
            gDsaScores.resize((NnSize)batchSize * maxLen);
        if (isQ80) {
            const NnSize needBlk = (NnSize)batchSize * nH * nBlk;
            if (gDsaQ80.size() < needBlk) {
                gDsaQ80.resize(needBlk);
                gDsaQ80Scales.resize(needBlk);
            }
        }
    }
    if (nThreads > 1u) gDsaIdxBar.wait(nThreads);

    // Apply forward RoPE to Q heads (+ quantize Q heads to Q80 if isQ80) in parallel across (b * nH)
    {
        const NnUint totalQHeads = batchSize * nH;
        SPLIT_THREADS(qhStart, qhEnd, totalQHeads, nThreads, threadIndex);
        for (NnUint qh = qhStart; qh < qhEnd; qh++) {
            const NnUint b = qh / nH;
            const NnUint h = qh % nH;
            const NnUint pos = (NnUint)positions[b];
            float *qVec = (float *)context->input[b] + (NnSize)h * hd;
            dsv4ApplyRope1(qVec, ropeCache, pos, cfg->rotaryDim, cfg->rotaryOffset);
            if (isQ80) {
                NnBlockQ80 *dstQ = gDsaQ80.data() + (NnSize)qh * nBlk;
                dsv4QuantizeRowQ80(qVec, dstQ, hd);
                float *dstS = gDsaQ80Scales.data() + (NnSize)qh * nBlk;
                for (NnUint k = 0u; k < nBlk; k++) dstS[k] = CONVERT_F16_TO_F32(dstQ[k].d);
            }
        }
    }
    if (nThreads > 1u) gDsaIdxBar.wait(nThreads);

    // Score compressed positions t in parallel (split by t so each idxKCache[t] is loaded ONCE for ALL batchSize rows!)
    {
        NnUint treeIdxGroup = UINT_MAX;
        const NnFp16 *treeIdxVec[3] = { nullptr, nullptr, nullptr };
        const NnBlockQ80 *treeIdxVecQ80[3] = { nullptr, nullptr, nullptr };
        if (isTree) {
            auto it = gTreeDsaIdxSave.find(idxKCacheRaw);
            if (it != gTreeDsaIdxSave.end() && it->second.pos == (NnUint)positions[1] && it->second.idxGroupIdx != UINT_MAX) {
                treeIdxGroup = it->second.idxGroupIdx;
                for (NnUint k = 0u; k < 3u && k < it->second.nBranches; k++) {
                    if (isQ80) treeIdxVecQ80[k] = it->second.idxKQ80[k].data();
                    else treeIdxVec[k] = it->second.idxK[k].data();
                }
            }
        }
        NnUint bLens[64];
        for (NnUint b = 0u; b < batchSize && b < 64u; b++)
            bLens[b] = ((NnUint)positions[b] + 1u) / ratio;

        SPLIT_THREADS(tStart, tEnd, maxLen, nThreads, threadIndex);
        if (isQ80) {
            const NnBlockQ80 *idxKQ80 = (const NnBlockQ80 *)idxKCacheRaw;
#if defined(__AVX2__) && defined(__F16C__)
            const __m256i ones16 = _mm256_set1_epi16(1);
#endif
            for (NnUint t = tStart; t < tEnd; t++) {
                const NnBlockQ80 *kBase = idxKQ80 + (NnSize)t * nBlk;
#if defined(__AVX2__) && defined(__F16C__)
                __m256i kqBase[8], kabsBase[8];
                float kdBase[8];
                const bool fastUnroll = (nBlk <= 8u);
                if (fastUnroll) {
                    for (NnUint blk = 0u; blk < nBlk; blk++) {
                        kqBase[blk] = _mm256_loadu_si256((const __m256i *)kBase[blk].qs);
                        kabsBase[blk] = _mm256_abs_epi8(kqBase[blk]);
                        kdBase[blk] = CONVERT_F16_TO_F32(kBase[blk].d);
                    }
                }
#endif
                for (NnUint b = 0u; b < batchSize; b++) {
                    const NnUint cl = (b < 64u) ? bLens[b] : (((NnUint)positions[b] + 1u) / ratio);
                    if (t >= cl || (cfg->usesCandidates && candMaskAll != nullptr && candMaskAll[(NnSize)b * maxCompPos + t] == 0u)) {
                        gDsaScores[(NnSize)b * maxLen + t] = -1e30f;
                        continue;
                    }
                    const float *wRow = idxWeightsAll + (NnSize)b * nH;
                    const bool useTreeK = (isTree && b >= 1u && b <= 3u && t == treeIdxGroup && treeIdxVecQ80[b - 1u] != nullptr);
                    const NnBlockQ80 *kVec = useTreeK ? treeIdxVecQ80[b - 1u] : kBase;
                    const NnBlockQ80 *qRowBlk = gDsaQ80.data() + (NnSize)b * nH * nBlk;
                    const float *qRowSc = gDsaQ80Scales.data() + (NnSize)b * nH * nBlk;
                    float acc = 0.0f;
#if defined(__AVX2__) && defined(__F16C__)
                    if (fastUnroll && !useTreeK) {
                        for (NnUint h = 0u; h < nH; h++) {
                            const NnBlockQ80 *qH = qRowBlk + (NnSize)h * nBlk;
                            const float *qS = qRowSc + (NnSize)h * nBlk;
                            __m256 accV = _mm256_setzero_ps();
                            for (NnUint blk = 0u; blk < nBlk; blk++) {
                                const __m256i qv = _mm256_loadu_si256((const __m256i *)qH[blk].qs);
                                const __m256i p16 = _mm256_maddubs_epi16(kabsBase[blk], _mm256_sign_epi8(qv, kqBase[blk]));
                                const __m256i p32 = _mm256_madd_epi16(p16, ones16);
                                accV = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(kdBase[blk] * qS[blk]), accV);
                            }
                            const float dot = horizontalSum_avx2(accV);
                            if (dot > 0.0f) acc += dot * wRow[h];
                        }
                    } else
#endif
                    {
                        for (NnUint h = 0u; h < nH; h++) {
                            const NnBlockQ80 *qH = qRowBlk + (NnSize)h * nBlk;
                            const float *qS = qRowSc + (NnSize)h * nBlk;
                            float dot = 0.0f;
                            for (NnUint blk = 0u; blk < nBlk; blk++) {
                                int sumI = 0;
                                for (NnUint j = 0u; j < Q80_BLOCK_SIZE; j++)
                                    sumI += (int)qH[blk].qs[j] * (int)kVec[blk].qs[j];
                                dot += (float)sumI * (CONVERT_F16_TO_F32(kVec[blk].d) * qS[blk]);
                            }
                            if (dot > 0.0f) acc += dot * wRow[h];
                        }
                    }
                    gDsaScores[(NnSize)b * maxLen + t] = acc * wScale;
                }
            }
        } else {
            const NnFp16 *idxKCache = (const NnFp16 *)idxKCacheRaw;
            for (NnUint t = tStart; t < tEnd; t++) {
                const NnFp16 *kBase = idxKCache + (NnSize)t * hd;
                for (NnUint b = 0u; b < batchSize; b++) {
                    const NnUint cl = (b < 64u) ? bLens[b] : (((NnUint)positions[b] + 1u) / ratio);
                    if (t >= cl || (cfg->usesCandidates && candMaskAll != nullptr && candMaskAll[(NnSize)b * maxCompPos + t] == 0u)) {
                        gDsaScores[(NnSize)b * maxLen + t] = -1e30f;
                        continue;
                    }
                    const float *qBase = (const float *)context->input[b];
                    const float *wRow = idxWeightsAll + (NnSize)b * nH;
                    const NnFp16 *kVec = (isTree && b >= 1u && b <= 3u && t == treeIdxGroup && treeIdxVec[b - 1u] != nullptr)
                        ? treeIdxVec[b - 1u]
                        : kBase;
                    float acc = 0.0f;
                    NnUint h = 0u;
#if defined(__AVX2__) && defined(__F16C__)
                    if (hd % 8u == 0u) {
                        for (; h + 7u < nH; h += 8u) {
                            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                            __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                            const float *q0 = qBase + (NnSize)(h + 0u) * hd;
                            const float *q1 = qBase + (NnSize)(h + 1u) * hd;
                            const float *q2 = qBase + (NnSize)(h + 2u) * hd;
                            const float *q3 = qBase + (NnSize)(h + 3u) * hd;
                            const float *q4 = qBase + (NnSize)(h + 4u) * hd;
                            const float *q5 = qBase + (NnSize)(h + 5u) * hd;
                            const float *q6 = qBase + (NnSize)(h + 6u) * hd;
                            const float *q7 = qBase + (NnSize)(h + 7u) * hd;
                            for (NnUint d = 0u; d < hd; d += 8u) {
                                const __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kVec + d)));
                                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, a0);
                                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, a1);
                                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), kv, a2);
                                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), kv, a3);
                                a4 = _mm256_fmadd_ps(_mm256_loadu_ps(q4 + d), kv, a4);
                                a5 = _mm256_fmadd_ps(_mm256_loadu_ps(q5 + d), kv, a5);
                                a6 = _mm256_fmadd_ps(_mm256_loadu_ps(q6 + d), kv, a6);
                                a7 = _mm256_fmadd_ps(_mm256_loadu_ps(q7 + d), kv, a7);
                            }
                            const float d0 = horizontalSum_avx2(a0); if (d0 > 0.0f) acc += d0 * wRow[h + 0u];
                            const float d1 = horizontalSum_avx2(a1); if (d1 > 0.0f) acc += d1 * wRow[h + 1u];
                            const float d2 = horizontalSum_avx2(a2); if (d2 > 0.0f) acc += d2 * wRow[h + 2u];
                            const float d3 = horizontalSum_avx2(a3); if (d3 > 0.0f) acc += d3 * wRow[h + 3u];
                            const float d4 = horizontalSum_avx2(a4); if (d4 > 0.0f) acc += d4 * wRow[h + 4u];
                            const float d5 = horizontalSum_avx2(a5); if (d5 > 0.0f) acc += d5 * wRow[h + 5u];
                            const float d6 = horizontalSum_avx2(a6); if (d6 > 0.0f) acc += d6 * wRow[h + 6u];
                            const float d7 = horizontalSum_avx2(a7); if (d7 > 0.0f) acc += d7 * wRow[h + 7u];
                        }
                    }
#endif
                    for (; h < nH; h++) {
                        const float dot = dsv4DotF32F16(qBase + (NnSize)h * hd, kVec, hd);
                        if (dot > 0.0f) acc += dot * wRow[h];
                    }
                    gDsaScores[(NnSize)b * maxLen + t] = acc * wScale;
                }
            }
        }
    }
    if (nThreads > 1u) gDsaIdxBar.wait(nThreads);

    // Select top-K per batch row (split across batchSize, zero heap allocs via thread_local)
    SPLIT_THREADS(bStart, bEnd, batchSize, nThreads, threadIndex);
    static thread_local std::vector<std::pair<float, int32_t>> cand;
    static thread_local std::vector<std::pair<float, NnUint>> bScores;
    for (NnUint b = bStart; b < bEnd; b++) {
        const NnUint cl = ((NnUint)positions[b] + 1u) / ratio;
        int32_t *out = (int32_t *)context->output[b];
        const float *sc = gDsaScores.data() + (NnSize)b * maxLen;
        if (cfg->isCandidateSource && candMaskAll != nullptr) {
            uint8_t *mask = candMaskAll + (NnSize)b * maxCompPos;
            if (cl <= candCap) {
                std::memset(mask, 1, cl);
            } else {
                const NnUint bsz = cfg->candBlockSize;
                const NnUint nBlocks = (cl + bsz - 1u) / bsz;
                bScores.resize(nBlocks);
                const NnUint lastBlk = (cl - 1u) / bsz;
                for (NnUint bi = 0u; bi < nBlocks; bi++) {
                    if (bi == lastBlk) { bScores[bi] = { 1e30f, bi }; continue; }
                    float mx = -1e30f;
                    const NnUint tEnd = std::min(cl, (bi + 1u) * bsz);
                    for (NnUint t = bi * bsz; t < tEnd; t++) if (sc[t] > mx) mx = sc[t];
                    bScores[bi] = { mx, bi };
                }
                const NnUint keepB = std::min(cfg->candTopKBlocks, nBlocks);
                std::nth_element(bScores.begin(), bScores.begin() + keepB, bScores.end(),
                    [](const std::pair<float, NnUint> &a, const std::pair<float, NnUint> &b2) { return a.first > b2.first; });
                std::memset(mask, 0, cl);
                for (NnUint i = 0u; i < keepB; i++) {
                    const NnUint bi = bScores[i].second;
                    const NnUint tEnd = std::min(cl, (bi + 1u) * bsz);
                    for (NnUint t = bi * bsz; t < tEnd; t++) mask[t] = 1u;
                }
            }
        }
        if (cl <= topK) {
            for (NnUint t = 0u; t < cl; t++) out[t] = (int32_t)t;
            if (cl < topK) out[cl] = -1;
            continue;
        }
        cand.resize(cl);
        for (NnUint t = 0u; t < cl; t++) cand[t] = { sc[t], (int32_t)t };
        std::nth_element(cand.begin(), cand.begin() + topK, cand.end(),
            [](const std::pair<float, int32_t> &a, const std::pair<float, int32_t> &b2) {
                return (a.first != b2.first) ? (a.first > b2.first) : (a.second < b2.second);
            });
        for (NnUint k = 0u; k < topK; k++) out[k] = cand[k].second;
        std::sort(out, out + topK);
    }

    // Update HKV refresh cache on full scan during decode
    if (refInt > 1u && batchSize <= 8u && !isTree) {
        if (nThreads > 1u) gDsaIdxBar.wait(nThreads);
        if (threadIndex == 0u) {
            const NnUint cl0 = ((NnUint)positions[0] + 1u) / ratio;
            if (cl0 > topK) {
                Dsv4DsaRefreshEntry &ce = gDsaRefreshMap[cfg];
                ce.lastPos0 = (NnUint)positions[0];
                ce.cachedCl = cl0;
                ce.stepsSinceFull = 0u;
                ce.topk.assign((const int32_t *)context->output[0], (const int32_t *)context->output[0] + topK);
                if (cfg->isCandidateSource && candMaskAll != nullptr) {
                    ce.candMask.assign(candMaskAll, candMaskAll + cl0);
                }
            }
        }
    }
}

namespace {

#if defined(__AVX2__) && defined(__F16C__)
static inline void quantizeBlockQ80_avx2(const float *x, NnBlockQ80 *dst) {
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256 v0 = _mm256_loadu_ps(x + 0);
    const __m256 v1 = _mm256_loadu_ps(x + 8);
    const __m256 v2 = _mm256_loadu_ps(x + 16);
    const __m256 v3 = _mm256_loadu_ps(x + 24);
    const __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, absMask), _mm256_and_ps(v1, absMask));
    const __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, absMask), _mm256_and_ps(v3, absMask));
    const __m256 maxAbs = _mm256_max_ps(m01, m23);
    __m128 m128 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(1, 1, 1, 1)));
    const float amax = _mm_cvtss_f32(m128);
    const float d = amax / 127.0f;
    const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
    dst->d = CONVERT_F32_TO_F16(d);
    const __m256 idVec = _mm256_set1_ps(id);
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i p01 = _mm256_packs_epi32(i0, i1);
    const __m256i p23 = _mm256_packs_epi32(i2, i3);
    _mm256_storeu_si256((__m256i *)dst->qs, _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm));
}
#endif

static bool dsv4CanFuseWoBCast(const NnCpuOpContext *contexts) {
#if defined(__AVX2__) && defined(__F16C__)
    const NnCpuOpContext &cw = contexts[0];
    const NnCpuOpContext &cc = contexts[1];
    if (!cw.isMatmul || !cw.weightRepacked || cw.opConfig == nullptr) return false;
    const NnMatmulOpConfig *mc = (const NnMatmulOpConfig *)cw.opConfig;
    if (mc->nActiveExperts != 0u || mc->batchMode != BATCH_MODE_ALL) return false;
    if (cw.inputSize.floatType != F_Q80 || cw.outputSize.floatType != F_32) return false;
    if (cw.weightSize.floatType != F_Q40 && cw.weightSize.floatType != F_Q80) return false;
    if (cc.inputSize.floatType != F_32 || cc.outputSize.floatType != F_Q80) return false;
    if (cw.weightSize.x != cc.outputSize.x || cw.weightSize.x % Q80_BLOCK_SIZE != 0u) return false;
    return true;
#else
    (void)contexts;
    return false;
#endif
}

static bool dsv4FusedWoBCastRange(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex,
    NnUint batchSize, NnUint blockStart, NnUint blockCount) {
#if defined(__AVX2__) && defined(__F16C__)
    if (batchSize == 0u || !dsv4CanFuseWoBCast(contexts)) return false;
    const NnCpuOpContext &cw = contexts[0];
    const NnCpuOpContext &cc = contexts[1];
    const NnFloatType wt = cw.weightSize.floatType;
    const NnUint totalBlocks = cw.weightSize.x / Q80_BLOCK_SIZE;
    const NnUint count = (blockCount == 0u) ? (totalBlocks - blockStart) : blockCount;
    const NnUint nbIn = cw.weightSize.y / Q80_BLOCK_SIZE;
    SPLIT_THREADS(relStart, relEnd, count, nThreads, threadIndex);
    if (relStart >= relEnd) return true;

    static thread_local std::vector<float> rowXd;
    static thread_local std::vector<int32_t> rowXb;
    if (rowXd.size() < (NnSize)batchSize * nbIn) rowXd.resize((NnSize)batchSize * nbIn);
    if (wt == F_Q40 && rowXb.size() < (NnSize)batchSize * nbIn) rowXb.resize((NnSize)batchSize * nbIn);
    for (NnUint y = 0u; y < batchSize; y++) {
        const NnBlockQ80 *x0 = (const NnBlockQ80 *)cw.input[y];
        float *xd = rowXd.data() + (NnSize)y * nbIn;
        int32_t *xb = (wt == F_Q40) ? (rowXb.data() + (NnSize)y * nbIn) : nullptr;
        for (NnUint j = 0u; j < nbIn; j++) {
            xd[j] = CONVERT_F16_TO_F32(x0[j].d);
            if (wt == F_Q40) xb[j] = nnQ80BlockSum8_avx2(&x0[j]);
        }
    }

    if (batchSize == 1u) {
        const NnBlockQ80 *x = (const NnBlockQ80 *)cw.input[0];
        const float *xd = rowXd.data();
        const int32_t *xb = (wt == F_Q40) ? rowXb.data() : nullptr;
        NnBlockQ80 *dst = (NnBlockQ80 *)cc.output[0];
        float out32[32];
        for (NnUint r = relStart; r < relEnd; r++) {
            const NnUint bo = blockStart + r;
            const NnUint g0 = bo * 4u;
            if (wt == F_Q40)
                nnMatmulRepackedCore_Q80_Q40x8_F32(out32 - (NnSize)g0 * 8u, x, xd, xb, (const NnBlockQ40x8 *)cw.weight, nbIn, g0, g0 + 4u);
            else
                nnMatmulRepackedCore_Q80_Q80x8_F32(out32 - (NnSize)g0 * 8u, x, xd, (const NnBlockQ80x8 *)cw.weight, nbIn, g0, g0 + 4u);
            quantizeBlockQ80_avx2(out32, &dst[bo]);
        }
        return true;
    }

    float out32[16][32];
    const NnBlockQ80 *xs[16];
    const float *xds[16];
    const int32_t *xbs[16];
    float *outs[16];

    for (NnUint b0 = 0u; b0 < batchSize; b0 += 16u) {
        const NnUint M = std::min(16u, batchSize - b0);
        for (NnUint m = 0u; m < M; m++) {
            xs[m] = (const NnBlockQ80 *)cw.input[b0 + m];
            xds[m] = rowXd.data() + (NnSize)(b0 + m) * nbIn;
            if (wt == F_Q40) xbs[m] = rowXb.data() + (NnSize)(b0 + m) * nbIn;
        }
        for (NnUint r = relStart; r < relEnd; r++) {
            const NnUint bo = blockStart + r;
            const NnUint g0 = bo * 4u;
            if (wt == F_Q40) {
                const NnBlockQ40x8 *w = (const NnBlockQ40x8 *)cw.weight;
                for (NnUint gg = 0u; gg < 4u; gg++) {
                    for (NnUint m = 0u; m < M; m++) outs[m] = &out32[m][gg * 8u];
                    nnMatmulRepackedMultiPre_Q80_Q40x8_F32(w + (NnSize)(g0 + gg) * nbIn, nbIn, xs, xds, xbs, outs, M);
                }
            } else {
                const NnBlockQ80x8 *w = (const NnBlockQ80x8 *)cw.weight;
                for (NnUint gg = 0u; gg < 4u; gg++) {
                    for (NnUint m = 0u; m < M; m++) outs[m] = &out32[m][gg * 8u];
                    nnMatmulRepackedMultiPre_Q80_Q80x8_F32(w + (NnSize)(g0 + gg) * nbIn, nbIn, xs, xds, outs, M);
                }
            }
            for (NnUint m = 0u; m < M; m++) {
                NnBlockQ80 *dst = (NnBlockQ80 *)cc.output[b0 + m];
                quantizeBlockQ80_avx2(out32[m], &dst[bo]);
            }
        }
    }
    return true;
#else
    (void)contexts; (void)nThreads; (void)threadIndex; (void)batchSize; (void)blockStart; (void)blockCount;
    return false;
#endif
}

static bool dsv4CanFuseFfnW2Cast(const NnCpuOpContext *contexts) {
#if defined(__AVX2__) && defined(__F16C__)
    const NnCpuOpContext &cm = contexts[0];
    const NnCpuOpContext &cs = contexts[1];
    const NnCpuOpContext &csum = contexts[2];
    const NnCpuOpContext &cc = contexts[4];
    if (!cm.isMatmul || !cm.weightRepacked || cm.opConfig == nullptr) return false;
    if (!cs.isMatmul || !cs.weightRepacked || cs.opConfig == nullptr) return false;
    const NnMatmulOpConfig *mc = (const NnMatmulOpConfig *)cm.opConfig;
    const NnMatmulOpConfig *sc = (const NnMatmulOpConfig *)cs.opConfig;
    if (mc->nActiveExperts == 0u || sc->nActiveExperts != 0u) return false;
    if (mc->batchMode != BATCH_MODE_ALL || sc->batchMode != BATCH_MODE_ALL) return false;
    if (cm.inputSize.floatType != F_Q80 || cs.inputSize.floatType != F_Q80) return false;
    if (cm.weightSize.floatType != F_MXFP4 && cm.weightSize.floatType != F_Q40 && cm.weightSize.floatType != F_Q80) return false;
    if (cs.weightSize.floatType != F_Q40 && cs.weightSize.floatType != F_Q80) return false;
    if (csum.inputSize.z != mc->nActiveExperts) return false;
    if (cc.outputSize.floatType != F_Q80) return false;
    if (cm.weightSize.x != cs.weightSize.x || cm.weightSize.x != cc.outputSize.x || cm.weightSize.x % Q80_BLOCK_SIZE != 0u) return false;
    return true;
#else
    (void)contexts;
    return false;
#endif
}

static bool dsv4FusedFfnW2CastRange(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex,
    NnUint batchSize, NnUint blockStart, NnUint blockCount) {
#if defined(__AVX2__) && defined(__F16C__)
    if (batchSize == 0u || !dsv4CanFuseFfnW2Cast(contexts)) return false;
    const NnCpuOpContext &cm = contexts[0];
    const NnCpuOpContext &cs = contexts[1];
    const NnCpuOpContext &csum = contexts[2];
    const NnCpuOpContext &cc = contexts[4];

    const NnFloatType mwt = cm.weightSize.floatType;
    const NnFloatType swt = cs.weightSize.floatType;
    const NnUint totalBlocks = cm.weightSize.x / Q80_BLOCK_SIZE;
    const NnUint count = (blockCount == 0u) ? (totalBlocks - blockStart) : blockCount;
    const NnUint nbMoe = cm.weightSize.y / Q80_BLOCK_SIZE;
    const NnUint nbSh = cs.weightSize.y / Q80_BLOCK_SIZE;
    SPLIT_THREADS(relStart, relEnd, count, nThreads, threadIndex);
    if (relStart >= relEnd) return true;

    const NnMatmulOpConfig *mc = (const NnMatmulOpConfig *)cm.opConfig;
    const NnUint nActive = mc->nActiveExperts;
    const float *activeIdx = (const float *)cm.buffers[mc->activeExpertIndexesBufferIndex];
    const NnMergeSumOpCodeConfig *sumCfg = (const NnMergeSumOpCodeConfig *)csum.opConfig;
    const float *scales = (sumCfg->fusedScaleBufferIndexPlus1 > 0u)
        ? (const float *)csum.buffers[sumCfg->fusedScaleBufferIndexPlus1 - 1u]
        : nullptr;

    // Precompute xd/xb for shared expert input rows
    static thread_local std::vector<float> shXd;
    static thread_local std::vector<int32_t> shXb;
    if (shXd.size() < (NnSize)batchSize * nbSh) shXd.resize((NnSize)batchSize * nbSh);
    if (swt == F_Q40 && shXb.size() < (NnSize)batchSize * nbSh) shXb.resize((NnSize)batchSize * nbSh);
    for (NnUint y = 0u; y < batchSize; y++) {
        const NnBlockQ80 *x0 = (const NnBlockQ80 *)cs.input[y];
        float *xd = shXd.data() + (NnSize)y * nbSh;
        int32_t *xb = (swt == F_Q40) ? (shXb.data() + (NnSize)y * nbSh) : nullptr;
        for (NnUint j = 0u; j < nbSh; j++) {
            xd[j] = CONVERT_F16_TO_F32(x0[j].d);
            if (swt == F_Q40) xb[j] = nnQ80BlockSum8_avx2(&x0[j]);
        }
    }

    // Precompute xd/xb for MoE input rows (nActive * batchSize tiny vectors of nbMoe blocks)
    const NnUint nMoeRows = nActive * batchSize;
    static thread_local std::vector<float> moeXd;
    static thread_local std::vector<int32_t> moeXb;
    if (moeXd.size() < (NnSize)nMoeRows * nbMoe) moeXd.resize((NnSize)nMoeRows * nbMoe);
    if ((mwt == F_MXFP4 || mwt == F_Q40) && moeXb.size() < (NnSize)nMoeRows * nbMoe)
        moeXb.resize((NnSize)nMoeRows * nbMoe);
    for (NnUint y = 0u; y < batchSize; y++) {
        for (NnUint e = 0u; e < nActive; e++) {
            if (activeIdx[y * nActive + e] < 0.0f) continue;
            const NnUint idx = y * nActive + e;
            const NnBlockQ80 *x0 = (const NnBlockQ80 *)cm.input[e * cm.inputSize.y + y];
            float *xd = moeXd.data() + (NnSize)idx * nbMoe;
            int32_t *xb = (mwt == F_MXFP4 || mwt == F_Q40) ? (moeXb.data() + (NnSize)idx * nbMoe) : nullptr;
            for (NnUint j = 0u; j < nbMoe; j++) {
                xd[j] = CONVERT_F16_TO_F32(x0[j].d);
                if (mwt == F_MXFP4) xb[j] = nnQ80BlockSum12_avx2(&x0[j]);
                else if (mwt == F_Q40) xb[j] = nnQ80BlockSum8_avx2(&x0[j]);
            }
        }
    }

    struct MoeItem { NnUint ex; NnUint localY; NnUint flatIdx; float weight; const NnBlockQ80 *x; };
    static thread_local std::vector<MoeItem> items;
    static thread_local std::vector<NnUint> segStart;

    const NnUint relCount = relEnd - relStart;
    const NnUint chunkLen = relCount * 32u;
    static thread_local std::vector<float> accBuf;
    if (accBuf.size() < (NnSize)16u * chunkLen) accBuf.resize((NnSize)16u * chunkLen);

    float tmp[16][32];
    const NnBlockQ80 *xs[16];
    const float *xds[16];
    const int32_t *xbs[16];
    float *outs[16];

    if (batchSize == 1u) {
        const NnUint gStart = (blockStart + relStart) * 4u;
        const NnUint gEnd = gStart + relCount * 4u;
        float *acc0 = accBuf.data();
        const NnBlockQ80 *shX = (const NnBlockQ80 *)cs.input[0];
        if (swt == F_Q40)
            nnMatmulRepackedCore_Q80_Q40x8_F32(acc0 - (NnSize)gStart * 8u, shX, shXd.data(), shXb.data(), (const NnBlockQ40x8 *)cs.weight, nbSh, gStart, gEnd);
        else
            nnMatmulRepackedCore_Q80_Q80x8_F32(acc0 - (NnSize)gStart * 8u, shX, shXd.data(), (const NnBlockQ80x8 *)cs.weight, nbSh, gStart, gEnd);

        static thread_local std::vector<float> exTmp;
        if (exTmp.size() < chunkLen) exTmp.resize(chunkLen);
        float *tmp0 = exTmp.data();
        for (NnUint e = 0u; e < nActive; e++) {
            if (activeIdx[e] < 0.0f) continue;
            const NnUint ex = (NnUint)activeIdx[e];
            const float w = (scales != nullptr) ? scales[e * csum.nBatches] : 1.0f;
            const NnBlockQ80 *mx = (const NnBlockQ80 *)cm.input[e * cm.inputSize.y];
            const float *mxd = moeXd.data() + (NnSize)e * nbMoe;
            const int32_t *mxb = (mwt == F_MXFP4 || mwt == F_Q40) ? (moeXb.data() + (NnSize)e * nbMoe) : nullptr;
            if (mwt == F_MXFP4)
                nnMatmulRepackedCore_Q80_MXFP4x8_F32(tmp0 - (NnSize)gStart * 8u, mx, mxd, mxb,
                    (const NnBlockMXFP4x8 *)&cm.weight[(NnSize)ex * cm.weightSize.nBytesXY], nbMoe, gStart, gEnd);
            else if (mwt == F_Q40)
                nnMatmulRepackedCore_Q80_Q40x8_F32(tmp0 - (NnSize)gStart * 8u, mx, mxd, mxb,
                    (const NnBlockQ40x8 *)&cm.weight[(NnSize)ex * cm.weightSize.nBytesXY], nbMoe, gStart, gEnd);
            else
                nnMatmulRepackedCore_Q80_Q80x8_F32(tmp0 - (NnSize)gStart * 8u, mx, mxd,
                    (const NnBlockQ80x8 *)&cm.weight[(NnSize)ex * cm.weightSize.nBytesXY], nbMoe, gStart, gEnd);
            const __m256 wv = _mm256_set1_ps(w);
            for (NnUint d = 0u; d < chunkLen; d += 8u)
                _mm256_storeu_ps(acc0 + d, _mm256_fmadd_ps(_mm256_loadu_ps(tmp0 + d), wv, _mm256_loadu_ps(acc0 + d)));
        }
        NnBlockQ80 *dst = (NnBlockQ80 *)cc.output[0];
        for (NnUint r = 0u; r < relCount; r++)
            quantizeBlockQ80_avx2(acc0 + r * 32u, &dst[blockStart + relStart + r]);
        return true;
    }

    for (NnUint b0 = 0u; b0 < batchSize; b0 += 16u) {
        const NnUint M = std::min(16u, batchSize - b0);
        // Group identical experts within this batch chunk [b0, b0 + M)
        items.clear();
        for (NnUint m = 0u; m < M; m++) {
            const NnUint y = b0 + m;
            for (NnUint e = 0u; e < nActive; e++) {
                if (activeIdx[y * nActive + e] < 0.0f) continue;
                const NnUint ex = (NnUint)activeIdx[y * nActive + e];
                const float w = (scales != nullptr) ? scales[e * csum.nBatches + y] : 1.0f;
                items.push_back(MoeItem{
                    ex, m, y * nActive + e, w,
                    (const NnBlockQ80 *)cm.input[e * cm.inputSize.y + y]
                });
            }
        }
        for (size_t i = 1; i < items.size(); i++) {
            const MoeItem key = items[i];
            size_t j = i;
            while (j > 0 && key.ex < items[j - 1].ex) { items[j] = items[j - 1]; j--; }
            items[j] = key;
        }
        segStart.clear();
        for (NnUint i = 0u; i < (NnUint)items.size(); i++) {
            if (i == 0u || items[i].ex != items[i - 1u].ex) segStart.push_back(i);
        }
        const NnUint nSegs = (NnUint)segStart.size();

        const NnBlockQ80 *shXs[16];
        const float *shXds[16];
        const int32_t *shXbs[16];
        for (NnUint m = 0u; m < M; m++) {
            shXs[m] = (const NnBlockQ80 *)cs.input[b0 + m];
            shXds[m] = shXd.data() + (NnSize)(b0 + m) * nbSh;
            if (swt == F_Q40) shXbs[m] = shXb.data() + (NnSize)(b0 + m) * nbSh;
        }

        // 1. Shared expert W2: 1 sequential DRAM pass over [relStart..relEnd) initializes L1-resident accBuf!
        if (swt == F_Q40) {
            const NnBlockQ40x8 *w = (const NnBlockQ40x8 *)cs.weight;
            for (NnUint r = 0u; r < relCount; r++) {
                const NnUint g0 = (blockStart + relStart + r) * 4u;
                for (NnUint gg = 0u; gg < 4u; gg++) {
                    for (NnUint m = 0u; m < M; m++) outs[m] = &accBuf[(NnSize)m * chunkLen + r * 32u + gg * 8u];
                    nnMatmulRepackedMultiPre_Q80_Q40x8_F32(w + (NnSize)(g0 + gg) * nbSh, nbSh, shXs, shXds, shXbs, outs, M);
                }
            }
        } else {
            const NnBlockQ80x8 *w = (const NnBlockQ80x8 *)cs.weight;
            for (NnUint r = 0u; r < relCount; r++) {
                const NnUint g0 = (blockStart + relStart + r) * 4u;
                for (NnUint gg = 0u; gg < 4u; gg++) {
                    for (NnUint m = 0u; m < M; m++) outs[m] = &accBuf[(NnSize)m * chunkLen + r * 32u + gg * 8u];
                    nnMatmulRepackedMultiPre_Q80_Q80x8_F32(w + (NnSize)(g0 + gg) * nbSh, nbSh, shXs, shXds, outs, M);
                }
            }
        }

        // 2. Routed MoE W2: EXPERT-OUTER, BLOCK-INNER -> 1 contiguous hardware-prefetched DRAM stream per expert!
        for (NnUint sIdx = 0u; sIdx < nSegs; sIdx++) {
            const NnUint beg = segStart[sIdx];
            const NnUint end = (sIdx + 1u < nSegs) ? segStart[sIdx + 1u] : (NnUint)items.size();
            const NnUint ex = items[beg].ex;
            for (NnUint p = beg; p < end; p += 16u) {
                const NnUint Me = std::min(16u, end - p);
                for (NnUint m = 0u; m < Me; m++) {
                    xs[m] = items[p + m].x;
                    xds[m] = moeXd.data() + (NnSize)items[p + m].flatIdx * nbMoe;
                    if (mwt == F_MXFP4 || mwt == F_Q40)
                        xbs[m] = moeXb.data() + (NnSize)items[p + m].flatIdx * nbMoe;
                }
                for (NnUint r = 0u; r < relCount; r++) {
                    const NnUint g0 = (blockStart + relStart + r) * 4u;
                    if (mwt == F_MXFP4) {
                        const NnBlockMXFP4x8 *w = (const NnBlockMXFP4x8 *)&cm.weight[(NnSize)ex * cm.weightSize.nBytesXY];
                        for (NnUint gg = 0u; gg < 4u; gg++) {
                            for (NnUint m = 0u; m < Me; m++) outs[m] = &tmp[m][gg * 8u];
                            nnMatmulRepackedMultiPre_Q80_MXFP4x8_F32(w + (NnSize)(g0 + gg) * nbMoe, nbMoe, xs, xds, xbs, outs, Me);
                        }
                    } else if (mwt == F_Q40) {
                        const NnBlockQ40x8 *w = (const NnBlockQ40x8 *)&cm.weight[(NnSize)ex * cm.weightSize.nBytesXY];
                        for (NnUint gg = 0u; gg < 4u; gg++) {
                            for (NnUint m = 0u; m < Me; m++) outs[m] = &tmp[m][gg * 8u];
                            nnMatmulRepackedMultiPre_Q80_Q40x8_F32(w + (NnSize)(g0 + gg) * nbMoe, nbMoe, xs, xds, xbs, outs, Me);
                        }
                    } else {
                        const NnBlockQ80x8 *w = (const NnBlockQ80x8 *)&cm.weight[(NnSize)ex * cm.weightSize.nBytesXY];
                        for (NnUint gg = 0u; gg < 4u; gg++) {
                            for (NnUint m = 0u; m < Me; m++) outs[m] = &tmp[m][gg * 8u];
                            nnMatmulRepackedMultiPre_Q80_Q80x8_F32(w + (NnSize)(g0 + gg) * nbMoe, nbMoe, xs, xds, outs, Me);
                        }
                    }
                    for (NnUint m = 0u; m < Me; m++) {
                        float *dstRow = &accBuf[(NnSize)items[p + m].localY * chunkLen + r * 32u];
                        const __m256 wv = _mm256_set1_ps(items[p + m].weight);
                        _mm256_storeu_ps(dstRow + 0,  _mm256_fmadd_ps(_mm256_loadu_ps(tmp[m] + 0),  wv, _mm256_loadu_ps(dstRow + 0)));
                        _mm256_storeu_ps(dstRow + 8,  _mm256_fmadd_ps(_mm256_loadu_ps(tmp[m] + 8),  wv, _mm256_loadu_ps(dstRow + 8)));
                        _mm256_storeu_ps(dstRow + 16, _mm256_fmadd_ps(_mm256_loadu_ps(tmp[m] + 16), wv, _mm256_loadu_ps(dstRow + 16)));
                        _mm256_storeu_ps(dstRow + 24, _mm256_fmadd_ps(_mm256_loadu_ps(tmp[m] + 24), wv, _mm256_loadu_ps(dstRow + 24)));
                    }
                }
            }
        }

        // 3. Quantize L1-hot accBuf directly into zSyncPipe slice Q80 blocks!
        for (NnUint m = 0u; m < M; m++) {
            NnBlockQ80 *dst = (NnBlockQ80 *)cc.output[b0 + m];
            for (NnUint r = 0u; r < relCount; r++) {
                quantizeBlockQ80_avx2(&accBuf[(NnSize)m * chunkLen + r * 32u], &dst[blockStart + relStart + r]);
            }
        }
    }
    return true;
#else
    (void)contexts; (void)nThreads; (void)threadIndex; (void)batchSize; (void)blockStart; (void)blockCount;
    return false;
#endif
}


static NnSpinBarrier gFusedHcBar;

static bool dsv4CanFuseHcPostMixPreNorm(const NnCpuOpContext *contexts) {
#if defined(__AVX2__) && defined(__F16C__)
    const NnCpuOpContext &cPost = contexts[0];
    const NnCpuOpContext &cMix  = contexts[1];
    const NnCpuOpContext &cPre  = contexts[2];
    if (cPost.inputSize.floatType != F_Q80 || cPost.outputSize.floatType != F_32) return false;
    if (!cMix.weightQ80 || !cMix.weightRepacked) return false;
    if (cPre.outputSize.floatType != F_Q80) return false;
    const NnDsv4HcPostOpConfig *pCfg = (const NnDsv4HcPostOpConfig *)cPost.opConfig;
    const NnDsv4HcMixesOpConfig *mCfg = (const NnDsv4HcMixesOpConfig *)cMix.opConfig;
    const NnDsv4HcPreNormCastOpConfig *nCfg = (const NnDsv4HcPreNormCastOpConfig *)cPre.opConfig;
    if (pCfg->hcCount != 4u || mCfg->hcCount != 4u || nCfg->hcCount != 4u) return false;
    if (nCfg->copyStream0 != 0u) return false;
    if (nCfg->mixBufferIndex != pCfg->mixBufferIndex) return false;
    if (cMix.output[0] == cPre.buffers[nCfg->mixBufferIndex]) return false;
    if (cPost.output[0] != cMix.input[0] || cPost.output[0] != cPre.input[0]) return false;
    const NnUint dim = cPre.outputSize.x;
    if (dim == 0u || (dim % Q80_BLOCK_SIZE) != 0u) return false;
    if (cPost.outputSize.x != 4u * dim || cMix.inputSize.x != 4u * dim) return false;
    return true;
#else
    (void)contexts;
    return false;
#endif
}

static bool dsv4FusedHcPostMixPreNorm(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
#if defined(__AVX2__) && defined(__F16C__)
    if (batchSize == 0u || nThreads > 128u) return false;
    const NnCpuOpContext &cPost = contexts[0];
    const NnCpuOpContext &cMix  = contexts[1];
    const NnCpuOpContext &cPre  = contexts[2];
    const NnDsv4HcPostOpConfig *pCfg = (const NnDsv4HcPostOpConfig *)cPost.opConfig;
    const NnDsv4HcMixesOpConfig *mCfg = (const NnDsv4HcMixesOpConfig *)cMix.opConfig;
    const NnDsv4HcPreNormCastOpConfig *nCfg = (const NnDsv4HcPreNormCastOpConfig *)cPre.opConfig;

    const NnUint dim = cPre.outputSize.x;
    const NnUint nb = dim / Q80_BLOCK_SIZE;
    const NnUint hcDim = 4u * dim;
    const NnUint totalNb = 4u * nb;
    const NnUint mixDim = 24u;
    const NnUint nGroups = 3u;
    const NnUint nSlices = cPost.inputSize.x / dim;

    const float *resAll = (const float *)cPost.buffers[pCfg->residualBufferIndex];
    const float *oldMixAll = (const float *)cPost.buffers[pCfg->mixBufferIndex];
    const float *normW = (const float *)cPre.weight;
    float *curF32Base = (nCfg->curF32BufferIndex != ~0u) ? (float *)cPre.buffers[nCfg->curF32BufferIndex] : nullptr;
    const float *wF32 = (const float *)cMix.weight;
    const float *mixBase = wF32 + (NnSize)mixDim * hcDim;
    const float *mixScale = mixBase + mixDim;
    const NnBlockQ80x8 *wBase = (const NnBlockQ80x8 *)cMix.weight;

    SPLIT_THREADS(bStart, bEnd, nb, nThreads, threadIndex);
    const NnUint sliceNb = bEnd - bStart;
    const NnUint len = sliceNb * Q80_BLOCK_SIZE;

    static float gFusedMixSumSq[128][16];
    static float gFusedPreSumSq[128][16];
    static float gFusedMixPartials[128][16][32];

    static thread_local std::vector<float> preTmpBuf;
    static thread_local std::vector<NnBlockQ80> localQ80;
    static thread_local std::vector<float> localXd;
    if (preTmpBuf.size() < (NnSize)16u * std::max<NnUint>(len, 1u))
        preTmpBuf.resize((NnSize)16u * std::max<NnUint>(len, 1u));
    if (localQ80.size() < (NnSize)16u * std::max<NnUint>(sliceNb, 1u))
        localQ80.resize((NnSize)16u * std::max<NnUint>(sliceNb, 1u));
    if (localXd.size() < (NnSize)16u * std::max<NnUint>(sliceNb, 1u))
        localXd.resize((NnSize)16u * std::max<NnUint>(sliceNb, 1u));

    for (NnUint b0 = 0u; b0 < batchSize; b0 += 16u) {
        const NnUint M = std::min<NnUint>(16u, batchSize - b0);

        for (NnUint m = 0u; m < M; m++) {
            const NnUint b = b0 + m;
            float mixSq = 0.0f;
            float preSq = 0.0f;
            if (sliceNb > 0u) {
                const NnBlockQ80 *inQ = (const NnBlockQ80 *)cPost.input[b];
                const float *res = resAll + (NnSize)b * hcDim;
                float *out = (float *)cPost.output[b];
                const float *r0 = res, *r1 = res + dim, *r2 = res + 2u * dim, *r3 = res + 3u * dim;
                float *o0 = out, *o1 = out + dim, *o2 = out + 2u * dim, *o3 = out + 3u * dim;
                const float *oldMix = oldMixAll + (NnSize)b * mixDim;
                const float *preW = oldMix;
                const float *post = oldMix + 4u;
                const float *comb = oldMix + 8u;
                float *preOut = preTmpBuf.data() + (NnSize)m * len;

                const __m256 pw0 = _mm256_set1_ps(preW[0]), pw1 = _mm256_set1_ps(preW[1]), pw2 = _mm256_set1_ps(preW[2]), pw3 = _mm256_set1_ps(preW[3]);
                const __m256 p0 = _mm256_set1_ps(post[0]), p1 = _mm256_set1_ps(post[1]), p2 = _mm256_set1_ps(post[2]), p3 = _mm256_set1_ps(post[3]);
                const __m256 c00 = _mm256_set1_ps(comb[0]),  c10 = _mm256_set1_ps(comb[4]),  c20 = _mm256_set1_ps(comb[8]),  c30 = _mm256_set1_ps(comb[12]);
                const __m256 c01 = _mm256_set1_ps(comb[1]),  c11 = _mm256_set1_ps(comb[5]),  c21 = _mm256_set1_ps(comb[9]),  c31 = _mm256_set1_ps(comb[13]);
                const __m256 c02 = _mm256_set1_ps(comb[2]),  c12 = _mm256_set1_ps(comb[6]),  c22 = _mm256_set1_ps(comb[10]), c32 = _mm256_set1_ps(comb[14]);
                const __m256 c03 = _mm256_set1_ps(comb[3]),  c13 = _mm256_set1_ps(comb[7]),  c23 = _mm256_set1_ps(comb[11]), c33 = _mm256_set1_ps(comb[15]);

                __m256 mixAcc = _mm256_setzero_ps();
                __m256 preAcc = _mm256_setzero_ps();
                for (NnUint k = 0u; k < sliceNb; k++) {
                    const NnUint bi = bStart + k;
                    __m256 x0 = _mm256_setzero_ps(), x1 = _mm256_setzero_ps(), x2 = _mm256_setzero_ps(), x3 = _mm256_setzero_ps();
                    for (NnUint s = 0u; s < nSlices; s++) {
                        const NnBlockQ80 &blk = inQ[(NnSize)s * nb + bi];
                        if (blk.d == 0) continue;
                        const __m256 dv = _mm256_set1_ps(CONVERT_F16_TO_F32(blk.d));
                        const __m128i qLo = _mm_loadu_si128((const __m128i *)blk.qs);
                        const __m128i qHi = _mm_loadu_si128((const __m128i *)(blk.qs + 16));
                        x0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qLo)), dv, x0);
                        x1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qLo, 8))), dv, x1);
                        x2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qHi)), dv, x2);
                        x3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qHi, 8))), dv, x3);
                    }
                    const __m256 xs4[4] = { x0, x1, x2, x3 };
                    for (NnUint q = 0u; q < 4u; q++) {
                        const NnUint idx = bi * 32u + q * 8u;
                        const __m256 x = xs4[q];
                        const __m256 v0 = _mm256_loadu_ps(r0 + idx);
                        const __m256 v1 = _mm256_loadu_ps(r1 + idx);
                        const __m256 v2 = _mm256_loadu_ps(r2 + idx);
                        const __m256 v3 = _mm256_loadu_ps(r3 + idx);
                        const __m256 a0 = _mm256_fmadd_ps(v3, c30, _mm256_fmadd_ps(v2, c20, _mm256_fmadd_ps(v1, c10, _mm256_fmadd_ps(v0, c00, _mm256_mul_ps(x, p0)))));
                        const __m256 a1 = _mm256_fmadd_ps(v3, c31, _mm256_fmadd_ps(v2, c21, _mm256_fmadd_ps(v1, c11, _mm256_fmadd_ps(v0, c01, _mm256_mul_ps(x, p1)))));
                        const __m256 a2 = _mm256_fmadd_ps(v3, c32, _mm256_fmadd_ps(v2, c22, _mm256_fmadd_ps(v1, c12, _mm256_fmadd_ps(v0, c02, _mm256_mul_ps(x, p2)))));
                        const __m256 a3 = _mm256_fmadd_ps(v3, c33, _mm256_fmadd_ps(v2, c23, _mm256_fmadd_ps(v1, c13, _mm256_fmadd_ps(v0, c03, _mm256_mul_ps(x, p3)))));
                        _mm256_storeu_ps(o0 + idx, a0);
                        _mm256_storeu_ps(o1 + idx, a1);
                        _mm256_storeu_ps(o2 + idx, a2);
                        _mm256_storeu_ps(o3 + idx, a3);
                        mixAcc = _mm256_fmadd_ps(a0, a0, mixAcc);
                        mixAcc = _mm256_fmadd_ps(a1, a1, mixAcc);
                        mixAcc = _mm256_fmadd_ps(a2, a2, mixAcc);
                        mixAcc = _mm256_fmadd_ps(a3, a3, mixAcc);
                        const __m256 pv = _mm256_fmadd_ps(a3, pw3, _mm256_fmadd_ps(a2, pw2, _mm256_fmadd_ps(a1, pw1, _mm256_mul_ps(a0, pw0))));
                        _mm256_storeu_ps(preOut + k * 32u + q * 8u, pv);
                        preAcc = _mm256_fmadd_ps(pv, pv, preAcc);
                    }
                }
                mixSq = horizontalSum_avx2(mixAcc);
                preSq = horizontalSum_avx2(preAcc);
            }
            gFusedMixSumSq[threadIndex][m] = mixSq;
            gFusedPreSumSq[threadIndex][m] = preSq;
        }

        gFusedHcBar.wait(nThreads);

        float invRmsMix[16];
        float invRmsPre[16];
        for (NnUint m = 0u; m < M; m++) {
            float mSq = 0.0f, pSq = 0.0f;
            for (NnUint t = 0u; t < nThreads; t++) {
                mSq += gFusedMixSumSq[t][m];
                pSq += gFusedPreSumSq[t][m];
            }
            invRmsMix[m] = 1.0f / std::sqrt(mSq / (float)hcDim + mCfg->normEps);
            invRmsPre[m] = 1.0f / std::sqrt(pSq / (float)dim + nCfg->epsilon);
            std::memset(gFusedMixPartials[threadIndex][m], 0, mixDim * sizeof(float));
        }

        if (sliceNb > 0u) {
            float blk[32];
            for (NnUint m = 0u; m < M; m++) {
                const NnUint b = b0 + m;
                const __m256 vInv = _mm256_set1_ps(invRmsPre[m]);
                const float *preSrc = preTmpBuf.data() + (NnSize)m * len;
                NnBlockQ80 *outQ = (NnBlockQ80 *)cPre.output[b];
                float *outF32 = (curF32Base != nullptr) ? (curF32Base + (NnSize)b * dim) : nullptr;
                for (NnUint k = 0u; k < sliceNb; k++) {
                    const NnUint bi = bStart + k;
                    const NnUint baseIdx = bi * 32u;
                    for (NnUint q = 0u; q < 32u; q += 8u) {
                        const __m256 v = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(preSrc + k * 32u + q), vInv), _mm256_loadu_ps(normW + baseIdx + q));
                        _mm256_storeu_ps(blk + q, v);
                        if (outF32 != nullptr) _mm256_storeu_ps(outF32 + baseIdx + q, v);
                    }
                    dsv4QuantizeBlock32_avx2(blk, &outQ[bi]);
                }
            }

            const NnBlockQ80 *xs[16];
            const float *xds[16];
            float *outs[16];
            float tmpOut[16][8];
            const __m256i ones16 = _mm256_set1_epi16(1);
            for (NnUint s = 0u; s < 4u; s++) {
                float blkTmp[32];
                for (NnUint m = 0u; m < M; m++) {
                    const float *inS = (const float *)cPost.output[b0 + m] + (NnSize)s * dim;
                    const __m256 vInv = _mm256_set1_ps(invRmsMix[m]);
                    NnBlockQ80 *dstQ = localQ80.data() + (NnSize)m * sliceNb;
                    float *dstD = localXd.data() + (NnSize)m * sliceNb;
                    for (NnUint k = 0u; k < sliceNb; k++) {
                        const float *p = inS + (NnSize)(bStart + k) * 32u;
                        _mm256_storeu_ps(blkTmp + 0,  _mm256_mul_ps(_mm256_loadu_ps(p + 0),  vInv));
                        _mm256_storeu_ps(blkTmp + 8,  _mm256_mul_ps(_mm256_loadu_ps(p + 8),  vInv));
                        _mm256_storeu_ps(blkTmp + 16, _mm256_mul_ps(_mm256_loadu_ps(p + 16), vInv));
                        _mm256_storeu_ps(blkTmp + 24, _mm256_mul_ps(_mm256_loadu_ps(p + 24), vInv));
                        dsv4QuantizeBlock32_avx2(blkTmp, &dstQ[k]);
                        dstD[k] = CONVERT_F16_TO_F32(dstQ[k].d);
                    }
                    xs[m] = dstQ;
                    xds[m] = dstD;
                }
                const NnUint streamOff = s * nb + bStart;
                if (M == 1u) {
                    const NnBlockQ80 *xq = xs[0];
                    const float *xd = xds[0];
                    for (NnUint g = 0u; g < nGroups; g++) {
                        const NnBlockQ80x8 *wg = wBase + (NnSize)g * totalNb + streamOff;
                        __m256 gAcc = _mm256_loadu_ps(&gFusedMixPartials[threadIndex][0][g * 8u]);
                        for (NnUint k = 0u; k < sliceNb; k++) {
                            const int32_t *x32 = (const int32_t *)xq[k].qs;
                            __m256i sum32 = _mm256_setzero_si256();
                            for (NnUint c = 0u; c < 8u; c++) {
                                const __m256i wv = _mm256_loadu_si256((const __m256i *)wg[k].qs + c);
                                const __m256i xv = _mm256_set1_epi32(x32[c]);
                                const __m256i aw = _mm256_sign_epi8(wv, wv);
                                const __m256i sx = _mm256_sign_epi8(xv, wv);
                                sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16));
                            }
                            const __m256 cs = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)wg[k].d));
                            gAcc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum32), _mm256_mul_ps(cs, _mm256_set1_ps(xd[k])), gAcc);
                        }
                        _mm256_storeu_ps(&gFusedMixPartials[threadIndex][0][g * 8u], gAcc);
                    }
                } else {
                    for (NnUint g = 0u; g < nGroups; g++) {
                        for (NnUint m = 0u; m < M; m++) outs[m] = tmpOut[m];
                        nnMatmulRepackedMultiPre_Q80_Q80x8_F32(wBase + (NnSize)g * totalNb + streamOff, sliceNb, xs, xds, outs, M);
                        for (NnUint m = 0u; m < M; m++) {
                            float *acc = &gFusedMixPartials[threadIndex][m][g * 8u];
                            for (NnUint r = 0u; r < 8u; r++) acc[r] += tmpOut[m][r];
                        }
                    }
                }
            }
        }

        gFusedHcBar.wait(nThreads);

        for (NnUint m = threadIndex; m < M; m += nThreads) {
            float mv[32];
            for (NnUint r = 0u; r < mixDim; r++) {
                float sum = 0.0f;
                for (NnUint t = 0u; t < nThreads; t++) sum += gFusedMixPartials[t][m][r];
                mv[r] = sum;
            }
            dsv4RunSinkhorn24(mv, mixBase, mixScale, (float *)cMix.output[b0 + m], 4u, mCfg->sinkhornIters, mCfg->hcEps);
        }
        if (b0 + 16u < batchSize) gFusedHcBar.wait(nThreads);
    }
    return true;
#else
    (void)contexts; (void)nThreads; (void)threadIndex; (void)batchSize;
    return false;
#endif
}

struct Dsv41OpsRegistrar {
    Dsv41OpsRegistrar() {
        registerCpuOp(OP_DSV4_HC_FLAT_NORM, F32_F32_F32, initDsv4HcFlatNormForward, dsv4HcFlatNormForward_F32_F32);
        registerCpuOp(OP_DSV4_HC_SINKHORN, F32_F32_F32, initDsv4HcSinkhornForward, dsv4HcSinkhornForward_F32_F32_F32);
        registerCpuOp(OP_DSV4_HC_PRE, F32_F32_F32, initDsv4HcPreForward, dsv4HcPreForward_F32_F32);
        registerCpuOp(OP_DSV4_HC_POST, F32_F32_F32, initDsv4HcPostForward, dsv4HcPostForward_F32_F32);
        registerCpuOp(OP_DSV4_HC_POST, Q80_Q80_F32, initDsv4HcPostForward, dsv4HcPostForward_Q80_F32);
        registerCpuOp(OP_DSV4_ROPE, F32_F32_F32, initDsv4RopeForward, dsv4RopeForward_F32_F32);
        registerCpuOp(OP_DSV4_KV_WRITE, F32_F32_F16, initDsv4KvWriteForward, dsv4KvWriteForward_F32_F16);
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
        registerCpuOp(OP_DSV4_DSA_COMPRESS, F32_F32_Q80, initDsv4DsaCompressForward, dsv4DsaCompressForward_F32_F32_Q80);
        registerCpuOp(OP_DSV4_DSA_INDEX_K_WRITE, F32_F32_F32, initDsv4DsaIndexKWriteForward, dsv4DsaIndexKWriteForward_F32_F32_F32);
        registerCpuOp(OP_DSV4_DSA_INDEX, F32_F32_F32, initDsv4DsaIndexForward, dsv4DsaIndexForward_F32_F32);
        registerCpuFusionDsv4W13ClampQ80(dsv4FusedW13ClampQ80);
        registerCpuFusionDsv4WoBCast(dsv4CanFuseWoBCast, dsv4FusedWoBCastRange);
        registerCpuFusionDsv4FfnW2Cast(dsv4CanFuseFfnW2Cast, dsv4FusedFfnW2CastRange);
        registerCpuFusionDsv4HcPostMixPreNorm(dsv4CanFuseHcPostMixPreNorm, dsv4FusedHcPostMixPreNorm);
        registerCpuDsv4EngramPreload(dsv4EngramPreloadRam);
    }
};
static Dsv41OpsRegistrar sDsv41OpsRegistrar;
}
