#include "../../nn/nn-cpu-ops-internal.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define horizontalSum_avx2 nnHorizontalSum_avx2
#define horizontalSumI32_avx2 nnHorizontalSumI32_avx2
#define expf_avx2 nnExpf_avx2
#define dotProduct_F32 nnDotProduct_F32
#define invRms_F32 nnInvRms_F32
#define sigmoid_F32 nnSigmoid_F32
#define floatToUintInRange nnFloatToUintInRange
using Qwen4IdxBarrier = NnSpinBarrier;

// --- Qwen4 QSA Sparse Attention Indexer ---

struct IdxPoolScore {
    float s;
    NnUint p;
};
static Qwen4IdxBarrier gIdxBar;
static std::vector<float> gIdxKRaw;
static std::vector<float> gIdxQ;
static std::vector<NnBlockQ80> gIdxXQ80;
static std::vector<float> gIdxXD;
static std::vector<NnBlockQ80> gIdxQQ80;
static std::vector<float> gIdxQD;
static std::vector<IdxPoolScore> gIdxPoolScores;
static NnUint gIdxMaxPoolsCap = 0u;

static void initQwen4IndexerForward(NnCpuOpContext *context) {
    const NnQwen4IndexerOpConfig *config = (NnQwen4IndexerOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->weightSize.floatType, F_32);
    assert(config->compressRatio > 1u && (config->topK % config->compressRatio == 0u));
    assert(config->headDim > 0u && config->headDim <= 512u && config->rotaryDim <= config->headDim);
    const NnUint maxPools = std::max(1u, config->seqLen / config->compressRatio);
    const NnSize kNeed = (NnSize)context->nBatches * config->headDim;
    const NnSize qNeed = (NnSize)context->nBatches * config->nHeads * config->headDim;
    if (gIdxKRaw.size() < kNeed) gIdxKRaw.resize(kNeed);
    if (gIdxQ.size() < qNeed) gIdxQ.resize(qNeed);
    const NnSize xNb = (NnSize)context->nBatches * (context->inputSize.x / Q80_BLOCK_SIZE + 1u);
    if (gIdxXQ80.size() < xNb) gIdxXQ80.resize(xNb);
    if (gIdxXD.size() < xNb) gIdxXD.resize(xNb);
    const NnSize qNb = (NnSize)context->nBatches * config->nHeads * (config->headDim / Q80_BLOCK_SIZE + 1u);
    if (gIdxQQ80.size() < qNb) gIdxQQ80.resize(qNb);
    if (gIdxQD.size() < qNb) gIdxQD.resize(qNb);
    if (maxPools > gIdxMaxPoolsCap) gIdxMaxPoolsCap = maxPools;
    const NnSize sNeed = (NnSize)context->nBatches * gIdxMaxPoolsCap;
    if (gIdxPoolScores.size() < sNeed) gIdxPoolScores.resize(sNeed);
}

#if defined(__AVX2__) && defined(__F16C__)
static inline __m256 dotQ80BlockAcc_avx2(const NnBlockQ80 &wb, const __m256i xqv, const float xdj, const __m256i ones16, __m256 acc) {
    const __m256i wq = _mm256_loadu_si256((const __m256i *)wb.qs);
    const __m256i aw = _mm256_sign_epi8(wq, wq);
    const __m256i sx = _mm256_sign_epi8(xqv, wq);
    const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
    const float sc = CONVERT_F16_TO_F32(wb.d) * xdj;
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(sc), acc);
}

static void idxMatmulRows_Q80(float *dst, const NnBlockQ80 *xQ80Base, const float *xDBase,
    const NnUint *rowIdx, NnUint nRows, const NnBlockQ80 *wQ80,
    NnUint outStart, NnUint outEnd, NnUint outStride, NnUint nb) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    NnUint r = outStart;
    for (; r + 4u <= outEnd; r += 4u) {
        const NnBlockQ80 *w0 = &wQ80[(NnSize)(r + 0u) * nb];
        const NnBlockQ80 *w1 = &wQ80[(NnSize)(r + 1u) * nb];
        const NnBlockQ80 *w2 = &wQ80[(NnSize)(r + 2u) * nb];
        const NnBlockQ80 *w3 = &wQ80[(NnSize)(r + 3u) * nb];
        for (NnUint s = 0u; s < nRows; s++) {
            const NnUint rb = rowIdx != nullptr ? rowIdx[s] : s;
            const NnBlockQ80 *xq = &xQ80Base[(NnSize)rb * nb];
            const float *xd = &xDBase[(NnSize)rb * nb];
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (NnUint j = 0u; j < nb; j++) {
                const __m256i xqv = _mm256_loadu_si256((const __m256i *)xq[j].qs);
                const float xdj = xd[j];
                a0 = dotQ80BlockAcc_avx2(w0[j], xqv, xdj, ones16, a0);
                a1 = dotQ80BlockAcc_avx2(w1[j], xqv, xdj, ones16, a1);
                a2 = dotQ80BlockAcc_avx2(w2[j], xqv, xdj, ones16, a2);
                a3 = dotQ80BlockAcc_avx2(w3[j], xqv, xdj, ones16, a3);
            }
            float *o = &dst[(NnSize)s * outStride + r];
            o[0] = horizontalSum_avx2(a0);
            o[1] = horizontalSum_avx2(a1);
            o[2] = horizontalSum_avx2(a2);
            o[3] = horizontalSum_avx2(a3);
        }
    }
    for (; r < outEnd; r++) {
        const NnBlockQ80 *w0 = &wQ80[(NnSize)r * nb];
        for (NnUint s = 0u; s < nRows; s++) {
            const NnUint rb = rowIdx != nullptr ? rowIdx[s] : s;
            const NnBlockQ80 *xq = &xQ80Base[(NnSize)rb * nb];
            const float *xd = &xDBase[(NnSize)rb * nb];
            __m256 a0 = _mm256_setzero_ps();
            for (NnUint j = 0u; j < nb; j++) {
                const __m256i xqv = _mm256_loadu_si256((const __m256i *)xq[j].qs);
                a0 = dotQ80BlockAcc_avx2(w0[j], xqv, xd[j], ones16, a0);
            }
            dst[(NnSize)s * outStride + r] = horizontalSum_avx2(a0);
        }
    }
}
#endif

static void idxMatmulRows(float *dst, const float *const *inputs, NnUint nRows,
    const void *weight, bool weightF16, NnUint outStart, NnUint outEnd, NnUint outStride, NnUint dim) {
#if defined(__AVX2__) && defined(__F16C__)
    if (weightF16) {
        const std::uint16_t *w16 = (const std::uint16_t *)weight;
        NnUint r = outStart;
        for (; r + 4u <= outEnd; r += 4u) {
            const std::uint16_t *w0 = &w16[(NnSize)(r + 0u) * dim];
            const std::uint16_t *w1 = &w16[(NnSize)(r + 1u) * dim];
            const std::uint16_t *w2 = &w16[(NnSize)(r + 2u) * dim];
            const std::uint16_t *w3 = &w16[(NnSize)(r + 3u) * dim];
            for (NnUint s = 0u; s < nRows; s++) {
                const float *x = inputs[s];
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                NnUint i = 0u;
                for (; i + 8u <= dim; i += 8u) {
                    const __m256 xv = _mm256_loadu_ps(&x[i]);
                    a0 = _mm256_fmadd_ps(xv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&w0[i])), a0);
                    a1 = _mm256_fmadd_ps(xv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&w1[i])), a1);
                    a2 = _mm256_fmadd_ps(xv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&w2[i])), a2);
                    a3 = _mm256_fmadd_ps(xv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&w3[i])), a3);
                }
                float *o = &dst[(NnSize)s * outStride + r];
                o[0] = horizontalSum_avx2(a0);
                o[1] = horizontalSum_avx2(a1);
                o[2] = horizontalSum_avx2(a2);
                o[3] = horizontalSum_avx2(a3);
            }
        }
        for (; r < outEnd; r++) {
            const std::uint16_t *w0 = &w16[(NnSize)r * dim];
            for (NnUint s = 0u; s < nRows; s++) {
                const float *x = inputs[s];
                __m256 a0 = _mm256_setzero_ps();
                for (NnUint i = 0u; i + 8u <= dim; i += 8u)
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(&x[i]), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&w0[i])), a0);
                dst[(NnSize)s * outStride + r] = horizontalSum_avx2(a0);
            }
        }
        return;
    }
#endif
    (void)weightF16;
    const float *wf = (const float *)weight;
    for (NnUint r = outStart; r < outEnd; r++) {
        const float *w0 = &wf[(NnSize)r * dim];
        for (NnUint s = 0u; s < nRows; s++)
            dst[(NnSize)s * outStride + r] = dotProduct_F32(inputs[s], w0, dim);
    }
}

static inline void idxRmsNormRope(float *v, const float *normW, const float *ropePosCache,
    NnUint headDim, NnUint rotaryDim, float epsilon, float postScale) {
    float ss = 0.0f;
    for (NnUint i = 0u; i < headDim; i++) ss += v[i] * v[i];
    const float inv = 1.0f / sqrtf(ss / (float)headDim + epsilon);
    for (NnUint i = 0u; i < headDim; i++) v[i] = v[i] * inv * normW[i];
    const NnUint rotaryHalf = rotaryDim / 2u;
    for (NnUint i = 0u; i < rotaryHalf; i++) {
        const float x0 = v[i];
        const float x1 = v[rotaryHalf + i];
        const float c = ropePosCache[i];
        const float s = ropePosCache[rotaryHalf + i];
        v[i] = x0 * c - x1 * s;
        v[rotaryHalf + i] = x1 * c + x0 * s;
    }
    if (postScale != 1.0f) {
        for (NnUint i = 0u; i < headDim; i++) v[i] *= postScale;
    }
}

static void qwen4IndexerForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnQwen4IndexerOpConfig *config = (NnQwen4IndexerOpConfig *)context->opConfig;
    const NnUint dim = context->inputSize.x;
    const NnUint nHeads = config->nHeads;
    const NnUint headDim = config->headDim;
    const NnUint qDim = nHeads * headDim;
    const NnUint kpool = config->compressRatio;
    const NnUint nTopPools = config->topK / kpool;
    const NnUint ringSize = config->ringSize;
    const float *positions = (const float *)context->pipes[config->positionPipeIndex];
    const NnBufferConfig *ropeCfg = &context->bufferConfigs[config->ropeCacheBufferIndex];
    const float *ropeCache = (const float *)context->buffers[config->ropeCacheBufferIndex];
    float *kRawRing = (float *)context->buffers[config->kRawRingBufferIndex];
    NnByte *pooledKCache = context->buffers[config->pooledKCacheBufferIndex];

    const NnSize qElems = (NnSize)qDim * dim;
    const NnSize projElems = qElems + (NnSize)headDim * dim;
    const NnUint xNb = dim / Q80_BLOCK_SIZE;
    const NnUint hNb = headDim / Q80_BLOCK_SIZE;
    const void *qProjW = context->weight;
    const void *kProjW = context->weightQ80
        ? (const void *)((const NnBlockQ80 *)context->weight + (NnSize)qDim * xNb)
        : (context->weightF16
            ? (const void *)((const std::uint16_t *)context->weight + qElems)
            : (const void *)((const float *)context->weight + qElems));
    const float *qNormW = (const float *)context->weight + projElems;
    const float *kNormW = qNormW + headDim;

    NnUint posArr[256];
    const float *allInputs[256];
    const float *sparseInputs[256];
    NnUint sparseRow[256];
    NnUint sparseNPool[256];
    assert(batchSize <= 256u);
    NnUint nSparse = 0u;
    NnUint maxNPool = 0u;
    for (NnUint b = 0u; b < batchSize; b++) {
        const NnUint pos = (NnUint)positions[b];
        assert(pos < config->seqLen);
        posArr[b] = pos;
        allInputs[b] = (const float *)context->input[b];
        if (!config->kvOnly) {
            const NnUint np = (pos + 1u) / kpool;
            if (np > nTopPools) {
                sparseInputs[nSparse] = allInputs[b];
                sparseRow[nSparse] = b;
                sparseNPool[nSparse] = np;
                if (np > maxNPool) maxNPool = np;
                nSparse++;
            }
        }
    }

    if (nSparse == 0u) {
        bool anyPoolComplete = false;
        for (NnUint b = 0u; b < batchSize; b++) {
            if ((posArr[b] % kpool) == (kpool - 1u)) {
                anyPoolComplete = true;
                break;
            }
        }
        if (!anyPoolComplete) {
            SPLIT_THREADS(kStart, kEnd, headDim, nThreads, threadIndex);
            if (kEnd > kStart) {
#if defined(__AVX2__) && defined(__F16C__)
                if (context->weightQ80) {
                    NnBlockQ80 xqLocal[256];
                    float xdLocal[256];
                    assert(xNb <= 256u);
                    for (NnUint b = 0u; b < batchSize; b++) {
                        quantizeF32toQ80(allInputs[b], xqLocal, dim, 1u, 0u);
                        for (NnUint j = 0u; j < xNb; j++) xdLocal[j] = CONVERT_F16_TO_F32(xqLocal[j].d);
                        idxMatmulRows_Q80(&kRawRing[(NnSize)(posArr[b] % ringSize) * headDim],
                            xqLocal, xdLocal, nullptr, 1u, (const NnBlockQ80 *)kProjW, kStart, kEnd, headDim, xNb);
                    }
                } else
#endif
                {
                    for (NnUint b = 0u; b < batchSize; b++) {
                        const float *inp1[1] = { allInputs[b] };
                        idxMatmulRows(&kRawRing[(NnSize)(posArr[b] % ringSize) * headDim], inp1, 1u, kProjW, context->weightF16, kStart, kEnd, headDim, dim);
                    }
                }
            }
            if (threadIndex == 0u && !config->kvOnly) {
                for (NnUint b = 0u; b < batchSize; b++)
                    ((std::int32_t *)context->output[b])[0] = 0;
            }
            return;
        }
    }

#if defined(__AVX2__) && defined(__F16C__)
    if (context->weightQ80) {
        for (NnUint b = threadIndex; b < batchSize; b += nThreads) {
            NnBlockQ80 *xq = &gIdxXQ80[(NnSize)b * xNb];
            float *xd = &gIdxXD[(NnSize)b * xNb];
            quantizeF32toQ80(allInputs[b], xq, dim, 1u, 0u);
            for (NnUint j = 0u; j < xNb; j++) xd[j] = CONVERT_F16_TO_F32(xq[j].d);
        }
        gIdxBar.wait(nThreads);
        {
            SPLIT_THREADS(kStart, kEnd, headDim, nThreads, threadIndex);
            if (kEnd > kStart)
                idxMatmulRows_Q80(gIdxKRaw.data(), gIdxXQ80.data(), gIdxXD.data(), nullptr, batchSize,
                    (const NnBlockQ80 *)kProjW, kStart, kEnd, headDim, xNb);
        }
        if (nSparse > 0u) {
            SPLIT_THREADS(qStart, qEnd, qDim, nThreads, threadIndex);
            if (qEnd > qStart)
                idxMatmulRows_Q80(gIdxQ.data(), gIdxXQ80.data(), gIdxXD.data(), sparseRow, nSparse,
                    (const NnBlockQ80 *)qProjW, qStart, qEnd, qDim, xNb);
        }
    } else
#endif
    {
        {
            SPLIT_THREADS(kStart, kEnd, headDim, nThreads, threadIndex);
            if (kEnd > kStart)
                idxMatmulRows(gIdxKRaw.data(), allInputs, batchSize, kProjW, context->weightF16, kStart, kEnd, headDim, dim);
        }
        if (nSparse > 0u) {
            SPLIT_THREADS(qStart, qEnd, qDim, nThreads, threadIndex);
            if (qEnd > qStart)
                idxMatmulRows(gIdxQ.data(), sparseInputs, nSparse, qProjW, context->weightF16, qStart, qEnd, qDim, dim);
        }
    }

    gIdxBar.wait(nThreads);

    if (threadIndex == 0u) {
        const float invKpool = 1.0f / (float)kpool;
        float pooledTmp[512];
        for (NnUint b = 0u; b < batchSize; b++) {
            const NnUint pos = posArr[b];
            std::memcpy(&kRawRing[(NnSize)(pos % ringSize) * headDim], &gIdxKRaw[(NnSize)b * headDim], headDim * sizeof(float));
            if ((pos % kpool) == (kpool - 1u)) {
                const NnUint poolIdx = pos / kpool;
                const NnUint firstPos = poolIdx * kpool;
                std::memset(pooledTmp, 0, headDim * sizeof(float));
                for (NnUint m = 0u; m < kpool; m++) {
                    const float *src = &kRawRing[(NnSize)((firstPos + m) % ringSize) * headDim];
                    for (NnUint i = 0u; i < headDim; i++) pooledTmp[i] += src[i];
                }
                for (NnUint i = 0u; i < headDim; i++) pooledTmp[i] *= invKpool;
                idxRmsNormRope(pooledTmp, kNormW, &ropeCache[(NnSize)firstPos * ropeCfg->size.x],
                    headDim, config->rotaryDim, config->epsilon, 1.0f);
#if defined(__AVX2__) && defined(__F16C__)
                if (config->pooledF16 == 2u) {
                    NnBlockQ80 *dstQ = (NnBlockQ80 *)pooledKCache + (NnSize)poolIdx * hNb;
                    quantizeF32toQ80(pooledTmp, dstQ, headDim, 1u, 0u);
                } else if (config->pooledF16 == 1u) {
                    std::uint16_t *dst16 = (std::uint16_t *)pooledKCache + (NnSize)poolIdx * headDim;
                    for (NnUint i = 0u; i < headDim; i += 8u)
                        _mm_storeu_si128((__m128i *)&dst16[i], _mm256_cvtps_ph(_mm256_loadu_ps(&pooledTmp[i]), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                } else
#endif
                {
                    float *dst32 = (float *)pooledKCache + (NnSize)poolIdx * headDim;
                    std::memcpy(dst32, pooledTmp, headDim * sizeof(float));
                }
            }
            if (!config->kvOnly && ((pos + 1u) / kpool) <= nTopPools) {
                std::int32_t *outSel = (std::int32_t *)context->output[b];
                outSel[0] = 0;
            }
        }
    }

    if (nSparse == 0u)
        return;

    const float invSqrtDim = 1.0f / sqrtf((float)headDim);
    const NnUint totalQHeads = nSparse * nHeads;
    for (NnUint idx = threadIndex; idx < totalQHeads; idx += nThreads) {
        const NnUint s = idx / nHeads;
        const NnUint h = idx % nHeads;
        const NnUint pos = posArr[sparseRow[s]];
        float *qh = &gIdxQ[((NnSize)s * nHeads + h) * headDim];
        idxRmsNormRope(qh, qNormW, &ropeCache[(NnSize)pos * ropeCfg->size.x],
            headDim, config->rotaryDim, config->epsilon, invSqrtDim);
#if defined(__AVX2__) && defined(__F16C__)
        if (config->pooledF16 == 2u) {
            NnBlockQ80 *qq = &gIdxQQ80[(NnSize)idx * hNb];
            float *qd = &gIdxQD[(NnSize)idx * hNb];
            quantizeF32toQ80(qh, qq, headDim, 1u, 0u);
            for (NnUint j = 0u; j < hNb; j++) qd[j] = CONVERT_F16_TO_F32(qq[j].d);
        }
#endif
    }

    gIdxBar.wait(nThreads);

    {
        SPLIT_THREADS(pStart, pEnd, maxNPool, nThreads, threadIndex);
#if defined(__AVX2__) && defined(__F16C__)
        if (config->pooledF16 == 2u && nHeads == 4u && hNb == 4u) {
            const __m256i ones16 = _mm256_set1_epi16(1);
            const NnBlockQ80 *pkBase = (const NnBlockQ80 *)pooledKCache;
            for (NnUint p = pStart; p < pEnd; p++) {
                const NnBlockQ80 *kb = &pkBase[(NnSize)p * 4u];
                const __m256i k0 = _mm256_loadu_si256((const __m256i *)kb[0].qs);
                const __m256i k1 = _mm256_loadu_si256((const __m256i *)kb[1].qs);
                const __m256i k2 = _mm256_loadu_si256((const __m256i *)kb[2].qs);
                const __m256i k3 = _mm256_loadu_si256((const __m256i *)kb[3].qs);
                const __m256i ak0 = _mm256_sign_epi8(k0, k0);
                const __m256i ak1 = _mm256_sign_epi8(k1, k1);
                const __m256i ak2 = _mm256_sign_epi8(k2, k2);
                const __m256i ak3 = _mm256_sign_epi8(k3, k3);
                const float kd0 = CONVERT_F16_TO_F32(kb[0].d);
                const float kd1 = CONVERT_F16_TO_F32(kb[1].d);
                const float kd2 = CONVERT_F16_TO_F32(kb[2].d);
                const float kd3 = CONVERT_F16_TO_F32(kb[3].d);
                for (NnUint s = 0u; s < nSparse; s++) {
                    if (p >= sparseNPool[s]) continue;
                    float score = 0.0f;
                    const NnSize qHeadBase = (NnSize)s * 4u;
                    for (NnUint h = 0u; h < 4u; h++) {
                        const NnBlockQ80 *qb = &gIdxQQ80[(qHeadBase + h) * 4u];
                        const float *qd = &gIdxQD[(qHeadBase + h) * 4u];
                        const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ak0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)qb[0].qs), k0)), ones16);
                        const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ak1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)qb[1].qs), k1)), ones16);
                        const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ak2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)qb[2].qs), k2)), ones16);
                        const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ak3, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)qb[3].qs), k3)), ones16);
                        __m256 acc = _mm256_mul_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(kd0 * qd[0]));
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(kd1 * qd[1]), acc);
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_set1_ps(kd2 * qd[2]), acc);
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_set1_ps(kd3 * qd[3]), acc);
                        const float d = horizontalSum_avx2(acc);
                        if (d > 0.0f) score += d;
                    }
                    gIdxPoolScores[(NnSize)s * gIdxMaxPoolsCap + p] = IdxPoolScore{score, p};
                }
            }
        } else
#endif
        {
            float kTmp[512];
            for (NnUint p = pStart; p < pEnd; p++) {
                const float *kp = nullptr;
#if defined(__AVX2__) && defined(__F16C__)
                if (config->pooledF16 == 1u) {
                    const std::uint16_t *src16 = (const std::uint16_t *)pooledKCache + (NnSize)p * headDim;
                    for (NnUint i = 0u; i < headDim; i += 8u)
                        _mm256_storeu_ps(&kTmp[i], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&src16[i])));
                    kp = kTmp;
                } else
#endif
                {
                    kp = (const float *)pooledKCache + (NnSize)p * headDim;
                }
                for (NnUint s = 0u; s < nSparse; s++) {
                    if (p >= sparseNPool[s]) continue;
                    const float *qs = &gIdxQ[(NnSize)s * qDim];
                    float score = 0.0f;
#if defined(__AVX2__)
                    if (nHeads == 4u && headDim % 16u == 0u) {
                        const float *q0 = qs;
                        const float *q1 = qs + headDim;
                        const float *q2 = qs + 2u * headDim;
                        const float *q3 = qs + 3u * headDim;
                        __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
                        __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
                        __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
                        __m256 a3 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
                        for (NnUint i = 0u; i < headDim; i += 16u) {
                            const __m256 ka = _mm256_loadu_ps(&kp[i]);
                            const __m256 kb = _mm256_loadu_ps(&kp[i + 8u]);
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(&q0[i]), ka, a0);
                            b0 = _mm256_fmadd_ps(_mm256_loadu_ps(&q0[i + 8u]), kb, b0);
                            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(&q1[i]), ka, a1);
                            b1 = _mm256_fmadd_ps(_mm256_loadu_ps(&q1[i + 8u]), kb, b1);
                            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(&q2[i]), ka, a2);
                            b2 = _mm256_fmadd_ps(_mm256_loadu_ps(&q2[i + 8u]), kb, b2);
                            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(&q3[i]), ka, a3);
                            b3 = _mm256_fmadd_ps(_mm256_loadu_ps(&q3[i + 8u]), kb, b3);
                        }
                        const float d0 = horizontalSum_avx2(_mm256_add_ps(a0, b0));
                        const float d1 = horizontalSum_avx2(_mm256_add_ps(a1, b1));
                        const float d2 = horizontalSum_avx2(_mm256_add_ps(a2, b2));
                        const float d3 = horizontalSum_avx2(_mm256_add_ps(a3, b3));
                        score = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f)
                              + (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
                    } else
#endif
                    {
                        for (NnUint h = 0u; h < nHeads; h++) {
                            const float d = dotProduct_F32(&qs[h * headDim], kp, headDim);
                            if (d > 0.0f) score += d;
                        }
                    }
                    gIdxPoolScores[(NnSize)s * gIdxMaxPoolsCap + p] = IdxPoolScore{score, p};
                }
            }
        }
    }

    gIdxBar.wait(nThreads);

    for (NnUint s = threadIndex; s < nSparse; s += nThreads) {
        const NnUint b = sparseRow[s];
        const NnUint pos = posArr[b];
        const NnUint np = sparseNPool[s];
        IdxPoolScore *arr = &gIdxPoolScores[(NnSize)s * gIdxMaxPoolsCap];
        std::nth_element(arr, arr + nTopPools, arr + np, [](const IdxPoolScore &a, const IdxPoolScore &bItem) {
            return a.s > bItem.s || (a.s == bItem.s && a.p < bItem.p);
        });
        std::sort(arr, arr + nTopPools, [](const IdxPoolScore &a, const IdxPoolScore &bItem) {
            return a.p < bItem.p;
        });

        std::int32_t *outSel = (std::int32_t *)context->output[b];
        const NnUint nTail = (pos + 1u) % kpool;
        outSel[0] = (std::int32_t)(nTopPools * kpool + nTail);
        NnUint k = 1u;
        for (NnUint i = 0u; i < nTopPools; i++) {
            const NnUint base = arr[i].p * kpool;
            for (NnUint m = 0u; m < kpool; m++)
                outSel[k++] = (std::int32_t)(base + m);
        }
        const NnUint tailBase = np * kpool;
        for (NnUint m = 0u; m < nTail; m++)
            outSel[k++] = (std::int32_t)(tailBase + m);
    }
}


// ---- Qwen4 ops: hyper-connections, n-gram embeddings, PLE ----

// Grouped RMS norm: every stream is normalized on its own, the weight covers all streams.
static void hcNormForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnHcNormOpConfig *config = (NnHcNormOpConfig *)context->opConfig;
    const float *weight = (float *)context->weight;
    const NnUint dim = context->inputSize.x / config->nStreams;
    SPLIT_THREADS(start, end, config->nStreams, nThreads, threadIndex);
    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const float *input = (float *)context->input[batchIndex];
        float *output = (float *)context->output[batchIndex];
        for (NnUint c = start; c < end; c++) {
            const float *in = &input[c * dim];
            const float *w = &weight[c * dim];
            float *out = &output[c * dim];
            const float inv = invRms_F32(in, dim, config->epsilon);
            for (NnUint i = 0u; i < dim; i++)
                out[i] = in[i] * inv * w[i];
        }
    }
}

static void initHcNormForward(NnCpuOpContext *context) {
    const NnHcNormOpConfig *config = (NnHcNormOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->weightSize.x, context->inputSize.x);
    ASSERT_EQ(context->inputSize.x % config->nStreams, 0u);
}

static void scaleSiluForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnScaleSiluOpConfig *config = (NnScaleSiluOpConfig *)context->opConfig;
#if defined(__AVX2__)
    if (context->inputSize.x % 8u == 0u) {
        SPLIT_THREADS(gStart, gEnd, context->inputSize.x / 8u, nThreads, threadIndex);
        const __m256 vScale = _mm256_set1_ps(config->scale);
        const __m256 ones = _mm256_set1_ps(1.0f);
        const __m256 zero = _mm256_setzero_ps();
        for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
            const float *input = (float *)context->input[batchIndex];
            float *output = (float *)context->output[batchIndex];
            for (NnUint i = gStart * 8u; i < gEnd * 8u; i += 8u) {
                const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(&input[i]), vScale);
                const __m256 denom = _mm256_add_ps(ones, expf_avx2(_mm256_sub_ps(zero, v)));
                _mm256_storeu_ps(&output[i], _mm256_div_ps(v, denom));
            }
        }
        return;
    }
#endif
    SPLIT_THREADS(start, end, context->inputSize.x, nThreads, threadIndex);
    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const float *input = (float *)context->input[batchIndex];
        float *output = (float *)context->output[batchIndex];
        for (NnUint i = start; i < end; i++) {
            const float v = input[i] * config->scale;
            output[i] = v * sigmoid_F32(v);
        }
    }
}

static void sigmoidForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    SPLIT_THREADS(start, end, context->inputSize.x, nThreads, threadIndex);
    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const float *input = (float *)context->input[batchIndex];
        float *output = (float *)context->output[batchIndex];
        for (NnUint i = start; i < end; i++)
            output[i] = sigmoid_F32(input[i]);
    }
}

// mixed[i] = mean over streams of xn[c][i] * sigmoid(gate[c][i])
static void hcMixForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnHcMixOpConfig *config = (NnHcMixOpConfig *)context->opConfig;
    const float *gates = (float *)context->buffers[config->gateBufferIndex];
    const NnUint dim = context->outputSize.x;
    const NnUint hcDim = context->inputSize.x;
    const float scale = 1.0f / (float)config->nStreams;
#if defined(__AVX2__)
    if (dim % 8u == 0u) {
        // threads take whole groups of 8, so the result does not depend on the thread count
        SPLIT_THREADS(groupStart, groupEnd, dim / 8u, nThreads, threadIndex);
        const __m256 ones = _mm256_set1_ps(1.0f);
        const __m256 zero = _mm256_setzero_ps();
        const __m256 vScale = _mm256_set1_ps(scale);
        for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
            const float *xn = (float *)context->input[batchIndex];
            const float *gate = &gates[(NnSize)batchIndex * hcDim];
            float *output = (float *)context->output[batchIndex];
            for (NnUint i = groupStart * 8u; i < groupEnd * 8u; i += 8u) {
                __m256 sum = zero;
                for (NnUint c = 0u; c < config->nStreams; c++) {
                    const __m256 g = _mm256_loadu_ps(&gate[c * dim + i]);
                    const __m256 denominator = _mm256_add_ps(ones, expf_avx2(_mm256_sub_ps(zero, g)));
                    sum = _mm256_add_ps(sum, _mm256_div_ps(_mm256_loadu_ps(&xn[c * dim + i]), denominator));
                }
                _mm256_storeu_ps(&output[i], _mm256_mul_ps(sum, vScale));
            }
        }
        return;
    }
#endif
    SPLIT_THREADS(start, end, dim, nThreads, threadIndex);
    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const float *xn = (float *)context->input[batchIndex];
        const float *gate = &gates[(NnSize)batchIndex * hcDim];
        float *output = (float *)context->output[batchIndex];
        for (NnUint i = start; i < end; i++) {
            float sum = 0.0f;
            for (NnUint c = 0u; c < config->nStreams; c++)
                sum += xn[c * dim + i] * sigmoid_F32(gate[c * dim + i]);
            output[i] = sum * scale;
        }
    }
}

static void initHcMixForward(NnCpuOpContext *context) {
    const NnHcMixOpConfig *config = (NnHcMixOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, context->outputSize.x * config->nStreams);
    ASSERT_EQ(context->bufferConfigs[config->gateBufferIndex].size.x, context->inputSize.x);
}

static void initHcCombineForward(NnCpuOpContext *context) {
    const NnHcCombineOpConfig *config = (NnHcCombineOpConfig *)context->opConfig;
    ASSERT_EQ(context->outputSize.x % config->nStreams, 0u);
    ASSERT_EQ(context->inputSize.x % (context->outputSize.x / config->nStreams), 0u);
    ASSERT_EQ(context->outputSize.floatType, F_32);
}

// res[c] += blockOut * 2 * sigmoid(inject[c] * injectScale); blockOut is the sum of the node slices of the input.
// With isInit every stream becomes a copy of the input.
static void hcCombineForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnHcCombineOpConfig *config = (NnHcCombineOpConfig *)context->opConfig;
    const NnUint dim = context->outputSize.x / config->nStreams;
    const NnUint nSlices = context->inputSize.x / dim;
    const float *injects = config->isInit ? nullptr : (float *)context->buffers[config->injectBufferIndex];
    const NnUint injectSize = config->isInit ? 0u : context->bufferConfigs[config->injectBufferIndex].size.x;
    SPLIT_THREADS(start, end, dim, nThreads, threadIndex);
    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const float *input = (float *)context->input[batchIndex];
        float *output = (float *)context->output[batchIndex];
        float w[NN_HC_MAX_STREAMS];
        for (NnUint c = 0u; c < config->nStreams; c++)
            w[c] = config->isInit ? 0.0f : 2.0f * sigmoid_F32(injects[batchIndex * injectSize + c] * config->injectScale);
        for (NnUint i = start; i < end; i++) {
            float v = 0.0f;
            for (NnUint s = 0u; s < nSlices; s++)
                v += input[s * dim + i];
            for (NnUint c = 0u; c < config->nStreams; c++) {
                if (config->isInit) output[c * dim + i] = v;
                else output[c * dim + i] += v * w[c];
            }
        }
    }
}

#if defined(__AVX2__) && defined(__F16C__)
static inline void quantize4YmmToQ80_avx2(__m256 v0, __m256 v1, __m256 v2, __m256 v3, NnBlockQ80 *outBlk) {
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    __m256 maxAbs = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, absMask), _mm256_and_ps(v1, absMask)),
                                  _mm256_max_ps(_mm256_and_ps(v2, absMask), _mm256_and_ps(v3, absMask)));
    __m128 m128 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(1, 1, 1, 1)));
    const float dScale = _mm_cvtss_f32(m128) / 127.0f;
    const float id = (dScale != 0.0f) ? 1.0f / dScale : 0.0f;
    outBlk->d = CONVERT_F32_TO_F16(dScale);
    const __m256 idVec = _mm256_set1_ps(id);
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    _mm256_storeu_si256((__m256i *)outBlk->qs, _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3)), perm));
}
#endif

static bool qwen4FusedHcNormCast_F32_Q80(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
#if defined(__AVX2__) && defined(__F16C__)
    const NnCpuOpContext &cn = contexts[0];
    const NnCpuOpContext &cc = contexts[1];
    if (cn.inputSize.floatType != F_32 || cn.outputSize.floatType != F_32 || cc.outputSize.floatType != F_Q80) return false;
    if (cn.input[0] == cn.output[0] || cc.input[0] != cn.output[0] || cc.outputSize.x != cn.outputSize.x) return false;
    const NnHcNormOpConfig *cfg = (const NnHcNormOpConfig *)cn.opConfig;
    if (cfg->nStreams == 0u || cfg->nStreams > NN_HC_MAX_STREAMS) return false;
    const NnUint dim = cn.inputSize.x / cfg->nStreams;
    if (dim % Q80_BLOCK_SIZE != 0u) return false;
    const NnUint blocksPerStream = dim / Q80_BLOCK_SIZE;
    const NnUint totalBlocks = cfg->nStreams * blocksPerStream;
    SPLIT_THREADS(bStart, bEnd, totalBlocks, nThreads, threadIndex);
    if (bStart >= bEnd) return true;
    const float *weight = (const float *)cn.weight;
    const NnUint cFirst = bStart / blocksPerStream;
    const NnUint cLast = (bEnd - 1u) / blocksPerStream;
    for (NnUint y = 0u; y < batchSize; y++) {
        const float *input = (const float *)cn.input[y];
        float *outF = (float *)cn.output[y];
        NnBlockQ80 *outQ = (NnBlockQ80 *)cc.output[y];
        float invs[NN_HC_MAX_STREAMS];
        for (NnUint c = cFirst; c <= cLast; c++)
            invs[c] = invRms_F32(&input[c * dim], dim, cfg->epsilon);
        for (NnUint b = bStart; b < bEnd; b++) {
            const NnUint c = b / blocksPerStream;
            const NnUint off = b * Q80_BLOCK_SIZE;
            const __m256 vInv = _mm256_set1_ps(invs[c]);
            const __m256 v0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(&input[off]), vInv), _mm256_loadu_ps(&weight[off]));
            const __m256 v1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(&input[off + 8u]), vInv), _mm256_loadu_ps(&weight[off + 8u]));
            const __m256 v2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(&input[off + 16u]), vInv), _mm256_loadu_ps(&weight[off + 16u]));
            const __m256 v3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(&input[off + 24u]), vInv), _mm256_loadu_ps(&weight[off + 24u]));
            _mm256_storeu_ps(&outF[off], v0); _mm256_storeu_ps(&outF[off + 8u], v1);
            _mm256_storeu_ps(&outF[off + 16u], v2); _mm256_storeu_ps(&outF[off + 24u], v3);
            quantize4YmmToQ80_avx2(v0, v1, v2, v3, &outQ[b]);
        }
    }
    return true;
#else
    (void)contexts; (void)nThreads; (void)threadIndex; (void)batchSize;
    return false;
#endif
}

static bool qwen4FusedHcMixCast_F32_Q80(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
#if defined(__AVX2__) && defined(__F16C__)
    const NnCpuOpContext &cm = contexts[0];
    const NnCpuOpContext &cc = contexts[1];
    if (cm.inputSize.floatType != F_32 || cm.outputSize.floatType != F_32 || cc.outputSize.floatType != F_Q80) return false;
    if (cc.input[0] != cm.output[0] || cc.outputSize.x != cm.outputSize.x) return false;
    const NnUint dim = cm.outputSize.x;
    if (dim % Q80_BLOCK_SIZE != 0u) return false;
    const NnHcMixOpConfig *cfg = (const NnHcMixOpConfig *)cm.opConfig;
    const float *gates = (const float *)cm.buffers[cfg->gateBufferIndex];
    const NnUint hcDim = cm.inputSize.x;
    const NnUint nBlocks = dim / Q80_BLOCK_SIZE;
    SPLIT_THREADS(bStart, bEnd, nBlocks, nThreads, threadIndex);
    if (bStart >= bEnd) return true;
    const __m256 ones = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 vScale = _mm256_set1_ps(1.0f / (float)cfg->nStreams);
    for (NnUint y = 0u; y < batchSize; y++) {
        const float *xn = (const float *)cm.input[y];
        const float *gate = &gates[(NnSize)y * hcDim];
        float *outF = (float *)cm.output[y];
        NnBlockQ80 *outQ = (NnBlockQ80 *)cc.output[y];
        for (NnUint b = bStart; b < bEnd; b++) {
            const NnUint base = b * Q80_BLOCK_SIZE;
            __m256 vs[4] = {zero, zero, zero, zero};
            for (NnUint c = 0u; c < cfg->nStreams; c++) {
                const NnUint off = c * dim + base;
                for (NnUint t = 0u; t < 4u; t++) {
                    const __m256 g = _mm256_loadu_ps(&gate[off + t * 8u]);
                    const __m256 denom = _mm256_add_ps(ones, expf_avx2(_mm256_sub_ps(zero, g)));
                    vs[t] = _mm256_add_ps(vs[t], _mm256_div_ps(_mm256_loadu_ps(&xn[off + t * 8u]), denom));
                }
            }
            const __m256 v0 = _mm256_mul_ps(vs[0], vScale);
            const __m256 v1 = _mm256_mul_ps(vs[1], vScale);
            const __m256 v2 = _mm256_mul_ps(vs[2], vScale);
            const __m256 v3 = _mm256_mul_ps(vs[3], vScale);
            _mm256_storeu_ps(&outF[base], v0); _mm256_storeu_ps(&outF[base + 8u], v1);
            _mm256_storeu_ps(&outF[base + 16u], v2); _mm256_storeu_ps(&outF[base + 24u], v3);
            quantize4YmmToQ80_avx2(v0, v1, v2, v3, &outQ[b]);
        }
    }
    return true;
#else
    (void)contexts; (void)nThreads; (void)threadIndex; (void)batchSize;
    return false;
#endif
}

static bool qwen4FusedMoeMergeAddCast_F32_Q80(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
#if defined(__AVX2__) && defined(__F16C__)
    const NnCpuOpContext &cs = contexts[0];
    const NnCpuOpContext &ca = contexts[1];
    const NnCpuOpContext &cc = contexts[2];
    if (cs.inputSize.floatType != F_32 || cs.outputSize.floatType != F_32 || cs.outputSize.z != 1u) return false;
    if (ca.inputSize.floatType != F_32 || ca.outputSize.floatType != F_32 || ca.output[0] != cs.output[0]) return false;
    if (cc.input[0] != cs.output[0] || cc.outputSize.floatType != F_Q80) return false;
    const NnUint dim = cs.outputSize.x;
    if (ca.inputSize.x != dim || cc.outputSize.x != dim || dim % Q80_BLOCK_SIZE != 0u) return false;
    const NnMergeSumOpCodeConfig *cfg = (const NnMergeSumOpCodeConfig *)cs.opConfig;
    const float *scales = cfg->fusedScaleBufferIndexPlus1 > 0u ? (const float *)cs.buffers[cfg->fusedScaleBufferIndexPlus1 - 1u] : nullptr;
    const NnUint nZ = cs.inputSize.z;
    const NnUint nBlocks = dim / Q80_BLOCK_SIZE;
    SPLIT_THREADS(bStart, bEnd, nBlocks, nThreads, threadIndex);
    if (bStart >= bEnd) return true;
    for (NnUint y = 0u; y < batchSize; y++) {
        const float *addIn = (const float *)ca.input[y];
        float *outF = (float *)cs.output[y];
        NnBlockQ80 *outQ = (NnBlockQ80 *)cc.output[y];
        for (NnUint b = bStart; b < bEnd; b++) {
            const NnUint off = b * Q80_BLOCK_SIZE;
            __m256 v0 = _mm256_loadu_ps(&addIn[off]);
            __m256 v1 = _mm256_loadu_ps(&addIn[off + 8u]);
            __m256 v2 = _mm256_loadu_ps(&addIn[off + 16u]);
            __m256 v3 = _mm256_loadu_ps(&addIn[off + 24u]);
            for (NnUint z = 0u; z < nZ; z++) {
                const float *inZ = (const float *)cs.input[z * cs.nBatches + y];
                if (scales != nullptr) {
                    const __m256 sc = _mm256_set1_ps(scales[z * cs.nBatches + y]);
                    v0 = _mm256_fmadd_ps(_mm256_loadu_ps(&inZ[off]), sc, v0);
                    v1 = _mm256_fmadd_ps(_mm256_loadu_ps(&inZ[off + 8u]), sc, v1);
                    v2 = _mm256_fmadd_ps(_mm256_loadu_ps(&inZ[off + 16u]), sc, v2);
                    v3 = _mm256_fmadd_ps(_mm256_loadu_ps(&inZ[off + 24u]), sc, v3);
                } else {
                    v0 = _mm256_add_ps(v0, _mm256_loadu_ps(&inZ[off]));
                    v1 = _mm256_add_ps(v1, _mm256_loadu_ps(&inZ[off + 8u]));
                    v2 = _mm256_add_ps(v2, _mm256_loadu_ps(&inZ[off + 16u]));
                    v3 = _mm256_add_ps(v3, _mm256_loadu_ps(&inZ[off + 24u]));
                }
            }
            _mm256_storeu_ps(&outF[off], v0); _mm256_storeu_ps(&outF[off + 8u], v1);
            _mm256_storeu_ps(&outF[off + 16u], v2); _mm256_storeu_ps(&outF[off + 24u], v3);
            quantize4YmmToQ80_avx2(v0, v1, v2, v3, &outQ[b]);
        }
    }
    return true;
#else
    (void)contexts; (void)nThreads; (void)threadIndex; (void)batchSize;
    return false;
#endif
}

static void hcCombineForward_Q80_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnHcCombineOpConfig *config = (NnHcCombineOpConfig *)context->opConfig;
    const NnUint dim = context->outputSize.x / config->nStreams;
    const NnUint nSlices = context->inputSize.x / dim;
    const NnUint nBlocks = dim / Q80_BLOCK_SIZE;
    const float *injects = config->isInit ? nullptr : (float *)context->buffers[config->injectBufferIndex];
    const NnUint injectSize = config->isInit ? 0u : context->bufferConfigs[config->injectBufferIndex].size.x;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);
    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const NnBlockQ80 *input = (NnBlockQ80 *)context->input[batchIndex];
        float *output = (float *)context->output[batchIndex];
        float w[NN_HC_MAX_STREAMS];
        for (NnUint c = 0u; c < config->nStreams; c++)
            w[c] = config->isInit ? 0.0f : 2.0f * sigmoid_F32(injects[batchIndex * injectSize + c] * config->injectScale);
#if defined(__AVX2__) && defined(__F16C__)
        for (NnUint b = start; b < end; b++) {
            __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
            __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
            for (NnUint s = 0u; s < nSlices; s++) {
                const NnBlockQ80 *block = &input[s * nBlocks + b];
                if (block->d == 0) continue;
                const __m256 vd = _mm256_set1_ps(CONVERT_F16_TO_F32(block->d));
                const __m128i lo16 = _mm_loadu_si128((const __m128i *)block->qs);
                const __m128i hi16 = _mm_loadu_si128((const __m128i *)(block->qs + 16));
                v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)), vd, v0);
                v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))), vd, v1);
                v2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)), vd, v2);
                v3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))), vd, v3);
            }
            for (NnUint c = 0u; c < config->nStreams; c++) {
                float *out = &output[c * dim + b * Q80_BLOCK_SIZE];
                if (config->isInit) {
                    _mm256_storeu_ps(out, v0); _mm256_storeu_ps(out + 8, v1);
                    _mm256_storeu_ps(out + 16, v2); _mm256_storeu_ps(out + 24, v3);
                } else {
                    const __m256 vw = _mm256_set1_ps(w[c]);
                    _mm256_storeu_ps(out, _mm256_fmadd_ps(v0, vw, _mm256_loadu_ps(out)));
                    _mm256_storeu_ps(out + 8, _mm256_fmadd_ps(v1, vw, _mm256_loadu_ps(out + 8)));
                    _mm256_storeu_ps(out + 16, _mm256_fmadd_ps(v2, vw, _mm256_loadu_ps(out + 16)));
                    _mm256_storeu_ps(out + 24, _mm256_fmadd_ps(v3, vw, _mm256_loadu_ps(out + 24)));
                }
            }
        }
#else
        for (NnUint b = start; b < end; b++) {
            float v[Q80_BLOCK_SIZE];
            for (NnUint j = 0u; j < Q80_BLOCK_SIZE; j++)
                v[j] = 0.0f;
            for (NnUint s = 0u; s < nSlices; s++) {
                const NnBlockQ80 *block = &input[s * nBlocks + b];
                const float d = CONVERT_F16_TO_F32(block->d);
                for (NnUint j = 0u; j < Q80_BLOCK_SIZE; j++)
                    v[j] += d * (float)block->qs[j];
            }
            for (NnUint c = 0u; c < config->nStreams; c++) {
                float *out = &output[c * dim + b * Q80_BLOCK_SIZE];
                for (NnUint j = 0u; j < Q80_BLOCK_SIZE; j++) {
                    if (config->isInit) out[j] = v[j];
                    else out[j] += v[j] * w[c];
                }
            }
        }
#endif
    }
}

static void initNgramEmbedForward(NnCpuOpContext *context) {
    const NnNgramEmbedOpConfig *config = (NnNgramEmbedOpConfig *)context->opConfig;
    const NnUint nHeads = (config->nGram - 1u) * config->headsPerGram;
    assert(config->nGram >= 2u && config->nGram <= NN_NGRAM_MAX_GRAM);
    assert(nHeads <= NN_NGRAM_MAX_HEADS);
    ASSERT_EQ(context->weightSize.floatType, F_Q40);
    ASSERT_EQ(context->weightSize.x, config->headDim);
    ASSERT_EQ(config->headDim % Q40_BLOCK_SIZE, 0u);
    ASSERT_EQ(context->outputSize.x, nHeads * config->headDim);
    ASSERT_EQ(context->outputSize.floatType, F_32);
}

// N-gram hash embedding: for n in 2..nGram, hash the last n tokens and gather headsPerGram rows of a Q40 table.
//   mixed_n = (t[p] * m[0]) ^ ... ^ (t[p-n+1] * m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// A missing predecessor or an EOS in the window cuts the context: everything from there back reads as EOS.
// Tokens are remembered by position, so the op works across batches and when positions are replayed.
static void ngramEmbedForward_F32_Q40_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    if (threadIndex != 0u)
        return;
    const NnNgramEmbedOpConfig *config = (NnNgramEmbedOpConfig *)context->opConfig;
    const float *positions = (float *)context->pipes[config->positionPipeIndex];
    float *history = (float *)context->buffers[config->historyBufferIndex];
    const NnUint historySize = context->bufferConfigs[config->historyBufferIndex].size.x;
    const NnBlockQ40 *table = (const NnBlockQ40 *)context->weight;
    const NnUint blocksPerRow = config->headDim / Q40_BLOCK_SIZE;

    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const NnUint position = floatToUintInRange(
            positions[batchIndex], 0u, historySize, "NGRAM_EMBED position must be inside the context");
        const float tokenValue = *(float *)context->input[batchIndex];
        history[position] = tokenValue;
        float *output = (float *)context->output[batchIndex];

        std::uint64_t ctx[NN_NGRAM_MAX_GRAM];
        ctx[0] = (std::uint64_t)tokenValue;
        bool cut = false;
        for (NnUint s = 1u; s < config->nGram; s++) {
            if (!cut) {
                if (position < s) cut = true;
                else {
                    const std::uint64_t t = (std::uint64_t)history[position - s];
                    if (t == config->eosToken) cut = true;
                    else ctx[s] = t;
                }
            }
            if (cut) ctx[s] = config->eosToken;
        }

        for (NnUint n = 2u; n <= config->nGram; n++) {
            std::uint64_t mixed = ctx[0] * config->multipliers[0];
            for (NnUint j = 1u; j < n; j++)
                mixed ^= ctx[j] * config->multipliers[j];
            for (NnUint g = 0u; g < config->headsPerGram; g++) {
                const NnUint head = (n - 2u) * config->headsPerGram + g;
                const std::uint64_t row = mixed % config->vocabSizes[head] + config->offsets[head];
                const NnBlockQ40 *blocks = &table[row * blocksPerRow];
                float *out = &output[head * config->headDim];
                for (NnUint b = 0u; b < blocksPerRow; b++) {
                    const float d = CONVERT_F16_TO_F32(blocks[b].d);
                    for (NnUint j = 0u; j < Q40_BLOCK_SIZE / 2u; j++) {
                        const std::uint8_t q = blocks[b].qs[j];
                        out[b * Q40_BLOCK_SIZE + j] = (float)((int)(q & 0x0F) - 8) * d;
                        out[b * Q40_BLOCK_SIZE + j + Q40_BLOCK_SIZE / 2u] = (float)((int)(q >> 4) - 8) * d;
                    }
                }
            }
        }
    }
}

static void initPleGateForward(NnCpuOpContext *context) {
    const NnPleGateOpConfig *config = (NnPleGateOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->bufferConfigs[config->queryBufferIndex].size.x, context->inputSize.x);
    ASSERT_EQ(context->bufferConfigs[config->valueBufferIndex].size.x * config->nStreams, context->inputSize.x);
}

// Per stream: s = sum(key * query) / sqrt(dim); gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6))); out = value * gate
static void pleGateForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnPleGateOpConfig *config = (NnPleGateOpConfig *)context->opConfig;
    const NnUint hcDim = context->inputSize.x;
    const NnUint dim = hcDim / config->nStreams;
    const float *queries = (float *)context->buffers[config->queryBufferIndex];
    const float *values = (float *)context->buffers[config->valueBufferIndex];
    const float scale = 1.0f / sqrtf((float)dim);
    SPLIT_THREADS(start, end, config->nStreams, nThreads, threadIndex);
    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const float *key = (float *)context->input[batchIndex];
        const float *query = &queries[(NnSize)batchIndex * hcDim];
        const float *value = &values[(NnSize)batchIndex * dim];
        float *output = (float *)context->output[batchIndex];
        for (NnUint c = start; c < end; c++) {
            float s = 0.0f;
            for (NnUint i = 0u; i < dim; i++)
                s += key[c * dim + i] * query[c * dim + i];
            s *= scale;
            const float mag = sqrtf(std::max(fabsf(s), 1e-6f));
            const float gate = sigmoid_F32(s > 0.0f ? mag : (s < 0.0f ? -mag : 0.0f));
            for (NnUint i = 0u; i < dim; i++)
                output[c * dim + i] = value[i] * gate;
        }
    }
}

static void initDilatedConv1dForward(NnCpuOpContext *context) {
    const NnDilatedConv1DOpConfig *config = (NnDilatedConv1DOpConfig *)context->opConfig;
    const NnBufferConfig *stateConfig = &context->bufferConfigs[config->stateBufferIndex];
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->weightSize.floatType, F_32);
    ASSERT_EQ(context->weightSize.x, config->kernelSize);
    ASSERT_EQ(context->weightSize.y, context->inputSize.x);
    assert(stateConfig->size.x >= (config->kernelSize - 1u) * config->dilation + 1u);
    ASSERT_EQ(stateConfig->size.y, context->inputSize.x);
}

// Depthwise causal convolution with dilation: out[c, t] = sum_k w[c][k] * x[c, t - (K-1-k) * dilation]
// The inputs of the last (K-1) * dilation + 1 positions are kept in a ring; positions before 0 read as zero.
static void dilatedConv1dForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnDilatedConv1DOpConfig *config = (NnDilatedConv1DOpConfig *)context->opConfig;
    const float *positions = (float *)context->pipes[config->positionPipeIndex];
    float *state = (float *)context->buffers[config->stateBufferIndex];
    const float *weight = (float *)context->weight;
    const NnUint ring = context->bufferConfigs[config->stateBufferIndex].size.x; // longer than the reach: replay
    SPLIT_THREADS(start, end, context->inputSize.x, nThreads, threadIndex);
    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const NnUint position = floatToUintInRange(
            positions[batchIndex], 0u, UINT32_MAX, "DILATED_CONV1D position must be a non-negative integer");
        const float *input = (float *)context->input[batchIndex];
        float *output = (float *)context->output[batchIndex];
        for (NnUint c = start; c < end; c++) {
            float *channelState = &state[c * ring];
            const float *w = &weight[c * config->kernelSize];
            channelState[position % ring] = input[c];
            float value = 0.0f;
            for (NnUint k = 0u; k < config->kernelSize; k++) {
                const NnUint lag = (config->kernelSize - 1u - k) * config->dilation;
                if (position >= lag)
                    value += w[k] * channelState[(position - lag) % ring];
            }
            output[c] = config->applySilu == 1u ? value * sigmoid_F32(value) : value;
        }
    }
}

// Wide residuals of the last positions, by position (see NN_HC_HISTORY_*). Batch rows are consecutive positions.
static void hcHistoryForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    if (threadIndex != 0u) return;
    const NnHcHistoryOpConfig *config = (NnHcHistoryOpConfig *)context->opConfig;
    const float *positions = (float *)context->pipes[config->positionPipeIndex];
    float *ring = (float *)context->buffers[config->ringBufferIndex];
    const NnUint nSlots = context->bufferConfigs[config->ringBufferIndex].size.y;
    const NnUint width = context->outputSize.x;
    const NnSize nBytes = width * sizeof(float);
    if (config->mode != NN_HC_HISTORY_STORE) {
        for (NnUint b = 0u; b < batchSize; b++) {
            const NnUint position = (NnUint)positions[b];
            float *output = (float *)context->output[b];
            if (position == 0u)
                std::memset(output, 0, nBytes);
            else if (b == 0u || config->mode == NN_HC_HISTORY_LOAD)
                std::memcpy(output, &ring[(NnSize)((position - 1u) % nSlots) * width], nBytes);
            else
                std::memcpy(output, context->input[b - 1u], nBytes);
        }
    }
    if (config->mode != NN_HC_HISTORY_LOAD) {
        for (NnUint b = 0u; b < batchSize; b++)
            std::memcpy(&ring[(NnSize)((NnUint)positions[b] % nSlots) * width], context->input[b], nBytes);
    }
}

static void initHcHistoryForward(NnCpuOpContext *context) {
    const NnHcHistoryOpConfig *config = (NnHcHistoryOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->bufferConfigs[config->ringBufferIndex].size.x, context->inputSize.x);
    assert(config->mode <= NN_HC_HISTORY_STORE);
}

// out[stream][batch] = [input[batch], streams[batch][stream]]
static void hcPairForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    if (threadIndex != 0u) return;
    const NnHcPairOpConfig *config = (NnHcPairOpConfig *)context->opConfig;
    const NnUint dim = context->inputSize.x;
    const float *streams = (float *)context->buffers[config->streamsBufferIndex];
    const NnUint streamsWidth = config->nStreams * dim;
    for (NnUint b = 0u; b < batchSize; b++) {
        for (NnUint c = 0u; c < config->nStreams; c++) {
            float *output = (float *)context->output[c * context->outputSize.y + b];
            std::memcpy(output, context->input[b], dim * sizeof(float));
            std::memcpy(&output[dim], &streams[(NnSize)b * streamsWidth + c * dim], dim * sizeof(float));
        }
    }
}

static void initHcPairForward(NnCpuOpContext *context) {
    const NnHcPairOpConfig *config = (NnHcPairOpConfig *)context->opConfig;
    ASSERT_EQ(context->outputSize.x, 2u * context->inputSize.x);
    ASSERT_EQ(context->outputSize.z, config->nStreams);
    ASSERT_EQ(context->bufferConfigs[config->streamsBufferIndex].size.x, config->nStreams * context->inputSize.x);
}

// out[batch] = [input[stream 0][batch], input[stream 1][batch], ...]
static void hcStackForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    if (threadIndex != 0u) return;
    const NnHcStackOpConfig *config = (NnHcStackOpConfig *)context->opConfig;
    const NnUint dim = context->inputSize.x;
    for (NnUint b = 0u; b < batchSize; b++) {
        float *output = (float *)context->output[b];
        for (NnUint c = 0u; c < config->nStreams; c++)
            std::memcpy(&output[c * dim], context->input[c * context->inputSize.y + b], dim * sizeof(float));
    }
}

static void initHcStackForward(NnCpuOpContext *context) {
    const NnHcStackOpConfig *config = (NnHcStackOpConfig *)context->opConfig;
    ASSERT_EQ(context->outputSize.x, config->nStreams * context->inputSize.x);
    ASSERT_EQ(context->inputSize.z, config->nStreams);
}

static void initSharedGateScaleForward(NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.x, context->weightSize.y);
    ASSERT_EQ(context->weightSize.x, 1u);
    ASSERT_EQ(context->inputSize.z, 1u);
    ASSERT_EQ(context->outputSize.z, 1u);
}

static void sharedGateScaleForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnUint dim = context->inputSize.x;
    const float *w = (const float *)context->weight;
    SPLIT_THREADS(start, end, dim, nThreads, threadIndex);
    if (start >= end) return;
    for (NnUint b = 0u; b < batchSize; b++) {
        const float *x = (const float *)context->input[b];
        const float dot = nnDotProduct_F32(x, w, dim);
        const float g = 1.0f / (1.0f + std::exp(-dot));
        float *out = (float *)context->output[b];
        NnUint i = start;
#if defined(__AVX2__)
        const __m256 vg = _mm256_set1_ps(g);
        for (; i + 7u < end; i += 8u)
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(out + i), vg));
#endif
        for (; i < end; i++)
            out[i] *= g;
    }
}



namespace {
struct Qwen4OpsRegistrar {
    Qwen4OpsRegistrar() {
        registerCpuOp(OP_HC_NORM, F32_F32_F32, initHcNormForward, hcNormForward_F32_F32_F32);
        registerCpuOp(OP_HC_MIX, F32_F32_F32, initHcMixForward, hcMixForward_F32_F32);
        registerCpuOp(OP_HC_COMBINE, F32_F32_F32, initHcCombineForward, hcCombineForward_F32_F32);
        registerCpuOp(OP_HC_COMBINE, Q80_Q80_F32, initHcCombineForward, hcCombineForward_Q80_F32);
        registerCpuOp(OP_SCALE_SILU, F32_F32_F32, nullptr, scaleSiluForward_F32_F32);
        registerCpuOp(OP_SIGMOID, F32_F32_F32, nullptr, sigmoidForward_F32_F32);
        registerCpuOp(OP_NGRAM_EMBED, F32_Q40_F32, initNgramEmbedForward, ngramEmbedForward_F32_Q40_F32);
        registerCpuOp(OP_PLE_GATE, F32_F32_F32, initPleGateForward, pleGateForward_F32_F32);
        registerCpuOp(OP_DILATED_CONV1D, F32_F32_F32, initDilatedConv1dForward, dilatedConv1dForward_F32_F32_F32);
        registerCpuOp(OP_HC_HISTORY, F32_F32_F32, initHcHistoryForward, hcHistoryForward_F32_F32);
        registerCpuOp(OP_HC_PAIR, F32_F32_F32, initHcPairForward, hcPairForward_F32_F32);
        registerCpuOp(OP_HC_STACK, F32_F32_F32, initHcStackForward, hcStackForward_F32_F32);
        registerCpuOp(OP_QWEN4_INDEXER, F32_F32_F32, initQwen4IndexerForward, qwen4IndexerForward_F32_F32_F32);
        registerCpuOp(OP_SHARED_GATE_SCALE, F32_F32_F32, initSharedGateScaleForward, sharedGateScaleForward_F32_F32_F32);
        registerCpuFusionHcNormCast(qwen4FusedHcNormCast_F32_Q80);
        registerCpuFusionHcMixCast(qwen4FusedHcMixCast_F32_Q80);
        registerCpuFusionMoeMergeAddCast(qwen4FusedMoeMergeAddCast_F32_Q80);
    }
};
static Qwen4OpsRegistrar sQwen4OpsRegistrar;
}
