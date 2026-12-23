#include <cstdint>
#include <atomic>
#include <cmath>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <vector>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <stdexcept>
#if defined(__ARM_NEON)
    #include <arm_neon.h>
#elif defined(__AVX2__) || defined(__AVX512F__)
    #include <immintrin.h>
#endif
#include "nn-cpu-ops.hpp"
#include "nn-quants.hpp"
#include "llamafile/sgemm.hpp"

#define DEBUG_OP_INPUT_OUTPUT false

#if DEBUG_OP_INPUT_OUTPUT
    #define DEBUG_VECTOR(context, suffix, v) \
        if (threadIndex == 0) { \
            printf("%20s.%6s: ", context->name, suffix); \
            for (int k = 0; k < 12; k++) printf("%f ", v[k]); \
            printf("\n"); \
        }

    #define DEBUG_SCALAR(context, suffix, scalar) \
        if (threadIndex == 0) \
            printf("%20s.%6s: %f\n", context->name, suffix, scalar);
#else
    #define DEBUG_VECTOR(context, suffix, vec)
    #define DEBUG_SCALAR(context, suffix, scalar)
#endif

#if defined(__ARM_NEON)
static inline float32x4_t expf_neon(float32x4_t x) {
    const float32x4_t minimum = vdupq_n_f32(-87.33654475f);
    const float32x4_t maximum = vdupq_n_f32(88.0f);
    const float32x4_t invLn2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2High = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2Low = vdupq_n_f32(-2.12194440e-4f);

    x = vmaxq_f32(minimum, vminq_f32(maximum, x));
    const float32x4_t z = vfmaq_f32(vdupq_n_f32(0.5f), x, invLn2);
    int32x4_t exponent = vcvtq_s32_f32(z);
    const float32x4_t truncated = vcvtq_f32_s32(exponent);
    exponent = vaddq_s32(exponent, vreinterpretq_s32_u32(vcltq_f32(z, truncated)));
    const float32x4_t exponentF32 = vcvtq_f32_s32(exponent);

    float32x4_t reduced = vfmsq_f32(x, exponentF32, ln2High);
    reduced = vfmsq_f32(reduced, exponentF32, ln2Low);

    float32x4_t polynomial = vdupq_n_f32(1.0f / 5040.0f);
    polynomial = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), polynomial, reduced);
    polynomial = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), polynomial, reduced);
    polynomial = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), polynomial, reduced);
    polynomial = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), polynomial, reduced);
    polynomial = vfmaq_f32(vdupq_n_f32(0.5f), polynomial, reduced);
    polynomial = vfmaq_f32(vdupq_n_f32(1.0f), polynomial, reduced);
    polynomial = vfmaq_f32(vdupq_n_f32(1.0f), polynomial, reduced);

    const int32x4_t scaleBits = vshlq_n_s32(
        vaddq_s32(exponent, vdupq_n_s32(127)), 23);
    return vmulq_f32(polynomial, vreinterpretq_f32_s32(scaleBits));
}

static inline float32x4_t tanh_neon(float32x4_t x) {
    const uint32x4_t negative = vcltq_f32(x, vdupq_n_f32(0.0f));
    const float32x4_t absolute = vabsq_f32(x);
    const float32x4_t exponential = expf_neon(vmulq_n_f32(absolute, -2.0f));
    const float32x4_t numerator = vsubq_f32(vdupq_n_f32(1.0f), exponential);
    const float32x4_t denominator = vaddq_f32(vdupq_n_f32(1.0f), exponential);
    float32x4_t reciprocal = vrecpeq_f32(denominator);
    reciprocal = vmulq_f32(reciprocal, vrecpsq_f32(denominator, reciprocal));
    reciprocal = vmulq_f32(reciprocal, vrecpsq_f32(denominator, reciprocal));
    const float32x4_t result = vmulq_f32(numerator, reciprocal);
    return vbslq_f32(negative, vnegq_f32(result), result);
}
#endif

#if defined(__AVX2__)
static inline float horizontalSum_avx2(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline int32_t horizontalSumI32_avx2(const __m256i values) {
    __m128i sums = _mm_add_epi32(_mm256_castsi256_si128(values), _mm256_extracti128_si256(values, 1));
    sums = _mm_add_epi32(sums, _mm_shuffle_epi32(sums, _MM_SHUFFLE(1, 0, 3, 2)));
    sums = _mm_add_epi32(sums, _mm_shuffle_epi32(sums, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sums);
}

static inline float horizontalMax_avx2(__m256 v) {
    __m128 v_low = _mm256_castps256_ps128(v);
    __m128 v_high = _mm256_extractf128_ps(v, 1);
    __m128 max128 = _mm_max_ps(v_low, v_high);
    __m128 max64 = _mm_max_ps(max128, _mm_movehl_ps(max128, max128));
    __m128 max32 = _mm_max_ss(max64, _mm_shuffle_ps(max64, max64, _MM_SHUFFLE(1, 1, 1, 1)));
    return _mm_cvtss_f32(max32);
}

static inline __m256 expf_avx2(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.0f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.0f));

    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 c0 = _mm256_set1_ps(1.0f);
    const __m256 c1 = _mm256_set1_ps(0.6931471805599453f);
    const __m256 c2 = _mm256_set1_ps(0.2402265069591007f);
    const __m256 c3 = _mm256_set1_ps(0.05550410866482158f);
    const __m256 c4 = _mm256_set1_ps(0.009618129107628477f);
    __m256 y = _mm256_mul_ps(x, log2e);
    __m256i n = _mm256_cvtps_epi32(y);
    __m256 n_float = _mm256_cvtepi32_ps(n);
    __m256 f = _mm256_sub_ps(y, n_float);
    __m256 p = c4;
    p = _mm256_fmadd_ps(p, f, c3);
    p = _mm256_fmadd_ps(p, f, c2);
    p = _mm256_fmadd_ps(p, f, c1);
    p = _mm256_fmadd_ps(p, f, c0);
    __m256i exponent = _mm256_add_epi32(n, _mm256_set1_epi32(127));
    exponent = _mm256_slli_epi32(exponent, 23);
    __m256 two_n = _mm256_castsi256_ps(exponent);
    return _mm256_mul_ps(p, two_n);
}

static inline __m256 tanhExp_avx2(__m256 x) {
    const __m256 minimum = _mm256_set1_ps(-87.33654475f);
    const __m256 maximum = _mm256_set1_ps(88.0f);
    const __m256 invLn2 = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2High = _mm256_set1_ps(0.693359375f);
    const __m256 ln2Low = _mm256_set1_ps(-2.12194440e-4f);

    x = _mm256_max_ps(minimum, _mm256_min_ps(maximum, x));
    const __m256 z = _mm256_fmadd_ps(x, invLn2, _mm256_set1_ps(0.5f));
    __m256i exponent = _mm256_cvttps_epi32(z);
    const __m256 truncated = _mm256_cvtepi32_ps(exponent);
    exponent = _mm256_add_epi32(exponent,
        _mm256_castps_si256(_mm256_cmp_ps(z, truncated, _CMP_LT_OQ)));
    const __m256 exponentF32 = _mm256_cvtepi32_ps(exponent);

    __m256 reduced = _mm256_fnmadd_ps(exponentF32, ln2High, x);
    reduced = _mm256_fnmadd_ps(exponentF32, ln2Low, reduced);

    __m256 polynomial = _mm256_set1_ps(1.0f / 5040.0f);
    polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f / 720.0f));
    polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f / 120.0f));
    polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f / 24.0f));
    polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f / 6.0f));
    polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(0.5f));
    polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f));
    polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f));

    const __m256i scaleBits = _mm256_slli_epi32(
        _mm256_add_epi32(exponent, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(polynomial, _mm256_castsi256_ps(scaleBits));
}

static inline __m256 tanh_avx2(__m256 x) {
    const __m256 negative = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
    const __m256 absolute = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    const __m256 exponential = tanhExp_avx2(
        _mm256_mul_ps(absolute, _mm256_set1_ps(-2.0f)));
    const __m256 numerator = _mm256_sub_ps(_mm256_set1_ps(1.0f), exponential);
    const __m256 denominator = _mm256_add_ps(_mm256_set1_ps(1.0f), exponential);
    __m256 reciprocal = _mm256_rcp_ps(denominator);
    reciprocal = _mm256_mul_ps(reciprocal,
        _mm256_fnmadd_ps(denominator, reciprocal, _mm256_set1_ps(2.0f)));
    reciprocal = _mm256_mul_ps(reciprocal,
        _mm256_fnmadd_ps(denominator, reciprocal, _mm256_set1_ps(2.0f)));
    const __m256 result = _mm256_mul_ps(numerator, reciprocal);
    return _mm256_blendv_ps(result, _mm256_sub_ps(_mm256_setzero_ps(), result), negative);
}
#endif

static float invRms_F32(const float *x, const unsigned int size, const float epsilon) {
    float sum;
#if defined(__ARM_NEON)
    assert(size % 4 == 0);
    float32x4_t fsq;
    float32x4_t fs = vmovq_n_f32(0);
    for (unsigned int j = 0; j < size; j += 4) {
        fsq = vld1q_f32(&x[j]);
        fs = vmlaq_f32(fs, fsq, fsq);
    }
    sum = vaddvq_f32(fs);
#elif defined(__AVX2__)
    assert(size % 8 == 0);
    __m256 u0 = _mm256_setzero_ps(), u1 = _mm256_setzero_ps();
    __m256 u2 = _mm256_setzero_ps(), u3 = _mm256_setzero_ps();
    unsigned int j = 0;
    for (; j + 32 <= size; j += 32) {
        const __m256 a0 = _mm256_loadu_ps(&x[j]);
        const __m256 a1 = _mm256_loadu_ps(&x[j + 8]);
        const __m256 a2 = _mm256_loadu_ps(&x[j + 16]);
        const __m256 a3 = _mm256_loadu_ps(&x[j + 24]);
        u0 = _mm256_fmadd_ps(a0, a0, u0);
        u1 = _mm256_fmadd_ps(a1, a1, u1);
        u2 = _mm256_fmadd_ps(a2, a2, u2);
        u3 = _mm256_fmadd_ps(a3, a3, u3);
    }
    for (; j < size; j += 8) {
        const __m256 a = _mm256_loadu_ps(&x[j]);
        u0 = _mm256_fmadd_ps(a, a, u0);
    }
    sum = horizontalSum_avx2(_mm256_add_ps(_mm256_add_ps(u0, u1), _mm256_add_ps(u2, u3)));
#else
    sum = 0;
    for (unsigned int j = 0; j < size; j++) {
        sum += x[j] * x[j];
    }
#endif
    sum /= size;
    sum += epsilon;
    return 1.0f / sqrtf(sum);
}

static void rmsNorm_F32(float *output, const float *x, const float invRms, const float *w, const NnUint size, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, size, nThreads, threadIndex);
    unsigned int i = start;
#if defined(__ARM_NEON)
    const unsigned int count = end - start;
    const unsigned int neonEnd = end - (count % 4);
    float32x4_t fw;
    float32x4_t fx;
    float32x4_t fss = vmovq_n_f32(invRms);
    for (; i < neonEnd; i += 4) {
        fw = vld1q_f32(&w[i]);
        fx = vld1q_f32(&x[i]);
        fx = vmulq_f32(fx, fw);
        fx = vmulq_f32(fx, fss);
        vst1q_f32(&output[i], fx);
    }
#elif defined(__AVX2__)
    const unsigned int count = end - start;
    const unsigned int avxEnd = end - (count % 8);
    const __m256 invRmsVec = _mm256_set1_ps(invRms);
    for (; i < avxEnd; i += 8) {
        __m256 xVec = _mm256_loadu_ps(&x[i]);
        __m256 wVec = _mm256_loadu_ps(&w[i]);
        __m256 scaledX = _mm256_mul_ps(xVec, invRmsVec);
        __m256 result = _mm256_mul_ps(scaledX, wVec);
        _mm256_storeu_ps(output + i, result);
    }
#endif
    for (; i < end; i++)
        output[i] = w[i] * (invRms * x[i]);
}

static void rmsNormZeroCentered_F32(
    float *output, const float *x, const float invRms, const float *w,
    const NnUint size, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, size, nThreads, threadIndex);
    for (NnUint i = start; i < end; i++)
        output[i] = (1.0f + w[i]) * (invRms * x[i]);
}

static inline float sigmoid_F32(float x) {
    if (x >= 0.0f)
        return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

static inline float softplus_F32(float x) {
    return std::max(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

static void sigmoidMul_F32(
    float *output, const float *input, const float *multiplier, NnUint size,
    NnUint nThreads, NnUint threadIndex) {
#if defined(__AVX2__)
    if (size % 8u == 0u) {
        SPLIT_THREADS(gStart, gEnd, size / 8u, nThreads, threadIndex);
        const __m256 ones = _mm256_set1_ps(1.0f);
        const __m256 zero = _mm256_setzero_ps();
        for (NnUint i = gStart * 8u; i < gEnd * 8u; i += 8u) {
            const __m256 m = _mm256_loadu_ps(&multiplier[i]);
            const __m256 denom = _mm256_add_ps(ones, expf_avx2(_mm256_sub_ps(zero, m)));
            _mm256_storeu_ps(&output[i], _mm256_div_ps(_mm256_loadu_ps(&input[i]), denom));
        }
        return;
    }
#endif
    SPLIT_THREADS(start, end, size, nThreads, threadIndex);
    for (NnUint i = start; i < end; i++)
        output[i] = input[i] * sigmoid_F32(multiplier[i]);
}

static void partialRope_F32(
    float *output, const float *input, const float *positionCache,
    NnUint nHeads, NnUint headDim, NnUint rotaryDim,
    NnUint nThreads, NnUint threadIndex) {
    assert(rotaryDim > 0u && rotaryDim <= headDim && rotaryDim % 2u == 0u);
    const NnUint rotaryHalf = rotaryDim / 2u;
    SPLIT_THREADS(headStart, headEnd, nHeads, nThreads, threadIndex);
    for (NnUint head = headStart; head < headEnd; head++) {
        const NnUint offset = head * headDim;
        for (NnUint i = 0u; i < rotaryHalf; i++) {
            const float x0 = input[offset + i];
            const float x1 = input[offset + rotaryHalf + i];
            const float cosine = positionCache[i];
            const float sine = positionCache[rotaryHalf + i];
            output[offset + i] = x0 * cosine - x1 * sine;
            output[offset + rotaryHalf + i] = x1 * cosine + x0 * sine;
        }
        if (output != input) {
            for (NnUint i = rotaryDim; i < headDim; i++)
                output[offset + i] = input[offset + i];
        }
    }
}

static void causalConv1d_F32(
    float *output, const float *input, float *state, const float *weight,
    NnUint nChannels, NnUint kernelSize, NnUint ringSize, NnUint position, bool applySilu,
    NnUint nThreads, NnUint threadIndex) {
    assert(kernelSize > 0u && ringSize >= kernelSize);
    // The ring keeps the inputs of the last ringSize positions, by position. A ring longer than the kernel lets
    // positions be replayed: the inputs before the replayed range are still there.
#if defined(__AVX2__)
    if (applySilu && nChannels % 8u == 0u) {
        SPLIT_THREADS(gStart, gEnd, nChannels / 8u, nThreads, threadIndex);
        const __m256 ones = _mm256_set1_ps(1.0f);
        const __m256 zero = _mm256_setzero_ps();
        const NnUint posSlot = position % ringSize;
        NnUint slots[8];
        const NnUint kLim = kernelSize < 8u ? kernelSize : 8u;
        for (NnUint ki = 0u; ki < kLim; ki++) {
            const NnUint lag = kernelSize - 1u - ki;
            slots[ki] = position >= lag ? (position - lag) % ringSize : UINT32_MAX;
        }
        for (NnUint g = gStart; g < gEnd; g++) {
            float vals[8];
            for (NnUint u = 0u; u < 8u; u++) {
                const NnUint ch = g * 8u + u;
                float *cs = &state[ch * ringSize];
                const float *cw = &weight[ch * kernelSize];
                cs[posSlot] = input[ch];
                float v = 0.0f;
                for (NnUint ki = 0u; ki < kernelSize; ki++) {
                    const NnUint sl = ki < kLim ? slots[ki] : (position >= (kernelSize - 1u - ki) ? (position - (kernelSize - 1u - ki)) % ringSize : UINT32_MAX);
                    if (sl != UINT32_MAX) v += cw[ki] * cs[sl];
                }
                vals[u] = v;
            }
            const __m256 vv = _mm256_loadu_ps(vals);
            const __m256 denom = _mm256_add_ps(ones, expf_avx2(_mm256_sub_ps(zero, vv)));
            _mm256_storeu_ps(&output[g * 8u], _mm256_div_ps(vv, denom));
        }
        return;
    }
#endif
    SPLIT_THREADS(channelStart, channelEnd, nChannels, nThreads, threadIndex);
    for (NnUint channel = channelStart; channel < channelEnd; channel++) {
        float *channelState = &state[channel * ringSize];
        const float *channelWeight = &weight[channel * kernelSize];
        channelState[position % ringSize] = input[channel];

        float value = 0.0f;
        for (NnUint kernelIndex = 0u; kernelIndex < kernelSize; kernelIndex++) {
            const NnUint lag = kernelSize - 1u - kernelIndex;
            if (position >= lag)
                value += channelWeight[kernelIndex] * channelState[(position - lag) % ringSize];
        }
        output[channel] = applySilu ? value * sigmoid_F32(value) : value;
    }
}

static void gatedDeltaNet_F32(
    float *output, const float *query, const float *key, const float *value,
    const float *a, const float *b, float *state,
    const float *aLog, const float *dtBias,
    NnUint nKeyHeads, NnUint nValueHeads, NnUint keyHeadDim, NnUint valueHeadDim,
    NnUint position, NnUint nStateSlots, NnUint nThreads, NnUint threadIndex) {
    assert(nKeyHeads > 0u && nValueHeads >= nKeyHeads);
    assert(nValueHeads % nKeyHeads == 0u);
    assert(valueHeadDim <= 1024u);
    const NnUint keyRepeat = nValueHeads / nKeyHeads;
    const float queryScale = 1.0f / sqrtf((float)keyHeadDim);
    const NnSize stateSize = (NnSize)keyHeadDim * valueHeadDim;
    const NnSize headSize = nStateSlots == 0u ? stateSize : (NnSize)nStateSlots * stateSize + valueHeadDim;
#if defined(__AVX2__)
    const NnUint nChunks = (valueHeadDim % 32u == 0u && (nStateSlots == 0u || (valueHeadDim / 32u) * nStateSlots <= valueHeadDim))
        ? (valueHeadDim / 32u) : 1u;
    if (nChunks > 1u) {
        SPLIT_THREADS(workStart, workEnd, nValueHeads * nChunks, nThreads, threadIndex);
        for (NnUint w = workStart; w < workEnd; w++) {
            const NnUint valueHead = w / nChunks;
            const NnUint chunk = w % nChunks;
            const NnUint v0 = chunk * 32u;
            const NnUint keyHead = valueHead / keyRepeat;
            const float *q = &query[keyHead * keyHeadDim];
            const float *k = &key[keyHead * keyHeadDim];
            const float *v = &value[valueHead * valueHeadDim + v0];
            float *headState = &state[valueHead * headSize];
            float *headOutput = &output[valueHead * valueHeadDim + v0];

            const float *source = nullptr;
            float *target = headState;
            if (nStateSlots == 0u) {
                if (position > 0u)
                    source = headState;
            } else {
                float *slotTable = &headState[(NnSize)nStateSlots * stateSize + (NnSize)chunk * nStateSlots];
                NnUint sourceSlot = nStateSlots;
                for (NnUint slot = 0u; slot < nStateSlots && position > 0u; slot++)
                    if (slotTable[slot] == (float)position) sourceSlot = slot;
                const NnUint targetSlot = sourceSlot == nStateSlots ? 0u : (sourceSlot + 1u) % nStateSlots;
                for (NnUint slot = 0u; slot < nStateSlots; slot++)
                    if (slot != sourceSlot && slotTable[slot] > (float)position) slotTable[slot] = 0.0f;
                slotTable[targetSlot] = (float)position + 1.0f;
                if (sourceSlot != nStateSlots)
                    source = &headState[(NnSize)sourceSlot * stateSize];
                target = &headState[(NnSize)targetSlot * stateSize];
            }

            __m256 vqs = _mm256_setzero_ps(), vks = _mm256_setzero_ps();
            NnUint ki = 0u;
            for (; ki + 8u <= keyHeadDim; ki += 8u) {
                const __m256 qv = _mm256_loadu_ps(&q[ki]);
                const __m256 kv = _mm256_loadu_ps(&k[ki]);
                vqs = _mm256_fmadd_ps(qv, qv, vqs);
                vks = _mm256_fmadd_ps(kv, kv, vks);
            }
            float qSquared = horizontalSum_avx2(vqs);
            float kSquared = horizontalSum_avx2(vks);
            for (; ki < keyHeadDim; ki++) { qSquared += q[ki] * q[ki]; kSquared += k[ki] * k[ki]; }
            const float qScale = queryScale / sqrtf(qSquared + 1e-6f);
            const float kScale = 1.0f / sqrtf(kSquared + 1e-6f);
            const float beta = sigmoid_F32(b[valueHead]);
            const float g = -expf(aLog[valueHead]) * softplus_F32(a[valueHead] + dtBias[valueHead]);
            const float decay = expf(g);
            const float kScaleDecay = kScale * decay;

            __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps();
            __m256 m2 = _mm256_setzero_ps(), m3 = _mm256_setzero_ps();
            if (source != nullptr) {
                for (NnUint keyIndex = 0u; keyIndex < keyHeadDim; keyIndex++) {
                    const float *sr = &source[keyIndex * valueHeadDim + v0];
                    const __m256 vkn = _mm256_set1_ps(k[keyIndex] * kScaleDecay);
                    m0 = _mm256_fmadd_ps(_mm256_loadu_ps(sr), vkn, m0);
                    m1 = _mm256_fmadd_ps(_mm256_loadu_ps(sr + 8), vkn, m1);
                    m2 = _mm256_fmadd_ps(_mm256_loadu_ps(sr + 16), vkn, m2);
                    m3 = _mm256_fmadd_ps(_mm256_loadu_ps(sr + 24), vkn, m3);
                }
            }
            const __m256 vbeta = _mm256_set1_ps(beta);
            const __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v), m0), vbeta);
            const __m256 d1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + 8), m1), vbeta);
            const __m256 d2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + 16), m2), vbeta);
            const __m256 d3 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + 24), m3), vbeta);
            __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
            __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
            const __m256 vdec = _mm256_set1_ps(decay);
            if (source != nullptr) {
                for (NnUint keyIndex = 0u; keyIndex < keyHeadDim; keyIndex++) {
                    const float *sr = &source[keyIndex * valueHeadDim + v0];
                    float *tr = &target[keyIndex * valueHeadDim + v0];
                    const __m256 vkn = _mm256_set1_ps(k[keyIndex] * kScale);
                    const __m256 vqn = _mm256_set1_ps(q[keyIndex] * qScale);
                    const __m256 u0 = _mm256_fmadd_ps(_mm256_loadu_ps(sr), vdec, _mm256_mul_ps(vkn, d0));
                    const __m256 u1 = _mm256_fmadd_ps(_mm256_loadu_ps(sr + 8), vdec, _mm256_mul_ps(vkn, d1));
                    const __m256 u2 = _mm256_fmadd_ps(_mm256_loadu_ps(sr + 16), vdec, _mm256_mul_ps(vkn, d2));
                    const __m256 u3 = _mm256_fmadd_ps(_mm256_loadu_ps(sr + 24), vdec, _mm256_mul_ps(vkn, d3));
                    _mm256_storeu_ps(tr, u0); _mm256_storeu_ps(tr + 8, u1);
                    _mm256_storeu_ps(tr + 16, u2); _mm256_storeu_ps(tr + 24, u3);
                    o0 = _mm256_fmadd_ps(u0, vqn, o0); o1 = _mm256_fmadd_ps(u1, vqn, o1);
                    o2 = _mm256_fmadd_ps(u2, vqn, o2); o3 = _mm256_fmadd_ps(u3, vqn, o3);
                }
            } else {
                for (NnUint keyIndex = 0u; keyIndex < keyHeadDim; keyIndex++) {
                    float *tr = &target[keyIndex * valueHeadDim + v0];
                    const __m256 vkn = _mm256_set1_ps(k[keyIndex] * kScale);
                    const __m256 vqn = _mm256_set1_ps(q[keyIndex] * qScale);
                    const __m256 u0 = _mm256_mul_ps(vkn, d0); const __m256 u1 = _mm256_mul_ps(vkn, d1);
                    const __m256 u2 = _mm256_mul_ps(vkn, d2); const __m256 u3 = _mm256_mul_ps(vkn, d3);
                    _mm256_storeu_ps(tr, u0); _mm256_storeu_ps(tr + 8, u1);
                    _mm256_storeu_ps(tr + 16, u2); _mm256_storeu_ps(tr + 24, u3);
                    o0 = _mm256_fmadd_ps(u0, vqn, o0); o1 = _mm256_fmadd_ps(u1, vqn, o1);
                    o2 = _mm256_fmadd_ps(u2, vqn, o2); o3 = _mm256_fmadd_ps(u3, vqn, o3);
                }
            }
            _mm256_storeu_ps(headOutput, o0); _mm256_storeu_ps(headOutput + 8, o1);
            _mm256_storeu_ps(headOutput + 16, o2); _mm256_storeu_ps(headOutput + 24, o3);
        }
        return;
    }
#endif
    SPLIT_THREADS(headStart, headEnd, nValueHeads, nThreads, threadIndex);

    for (NnUint valueHead = headStart; valueHead < headEnd; valueHead++) {
        const NnUint keyHead = valueHead / keyRepeat;
        const float *q = &query[keyHead * keyHeadDim];
        const float *k = &key[keyHead * keyHeadDim];
        const float *v = &value[valueHead * valueHeadDim];
        float *headState = &state[valueHead * headSize];
        float *headOutput = &output[valueHead * valueHeadDim];

        const float *source = nullptr;
        float *target = headState;
        if (nStateSlots == 0u) {
            if (position == 0u)
                std::memset(headState, 0, stateSize * sizeof(float));
            source = headState;
        } else {
            float *slotTable = &headState[(NnSize)nStateSlots * stateSize];
            NnUint sourceSlot = nStateSlots;
            for (NnUint slot = 0u; slot < nStateSlots && position > 0u; slot++)
                if (slotTable[slot] == (float)position) sourceSlot = slot;
            const NnUint targetSlot = sourceSlot == nStateSlots ? 0u : (sourceSlot + 1u) % nStateSlots;
            for (NnUint slot = 0u; slot < nStateSlots; slot++)
                if (slot != sourceSlot && slotTable[slot] > (float)position) slotTable[slot] = 0.0f;
            slotTable[targetSlot] = (float)position + 1.0f;
            if (sourceSlot != nStateSlots)
                source = &headState[(NnSize)sourceSlot * stateSize];
            target = &headState[(NnSize)targetSlot * stateSize];
        }

        float qSquared = 0.0f;
        float kSquared = 0.0f;
        for (NnUint keyIndex = 0u; keyIndex < keyHeadDim; keyIndex++) {
            qSquared += q[keyIndex] * q[keyIndex];
            kSquared += k[keyIndex] * k[keyIndex];
        }
        const float qScale = queryScale / sqrtf(qSquared + 1e-6f);
        const float kScale = 1.0f / sqrtf(kSquared + 1e-6f);
        const float beta = sigmoid_F32(b[valueHead]);
        const float g = -expf(aLog[valueHead]) * softplus_F32(a[valueHead] + dtBias[valueHead]);
        const float decay = expf(g);

        float memory[1024];
        float delta[1024];
        for (NnUint valueIndex = 0u; valueIndex < valueHeadDim; valueIndex++)
            memory[valueIndex] = 0.0f;
        if (source != nullptr) {
            for (NnUint keyIndex = 0u; keyIndex < keyHeadDim; keyIndex++) {
                const float *sourceRow = &source[keyIndex * valueHeadDim];
                const float kn = k[keyIndex] * kScale * decay;
                for (NnUint valueIndex = 0u; valueIndex < valueHeadDim; valueIndex++)
                    memory[valueIndex] += sourceRow[valueIndex] * kn;
            }
        }
        for (NnUint valueIndex = 0u; valueIndex < valueHeadDim; valueIndex++) {
            delta[valueIndex] = (v[valueIndex] - memory[valueIndex]) * beta;
            headOutput[valueIndex] = 0.0f;
        }
        for (NnUint keyIndex = 0u; keyIndex < keyHeadDim; keyIndex++) {
            float *targetRow = &target[keyIndex * valueHeadDim];
            const float kn = k[keyIndex] * kScale;
            const float qn = q[keyIndex] * qScale;
            if (source != nullptr) {
                const float *sourceRow = &source[keyIndex * valueHeadDim];
                for (NnUint valueIndex = 0u; valueIndex < valueHeadDim; valueIndex++) {
                    const float updated = sourceRow[valueIndex] * decay + kn * delta[valueIndex];
                    targetRow[valueIndex] = updated;
                    headOutput[valueIndex] += updated * qn;
                }
            } else {
                for (NnUint valueIndex = 0u; valueIndex < valueHeadDim; valueIndex++) {
                    const float updated = kn * delta[valueIndex];
                    targetRow[valueIndex] = updated;
                    headOutput[valueIndex] += updated * qn;
                }
            }
        }
    }
}

static void rmsNorm_Q80_F32_F32(float *output, const NnBlockQ80 *x, const float invRms, const float *w, const NnUint size, const NnUint nThreads, const NnUint threadIndex) {
    assert(size % Q80_BLOCK_SIZE == 0);
    const NnUint nBlocks = size / Q80_BLOCK_SIZE;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);

    for (NnUint i = start; i < end; i++) {
        float d = CONVERT_F16_TO_F32(x[i].d);
        for (NnUint j = 0; j < Q80_BLOCK_SIZE; j++) {
            NnUint k = i * Q80_BLOCK_SIZE + j;
            output[k] = w[k] * (invRms * d * x[i].qs[j]);
        }
    }
}

static void matmul_F32_F32_F32(float *output, const float *x, const float *w, const NnUint n, const NnUint d, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, d, nThreads, threadIndex);
    unsigned int i, j;
#if defined(__ARM_NEON)
    assert(n % 4 == 0);
    float32x4_t q;
    float32x4_t p;
    float32x4_t z;
    for (i = start; i < end; i++) {
        z = vmovq_n_f32(0);
        for (j = 0; j < n; j += 4) {
            q = vld1q_f32(&x[j]);
            p = vld1q_f32(&w[i * n + j]);
            z = vfmaq_f32(z, q, p);
        }
        output[i] = vaddvq_f32(z);
    }
#elif defined(__AVX2__)
    assert(n % 8 == 0);
    __m256 a0, b0, u;
    for (i = start; i < end; i++) {
        u = _mm256_set1_ps(0.0f);
        for (j = 0; j < n; j += 8) {
            a0 = _mm256_loadu_ps(&x[j]);
            b0 = _mm256_loadu_ps(&w[i * n + j]);
            u = _mm256_fmadd_ps(a0, b0, u);
        }
        output[i] = horizontalSum_avx2(u);
    }
#else
    for (i = start; i < end; i++) {
        float val = 0.0f;
        for (j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        output[i] = val;
    }
#endif
}

static void matmul_Q80_Q40_F32(float *output, const NnBlockQ80 *x, const NnBlockQ40 *w, const NnUint n, const NnUint d, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, d, nThreads, threadIndex);
    assert(n % Q40_BLOCK_SIZE == 0);
    const unsigned int nBlocks = n / Q40_BLOCK_SIZE;

#if defined(__ARM_NEON)
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b = vdupq_n_s8(0x8);

    for (unsigned int di = start; di < end; di++) {
        float32x4_t sumv0 = vmovq_n_f32(0.0f);
        float32x4_t sumv1 = vmovq_n_f32(0.0f);
        float32x4_t sumv2 = vmovq_n_f32(0.0f);
        float32x4_t sumv3 = vmovq_n_f32(0.0f);

        unsigned int j = 0;
        
#if defined(__ARM_FEATURE_DOTPROD)
        for (; j + 3 < nBlocks; j += 4) {
            __builtin_prefetch(&w[di * nBlocks + j + 4]);
            __builtin_prefetch(&x[j + 4]);

            const NnBlockQ40 *w0 = &w[di * nBlocks + j];
            const NnBlockQ40 *w1 = &w[di * nBlocks + j + 1];
            const NnBlockQ40 *w2 = &w[di * nBlocks + j + 2];
            const NnBlockQ40 *w3 = &w[di * nBlocks + j + 3];

            const NnBlockQ80 *x0 = &x[j];
            const NnBlockQ80 *x1 = &x[j + 1];
            const NnBlockQ80 *x2 = &x[j + 2];
            const NnBlockQ80 *x3 = &x[j + 3];

            int8x16_t w0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(w0->qs), m4b)), s8b);
            int8x16_t w0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(w0->qs), 4)), s8b);
            int8x16_t w1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(w1->qs), m4b)), s8b);
            int8x16_t w1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(w1->qs), 4)), s8b);
            int8x16_t w2l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(w2->qs), m4b)), s8b);
            int8x16_t w2h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(w2->qs), 4)), s8b);
            int8x16_t w3l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(w3->qs), m4b)), s8b);
            int8x16_t w3h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(w3->qs), 4)), s8b);

            const int8x16_t x0l = vld1q_s8(x0->qs);
            const int8x16_t x0h = vld1q_s8(x0->qs + 16);
            const int8x16_t x1l = vld1q_s8(x1->qs);
            const int8x16_t x1h = vld1q_s8(x1->qs + 16);
            const int8x16_t x2l = vld1q_s8(x2->qs);
            const int8x16_t x2h = vld1q_s8(x2->qs + 16);
            const int8x16_t x3l = vld1q_s8(x3->qs);
            const int8x16_t x3h = vld1q_s8(x3->qs + 16);

            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, x0l), w0h, x0h);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, x1l), w1h, x1h);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, x2l), w2h, x2h);
            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, x3l), w3h, x3h);

            sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p0), CONVERT_F16_TO_F32(w0->d) * CONVERT_F16_TO_F32(x0->d));
            sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p1), CONVERT_F16_TO_F32(w1->d) * CONVERT_F16_TO_F32(x1->d));
            sumv2 = vmlaq_n_f32(sumv2, vcvtq_f32_s32(p2), CONVERT_F16_TO_F32(w2->d) * CONVERT_F16_TO_F32(x2->d));
            sumv3 = vmlaq_n_f32(sumv3, vcvtq_f32_s32(p3), CONVERT_F16_TO_F32(w3->d) * CONVERT_F16_TO_F32(x3->d));
        }
#else
        for (; j + 1 < nBlocks; j += 2) {
            const NnBlockQ40 *w0 = &w[di * nBlocks + j];
            const NnBlockQ40 *w1 = &w[di * nBlocks + j + 1];
            const NnBlockQ80 *x0 = &x[j];
            const NnBlockQ80 *x1 = &x[j + 1];

            const uint8x16_t w0qs = vld1q_u8(w0->qs);
            const uint8x16_t w1qs = vld1q_u8(w1->qs);
            
            int8x16_t w0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(w0qs, m4b)), s8b);
            int8x16_t w0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(w0qs, 4)), s8b);
            int8x16_t w1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(w1qs, m4b)), s8b);
            int8x16_t w1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(w1qs, 4)), s8b);

            const int8x16_t x0l = vld1q_s8(x0->qs);
            const int8x16_t x0h = vld1q_s8(x0->qs + 16);
            const int8x16_t x1l = vld1q_s8(x1->qs);
            const int8x16_t x1h = vld1q_s8(x1->qs + 16);

            const int16x8_t pl0l = vmull_s8(vget_low_s8(w0l), vget_low_s8(x0l));
            const int16x8_t pl0h = vmull_s8(vget_high_s8(w0l), vget_high_s8(x0l));
            const int16x8_t ph0l = vmull_s8(vget_low_s8(w0h), vget_low_s8(x0h));
            const int16x8_t ph0h = vmull_s8(vget_high_s8(w0h), vget_high_s8(x0h));
            
            const int16x8_t pl1l = vmull_s8(vget_low_s8(w1l), vget_low_s8(x1l));
            const int16x8_t pl1h = vmull_s8(vget_high_s8(w1l), vget_high_s8(x1l));
            const int16x8_t ph1l = vmull_s8(vget_low_s8(w1h), vget_low_s8(x1h));
            const int16x8_t ph1h = vmull_s8(vget_high_s8(w1h), vget_high_s8(x1h));

            const int32x4_t pl0 = vaddq_s32(vpaddlq_s16(pl0l), vpaddlq_s16(pl0h));
            const int32x4_t ph0 = vaddq_s32(vpaddlq_s16(ph0l), vpaddlq_s16(ph0h));
            const int32x4_t pl1 = vaddq_s32(vpaddlq_s16(pl1l), vpaddlq_s16(pl1h));
            const int32x4_t ph1 = vaddq_s32(vpaddlq_s16(ph1l), vpaddlq_s16(ph1h));

            sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(vaddq_s32(pl0, ph0)), CONVERT_F16_TO_F32(w0->d) * CONVERT_F16_TO_F32(x0->d));
            sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(vaddq_s32(pl1, ph1)), CONVERT_F16_TO_F32(w1->d) * CONVERT_F16_TO_F32(x1->d));
        }
#endif

        for (; j < nBlocks; j++) {
            const NnBlockQ40 *wb = &w[di * nBlocks + j];
            const NnBlockQ80 *xb = &x[j];

            const uint8x16_t wqs = vld1q_u8(wb->qs);
            const int8x16_t wl = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(wqs, m4b)), s8b);
            const int8x16_t wh = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(wqs, 4)), s8b);

            const int8x16_t xl = vld1q_s8(xb->qs);
            const int8x16_t xh = vld1q_s8(xb->qs + 16);

#if defined(__ARM_FEATURE_DOTPROD)
            const int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl, xl), wh, xh);
#else
            const int16x8_t pll = vmull_s8(vget_low_s8(wl), vget_low_s8(xl));
            const int16x8_t plh = vmull_s8(vget_high_s8(wl), vget_high_s8(xl));
            const int16x8_t phl = vmull_s8(vget_low_s8(wh), vget_low_s8(xh));
            const int16x8_t phh = vmull_s8(vget_high_s8(wh), vget_high_s8(xh));
            
            const int32x4_t pl = vaddq_s32(vpaddlq_s16(pll), vpaddlq_s16(plh));
            const int32x4_t ph = vaddq_s32(vpaddlq_s16(phl), vpaddlq_s16(phh));
            const int32x4_t p = vaddq_s32(pl, ph);
#endif
            const float s = CONVERT_F16_TO_F32(wb->d) * CONVERT_F16_TO_F32(xb->d);
            sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p), s);
        }

        output[di] = vaddvq_f32(sumv0) + vaddvq_f32(sumv1) + vaddvq_f32(sumv2) + vaddvq_f32(sumv3);
    }
#elif defined(__AVX2__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
    constexpr NnUint tileRows = 4;
    const __m256i nibbleMask = _mm256_set1_epi8(0x0F);
    const __m256i weightZeroPoint = _mm256_set1_epi8(8);
    const __m256i zero = _mm256_setzero_si256();
    const auto computeTile = [&](NnUint firstRow, NnUint rows) {
        float sums[tileRows] = {};
        for (NnUint j = 0; j < nBlocks; ++j) {
            const __m256i activations = _mm256_loadu_si256((const __m256i *)x[j].qs);
            // Subtract the Q40 zero point once for all rows sharing these activations.
            const __m256i bias = _mm256_sub_epi32(zero, _mm256_dpbusd_epi32(zero, weightZeroPoint, activations));
            const float inputScale = CONVERT_F16_TO_F32(x[j].d);
            __m256i dots[tileRows];
            float scales[tileRows];
            for (NnUint row = 0; row < rows; ++row) {
                const NnBlockQ40 &weight = w[static_cast<NnSize>(firstRow + row) * nBlocks + j];
                const __m128i packed = _mm_loadu_si128((const __m128i *)weight.qs);
                const __m256i nibbles = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
                dots[row] = _mm256_dpbusd_epi32(bias, _mm256_and_si256(nibbles, nibbleMask), activations);
                scales[row] = CONVERT_F16_TO_F32(weight.d) * inputScale;
            }
            if (rows == tileRows) {
                // Each 128-bit half now reduces to one subtotal for each of the four rows.
                const __m256i pairs01 = _mm256_hadd_epi32(dots[0], dots[1]);
                const __m256i pairs23 = _mm256_hadd_epi32(dots[2], dots[3]);
                const __m256i halves = _mm256_hadd_epi32(pairs01, pairs23);
                const __m128i totals = _mm_add_epi32(_mm256_castsi256_si128(halves), _mm256_extracti128_si256(halves, 1));
                int32_t blockSums[tileRows];
                _mm_storeu_si128((__m128i *)blockSums, totals);
                for (NnUint row = 0; row < tileRows; ++row)
                    sums[row] += blockSums[row] * scales[row];
            } else {
                sums[0] += horizontalSumI32_avx2(dots[0]) * scales[0];
            }
        }
        for (NnUint row = 0; row < rows; ++row)
            output[firstRow + row] = sums[row];
    };

    NnUint row = start;
    for (; end - row >= tileRows; row += tileRows)
        computeTile(row, tileRows);
    for (; row < end; ++row)
        computeTile(row, 1);
#elif defined(__AVX2__)
    // Ported from llama.cpp ggml_vec_dot_q4_0_q8_0 (AVX2): keep per-block products in float lanes and
    // reduce once per row; 4 rows share each activation block load and scale lookup.
    const __m256i lowMask = _mm256_set1_epi8(0x0F);
    const __m256i off = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const auto dotBlock = [&](const NnBlockQ40 *wb, const __m256i qy) -> __m256 {
        const __m128i tmp = _mm_loadu_si128((const __m128i *)wb->qs);
        __m256i qx = _mm256_and_si256(lowMask, _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp));
        qx = _mm256_sub_epi8(qx, off);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        const __m256i sy = _mm256_sign_epi8(qy, qx);
        return _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones16));
    };
    const auto hsum = [](const __m256 v) -> float {
        __m128 r = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        r = _mm_add_ps(r, _mm_movehl_ps(r, r));
        r = _mm_add_ss(r, _mm_movehdup_ps(r));
        return _mm_cvtss_f32(r);
    };
    NnUint i = start;
    for (; i + 4 <= end; i += 4) {
        const NnBlockQ40 *w0 = &w[static_cast<NnSize>(i) * nBlocks];
        const NnBlockQ40 *w1 = w0 + nBlocks;
        const NnBlockQ40 *w2 = w1 + nBlocks;
        const NnBlockQ40 *w3 = w2 + nBlocks;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        for (NnUint j = 0; j < nBlocks; j++) {
            const __m256i qy = _mm256_loadu_si256((const __m256i *)x[j].qs);
            const float xd = CONVERT_F16_TO_F32(x[j].d);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(CONVERT_F16_TO_F32(w0[j].d) * xd), dotBlock(&w0[j], qy), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(CONVERT_F16_TO_F32(w1[j].d) * xd), dotBlock(&w1[j], qy), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(CONVERT_F16_TO_F32(w2[j].d) * xd), dotBlock(&w2[j], qy), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(CONVERT_F16_TO_F32(w3[j].d) * xd), dotBlock(&w3[j], qy), acc3);
        }
        output[i] = hsum(acc0); output[i + 1] = hsum(acc1); output[i + 2] = hsum(acc2); output[i + 3] = hsum(acc3);
    }
    for (; i < end; i++) {
        const NnBlockQ40 *wr = &w[static_cast<NnSize>(i) * nBlocks];
        __m256 acc = _mm256_setzero_ps();
        for (NnUint j = 0; j < nBlocks; j++) {
            const __m256i qy = _mm256_loadu_si256((const __m256i *)x[j].qs);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(CONVERT_F16_TO_F32(wr[j].d) * CONVERT_F16_TO_F32(x[j].d)), dotBlock(&wr[j], qy), acc);
        }
        output[i] = hsum(acc);
    }
#else
    for (NnUint i = start; i < end; i++) {
        float sum = 0.0;
        for (NnUint j = 0; j < nBlocks; j++) {
            const NnBlockQ40 *wb = &w[i * nBlocks + j];
            const NnBlockQ80 *xb = &x[j];
            const float s = CONVERT_F16_TO_F32(wb->d) * CONVERT_F16_TO_F32(xb->d);
            for (NnUint k = 0; k < Q40_BLOCK_SIZE / 2; k++) {
                const int w0 = (wb->qs[k] & 0x0F) - 8;
                const int w1 = (wb->qs[k] >> 4) - 8;
                const int i1 = xb->qs[k];
                const int i2 = xb->qs[k + Q80_BLOCK_SIZE / 2];
                sum += (w0 * i1 + w1 * i2) * s;
            }
        }
        output[i] = sum;
    }
#endif
}

#define SQRT_2_OVER_PI 0.79788456080286535587989211986876f
#define GELU_COEF_A 0.044715f

static void gelu_F32(float *output, const unsigned int n, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, n, nThreads, threadIndex);
    unsigned int i = start;
#if defined(__ARM_NEON)
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4u <= end; i += 4u) {
        const float32x4_t x = vld1q_f32(output + i);
        const float32x4_t x2 = vmulq_f32(x, x);
        const float32x4_t inner = vfmaq_n_f32(one, x2, GELU_COEF_A);
        const float32x4_t argument = vmulq_n_f32(vmulq_f32(x, inner), SQRT_2_OVER_PI);
        const float32x4_t result = vmulq_n_f32(
            vmulq_f32(x, vaddq_f32(one, tanh_neon(argument))), 0.5f);
        vst1q_f32(output + i, result);
    }
#elif defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    for (; i + 8u <= end; i += 8u) {
        const __m256 x = _mm256_loadu_ps(output + i);
        const __m256 x2 = _mm256_mul_ps(x, x);
        const __m256 inner = _mm256_fmadd_ps(x2, _mm256_set1_ps(GELU_COEF_A), one);
        const __m256 argument = _mm256_mul_ps(
            _mm256_mul_ps(x, inner), _mm256_set1_ps(SQRT_2_OVER_PI));
        const __m256 result = _mm256_mul_ps(
            _mm256_mul_ps(x, _mm256_add_ps(one, tanh_avx2(argument))),
            _mm256_set1_ps(0.5f));
        _mm256_storeu_ps(output + i, result);
    }
#endif
    for (; i < end; i++) {
        float x = output[i];
        output[i] = 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x)));
    }
}

static void silu_F32(float *output, const unsigned int n, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, n, nThreads, threadIndex);
    unsigned int i = start;
#if defined(__ARM_NEON)
    const unsigned int count = end - start;
    const unsigned int neonEnd = end - (count % 4);

    for (; i < neonEnd; i += 4) {
        float32x4_t x = vld1q_f32(&output[i]);
        float32x4_t neg_x = vnegq_f32(x);
        float32x4_t exp_negx = expf_neon(neg_x);
        float32x4_t denominator = vaddq_f32(exp_negx, vdupq_n_f32(1.0f));

        float32x4_t recip = vrecpeq_f32(denominator);
        recip = vmulq_f32(recip, vsubq_f32(vdupq_n_f32(2.0f), vmulq_f32(denominator, recip)));

        float32x4_t result = vmulq_f32(x, recip);
        vst1q_f32(output + i, result);
    }
#elif defined(__AVX2__)
    const unsigned int count = end - start;
    const unsigned int avxEnd = end - (count % 8);

    const __m256 ones = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    for (; i < avxEnd; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(output + i);
        __m256 neg_x = _mm256_sub_ps(zero, x_vec);
        __m256 exp_negx = expf_avx2(neg_x);
        __m256 denominator = _mm256_add_ps(ones, exp_negx);
        __m256 result = _mm256_div_ps(x_vec, denominator);
        _mm256_storeu_ps(output + i, result);
    }
#endif
    for (; i < end; i++) {
        float x = output[i];
        output[i] = x / (1.0f + expf(-x));
    }
}

static void add_F32(float *output, const float *x, const unsigned int n, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, n, nThreads, threadIndex);
    for (unsigned int i = start; i < end; i++) {
        output[i] += x[i];
    }
}

static void add_Q80_F32(float *y, const NnBlockQ80 *x, const NnUint n, const NnUint nThreads, const NnUint threadIndex) {
    const NnUint nBlocks = n / Q80_BLOCK_SIZE;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);

#if defined(__ARM_NEON)
    for (unsigned int i = start; i < end; i++) {
        const NnBlockQ80 *xi = &x[i];
        const float xid = CONVERT_F16_TO_F32(xi->d);
        float *y_base = y + i * Q80_BLOCK_SIZE;
        const int8_t *qs = xi->qs;

        for (unsigned int j = 0; j < Q80_BLOCK_SIZE; j += 16) {
            // Load 16x 8-bit quantized values
            const int8x16_t q8 = vld1q_s8(qs + j);
            
            // Split into 8-bit high/low components
            const int8x8_t q8_low = vget_low_s8(q8);
            const int8x8_t q8_high = vget_high_s8(q8);
            
            // Sign extend to 16-bit
            const int16x8_t q16_low = vmovl_s8(q8_low);
            const int16x8_t q16_high = vmovl_s8(q8_high);
            
            // Sign extend to 32-bit and convert to float
            const float32x4_t qf_ll = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_low)));
            const float32x4_t qf_lh = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_low)));
            const float32x4_t qf_hl = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_high)));
            const float32x4_t qf_hh = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_high)));
            
            // Multiply by scale factor
            const float32x4_t sf_ll = vmulq_n_f32(qf_ll, xid);
            const float32x4_t sf_lh = vmulq_n_f32(qf_lh, xid);
            const float32x4_t sf_hl = vmulq_n_f32(qf_hl, xid);
            const float32x4_t sf_hh = vmulq_n_f32(qf_hh, xid);
            
            // Load existing y values
            float32x4_t y_ll = vld1q_f32(y_base + j);
            float32x4_t y_lh = vld1q_f32(y_base + j + 4);
            float32x4_t y_hl = vld1q_f32(y_base + j + 8);
            float32x4_t y_hh = vld1q_f32(y_base + j + 12);
            
            // Accumulate results
            y_ll = vaddq_f32(y_ll, sf_ll);
            y_lh = vaddq_f32(y_lh, sf_lh);
            y_hl = vaddq_f32(y_hl, sf_hl);
            y_hh = vaddq_f32(y_hh, sf_hh);
            
            // Store results back
            vst1q_f32(y_base + j, y_ll);
            vst1q_f32(y_base + j + 4, y_lh);
            vst1q_f32(y_base + j + 8, y_hl);
            vst1q_f32(y_base + j + 12, y_hh);
        }
    }
#elif defined(__AVX2__)
    for (unsigned int i = start; i < end; i++) {
        const NnBlockQ80 *xi = &x[i];
        const float xid = CONVERT_F16_TO_F32(xi->d);

        for (unsigned int j = 0; j < Q80_BLOCK_SIZE; j += 8) {
            __m128i i8_vec = _mm_loadl_epi64((const __m128i*)(xi->qs + j));

            __m256i i32_vec = _mm256_cvtepi8_epi32(i8_vec);

            __m256 f_vec = _mm256_cvtepi32_ps(i32_vec);

            __m256 scale = _mm256_set1_ps(xid);
            __m256 scaled = _mm256_mul_ps(f_vec, scale);

            float* y_ptr = y + i * Q80_BLOCK_SIZE + j;
            __m256 y_vec = _mm256_loadu_ps(y_ptr);
            y_vec = _mm256_add_ps(y_vec, scaled);
            _mm256_storeu_ps(y_ptr, y_vec);
        }
    }
#else
    for (unsigned int i = start; i < end; i++) {
        const NnBlockQ80 *xi = &x[i];
        const float xid = CONVERT_F16_TO_F32(xi->d);
        for (unsigned int j = 0; j < Q80_BLOCK_SIZE; j++) {
            y[i * Q80_BLOCK_SIZE + j] += xid * xi->qs[j];
        }
    }
#endif
}

void softmax_F32(float *x, const NnUint size) {
    if (size == 0)
        return;

#if defined(__ARM_NEON)
    NnUint j;
    float maxVal;
    if (size >= 4) {
        float32x4_t fs;
        float32x4_t fmaxv = vld1q_f32(&x[0]);
        j = size - (size % 4);
        for (NnUint i = 4; i < j; i += 4) {
            fs = vld1q_f32(&x[i]);
            fmaxv = vmaxq_f32(fmaxv, fs);
        }
        maxVal = vmaxvq_f32(fmaxv);
    } else {
        maxVal = x[0];
        j = 1;
    }
    for (; j < size; j++)
        maxVal = fmaxf(maxVal, x[j]);

    const float32x4_t maxVal_vec = vdupq_n_f32(maxVal);
    float32x4_t sumv = vdupq_n_f32(0.0f);
    NnUint i = 0;
    for (; i + 4 <= size; i += 4) {
        float32x4_t val = vld1q_f32(x + i);
        val = vsubq_f32(val, maxVal_vec);
        val = expf_neon(val);
        vst1q_f32(x + i, val);
        sumv = vaddq_f32(sumv, val);
    }

    float32x2_t sum_lo = vadd_f32(vget_low_f32(sumv), vget_high_f32(sumv));
    float sum = vget_lane_f32(sum_lo, 0) + vget_lane_f32(sum_lo, 1);

    for (; i < size; i++) {
        x[i] = expf(x[i] - maxVal);
        sum += x[i];
    }

    if (sum == 0.0f)
        sum = 0.000001f;

    const float inv_sum = 1.0f / sum;
    const float32x4_t inv_sum_vec = vdupq_n_f32(inv_sum);

    i = 0;
    for (; i + 4 <= size; i += 4) {
        float32x4_t val = vld1q_f32(x + i);
        val = vmulq_f32(val, inv_sum_vec);
        vst1q_f32(x + i, val);
    }
    for (; i < size; ++i)
        x[i] /= sum;
#elif defined(__AVX2__)
    float maxVal;
    const unsigned avxEnd = size - (size % 8);
    NnUint i = 0;

    if (avxEnd >= 8) {
        __m256 max_vec = _mm256_loadu_ps(x);
        i = 8;
        for (; i < avxEnd; i += 8) {
            __m256 vec = _mm256_loadu_ps(&x[i]);
            max_vec = _mm256_max_ps(max_vec, vec);
        }
        maxVal = horizontalMax_avx2(max_vec);
    } else {
        maxVal = x[0];
        i = 1;
    }
    for (; i < size; ++i) {
        if (x[i] > maxVal)
            maxVal = x[i];
    }

    __m256 max_val_vec = _mm256_set1_ps(maxVal);
    __m256 sum_vec = _mm256_setzero_ps();
    float sum = 0.0f;
    i = 0;
    for (; i < avxEnd; i += 8) {
        __m256 vec = _mm256_loadu_ps(&x[i]);
        vec = _mm256_sub_ps(vec, max_val_vec);
        vec = expf_avx2(vec);
        _mm256_storeu_ps(&x[i], vec);
        sum_vec = _mm256_add_ps(sum_vec, vec);
    }
    sum = horizontalSum_avx2(sum_vec);
    for (; i < size; ++i) {
        x[i] = expf(x[i] - maxVal);
        sum += x[i];
    }

    if (sum == 0.0f)
        sum = 0.000001f;

    const float inv_sum = 1.0f / sum;
    const __m256 inv_sum_vec = _mm256_set1_ps(inv_sum);

    i = 0;
    for (; i < avxEnd; i += 8) {
        __m256 vec = _mm256_loadu_ps(x + i);
        vec = _mm256_mul_ps(vec, inv_sum_vec);
        _mm256_storeu_ps(x + i, vec);
    }
    for (; i < size; i++)
        x[i] *= inv_sum;
#else
    float maxVal = x[0];
    for (NnUint i = 1; i < size; i++) {
        if (x[i] > maxVal)
            maxVal = x[i];
    }
    float sum = 0.0f;
    for (NnUint i = 0; i < size; i++) {
        x[i] = expf(x[i] - maxVal);
        sum += x[i];
    }
    if (sum == 0.0)
        sum = 0.000001;
    for (NnUint i = 0; i < size; i++)
        x[i] /= sum;
#endif
}

static float dotProduct_F32(const float *a, const float *b, const unsigned int size) {
    float sum = 0.0f;
    unsigned int s = 0;
#if defined(__ARM_NEON)
    float32x4_t fa;
    float32x4_t fb;
    float32x4_t fs = vmovq_n_f32(0);
    s = size - (size % 4);
    for (unsigned int i = 0; i < s; i += 4) {
        fa = vld1q_f32(&a[i]);
        fb = vld1q_f32(&b[i]);
        fs = vmlaq_f32(fs, fa, fb);
    }
    sum = vaddvq_f32(fs);
#elif defined(__AVX2__)
    __m256 a0, b0;
    __m256 u = _mm256_set1_ps(0.0f);
    s = size - (size % 8);
    for (unsigned int i = 0; i < s; i += 8) {
        a0 = _mm256_loadu_ps(&a[i]);
        b0 = _mm256_loadu_ps(&b[i]);
        u = _mm256_fmadd_ps(a0, b0, u);
    }
    sum = horizontalSum_avx2(u);
#endif
    for (; s < size; s++)
        sum += a[s] * b[s];
    return sum;
}

static void multiheadAtt_F32(
    float *y, const float *q, float *att, float *keyCache, float *valueCache,
    const NnUint attentionLength, const NnUint nHeads, const NnUint nHeads0, const NnUint nKvHeads, const NnUint kvDim0, const NnUint headDim, const NnUint seqLen,
    const NnUint nThreads, const NnUint threadIndex) 
{
    SPLIT_THREADS(h0Start, h0End, nHeads0, nThreads, threadIndex);
    const NnUint kvMul = nHeads / nKvHeads;
    const float headDimRoot = sqrtf(headDim);

    for (NnUint h0 = h0Start; h0 < h0End; h0++) {
        const float *hQ = &q[h0 * headDim];
        const NnUint headIndex = h0 / kvMul;
        const float *hKc = &keyCache[headIndex * headDim];
        const float *hVc = &valueCache[headIndex * headDim];
        float *hAtt = &att[h0 * seqLen];

        for (NnUint t = 0; t < attentionLength; t++) {
            const float *posK = &hKc[t * kvDim0];
            const float score = dotProduct_F32(hQ, posK, headDim) / headDimRoot;
            hAtt[t] = score;
        }

        softmax_F32(hAtt, attentionLength);

        float *hY = &y[h0 * headDim];
        std::memset(hY, 0, headDim * sizeof(float));

        for (NnUint t = 0; t < attentionLength; t++) {
            const float *posV = &hVc[t * kvDim0];
            const float posA = hAtt[t];
            for (int i = 0; i < headDim; i++) {
                hY[i] += posA * posV[i];
            }
        }
    }
}

#if defined(__AVX2__) && defined(__F16C__)
// multiheadAtt_F32 over 16-bit key/value caches (large batches; small ones use the split version)
static void multiheadAtt_F16(
    float *y, const float *q, float *att, const std::uint16_t *keyCache, const std::uint16_t *valueCache,
    const NnUint attentionLength, const NnUint nHeads, const NnUint nHeads0, const NnUint nKvHeads, const NnUint kvDim0, const NnUint headDim, const NnUint seqLen,
    const NnUint nThreads, const NnUint threadIndex)
{
    SPLIT_THREADS(h0Start, h0End, nHeads0, nThreads, threadIndex);
    const NnUint kvMul = nHeads / nKvHeads;
    const float headDimRoot = sqrtf(headDim);
    for (NnUint h0 = h0Start; h0 < h0End; h0++) {
        const float *hQ = &q[h0 * headDim];
        (void)kvDim0;
        const std::uint16_t *hKc = &keyCache[(NnSize)(h0 / kvMul) * seqLen * headDim];
        const std::uint16_t *hVc = &valueCache[(NnSize)(h0 / kvMul) * seqLen * headDim];
        float *hAtt = &att[h0 * seqLen];
        for (NnUint t = 0; t < attentionLength; t++) {
            const std::uint16_t *k = &hKc[(NnSize)t * headDim];
            __m256 u = _mm256_setzero_ps();
            for (NnUint i = 0; i < headDim; i += 8)
                u = _mm256_fmadd_ps(_mm256_loadu_ps(&hQ[i]), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&k[i])), u);
            hAtt[t] = horizontalSum_avx2(u) / headDimRoot;
        }
        softmax_F32(hAtt, attentionLength);
        float *hY = &y[h0 * headDim];
        std::memset(hY, 0, headDim * sizeof(float));
        for (NnUint t = 0; t < attentionLength; t++) {
            const std::uint16_t *v = &hVc[(NnSize)t * headDim];
            const __m256 a = _mm256_set1_ps(hAtt[t]);
            for (NnUint i = 0; i < headDim; i += 8)
                _mm256_storeu_ps(&hY[i], _mm256_fmadd_ps(a, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&v[i])), _mm256_loadu_ps(&hY[i])));
        }
    }
}
#endif

static void mul_F32(float *y, const float *x, const float *m, const NnUint n, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, n, nThreads, threadIndex);
    unsigned int i = start;

#if defined(__ARM_NEON)
    const unsigned int count = end - start;
    const unsigned int neonEnd = end - (count % 4);
    for (; i < neonEnd; i += 4) {
        float32x4_t out_vec = vld1q_f32(&x[i]);
        float32x4_t x_vec = vld1q_f32(&m[i]);
        float32x4_t res_vec = vmulq_f32(out_vec, x_vec);
        vst1q_f32(&y[i], res_vec);
    }
#elif defined(__AVX2__)
    const unsigned int count = end - start;
    const unsigned int avxEnd = end - (count % 8);
    for (; i < avxEnd; i += 8) {
        __m256 out_vec = _mm256_loadu_ps(&x[i]);
        __m256 x_vec = _mm256_loadu_ps(&m[i]);
        __m256 res_vec = _mm256_mul_ps(out_vec, x_vec);
        _mm256_storeu_ps(&y[i], res_vec);
    }
#endif
    for (; i < end; i++)
        y[i] = x[i] * m[i];
}

static void scale_F32(const float *i, float *o, const float s, NnSize size, NnUint nThreads, NnUint threadIndex) {
    SPLIT_THREADS(start, end, size, nThreads, threadIndex);
    NnUint x = start;
#if defined(__ARM_NEON)
    const float32x4_t scale = vdupq_n_f32(s);
    for (; x + 4u <= end; x += 4u) {
        const float32x4_t input = vld1q_f32(i + x);
        vst1q_f32(o + x, vmulq_f32(input, scale));
    }
#elif defined(__AVX2__)
    const __m256 scale = _mm256_set1_ps(s);
    for (; x + 8u <= end; x += 8u) {
        const __m256 input = _mm256_loadu_ps(i + x);
        _mm256_storeu_ps(o + x, _mm256_mul_ps(input, scale));
    }
#endif
    for (; x < end; x++)
        o[x] = i[x] * s;
}

static void mul_Q80_F32(float *y, const float *x, const NnBlockQ80 *m, const NnUint n, const NnUint nThreads, const NnUint threadIndex) {
    const NnUint nBlocks = n / Q80_BLOCK_SIZE;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);
    for (NnUint i = start; i < end; i++) {
        const NnBlockQ80 *b = &m[i];
        float d = CONVERT_F16_TO_F32(b->d);
        for (NnUint j = 0; j < Q80_BLOCK_SIZE; j++) {
            NnUint k = i * Q80_BLOCK_SIZE + j;
            y[k] = x[k] * d * b->qs[j];
        }
    }
}

static void copy_UNK(NnByte *output, const NnByte *x, NnSize size, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, size, nThreads, threadIndex);
    NnUint s = end - start;
    if (s != 0)
        std::memcpy(&output[start], &x[start], s);
}


static void ropeLlama_F32(float* x, const float *cache, bool isQ, const NnUint pos, const NnRopeSlice *slice, const NnUint nThreads, const NnUint threadIndex) {
    const NnUint dim0Half = (isQ ? slice->qDim0 : slice->kvDim0) / 2;
    const NnUint shift = isQ ? slice->qShift : 0;
    SPLIT_THREADS(s, e, dim0Half, nThreads, threadIndex);
    const NnUint iStart = s * 2;
    const NnUint iEnd = e * 2;

    const float *posCache = &cache[pos * slice->sliceDim + shift];

    NnUint i = iStart;
#if defined(__AVX2__)
    for (; i + 8u <= iEnd; i += 8u) {
        const __m256 v = _mm256_loadu_ps(x + i);          // [v0, v1, v2, v3, v4, v5, v6, v7]
        const __m256 c = _mm256_loadu_ps(posCache + i);   // [c0, s0, c1, s1, c2, s2, c3, s3]
        const __m256 v_swap = _mm256_permute_ps(v, 0xB1); // [v1, v0, v3, v2, ...]
        const __m256 cos_dup = _mm256_moveldup_ps(c);     // [c0, c0, c1, c1, ...]
        const __m256 sin_dup = _mm256_movehdup_ps(c);     // [s0, s0, s1, s1, ...]
        // addsub: even lanes = v*cos - v_swap*sin, odd lanes = v*cos + v_swap*sin
        const __m256 res = _mm256_fmaddsub_ps(v, cos_dup, _mm256_mul_ps(v_swap, sin_dup));
        _mm256_storeu_ps(x + i, res);
    }
#endif
    for (; i < iEnd; i += 2) {
        const float fcr = posCache[i];
        const float fci = posCache[i + 1];
        const float v0 = x[i];
        const float v1 = x[i + 1];
        x[i] = v0 * fcr - v1 * fci;
        x[i + 1] = v0 * fci + v1 * fcr;
    }
}

static void ropeFalcon_F32(float* x, const float *cache, bool isQ, const NnUint pos, const NnRopeSlice *slice, const NnUint nThreads, const NnUint threadIndex) {
    unsigned int dim0 =  isQ ? slice->qDim0 : slice->kvDim0;
    assert(dim0 % slice->headDim == 0);
    unsigned int nHeads0 = dim0 / slice->headDim;
    SPLIT_THREADS(h0s, h0e, nHeads0, nThreads, threadIndex);

    const float *posCache = &cache[pos * slice->headDim];

    for (unsigned int h = h0s; h < h0e; h++) {
        const unsigned int o = h * slice->headDim;
        for (unsigned int j = 0; j < slice->headDim / 2; j++) {
            const float fcr0 = posCache[j];
            const float fci0 = posCache[j + slice->headDim / 2];

            float q0 = x[o + j];
            float q1 = x[o + j + slice->headDim / 2];
            x[o + j] = q0 * fcr0 - q1 * fci0;
            x[o + j + slice->headDim / 2] = q0 * fci0 + q1 * fcr0;
        }
    }
}

static void mergeSum_F32(float **output, float **input, const NnSize size, const NnSize batchSize, const NnSize nBatches, const NnSize nZ, const NnUint nThreads, const NnUint threadIndex, const float *scale = nullptr) {
    SPLIT_THREADS(start, end, size, nThreads, threadIndex);

    for (NnUint y = 0u; y < batchSize; y++) {
        if (scale != nullptr) {
            for (NnUint x = start; x < end; x++)
                output[y][x] = 0.0f;
            for (NnUint z = 0u; z < nZ; z++) {
                const float sz = scale[z * nBatches + y];
                const float *in = input[y + z * nBatches];
                for (NnUint x = start; x < end; x++)
                    output[y][x] += sz * in[x];
            }
            continue;
        }
        for (NnUint x = start; x < end; x++) {
            float s = 0.0f;
            for (NnUint z = 0u; z < nZ; z++)
                s += input[y + z * nBatches][x];
            output[y][x] = s;
        }
    }
}

static void topk_F32(const float *x, NnUint *y, NnSize size, NnUint k) {
    assert(k <= size);
    assert(k > 0u);

    std::vector<NnUint> items(size);
    for (NnSize i = 0u; i < size; i++)
        items[i] = i;

    std::sort(items.begin(), items.end(),
        [&x](int a, int b) {
            return x[a] > x[b];
        }
    );

    for (NnUint i = 0u; i < k; i++)
        y[i] = items[i];
}

//

static void mergeAddForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnMergeAddOpCodeConfig *config = (NnMergeAddOpCodeConfig *)context->opConfig;
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);
    const NnUint dim = context->outputSize.x;
    const NnUint nSlices = context->inputSize.x / dim;
    SPLIT_THREADS(start, end, dim, nThreads, threadIndex);

    for (NnUint batchIndex = batchRange.begin; batchIndex < batchRange.end; batchIndex++) {
        float *output = (float *)context->output[batchIndex];
        const float *input = (const float *)context->input[batchIndex];
        NnUint i = start;
#if defined(__AVX2__)
        for (; i + 8u <= end; i += 8u) {
            __m256 acc = _mm256_loadu_ps(output + i);
            for (NnUint sl = 0u; sl < nSlices; sl++)
                acc = _mm256_add_ps(acc, _mm256_loadu_ps(input + (NnSize)sl * dim + i));
            _mm256_storeu_ps(output + i, acc);
        }
#endif
        for (; i < end; i++) {
            float acc = output[i];
            for (NnUint sl = 0u; sl < nSlices; sl++)
                acc += input[(NnSize)sl * dim + i];
            output[i] = acc;
        }
    }
}

static void mergeAddForward_Q80_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    assert(context->inputSize.floatType == F_Q80);
    assert(context->outputSize.floatType == F_32);

    const NnMergeAddOpCodeConfig *config = (NnMergeAddOpCodeConfig *)context->opConfig;
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);
    NnUint nSlices = context->inputSize.x / context->outputSize.x;
    NnUint xSize = context->outputSize.x / Q80_BLOCK_SIZE;
    for (NnUint batchIndex = batchRange.begin; batchIndex < batchRange.end; batchIndex++) {
        float *output = (float *)context->output[batchIndex];
        NnBlockQ80 *input = (NnBlockQ80 *)context->input[batchIndex];
        for (NnUint sliceIndex = 0; sliceIndex < nSlices; sliceIndex++) {
            add_Q80_F32(
                output,
                &input[sliceIndex * xSize],
                context->outputSize.x,
                nThreads,
                threadIndex);
        }
    }
}

static void mergeSumForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.z, 1u);
    assert(context->inputSize.z >= 1u);

    mergeSum_F32(
        (float **)context->output,
        (float **)context->input,
        context->outputSize.x,
        batchSize,
        context->nBatches,
        context->inputSize.z,
        nThreads,
        threadIndex,
        ((const NnMergeSumOpCodeConfig *)context->opConfig)->fusedScaleBufferIndexPlus1 > 0u
            ? (const float *)context->buffers[((const NnMergeSumOpCodeConfig *)context->opConfig)->fusedScaleBufferIndexPlus1 - 1u]
            : nullptr);
}

static void initEmbeddingForward(NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.x, 1);
    ASSERT_EQ(context->inputSize.y, context->nBatches);
    ASSERT_EQ(context->weightSize.x, context->outputSize.x);
}

static NnUint floatToUintInRange(
    const float value,
    const NnUint begin,
    const NnUint end,
    const char *error)
{
    const double number = (double)value;
    if (!std::isfinite(value) || std::floor(value) != value ||
        number < (double)begin || number >= (double)end)
        throw std::runtime_error(error);
    return (NnUint)value;
}

static void embeddingForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    NnSize dimSize = getBytes(F_32, context->outputSize.x);

    for (NnUint batchIndex = 0; batchIndex < batchSize; batchIndex++) {
        const NnUint token = floatToUintInRange(
            *((float *)context->input[batchIndex]), 0u, context->weightSize.y,
            "EMBEDDING token must be an integer inside the vocabulary");
        copy_UNK(
            context->output[batchIndex],
            &context->weight[token * dimSize],
            dimSize,
            nThreads,
            threadIndex);
    }
}

static void embeddingForward_F32_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    NnSize dimSize = getBytes(F_32, context->outputSize.x);

    for (NnUint batchIndex = 0; batchIndex < batchSize; batchIndex++) {
        const NnUint token = floatToUintInRange(
            *((float *)context->input[batchIndex]), 0u, context->weightSize.y,
            "EMBEDDING token must be an integer inside the vocabulary");
        quantizeF32toQ80(
            (float *)&context->weight[token * dimSize],
            (NnBlockQ80 *)context->output[batchIndex],
            context->outputSize.x,
            nThreads,
            threadIndex);
    }
}

static void embeddingForward_F32_Q80_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnSize rowBytes = getBytes(F_Q80, context->outputSize.x);

    for (NnUint batchIndex = 0; batchIndex < batchSize; batchIndex++) {
        const NnUint token = floatToUintInRange(
            *((float *)context->input[batchIndex]), 0u, context->weightSize.y,
            "EMBEDDING token must be an integer inside the vocabulary");
        dequantizeQ80toF32(
            (const NnBlockQ80 *)&context->weight[(NnSize)token * rowBytes],
            (float *)context->output[batchIndex],
            context->outputSize.x,
            nThreads,
            threadIndex);
    }
}

static void initInvRmsForward(NnCpuOpContext *context) {
    NnRmsNormOpConfig *config = (NnRmsNormOpConfig *)context->opConfig;
    assert(context->outputSize.x >= config->nColumns);
    ASSERT_EQ(context->inputSize.y, context->nBatches);
    ASSERT_EQ(context->outputSize.y, context->nBatches);
}

static void invRmsForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnInvRmsOpConfig *config = (NnInvRmsOpConfig *)context->opConfig;
    const NnUint colSize = context->inputSize.x / config->nColumns;
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);

    for (NnUint batchIndex = batchRange.begin + threadIndex; batchIndex < batchRange.end; batchIndex += nThreads) {
        float *input = (float *)context->input[batchIndex];
        float *output = (float *)context->output[batchIndex];
        DEBUG_VECTOR(context, "input", input);
        for (NnUint colIndex = 0; colIndex < config->nColumns; colIndex++) {
            float rms = invRms_F32(
                &input[colIndex * colSize],
                colSize,
                config->epsilon);
            output[colIndex] = rms;
            DEBUG_SCALAR(context, "output", rms);
        }
    }
}

static void initRmsNormForward_ANY_F32_F32(NnCpuOpContext *context) {
    NnRmsNormOpConfig *config = (NnRmsNormOpConfig *)context->opConfig;
    NnBufferConfig *rmsBufferConfig = &context->bufferConfigs[config->invRmsBufferIndex];
    ASSERT_EQ(context->inputSize.y, context->nBatches);
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.x % config->nColumns, 0);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.y, context->nBatches);
    ASSERT_EQ(context->weightSize.floatType, F_32);
    ASSERT_EQ(context->weightSize.y, 1);
    ASSERT_EQ(context->weightSize.x, context->inputSize.x / config->nColumns);
    ASSERT_EQ(rmsBufferConfig->size.floatType, F_32);
    assert(rmsBufferConfig->size.x >= config->nColumns);
    ASSERT_EQ(rmsBufferConfig->size.y, context->nBatches);
}

static void rmsNormForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_32);

    const NnRmsNormOpConfig *config = (NnRmsNormOpConfig *)context->opConfig;
    const float *weight = (float *)context->weight;
    const NnUint invRmsBatchSize = context->bufferConfigs[config->invRmsBufferIndex].size.x;
    const float *invRms = (float *)context->buffers[config->invRmsBufferIndex];
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);

    const NnUint colSize = context->weightSize.x;
    if (config->fusedInvRms) {
        for (NnUint batchIndex = batchRange.begin; batchIndex < batchRange.end; batchIndex++) {
            float *input = (float *)context->input[batchIndex];
            float *output = (float *)context->output[batchIndex];
            if (input == output) {
                // In place: a thread owns whole columns, so nobody reads a column another thread already normalized.
                SPLIT_THREADS(colStart, colEnd, config->nColumns, nThreads, threadIndex);
                for (NnUint c = colStart; c < colEnd; c++)
                    rmsNorm_F32(&output[c * colSize], &input[c * colSize],
                        invRms_F32(&input[c * colSize], colSize, config->fusedEpsilon), weight, colSize, 1u, 0u);
            } else {
                for (NnUint c = 0; c < config->nColumns; c++)
                    rmsNorm_F32(&output[c * colSize], &input[c * colSize],
                        invRms_F32(&input[c * colSize], colSize, config->fusedEpsilon), weight, colSize, nThreads, threadIndex);
            }
        }
        return;
    }
    for (NnUint batchIndex = batchRange.begin; batchIndex < batchRange.end; batchIndex++) {
        float *input = (float *)context->input[batchIndex];
        float *output = (float *)context->output[batchIndex];
        DEBUG_VECTOR(context, "input", input);
        for (NnUint colIndex = 0; colIndex < config->nColumns; colIndex++) {
            rmsNorm_F32(
                &output[colIndex * colSize],
                &input[colIndex * colSize],
                invRms[batchIndex * invRmsBatchSize + colIndex],
                weight,
                colSize,
                nThreads,
                threadIndex);
        }
        DEBUG_VECTOR(context, "output", output);
    }
}

static void rmsNormForward_Q80_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_Q80);

    const NnRmsNormOpConfig *config = (NnRmsNormOpConfig *)context->opConfig;
    ASSERT_EQ(config->nColumns, 1); // TODO: add support multiple columns
    if (config->fusedInvRms)
        throw std::runtime_error("Fused invRms is not supported for Q80 rmsNorm input");

    const float *weight = (float *)context->weight;
    const float *invRms = (float *)context->buffers[config->invRmsBufferIndex];
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);

    for (NnUint batchIndex = batchRange.begin; batchIndex < batchRange.end; batchIndex++) {
        NnBlockQ80 *input = (NnBlockQ80 *)context->input[batchIndex];
        float *output = (float *)context->output[batchIndex];
        rmsNorm_Q80_F32_F32(
            output,
            input,
            invRms[batchIndex],
            weight,
            context->inputSize.x,
            nThreads,
            threadIndex);
        DEBUG_VECTOR(context, "output", output);
    }
}

static void rmsNormZeroCenteredForward_F32_F32_F32(
    NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_32);

    const NnRmsNormOpConfig *config = (NnRmsNormOpConfig *)context->opConfig;
    const float *weight = (float *)context->weight;
    const NnUint invRmsBatchSize = context->bufferConfigs[config->invRmsBufferIndex].size.x;
    const float *invRms = (float *)context->buffers[config->invRmsBufferIndex];
    const NnUint colSize = context->weightSize.x;
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);

    for (NnUint batchIndex = batchRange.begin; batchIndex < batchRange.end; batchIndex++) {
        const float *input = (float *)context->input[batchIndex];
        float *output = (float *)context->output[batchIndex];
        for (NnUint colIndex = 0; colIndex < config->nColumns; colIndex++) {
            rmsNormZeroCentered_F32(
                &output[colIndex * colSize],
                &input[colIndex * colSize],
                invRms[batchIndex * invRmsBatchSize + colIndex],
                weight, colSize, nThreads, threadIndex);
        }
    }
}

static void initMatmulForward(NnCpuOpContext *context) {
    const NnMatmulOpConfig *config = (NnMatmulOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.y, context->nBatches);
    ASSERT_EQ(context->outputSize.y, context->nBatches);
    ASSERT_EQ(context->inputSize.x, context->weightSize.y);
    ASSERT_EQ(context->inputSize.z, std::max(config->nActiveExperts, 1u));
    ASSERT_EQ(context->outputSize.x, context->weightSize.x);
    ASSERT_EQ(context->outputSize.z, std::max(config->nActiveExperts, 1u));
    ASSERT_EQ(context->weightSize.z, std::max(config->nExperts, 1u));

    if (!context->hasInputContinuousMemory)
        printf("🚧 Op %s does not have contiguous memory for input\n", context->name);
    if (!context->hasOutputContinuousMemory)
        printf("🚧 Op %s does not have contiguous memory for output\n", context->name);

}

static bool matmulForward_llamafile(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnMatmulOpConfig *config = (const NnMatmulOpConfig *)context->opConfig;
    if (config->batchMode != BATCH_MODE_ALL || config->nExperts != 0u || batchSize == 1u ||
        !context->hasInputContinuousMemory || !context->hasOutputContinuousMemory ||
        context->inputSize.z != 1u)
        return false;

    const NnUint n = context->weightSize.y / getBlockSize(context->inputSize.floatType);
    const NnUint d = context->weightSize.x;
    return llamafile_sgemm(
        d, batchSize, n,
        context->weight, n,
        context->input[0], n,
        context->output[0], d,
        threadIndex, nThreads, 0,
        context->weightSize.floatType,
        context->inputSize.floatType,
        F_32
    );
}

#if defined(__AVX2__) && defined(__F16C__)
static void matmul_F32_F16w_F32(float *output, const float *x, const std::uint16_t *w, const NnUint n, const NnUint d, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, d, nThreads, threadIndex);
    NnUint r = start;
    for (; r + 3u < end; r += 4u) {
        const std::uint16_t *r0 = &w[(NnSize)r * n];
        const std::uint16_t *r1 = &w[(NnSize)(r + 1u) * n];
        const std::uint16_t *r2 = &w[(NnSize)(r + 2u) * n];
        const std::uint16_t *r3 = &w[(NnSize)(r + 3u) * n];
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (NnUint j = 0u; j < n; j += 8u) {
            const __m256 xv = _mm256_loadu_ps(&x[j]);
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&r0[j])), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&r1[j])), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&r2[j])), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&r3[j])), xv, a3);
        }
        output[r] = horizontalSum_avx2(a0); output[r + 1u] = horizontalSum_avx2(a1);
        output[r + 2u] = horizontalSum_avx2(a2); output[r + 3u] = horizontalSum_avx2(a3);
    }
    for (; r < end; r++) {
        const std::uint16_t *row = &w[(NnSize)r * n];
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        NnUint j = 0;
        for (; j + 16 <= n; j += 16) {
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&row[j])), _mm256_loadu_ps(&x[j]), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&row[j + 8])), _mm256_loadu_ps(&x[j + 8]), a1);
        }
        for (; j < n; j += 8)
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&row[j])), _mm256_loadu_ps(&x[j]), a0);
        output[r] = horizontalSum_avx2(_mm256_add_ps(a0, a1));
    }
}

static void matmul_F32_Q80w_F32(float *output, const float *x, const NnBlockQ80 *w, const NnUint n, const NnUint d, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, d, nThreads, threadIndex);
    if (start >= end) return;
    const NnUint nb = n / Q80_BLOCK_SIZE;
    NnBlockQ80 xqStack[256];
    float xdStack[256];
    std::vector<NnBlockQ80> xqHeap;
    std::vector<float> xdHeap;
    NnBlockQ80 *xq = xqStack;
    float *xd = xdStack;
    if (nb > 256u) { xqHeap.resize(nb); xdHeap.resize(nb); xq = xqHeap.data(); xd = xdHeap.data(); }
    quantizeF32toQ80(x, xq, n, 1u, 0u);
    for (NnUint j = 0u; j < nb; j++) xd[j] = CONVERT_F16_TO_F32(xq[j].d);
    const __m256i ones16 = _mm256_set1_epi16(1);
    auto dotBlock = [&](const NnBlockQ80 &wb, const __m256i xqv) -> float {
        const __m256i wq = _mm256_loadu_si256((const __m256i *)wb.qs);
        const __m256i aw = _mm256_sign_epi8(wq, wq);
        const __m256i sx = _mm256_sign_epi8(xqv, wq);
        const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
        return (float)horizontalSumI32_avx2(s32) * CONVERT_F16_TO_F32(wb.d);
    };
    NnUint r = start;
    for (; r + 3u < end; r += 4u) {
        const NnBlockQ80 *r0 = &w[(NnSize)r * nb];
        const NnBlockQ80 *r1 = &w[(NnSize)(r + 1u) * nb];
        const NnBlockQ80 *r2 = &w[(NnSize)(r + 2u) * nb];
        const NnBlockQ80 *r3 = &w[(NnSize)(r + 3u) * nb];
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (NnUint j = 0u; j < nb; j++) {
            const __m256i xqv = _mm256_loadu_si256((const __m256i *)xq[j].qs);
            const float xdj = xd[j];
            a0 += dotBlock(r0[j], xqv) * xdj;
            a1 += dotBlock(r1[j], xqv) * xdj;
            a2 += dotBlock(r2[j], xqv) * xdj;
            a3 += dotBlock(r3[j], xqv) * xdj;
        }
        output[r] = a0; output[r + 1u] = a1; output[r + 2u] = a2; output[r + 3u] = a3;
    }
    for (; r < end; r++) {
        const NnBlockQ80 *row = &w[(NnSize)r * nb];
        float a0 = 0.0f;
        for (NnUint j = 0u; j < nb; j++) {
            const __m256i xqv = _mm256_loadu_si256((const __m256i *)xq[j].qs);
            a0 += dotBlock(row[j], xqv) * xd[j];
        }
        output[r] = a0;
    }
}
#endif

static void matmulForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
#if defined(__AVX2__) && defined(__F16C__)
    if (context->weightQ80) {
        const NnMatmulOpConfig *config = (NnMatmulOpConfig *)context->opConfig;
        const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);
        for (NnUint y = batchRange.begin; y < batchRange.end; y++)
            matmul_F32_Q80w_F32((float *)context->output[y], (const float *)context->input[y],
                (const NnBlockQ80 *)context->weight, context->weightSize.y, context->weightSize.x, nThreads, threadIndex);
        return;
    }
    if (context->weightF16) {
        const NnMatmulOpConfig *config = (NnMatmulOpConfig *)context->opConfig;
        const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);
        for (NnUint y = batchRange.begin; y < batchRange.end; y++)
            matmul_F32_F16w_F32((float *)context->output[y], (const float *)context->input[y],
                (const std::uint16_t *)context->weight, context->weightSize.y, context->weightSize.x, nThreads, threadIndex);
        return;
    }
#endif
    // Small batches (speculative verification) use the same per-row kernel as single tokens, so results match exactly.
    if (batchSize > 16u && matmulForward_llamafile(nThreads, threadIndex, batchSize, context))
        return;

    const NnMatmulOpConfig *config = (NnMatmulOpConfig *)context->opConfig;
    const NnUint nActiveExpertsOr1 = std::max(config->nActiveExperts, 1u);
    const float *activeExpertIndexes = (const float *)context->buffers[config->activeExpertIndexesBufferIndex];
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);

    for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
        for (NnUint e = 0; e < nActiveExpertsOr1; e++) {
            const NnUint activeExpertIndex = config->nActiveExperts == 0u
                ? 0u
                : (NnUint)activeExpertIndexes[y * config->nActiveExperts + e];

            float *output = (float *)context->output[e * context->outputSize.y + y];
            matmul_F32_F32_F32(
                output,
                (float *)context->input[e * context->inputSize.y + y],
                (float *)&context->weight[activeExpertIndex * context->weightSize.nBytesXY],
                context->weightSize.y,
                context->weightSize.x,
                nThreads,
                threadIndex);
            DEBUG_VECTOR(context, "output", output);
        }
    }
}

// ---- Q40 8-row interleaved layout + GEMV, ported from llama.cpp (MIT): ggml-cpu/repack.cpp make_block_q4_0x8
// and arch/x86/repack.cpp gemv_q4_b32_8x8_q8_0_lut_avx. Disable with DLLAMA_NO_REPACK=1.
typedef struct {
    std::uint16_t d[8];
    std::uint8_t qs[128];
} NnBlockQ40x8;
static_assert(sizeof(NnBlockQ40x8) == 8 * sizeof(NnBlockQ40), "repack must keep the weight size");

typedef struct {
    std::uint8_t e[8];
    std::uint8_t qs[128];
} NnBlockMXFP4x8;
static_assert(sizeof(NnBlockMXFP4x8) == 8 * sizeof(NnBlockMXFP4), "repack must keep the weight size");

typedef struct {
    std::uint16_t d[8];
    std::int8_t qs[256];
} NnBlockQ80x8;
static_assert(sizeof(NnBlockQ80x8) == 8 * sizeof(NnBlockQ80), "repack must keep the weight size");

static bool envSet(const char *name) {
    const char *v = std::getenv(name);
    return v != nullptr && v[0] == '1';
}

void repackWeightIfPossible(NnCpuOpContext *context) {
#if defined(__AVX2__) && defined(__F16C__)
    if (context->isIndexer && context->weightSize.floatType == F_32 && !envSet("DLLAMA_INDEXER_F32")) {
        const NnQwen4IndexerOpConfig *cfg = (const NnQwen4IndexerOpConfig *)context->opConfig;
        const NnSize dim = context->inputSize.x;
        const NnSize nProjRows = ((NnSize)cfg->nHeads + 1u) * cfg->headDim;
        if (!envSet("DLLAMA_INDEXER_F16") && dim % Q80_BLOCK_SIZE == 0u) {
            const NnUint nb = (NnUint)(dim / Q80_BLOCK_SIZE);
            const float *src = (const float *)context->weight;
            NnBlockQ80 *dst = (NnBlockQ80 *)context->weight;
            std::vector<NnBlockQ80> rowTmp(nb);
            for (NnSize r = 0; r < nProjRows; r++) {
                quantizeF32toQ80(&src[r * dim], rowTmp.data(), (NnUint)dim, 1u, 0u);
                std::memcpy(&dst[r * nb], rowTmp.data(), (NnSize)nb * sizeof(NnBlockQ80));
            }
            context->weightQ80 = true;
            return;
        }
        const NnSize projElems = nProjRows * dim;
        const float *src = (const float *)context->weight;
        std::uint16_t *dst = (std::uint16_t *)context->weight;
        for (NnSize i = 0; i < projElems; i++) {
            const std::uint16_t v = _cvtss_sh(src[i], _MM_FROUND_TO_NEAREST_INT);
            std::memcpy(&dst[i], &v, sizeof(v));
        }
        context->weightF16 = true;
        return;
    }
    if (context->isMatmul && context->weightSize.floatType == F_32 && context->inputSize.floatType == F_32 &&
        std::strstr(context->name, "moe_gate") != nullptr && context->weightSize.y % Q80_BLOCK_SIZE == 0u && envSet("DLLAMA_ROUTER_Q80")) {
        const NnUint d = context->weightSize.x;
        const NnUint n = context->weightSize.y;
        const NnUint nb = n / Q80_BLOCK_SIZE;
        const float *src = (const float *)context->weight;
        NnBlockQ80 *dst = (NnBlockQ80 *)context->weight;
        std::vector<NnBlockQ80> rowTmp(nb);
        for (NnUint r = 0u; r < d; r++) {
            quantizeF32toQ80(&src[(NnSize)r * n], rowTmp.data(), n, 1u, 0u);
            std::memcpy(&dst[(NnSize)r * nb], rowTmp.data(), (NnSize)nb * sizeof(NnBlockQ80));
        }
        context->weightQ80 = true;
        return;
    }
    if (context->isMatmul && context->weightSize.floatType == F_32 && context->inputSize.floatType == F_32 &&
        std::strstr(context->name, "moe_gate") != nullptr && context->weightSize.y % 8u == 0u && envSet("DLLAMA_ROUTER_F16")) {
        // Opt-in (DLLAMA_ROUTER_F16=1): MoE router F32 -> F16 in place. Measured slower on Haswell-EP (router is not bandwidth bound).
        const NnSize count = context->weightSize.nBytes / sizeof(float);
        const float *f = (const float *)context->weight;
        std::uint16_t *h = (std::uint16_t *)context->weight;
        for (NnSize i = 0; i < count; i++) {
            const std::uint16_t v = _cvtss_sh(f[i], _MM_FROUND_TO_NEAREST_INT);
            std::memcpy(&h[i], &v, sizeof(v));
        }
        context->weightF16 = true;
        return;
    }
    if (!context->isMatmul || context->inputSize.floatType != F_Q80)
        return;
    if (envSet("DLLAMA_NO_REPACK"))
        return;
    const NnUint d = context->weightSize.x;
    if (d % 8u != 0u)
        return;
    if (context->weightSize.floatType == F_Q40) {
        const NnUint nBlocks = context->weightSize.y / Q40_BLOCK_SIZE;
        const NnSize rowBytes = (NnSize)nBlocks * sizeof(NnBlockQ40);
        if (context->weightSize.y % Q40_BLOCK_SIZE != 0u || context->weightSize.nBytesXY != (NnSize)d * rowBytes)
            return;
        std::vector<NnBlockQ40> tmp((NnSize)8u * nBlocks);
        for (NnUint z = 0u; z < context->weightSize.z; z++) {
            NnByte *matrix = &context->weight[(NnSize)z * context->weightSize.nBytesXY];
            for (NnUint g = 0u; g < d / 8u; g++) {
                NnByte *group = &matrix[(NnSize)g * 8u * rowBytes];
                std::memcpy(tmp.data(), group, 8u * rowBytes);
                NnBlockQ40x8 *out = (NnBlockQ40x8 *)group;
                for (NnUint j = 0u; j < nBlocks; j++) {
                    NnBlockQ40x8 b;
                    for (NnUint r = 0u; r < 8u; r++)
                        b.d[r] = tmp[(NnSize)r * nBlocks + j].d;
                    // AVX2-native layout: 4 x 32-byte vectors p[0..3], where dword r of p[c] holds
                    // the 4 raw unsigned nibble bytes (low=k[4c..4c+3], high=k[16+4c..16+4c+3]) of row r.
                    for (NnUint c = 0u; c < 4u; c++) {
                        for (NnUint r = 0u; r < 8u; r++) {
                            std::memcpy(&b.qs[c * 32u + r * 4u], &tmp[(NnSize)r * nBlocks + j].qs[c * 4u], 4u);
                        }
                    }
                    std::memcpy(&out[j], &b, sizeof(b));
                }
            }
        }
        context->weightRepacked = true;
        return;
    }
    if (context->weightSize.floatType == F_MXFP4) {
        const NnUint nBlocks = context->weightSize.y / MXFP4_BLOCK_SIZE;
        const NnSize rowBytes = (NnSize)nBlocks * sizeof(NnBlockMXFP4);
        if (context->weightSize.y % MXFP4_BLOCK_SIZE != 0u || context->weightSize.nBytesXY != (NnSize)d * rowBytes)
            return;
        std::vector<NnBlockMXFP4> tmp((NnSize)8u * nBlocks);
        for (NnUint z = 0u; z < context->weightSize.z; z++) {
            NnByte *matrix = &context->weight[(NnSize)z * context->weightSize.nBytesXY];
            for (NnUint g = 0u; g < d / 8u; g++) {
                NnByte *group = &matrix[(NnSize)g * 8u * rowBytes];
                std::memcpy(tmp.data(), group, 8u * rowBytes);
                NnBlockMXFP4x8 *out = (NnBlockMXFP4x8 *)group;
                for (NnUint j = 0u; j < nBlocks; j++) {
                    NnBlockMXFP4x8 b;
                    for (NnUint r = 0u; r < 8u; r++)
                        b.e[r] = tmp[(NnSize)r * nBlocks + j].e;
                    for (NnUint c = 0u; c < 4u; c++) {
                        for (NnUint r = 0u; r < 8u; r++) {
                            std::memcpy(&b.qs[c * 32u + r * 4u], &tmp[(NnSize)r * nBlocks + j].qs[c * 4u], 4u);
                        }
                    }
                    std::memcpy(&out[j], &b, sizeof(b));
                }
            }
        }
        context->weightRepacked = true;
        return;
    }
    if (context->weightSize.floatType == F_Q80) {
        const NnUint nBlocks = context->weightSize.y / Q80_BLOCK_SIZE;
        const NnSize rowBytes = (NnSize)nBlocks * sizeof(NnBlockQ80);
        if (context->weightSize.y % Q80_BLOCK_SIZE != 0u || context->weightSize.nBytesXY != (NnSize)d * rowBytes)
            return;
        std::vector<NnBlockQ80> tmp((NnSize)8u * nBlocks);
        for (NnUint z = 0u; z < context->weightSize.z; z++) {
            NnByte *matrix = &context->weight[(NnSize)z * context->weightSize.nBytesXY];
            for (NnUint g = 0u; g < d / 8u; g++) {
                NnByte *group = &matrix[(NnSize)g * 8u * rowBytes];
                std::memcpy(tmp.data(), group, 8u * rowBytes);
                NnBlockQ80x8 *out = (NnBlockQ80x8 *)group;
                for (NnUint j = 0u; j < nBlocks; j++) {
                    NnBlockQ80x8 b;
                    for (NnUint r = 0u; r < 8u; r++)
                        b.d[r] = tmp[(NnSize)r * nBlocks + j].d;
                    // AVX2-native layout: 8 x 32-byte vectors p[0..7], where dword r of p[c] holds
                    // the 4 signed int8 bytes k[4c..4c+3] of row r.
                    for (NnUint c = 0u; c < 8u; c++) {
                        for (NnUint r = 0u; r < 8u; r++) {
                            std::memcpy(&b.qs[c * 32u + r * 4u], &tmp[(NnSize)r * nBlocks + j].qs[c * 4u], 4u);
                        }
                    }
                    std::memcpy(&out[j], &b, sizeof(b));
                }
            }
        }
        context->weightRepacked = true;
        return;
    }
#else
    (void)context;
#endif
}

#if defined(__AVX2__) && defined(__F16C__)
static inline int32_t q80BlockSum8_avx2(const NnBlockQ80 *x) {
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i q = _mm256_loadu_si256((const __m256i *)x->qs);
    const __m256i s16 = _mm256_maddubs_epi16(ones8, q);
    const __m256i s32 = _mm256_madd_epi16(s16, ones16);
    return horizontalSumI32_avx2(s32) << 3;
}

static inline __m256i q40x8DotBlock_avx2(const NnBlockQ40x8 &b, const int32_t *x32, const __m256i m4b, const __m256i ones16, const __m256i bias) {
    const __m256i p0 = _mm256_loadu_si256((const __m256i *)b.qs);
    const __m256i p1 = _mm256_loadu_si256((const __m256i *)b.qs + 1);
    const __m256i p2 = _mm256_loadu_si256((const __m256i *)b.qs + 2);
    const __m256i p3 = _mm256_loadu_si256((const __m256i *)b.qs + 3);
    __m256i s0 = _mm256_add_epi16(
        _mm256_maddubs_epi16(_mm256_and_si256(p0, m4b), _mm256_set1_epi32(x32[0])),
        _mm256_maddubs_epi16(_mm256_and_si256(p1, m4b), _mm256_set1_epi32(x32[1])));
    __m256i s1 = _mm256_add_epi16(
        _mm256_maddubs_epi16(_mm256_and_si256(p2, m4b), _mm256_set1_epi32(x32[2])),
        _mm256_maddubs_epi16(_mm256_and_si256(p3, m4b), _mm256_set1_epi32(x32[3])));
    __m256i s2 = _mm256_add_epi16(
        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p0, 4), m4b), _mm256_set1_epi32(x32[4])),
        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p1, 4), m4b), _mm256_set1_epi32(x32[5])));
    __m256i s3 = _mm256_add_epi16(
        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p2, 4), m4b), _mm256_set1_epi32(x32[6])),
        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p3, 4), m4b), _mm256_set1_epi32(x32[7])));
    const __m256i sum16 = _mm256_add_epi16(_mm256_add_epi16(s0, s1), _mm256_add_epi16(s2, s3));
    return _mm256_sub_epi32(_mm256_madd_epi16(sum16, ones16), bias);
}

static void matmulRepackedCore_Q80_Q40x8_F32(float *output, const NnBlockQ80 *x, const float *xd, const int32_t *xbias,
    const NnBlockQ40x8 *w, const NnUint nb, const NnUint start, const NnUint end) {
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    NnUint g = start;
    // Spill-free 2-group loop: x32[c] broadcasts come straight from L1d load ports (0 persistent YMMs)
    for (; g + 1u < end; g += 2u) {
        const NnBlockQ40x8 *b0 = &w[(NnSize)g * nb];
        const NnBlockQ40x8 *b1 = b0 + nb;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (NnUint j = 0u; j < nb; j++) {
            const int32_t *x32 = (const int32_t *)x[j].qs;
            const __m256i bias = _mm256_set1_epi32(xbias[j]);
            const __m256 rowScale = _mm256_set1_ps(xd[j]);
            const __m256i iacc0 = q40x8DotBlock_avx2(b0[j], x32, m4b, ones16, bias);
            const __m256 cs0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)b0[j].d));
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc0), _mm256_mul_ps(cs0, rowScale), acc0);
            const __m256i iacc1 = q40x8DotBlock_avx2(b1[j], x32, m4b, ones16, bias);
            const __m256 cs1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)b1[j].d));
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc1), _mm256_mul_ps(cs1, rowScale), acc1);
        }
        _mm256_storeu_ps(output + (NnSize)g * 8u, acc0);
        _mm256_storeu_ps(output + (NnSize)(g + 1u) * 8u, acc1);
    }
    for (; g < end; g++) {
        const NnBlockQ40x8 *b = &w[(NnSize)g * nb];
        __m256 acc = _mm256_setzero_ps();
        for (NnUint j = 0u; j < nb; j++) {
            const int32_t *x32 = (const int32_t *)x[j].qs;
            const __m256i bias = _mm256_set1_epi32(xbias[j]);
            const __m256i iacc = q40x8DotBlock_avx2(b[j], x32, m4b, ones16, bias);
            const __m256 cs = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)b[j].d));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc), _mm256_mul_ps(cs, _mm256_set1_ps(xd[j])), acc);
        }
        _mm256_storeu_ps(output + (NnSize)g * 8u, acc);
    }
}

// Computes 8-row groups [start, end) using unsigned [0..15] nibbles + precomputed 8*sum(x) bias.
static void matmulRepacked_Q80_Q40x8_F32(float *output, const NnBlockQ80 *x, const NnBlockQ40x8 *w, const NnUint n, const NnUint start, const NnUint end) {
    const NnUint nb = n / Q80_BLOCK_SIZE;
    float xdStack[1024];
    int32_t xbiasStack[1024];
    std::vector<float> xdHeap;
    std::vector<int32_t> xbiasHeap;
    float *xd = xdStack;
    int32_t *xbias = xbiasStack;
    if (nb > 1024u) {
        xdHeap.resize(nb);
        xbiasHeap.resize(nb);
        xd = xdHeap.data();
        xbias = xbiasHeap.data();
    }
    for (NnUint j = 0u; j < nb; j++) {
        xd[j] = CONVERT_F16_TO_F32(x[j].d);
        xbias[j] = q80BlockSum8_avx2(&x[j]);
    }
    matmulRepackedCore_Q80_Q40x8_F32(output, x, xd, xbias, w, nb, start, end);
}

// One 8-row group applied to up to 16 activation rows: each weight block is unpacked once and reused for all rows.
static void matmulRepackedMultiPre_Q80_Q40x8_F32(const NnBlockQ40x8 *b, const NnUint nb,
    const NnBlockQ80 *const *xs, const float *const *xds, const int32_t *const *xbiass,
    float *const *outs, const NnUint M) {
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[16];
    for (NnUint m = 0; m < M; m++) acc[m] = _mm256_setzero_ps();
    for (NnUint j = 0u; j < nb; j++) {
        const __m256i p0 = _mm256_loadu_si256((const __m256i *)b[j].qs);
        const __m256i p1 = _mm256_loadu_si256((const __m256i *)b[j].qs + 1);
        const __m256i p2 = _mm256_loadu_si256((const __m256i *)b[j].qs + 2);
        const __m256i p3 = _mm256_loadu_si256((const __m256i *)b[j].qs + 3);
        const __m256i w0 = _mm256_and_si256(p0, m4b);
        const __m256i w1 = _mm256_and_si256(p1, m4b);
        const __m256i w2 = _mm256_and_si256(p2, m4b);
        const __m256i w3 = _mm256_and_si256(p3, m4b);
        const __m256i w4 = _mm256_and_si256(_mm256_srli_epi16(p0, 4), m4b);
        const __m256i w5 = _mm256_and_si256(_mm256_srli_epi16(p1, 4), m4b);
        const __m256i w6 = _mm256_and_si256(_mm256_srli_epi16(p2, 4), m4b);
        const __m256i w7 = _mm256_and_si256(_mm256_srli_epi16(p3, 4), m4b);
        const __m256 colScale = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)b[j].d));
        for (NnUint m = 0; m < M; m++) {
            const int32_t *x32 = (const int32_t *)xs[m][j].qs;
            __m256i s0 = _mm256_add_epi16(
                _mm256_maddubs_epi16(w0, _mm256_set1_epi32(x32[0])),
                _mm256_maddubs_epi16(w1, _mm256_set1_epi32(x32[1])));
            __m256i s1 = _mm256_add_epi16(
                _mm256_maddubs_epi16(w2, _mm256_set1_epi32(x32[2])),
                _mm256_maddubs_epi16(w3, _mm256_set1_epi32(x32[3])));
            __m256i s2 = _mm256_add_epi16(
                _mm256_maddubs_epi16(w4, _mm256_set1_epi32(x32[4])),
                _mm256_maddubs_epi16(w5, _mm256_set1_epi32(x32[5])));
            __m256i s3 = _mm256_add_epi16(
                _mm256_maddubs_epi16(w6, _mm256_set1_epi32(x32[6])),
                _mm256_maddubs_epi16(w7, _mm256_set1_epi32(x32[7])));
            const __m256i sum16 = _mm256_add_epi16(_mm256_add_epi16(s0, s1), _mm256_add_epi16(s2, s3));
            const __m256i iacc = _mm256_sub_epi32(_mm256_madd_epi16(sum16, ones16), _mm256_set1_epi32(xbiass[m][j]));
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc),
                _mm256_mul_ps(colScale, _mm256_set1_ps(xds[m][j])), acc[m]);
        }
    }
    for (NnUint m = 0; m < M; m++)
        _mm256_storeu_ps(outs[m], acc[m]);
}

static void matmulRepackedMulti_Q80_Q40x8_F32(const NnBlockQ40x8 *b, const NnUint nb,
    const NnBlockQ80 *const *xs, float *const *outs, const NnUint M) {
    float xdBuf[16 * 256];
    int32_t xbBuf[16 * 256];
    std::vector<float> xdVec;
    std::vector<int32_t> xbVec;
    float *xdBase = xdBuf;
    int32_t *xbBase = xbBuf;
    if (nb > 256u) {
        xdVec.resize((NnSize)M * nb);
        xbVec.resize((NnSize)M * nb);
        xdBase = xdVec.data();
        xbBase = xbVec.data();
    }
    const float *xds[16];
    const int32_t *xbs[16];
    for (NnUint m = 0u; m < M; m++) {
        float *d = xdBase + (NnSize)m * nb;
        int32_t *bi = xbBase + (NnSize)m * nb;
        for (NnUint j = 0u; j < nb; j++) {
            d[j] = CONVERT_F16_TO_F32(xs[m][j].d);
            bi[j] = q80BlockSum8_avx2(&xs[m][j]);
        }
        xds[m] = d;
        xbs[m] = bi;
    }
    matmulRepackedMultiPre_Q80_Q40x8_F32(b, nb, xs, xds, xbs, outs, M);
}
#endif

static void matmulForward_Q80_Q40_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    if (!context->weightRepacked && matmulForward_llamafile(nThreads, threadIndex, batchSize, context))
        return;

    const NnMatmulOpConfig *config = (NnMatmulOpConfig *)context->opConfig;
    const NnUint nActiveExpertsOr1 = std::max(config->nActiveExperts, 1u);
    const float *activeExpertIndexes = (const float *)context->buffers[config->activeExpertIndexesBufferIndex];
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);

#if defined(__AVX2__) && defined(__F16C__)
    if (context->weightRepacked) {
        // Like llama.cpp mul_mat_id: split the 8-row groups of all active experts together across threads,
        // so small per-node expert slices do not leave most threads idle at the next barrier.
        const NnUint nGroups = context->weightSize.x / 8u;
        const NnUint nRows = batchRange.end - batchRange.begin;
        if (nRows > 1u && config->nActiveExperts == 0u && nRows <= 16u && !std::getenv("DLLAMA_NO_BATCH_GEMM")) {
            // Fast dense multi-row path (speculative verification / short prompt): zero sorting, precompute xd/xbias once
            const NnUint nb = context->weightSize.y / Q80_BLOCK_SIZE;
            SPLIT_THREADS(gStart, gEnd, nGroups, nThreads, threadIndex);
            if (gStart >= gEnd) return;
            const NnBlockQ80 *xs[16];
            float *outBase[16];
            float xdBuf[16 * 512];
            int32_t xbBuf[16 * 512];
            std::vector<float> xdVec;
            std::vector<int32_t> xbVec;
            float *xdMem = xdBuf;
            int32_t *xbMem = xbBuf;
            if (nb > 512u) {
                xdVec.resize((NnSize)nRows * nb);
                xbVec.resize((NnSize)nRows * nb);
                xdMem = xdVec.data();
                xbMem = xbVec.data();
            }
            const float *xds[16];
            const int32_t *xbs[16];
            for (NnUint m = 0u; m < nRows; m++) {
                const NnUint y = batchRange.begin + m;
                xs[m] = (const NnBlockQ80 *)context->input[y];
                outBase[m] = (float *)context->output[y];
                float *d = xdMem + (NnSize)m * nb;
                int32_t *bi = xbMem + (NnSize)m * nb;
                for (NnUint j = 0u; j < nb; j++) {
                    d[j] = CONVERT_F16_TO_F32(xs[m][j].d);
                    bi[j] = q80BlockSum8_avx2(&xs[m][j]);
                }
                xds[m] = d;
                xbs[m] = bi;
            }
            const NnBlockQ40x8 *wBase = (const NnBlockQ40x8 *)context->weight;
            float *outs[16];
            for (NnUint g = gStart; g < gEnd; g++) {
                for (NnUint m = 0u; m < nRows; m++) outs[m] = outBase[m] + (NnSize)g * 8u;
                matmulRepackedMultiPre_Q80_Q40x8_F32(wBase + (NnSize)g * nb, nb, xs, xds, xbs, outs, nRows);
            }
            return;
        }
        if (nRows > 1u && !std::getenv("DLLAMA_NO_BATCH_GEMM")) {
            // Several rows (speculative verify or prompt): group (row, slot) pairs by expert so every weight
            // group is unpacked once per batch instead of once per row.
            struct Item { NnUint expert; const NnBlockQ80 *x; float *out; };
            static thread_local std::vector<Item> items;
            static thread_local std::vector<NnUint> segStart;
            items.clear();
            for (NnUint y = batchRange.begin; y < batchRange.end; y++)
                for (NnUint e = 0; e < nActiveExpertsOr1; e++) {
                    const NnUint ex = config->nActiveExperts == 0u ? 0u : (NnUint)activeExpertIndexes[y * config->nActiveExperts + e];
                    items.push_back(Item{ex, (const NnBlockQ80 *)context->input[e * context->inputSize.y + y],
                        (float *)context->output[e * context->outputSize.y + y]});
                }
            std::stable_sort(items.begin(), items.end(), [](const Item &a, const Item &b) { return a.expert < b.expert; });
            segStart.clear();
            for (NnUint i = 0; i < items.size(); i++)
                if (i == 0 || items[i].expert != items[i - 1].expert) segStart.push_back(i);
            segStart.push_back((NnUint)items.size());
            const NnUint nSeg = (NnUint)segStart.size() - 1u;
            SPLIT_THREADS(uStart, uEnd, nSeg * nGroups, nThreads, threadIndex);
            const NnUint nb = context->weightSize.y / Q80_BLOCK_SIZE;
            const NnBlockQ80 *xs[16];
            float *outs[16];
            for (NnUint u = uStart; u < uEnd; u++) {
                const NnUint s = u / nGroups, g = u % nGroups;
                const NnBlockQ40x8 *w = (const NnBlockQ40x8 *)&context->weight[(NnSize)items[segStart[s]].expert * context->weightSize.nBytesXY]
                    + (NnSize)g * nb;
                for (NnUint i = segStart[s]; i < segStart[s + 1]; ) {
                    NnUint M = 0;
                    for (; M < 16u && i < segStart[s + 1]; M++, i++) {
                        xs[M] = items[i].x;
                        outs[M] = items[i].out + (NnSize)g * 8u;
                    }
                    matmulRepackedMulti_Q80_Q40x8_F32(w, nb, xs, outs, M);
                }
            }
            return;
        }
        if (config->nActiveExperts == 0u && nThreads >= 16u && nGroups % 2u == 0u && nGroups >= 2u * nThreads) {
            SPLIT_THREADS(pStart, pEnd, nGroups / 2u, nThreads, threadIndex);
            for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
                if (pStart < pEnd) {
                    matmulRepacked_Q80_Q40x8_F32(
                        (float *)context->output[y],
                        (NnBlockQ80 *)context->input[y],
                        (NnBlockQ40x8 *)context->weight,
                        context->weightSize.y,
                        pStart * 2u, pEnd * 2u);
                }
            }
            return;
        }
        const NnUint nUnits = nActiveExpertsOr1 * nGroups;
        SPLIT_THREADS(unitStart, unitEnd, nUnits, nThreads, threadIndex);
        for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
            NnUint u = unitStart;
            while (u < unitEnd) {
                const NnUint e = u / nGroups;
                const NnUint gStart = u % nGroups;
                const NnUint gEnd = std::min(nGroups, gStart + (unitEnd - u));
                const NnUint activeExpertIndex = config->nActiveExperts == 0u
                    ? 0u
                    : (NnUint)activeExpertIndexes[y * config->nActiveExperts + e];
                matmulRepacked_Q80_Q40x8_F32(
                    (float *)context->output[e * context->outputSize.y + y],
                    (NnBlockQ80 *)context->input[e * context->inputSize.y + y],
                    (NnBlockQ40x8 *)&context->weight[(NnSize)activeExpertIndex * context->weightSize.nBytesXY],
                    context->weightSize.y,
                    gStart, gEnd);
                u += gEnd - gStart;
            }
        }
        return;
    }
#endif

    for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
        for (NnUint e = 0; e < nActiveExpertsOr1; e++) {
            const NnUint activeExpertIndex = config->nActiveExperts == 0u
                ? 0u
                : (NnUint)activeExpertIndexes[y * config->nActiveExperts + e];

            float *output = (float *)context->output[e * context->outputSize.y + y];
            matmul_Q80_Q40_F32(
                output,
                (NnBlockQ80 *)context->input[e * context->inputSize.y + y],
                (NnBlockQ40 *)&context->weight[activeExpertIndex * context->weightSize.nBytesXY],
                context->weightSize.y,
                context->weightSize.x,
                nThreads,
                threadIndex);
            DEBUG_VECTOR(context, "output", output);
        }
    }
}

// ---- Plain + AVX2 8-row interleaved MXFP4x8 and Q80x8 kernels ----

static void matmul_Q80_MXFP4_F32(float *output, const NnBlockQ80 *x, const NnBlockMXFP4 *w,
    const NnUint n, const NnUint d, const NnUint nThreads, const NnUint threadIndex) {
    assert(n % MXFP4_BLOCK_SIZE == 0u);
    const NnUint nb = n / MXFP4_BLOCK_SIZE;
    SPLIT_THREADS(start, end, d, nThreads, threadIndex);
    for (NnUint i = start; i < end; i++) {
        const NnBlockMXFP4 *row = &w[(NnSize)i * nb];
        float sum = 0.0f;
        for (NnUint j = 0u; j < nb; j++) {
            const float scale = CONVERT_F16_TO_F32(x[j].d) * CONVERT_E8M0_TO_F32_HALF(row[j].e);
            int32_t s0 = 0;
            int32_t s1 = 0;
            for (NnUint k = 0u; k < MXFP4_BLOCK_SIZE / 2u; k++) {
                const std::uint8_t byte = row[j].qs[k];
                s0 += (int32_t)x[j].qs[k] * (int32_t)mxfp4Values[byte & 0x0F];
                s1 += (int32_t)x[j].qs[k + MXFP4_BLOCK_SIZE / 2u] * (int32_t)mxfp4Values[byte >> 4];
            }
            sum += scale * (float)(s0 + s1);
        }
        output[i] = sum;
    }
}

static void matmul_Q80_Q80_F32(float *output, const NnBlockQ80 *x, const NnBlockQ80 *w,
    const NnUint n, const NnUint d, const NnUint nThreads, const NnUint threadIndex) {
    assert(n % Q80_BLOCK_SIZE == 0u);
    const NnUint nb = n / Q80_BLOCK_SIZE;
    SPLIT_THREADS(start, end, d, nThreads, threadIndex);
#if defined(__AVX2__) && defined(__F16C__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (NnUint i = start; i < end; i++) {
        const NnBlockQ80 *row = &w[(NnSize)i * nb];
        float sum = 0.0f;
        for (NnUint j = 0u; j < nb; j++) {
            const __m256i wv = _mm256_loadu_si256((const __m256i *)row[j].qs);
            const __m256i xv = _mm256_loadu_si256((const __m256i *)x[j].qs);
            const __m256i aw = _mm256_sign_epi8(wv, wv);
            const __m256i sx = _mm256_sign_epi8(xv, wv);
            const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
            sum += (float)horizontalSumI32_avx2(s32) * CONVERT_F16_TO_F32(x[j].d) * CONVERT_F16_TO_F32(row[j].d);
        }
        output[i] = sum;
    }
#else
    for (NnUint i = start; i < end; i++) {
        const NnBlockQ80 *row = &w[(NnSize)i * nb];
        float sum = 0.0f;
        for (NnUint j = 0u; j < nb; j++) {
            int32_t s = 0;
            for (NnUint k = 0u; k < Q80_BLOCK_SIZE; k++)
                s += (int32_t)x[j].qs[k] * (int32_t)row[j].qs[k];
            sum += (float)s * CONVERT_F16_TO_F32(x[j].d) * CONVERT_F16_TO_F32(row[j].d);
        }
        output[i] = sum;
    }
#endif
}

#if defined(__AVX2__) && defined(__F16C__)
// Biased unsigned MXFP4 LUT: kvalues_fp4[nib] + 12 in [0..24] so _mm256_maddubs_epi16(u8, s8) needs no sign flips.
alignas(16) static const std::uint8_t mxfp4ValuesU8[16] = {
    12, 13, 14, 15, 16, 18, 20, 24,
    12, 11, 10,  9,  8,  6,  4,  0,
};

static inline int32_t q80BlockSum12_avx2(const NnBlockQ80 *x) {
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i q = _mm256_loadu_si256((const __m256i *)x->qs);
    const __m256i s16 = _mm256_maddubs_epi16(ones8, q);
    const __m256i s32 = _mm256_madd_epi16(s16, ones16);
    return horizontalSumI32_avx2(s32) * 12;
}

// Pure AVX2 bit-exact conversion of 8 E8M0 exponents to 0.5 * 2^(e-127) floats (matches convertE8M0toF32HalfImpl).
static inline __m256 e8m0x8ToF32Half_avx2(const std::uint8_t e[8]) {
    const __m256i ev = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)e));
    const __m256i norm = _mm256_slli_epi32(_mm256_sub_epi32(ev, _mm256_set1_epi32(1)), 23);
    const __m256i sub = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), ev);
    const __m256i lt2 = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), ev);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(norm, sub, lt2));
}

// Split 4+4 into int32 before adding because max 4-pair sum is 4*(24*128*2)=24576 <= 32767 (8 pairs would overflow int16).
static inline __m256i mxfp4x8DotBlock_avx2(const NnBlockMXFP4x8 &b, const int32_t *x32,
    const __m256i lut, const __m256i m4b, const __m256i ones16, const __m256i bias12) {
    const __m256i p0 = _mm256_loadu_si256((const __m256i *)b.qs);
    const __m256i p1 = _mm256_loadu_si256((const __m256i *)b.qs + 1);
    const __m256i p2 = _mm256_loadu_si256((const __m256i *)b.qs + 2);
    const __m256i p3 = _mm256_loadu_si256((const __m256i *)b.qs + 3);
    const __m256i s0 = _mm256_add_epi16(
        _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(p0, m4b)), _mm256_set1_epi32(x32[0])),
        _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(p1, m4b)), _mm256_set1_epi32(x32[1])));
    const __m256i s1 = _mm256_add_epi16(
        _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(p2, m4b)), _mm256_set1_epi32(x32[2])),
        _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(p3, m4b)), _mm256_set1_epi32(x32[3])));
    const __m256i s2 = _mm256_add_epi16(
        _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(p0, 4), m4b)), _mm256_set1_epi32(x32[4])),
        _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(p1, 4), m4b)), _mm256_set1_epi32(x32[5])));
    const __m256i s3 = _mm256_add_epi16(
        _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(p2, 4), m4b)), _mm256_set1_epi32(x32[6])),
        _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(p3, 4), m4b)), _mm256_set1_epi32(x32[7])));
    const __m256i sum32 = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_add_epi16(s0, s1), ones16),
        _mm256_madd_epi16(_mm256_add_epi16(s2, s3), ones16));
    return _mm256_sub_epi32(sum32, bias12);
}

static void matmulRepackedCore_Q80_MXFP4x8_F32(float *output, const NnBlockQ80 *x, const float *xd, const int32_t *xbias,
    const NnBlockMXFP4x8 *w, const NnUint nb, const NnUint start, const NnUint end) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)mxfp4ValuesU8));
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    NnUint g = start;
    for (; g + 1u < end; g += 2u) {
        const NnBlockMXFP4x8 *b0 = &w[(NnSize)g * nb];
        const NnBlockMXFP4x8 *b1 = b0 + nb;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (NnUint j = 0u; j < nb; j++) {
            const int32_t *x32 = (const int32_t *)x[j].qs;
            const __m256i bias = _mm256_set1_epi32(xbias[j]);
            const __m256 rowScale = _mm256_set1_ps(xd[j]);
            const __m256i iacc0 = mxfp4x8DotBlock_avx2(b0[j], x32, lut, m4b, ones16, bias);
            const __m256 cs0 = e8m0x8ToF32Half_avx2(b0[j].e);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc0), _mm256_mul_ps(cs0, rowScale), acc0);
            const __m256i iacc1 = mxfp4x8DotBlock_avx2(b1[j], x32, lut, m4b, ones16, bias);
            const __m256 cs1 = e8m0x8ToF32Half_avx2(b1[j].e);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc1), _mm256_mul_ps(cs1, rowScale), acc1);
        }
        _mm256_storeu_ps(output + (NnSize)g * 8u, acc0);
        _mm256_storeu_ps(output + (NnSize)(g + 1u) * 8u, acc1);
    }
    for (; g < end; g++) {
        const NnBlockMXFP4x8 *b = &w[(NnSize)g * nb];
        __m256 acc = _mm256_setzero_ps();
        for (NnUint j = 0u; j < nb; j++) {
            const int32_t *x32 = (const int32_t *)x[j].qs;
            const __m256i bias = _mm256_set1_epi32(xbias[j]);
            const __m256i iacc = mxfp4x8DotBlock_avx2(b[j], x32, lut, m4b, ones16, bias);
            const __m256 cs = e8m0x8ToF32Half_avx2(b[j].e);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc), _mm256_mul_ps(cs, _mm256_set1_ps(xd[j])), acc);
        }
        _mm256_storeu_ps(output + (NnSize)g * 8u, acc);
    }
}

static void matmulRepacked_Q80_MXFP4x8_F32(float *output, const NnBlockQ80 *x, const NnBlockMXFP4x8 *w,
    const NnUint n, const NnUint start, const NnUint end) {
    const NnUint nb = n / MXFP4_BLOCK_SIZE;
    float xdStack[1024];
    int32_t xbiasStack[1024];
    std::vector<float> xdHeap;
    std::vector<int32_t> xbiasHeap;
    float *xd = xdStack;
    int32_t *xbias = xbiasStack;
    if (nb > 1024u) {
        xdHeap.resize(nb);
        xbiasHeap.resize(nb);
        xd = xdHeap.data();
        xbias = xbiasHeap.data();
    }
    for (NnUint j = 0u; j < nb; j++) {
        xd[j] = CONVERT_F16_TO_F32(x[j].d);
        xbias[j] = q80BlockSum12_avx2(&x[j]);
    }
    matmulRepackedCore_Q80_MXFP4x8_F32(output, x, xd, xbias, w, nb, start, end);
}

static void matmulRepackedMultiPre_Q80_MXFP4x8_F32(const NnBlockMXFP4x8 *b, const NnUint nb,
    const NnBlockQ80 *const *xs, const float *const *xds, const int32_t *const *xbiass,
    float *const *outs, const NnUint M) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)mxfp4ValuesU8));
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[16];
    for (NnUint m = 0u; m < M; m++) acc[m] = _mm256_setzero_ps();
    for (NnUint j = 0u; j < nb; j++) {
        const __m256i p0 = _mm256_loadu_si256((const __m256i *)b[j].qs);
        const __m256i p1 = _mm256_loadu_si256((const __m256i *)b[j].qs + 1);
        const __m256i p2 = _mm256_loadu_si256((const __m256i *)b[j].qs + 2);
        const __m256i p3 = _mm256_loadu_si256((const __m256i *)b[j].qs + 3);
        const __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(p0, m4b));
        const __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(p1, m4b));
        const __m256i w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(p2, m4b));
        const __m256i w3 = _mm256_shuffle_epi8(lut, _mm256_and_si256(p3, m4b));
        const __m256i w4 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(p0, 4), m4b));
        const __m256i w5 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(p1, 4), m4b));
        const __m256i w6 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(p2, 4), m4b));
        const __m256i w7 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(p3, 4), m4b));
        const __m256 colScale = e8m0x8ToF32Half_avx2(b[j].e);
        for (NnUint m = 0u; m < M; m++) {
            const int32_t *x32 = (const int32_t *)xs[m][j].qs;
            const __m256i s0 = _mm256_add_epi16(
                _mm256_maddubs_epi16(w0, _mm256_set1_epi32(x32[0])),
                _mm256_maddubs_epi16(w1, _mm256_set1_epi32(x32[1])));
            const __m256i s1 = _mm256_add_epi16(
                _mm256_maddubs_epi16(w2, _mm256_set1_epi32(x32[2])),
                _mm256_maddubs_epi16(w3, _mm256_set1_epi32(x32[3])));
            const __m256i s2 = _mm256_add_epi16(
                _mm256_maddubs_epi16(w4, _mm256_set1_epi32(x32[4])),
                _mm256_maddubs_epi16(w5, _mm256_set1_epi32(x32[5])));
            const __m256i s3 = _mm256_add_epi16(
                _mm256_maddubs_epi16(w6, _mm256_set1_epi32(x32[6])),
                _mm256_maddubs_epi16(w7, _mm256_set1_epi32(x32[7])));
            const __m256i sum32 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_add_epi16(s0, s1), ones16),
                _mm256_madd_epi16(_mm256_add_epi16(s2, s3), ones16));
            const __m256i iacc = _mm256_sub_epi32(sum32, _mm256_set1_epi32(xbiass[m][j]));
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc),
                _mm256_mul_ps(colScale, _mm256_set1_ps(xds[m][j])), acc[m]);
        }
    }
    for (NnUint m = 0u; m < M; m++)
        _mm256_storeu_ps(outs[m], acc[m]);
}

static void matmulRepackedMulti_Q80_MXFP4x8_F32(const NnBlockMXFP4x8 *b, const NnUint nb,
    const NnBlockQ80 *const *xs, float *const *outs, const NnUint M) {
    float xdBuf[16 * 256];
    int32_t xbBuf[16 * 256];
    std::vector<float> xdVec;
    std::vector<int32_t> xbVec;
    float *xdBase = xdBuf;
    int32_t *xbBase = xbBuf;
    if (nb > 256u) {
        xdVec.resize((NnSize)M * nb);
        xbVec.resize((NnSize)M * nb);
        xdBase = xdVec.data();
        xbBase = xbVec.data();
    }
    const float *xds[16];
    const int32_t *xbs[16];
    for (NnUint m = 0u; m < M; m++) {
        float *d = xdBase + (NnSize)m * nb;
        int32_t *bi = xbBase + (NnSize)m * nb;
        for (NnUint j = 0u; j < nb; j++) {
            d[j] = CONVERT_F16_TO_F32(xs[m][j].d);
            bi[j] = q80BlockSum12_avx2(&xs[m][j]);
        }
        xds[m] = d;
        xbs[m] = bi;
    }
    matmulRepackedMultiPre_Q80_MXFP4x8_F32(b, nb, xs, xds, xbs, outs, M);
}

static inline __m256i q80x8DotBlock_avx2(const NnBlockQ80x8 &b, const int32_t *x32, const __m256i ones16) {
    __m256i sum32 = _mm256_setzero_si256();
    for (NnUint c = 0u; c < 8u; c++) {
        const __m256i wv = _mm256_loadu_si256((const __m256i *)b.qs + c);
        const __m256i xv = _mm256_set1_epi32(x32[c]);
        const __m256i aw = _mm256_sign_epi8(wv, wv);
        const __m256i sx = _mm256_sign_epi8(xv, wv);
        const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
        sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(p16, ones16));
    }
    return sum32;
}

static void matmulRepackedCore_Q80_Q80x8_F32(float *output, const NnBlockQ80 *x, const float *xd,
    const NnBlockQ80x8 *w, const NnUint nb, const NnUint start, const NnUint end) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    NnUint g = start;
    for (; g + 1u < end; g += 2u) {
        const NnBlockQ80x8 *b0 = &w[(NnSize)g * nb];
        const NnBlockQ80x8 *b1 = b0 + nb;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (NnUint j = 0u; j < nb; j++) {
            const int32_t *x32 = (const int32_t *)x[j].qs;
            const __m256 rowScale = _mm256_set1_ps(xd[j]);
            const __m256i iacc0 = q80x8DotBlock_avx2(b0[j], x32, ones16);
            const __m256 cs0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)b0[j].d));
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc0), _mm256_mul_ps(cs0, rowScale), acc0);
            const __m256i iacc1 = q80x8DotBlock_avx2(b1[j], x32, ones16);
            const __m256 cs1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)b1[j].d));
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc1), _mm256_mul_ps(cs1, rowScale), acc1);
        }
        _mm256_storeu_ps(output + (NnSize)g * 8u, acc0);
        _mm256_storeu_ps(output + (NnSize)(g + 1u) * 8u, acc1);
    }
    for (; g < end; g++) {
        const NnBlockQ80x8 *b = &w[(NnSize)g * nb];
        __m256 acc = _mm256_setzero_ps();
        for (NnUint j = 0u; j < nb; j++) {
            const int32_t *x32 = (const int32_t *)x[j].qs;
            const __m256i iacc = q80x8DotBlock_avx2(b[j], x32, ones16);
            const __m256 cs = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)b[j].d));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc), _mm256_mul_ps(cs, _mm256_set1_ps(xd[j])), acc);
        }
        _mm256_storeu_ps(output + (NnSize)g * 8u, acc);
    }
}

static void matmulRepacked_Q80_Q80x8_F32(float *output, const NnBlockQ80 *x, const NnBlockQ80x8 *w,
    const NnUint n, const NnUint start, const NnUint end) {
    const NnUint nb = n / Q80_BLOCK_SIZE;
    float xdStack[1024];
    std::vector<float> xdHeap;
    float *xd = xdStack;
    if (nb > 1024u) {
        xdHeap.resize(nb);
        xd = xdHeap.data();
    }
    for (NnUint j = 0u; j < nb; j++)
        xd[j] = CONVERT_F16_TO_F32(x[j].d);
    matmulRepackedCore_Q80_Q80x8_F32(output, x, xd, w, nb, start, end);
}

static void matmulRepackedMultiPre_Q80_Q80x8_F32(const NnBlockQ80x8 *b, const NnUint nb,
    const NnBlockQ80 *const *xs, const float *const *xds, float *const *outs, const NnUint M) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[16];
    for (NnUint m = 0u; m < M; m++) acc[m] = _mm256_setzero_ps();
    for (NnUint j = 0u; j < nb; j++) {
        __m256i wv[8], aw[8];
        for (NnUint c = 0u; c < 8u; c++) {
            wv[c] = _mm256_loadu_si256((const __m256i *)b[j].qs + c);
            aw[c] = _mm256_sign_epi8(wv[c], wv[c]);
        }
        const __m256 colScale = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)b[j].d));
        for (NnUint m = 0u; m < M; m++) {
            const int32_t *x32 = (const int32_t *)xs[m][j].qs;
            __m256i sum32 = _mm256_setzero_si256();
            for (NnUint c = 0u; c < 8u; c++) {
                const __m256i sx = _mm256_sign_epi8(_mm256_set1_epi32(x32[c]), wv[c]);
                sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(_mm256_maddubs_epi16(aw[c], sx), ones16));
            }
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum32),
                _mm256_mul_ps(colScale, _mm256_set1_ps(xds[m][j])), acc[m]);
        }
    }
    for (NnUint m = 0u; m < M; m++)
        _mm256_storeu_ps(outs[m], acc[m]);
}

static void matmulRepackedMulti_Q80_Q80x8_F32(const NnBlockQ80x8 *b, const NnUint nb,
    const NnBlockQ80 *const *xs, float *const *outs, const NnUint M) {
    float xdBuf[16 * 256];
    std::vector<float> xdVec;
    float *xdBase = xdBuf;
    if (nb > 256u) {
        xdVec.resize((NnSize)M * nb);
        xdBase = xdVec.data();
    }
    const float *xds[16];
    for (NnUint m = 0u; m < M; m++) {
        float *d = xdBase + (NnSize)m * nb;
        for (NnUint j = 0u; j < nb; j++)
            d[j] = CONVERT_F16_TO_F32(xs[m][j].d);
        xds[m] = d;
    }
    matmulRepackedMultiPre_Q80_Q80x8_F32(b, nb, xs, xds, outs, M);
}
#endif

static void matmulForward_Q80_MXFP4_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnMatmulOpConfig *config = (NnMatmulOpConfig *)context->opConfig;
    const NnUint nActiveExpertsOr1 = std::max(config->nActiveExperts, 1u);
    const float *activeExpertIndexes = (const float *)context->buffers[config->activeExpertIndexesBufferIndex];
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);

#if defined(__AVX2__) && defined(__F16C__)
    if (context->weightRepacked) {
        const NnUint nGroups = context->weightSize.x / 8u;
        const NnUint nRows = batchRange.end - batchRange.begin;
        if (config->nActiveExperts == 0u && nRows > 1u && nRows <= 16u && !std::getenv("DLLAMA_NO_BATCH_GEMM")) {
            SPLIT_THREADS(gStart, gEnd, nGroups, nThreads, threadIndex);
            const NnUint nb = context->weightSize.y / MXFP4_BLOCK_SIZE;
            const NnBlockQ80 *xs[16];
            float *outBase[16];
            float xdBuf[16 * 256];
            int32_t xbBuf[16 * 256];
            std::vector<float> xdVec;
            std::vector<int32_t> xbVec;
            float *xdMem = xdBuf;
            int32_t *xbMem = xbBuf;
            if (nb > 256u) {
                xdVec.resize((NnSize)nRows * nb);
                xbVec.resize((NnSize)nRows * nb);
                xdMem = xdVec.data();
                xbMem = xbVec.data();
            }
            const float *xds[16];
            const int32_t *xbs[16];
            for (NnUint m = 0u; m < nRows; m++) {
                const NnUint y = batchRange.begin + m;
                xs[m] = (const NnBlockQ80 *)context->input[y];
                outBase[m] = (float *)context->output[y];
                float *d = xdMem + (NnSize)m * nb;
                int32_t *bi = xbMem + (NnSize)m * nb;
                for (NnUint j = 0u; j < nb; j++) {
                    d[j] = CONVERT_F16_TO_F32(xs[m][j].d);
                    bi[j] = q80BlockSum12_avx2(&xs[m][j]);
                }
                xds[m] = d;
                xbs[m] = bi;
            }
            const NnBlockMXFP4x8 *wBase = (const NnBlockMXFP4x8 *)context->weight;
            float *outs[16];
            for (NnUint g = gStart; g < gEnd; g++) {
                for (NnUint m = 0u; m < nRows; m++) outs[m] = outBase[m] + (NnSize)g * 8u;
                matmulRepackedMultiPre_Q80_MXFP4x8_F32(wBase + (NnSize)g * nb, nb, xs, xds, xbs, outs, nRows);
            }
            return;
        }
        if (nRows > 1u && !std::getenv("DLLAMA_NO_BATCH_GEMM")) {
            struct Item { NnUint expert; const NnBlockQ80 *x; float *out; };
            static thread_local std::vector<Item> items;
            static thread_local std::vector<NnUint> segStart;
            items.clear();
            for (NnUint y = batchRange.begin; y < batchRange.end; y++)
                for (NnUint e = 0u; e < nActiveExpertsOr1; e++) {
                    const NnUint ex = config->nActiveExperts == 0u ? 0u : (NnUint)activeExpertIndexes[y * config->nActiveExperts + e];
                    items.push_back(Item{ex, (const NnBlockQ80 *)context->input[e * context->inputSize.y + y],
                        (float *)context->output[e * context->outputSize.y + y]});
                }
            std::stable_sort(items.begin(), items.end(), [](const Item &a, const Item &b) { return a.expert < b.expert; });
            segStart.clear();
            for (NnUint i = 0u; i < items.size(); i++)
                if (i == 0u || items[i].expert != items[i - 1u].expert) segStart.push_back(i);
            segStart.push_back((NnUint)items.size());
            const NnUint nSeg = (NnUint)segStart.size() - 1u;
            SPLIT_THREADS(uStart, uEnd, nSeg * nGroups, nThreads, threadIndex);
            const NnUint nb = context->weightSize.y / MXFP4_BLOCK_SIZE;
            const NnBlockQ80 *xs[16];
            float *outs[16];
            for (NnUint u = uStart; u < uEnd; u++) {
                const NnUint s = u / nGroups, g = u % nGroups;
                const NnBlockMXFP4x8 *w = (const NnBlockMXFP4x8 *)&context->weight[(NnSize)items[segStart[s]].expert * context->weightSize.nBytesXY]
                    + (NnSize)g * nb;
                for (NnUint i = segStart[s]; i < segStart[s + 1u]; ) {
                    NnUint M = 0u;
                    for (; M < 16u && i < segStart[s + 1u]; M++, i++) {
                        xs[M] = items[i].x;
                        outs[M] = items[i].out + (NnSize)g * 8u;
                    }
                    matmulRepackedMulti_Q80_MXFP4x8_F32(w, nb, xs, outs, M);
                }
            }
            return;
        }
        if (config->nActiveExperts == 0u && nThreads >= 16u && nGroups % 2u == 0u && nGroups >= 2u * nThreads) {
            SPLIT_THREADS(pStart, pEnd, nGroups / 2u, nThreads, threadIndex);
            for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
                if (pStart < pEnd) {
                    matmulRepacked_Q80_MXFP4x8_F32(
                        (float *)context->output[y],
                        (const NnBlockQ80 *)context->input[y],
                        (const NnBlockMXFP4x8 *)context->weight,
                        context->weightSize.y,
                        pStart * 2u, pEnd * 2u);
                }
            }
            return;
        }
        const NnUint nUnits = nActiveExpertsOr1 * nGroups;
        SPLIT_THREADS(unitStart, unitEnd, nUnits, nThreads, threadIndex);
        for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
            NnUint u = unitStart;
            while (u < unitEnd) {
                const NnUint e = u / nGroups;
                const NnUint gStart = u % nGroups;
                const NnUint gEnd = std::min(nGroups, gStart + (unitEnd - u));
                const NnUint activeExpertIndex = config->nActiveExperts == 0u
                    ? 0u
                    : (NnUint)activeExpertIndexes[y * config->nActiveExperts + e];
                matmulRepacked_Q80_MXFP4x8_F32(
                    (float *)context->output[e * context->outputSize.y + y],
                    (const NnBlockQ80 *)context->input[e * context->inputSize.y + y],
                    (const NnBlockMXFP4x8 *)&context->weight[(NnSize)activeExpertIndex * context->weightSize.nBytesXY],
                    context->weightSize.y,
                    gStart, gEnd);
                u += gEnd - gStart;
            }
        }
        return;
    }
#endif

    for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
        for (NnUint e = 0u; e < nActiveExpertsOr1; e++) {
            const NnUint activeExpertIndex = config->nActiveExperts == 0u
                ? 0u
                : (NnUint)activeExpertIndexes[y * config->nActiveExperts + e];
            float *output = (float *)context->output[e * context->outputSize.y + y];
            matmul_Q80_MXFP4_F32(
                output,
                (const NnBlockQ80 *)context->input[e * context->inputSize.y + y],
                (const NnBlockMXFP4 *)&context->weight[(NnSize)activeExpertIndex * context->weightSize.nBytesXY],
                context->weightSize.y,
                context->weightSize.x,
                nThreads,
                threadIndex);
            DEBUG_VECTOR(context, "output", output);
        }
    }
}

static void matmulForward_Q80_Q80_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnMatmulOpConfig *config = (NnMatmulOpConfig *)context->opConfig;
    const NnUint nActiveExpertsOr1 = std::max(config->nActiveExperts, 1u);
    const float *activeExpertIndexes = (const float *)context->buffers[config->activeExpertIndexesBufferIndex];
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);

#if defined(__AVX2__) && defined(__F16C__)
    if (context->weightRepacked) {
        const NnUint nGroups = context->weightSize.x / 8u;
        const NnUint nRows = batchRange.end - batchRange.begin;
        if (config->nActiveExperts == 0u && nRows > 1u && nRows <= 16u && !std::getenv("DLLAMA_NO_BATCH_GEMM")) {
            SPLIT_THREADS(gStart, gEnd, nGroups, nThreads, threadIndex);
            const NnUint nb = context->weightSize.y / Q80_BLOCK_SIZE;
            const NnBlockQ80 *xs[16];
            float *outBase[16];
            float xdBuf[16 * 256];
            std::vector<float> xdVec;
            float *xdMem = xdBuf;
            if (nb > 256u) {
                xdVec.resize((NnSize)nRows * nb);
                xdMem = xdVec.data();
            }
            const float *xds[16];
            for (NnUint m = 0u; m < nRows; m++) {
                const NnUint y = batchRange.begin + m;
                xs[m] = (const NnBlockQ80 *)context->input[y];
                outBase[m] = (float *)context->output[y];
                float *d = xdMem + (NnSize)m * nb;
                for (NnUint j = 0u; j < nb; j++)
                    d[j] = CONVERT_F16_TO_F32(xs[m][j].d);
                xds[m] = d;
            }
            const NnBlockQ80x8 *wBase = (const NnBlockQ80x8 *)context->weight;
            float *outs[16];
            for (NnUint g = gStart; g < gEnd; g++) {
                for (NnUint m = 0u; m < nRows; m++) outs[m] = outBase[m] + (NnSize)g * 8u;
                matmulRepackedMultiPre_Q80_Q80x8_F32(wBase + (NnSize)g * nb, nb, xs, xds, outs, nRows);
            }
            return;
        }
        if (nRows > 1u && !std::getenv("DLLAMA_NO_BATCH_GEMM")) {
            struct Item { NnUint expert; const NnBlockQ80 *x; float *out; };
            static thread_local std::vector<Item> items;
            static thread_local std::vector<NnUint> segStart;
            items.clear();
            for (NnUint y = batchRange.begin; y < batchRange.end; y++)
                for (NnUint e = 0u; e < nActiveExpertsOr1; e++) {
                    const NnUint ex = config->nActiveExperts == 0u ? 0u : (NnUint)activeExpertIndexes[y * config->nActiveExperts + e];
                    items.push_back(Item{ex, (const NnBlockQ80 *)context->input[e * context->inputSize.y + y],
                        (float *)context->output[e * context->outputSize.y + y]});
                }
            std::stable_sort(items.begin(), items.end(), [](const Item &a, const Item &b) { return a.expert < b.expert; });
            segStart.clear();
            for (NnUint i = 0u; i < items.size(); i++)
                if (i == 0u || items[i].expert != items[i - 1u].expert) segStart.push_back(i);
            segStart.push_back((NnUint)items.size());
            const NnUint nSeg = (NnUint)segStart.size() - 1u;
            SPLIT_THREADS(uStart, uEnd, nSeg * nGroups, nThreads, threadIndex);
            const NnUint nb = context->weightSize.y / Q80_BLOCK_SIZE;
            const NnBlockQ80 *xs[16];
            float *outs[16];
            for (NnUint u = uStart; u < uEnd; u++) {
                const NnUint s = u / nGroups, g = u % nGroups;
                const NnBlockQ80x8 *w = (const NnBlockQ80x8 *)&context->weight[(NnSize)items[segStart[s]].expert * context->weightSize.nBytesXY]
                    + (NnSize)g * nb;
                for (NnUint i = segStart[s]; i < segStart[s + 1u]; ) {
                    NnUint M = 0u;
                    for (; M < 16u && i < segStart[s + 1u]; M++, i++) {
                        xs[M] = items[i].x;
                        outs[M] = items[i].out + (NnSize)g * 8u;
                    }
                    matmulRepackedMulti_Q80_Q80x8_F32(w, nb, xs, outs, M);
                }
            }
            return;
        }
        if (config->nActiveExperts == 0u && nThreads >= 16u && nGroups % 2u == 0u && nGroups >= 2u * nThreads) {
            SPLIT_THREADS(pStart, pEnd, nGroups / 2u, nThreads, threadIndex);
            for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
                if (pStart < pEnd) {
                    matmulRepacked_Q80_Q80x8_F32(
                        (float *)context->output[y],
                        (const NnBlockQ80 *)context->input[y],
                        (const NnBlockQ80x8 *)context->weight,
                        context->weightSize.y,
                        pStart * 2u, pEnd * 2u);
                }
            }
            return;
        }
        const NnUint nUnits = nActiveExpertsOr1 * nGroups;
        SPLIT_THREADS(unitStart, unitEnd, nUnits, nThreads, threadIndex);
        for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
            NnUint u = unitStart;
            while (u < unitEnd) {
                const NnUint e = u / nGroups;
                const NnUint gStart = u % nGroups;
                const NnUint gEnd = std::min(nGroups, gStart + (unitEnd - u));
                const NnUint activeExpertIndex = config->nActiveExperts == 0u
                    ? 0u
                    : (NnUint)activeExpertIndexes[y * config->nActiveExperts + e];
                matmulRepacked_Q80_Q80x8_F32(
                    (float *)context->output[e * context->outputSize.y + y],
                    (const NnBlockQ80 *)context->input[e * context->inputSize.y + y],
                    (const NnBlockQ80x8 *)&context->weight[(NnSize)activeExpertIndex * context->weightSize.nBytesXY],
                    context->weightSize.y,
                    gStart, gEnd);
                u += gEnd - gStart;
            }
        }
        return;
    }
#endif

    for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
        for (NnUint e = 0u; e < nActiveExpertsOr1; e++) {
            const NnUint activeExpertIndex = config->nActiveExperts == 0u
                ? 0u
                : (NnUint)activeExpertIndexes[y * config->nActiveExperts + e];
            float *output = (float *)context->output[e * context->outputSize.y + y];
            matmul_Q80_Q80_F32(
                output,
                (const NnBlockQ80 *)context->input[e * context->inputSize.y + y],
                (const NnBlockQ80 *)&context->weight[(NnSize)activeExpertIndex * context->weightSize.nBytesXY],
                context->weightSize.y,
                context->weightSize.x,
                nThreads,
                threadIndex);
            DEBUG_VECTOR(context, "output", output);
        }
    }
}

bool fusedMergeAddNormCast_F32_Q80(NnCpuOpContext *contexts, NnUint nOps, NnUint batchSize) {
#if defined(__AVX2__) && defined(__F16C__)
    if (batchSize == 0u || nOps != 4u) return false;
    // Match: [MERGE_ADD(F32->F32), INV_RMS(F32->F32, nCols=1), RMS_NORM(F32,w=F32->F32, nCols=1), CAST(F32->Q80)]
    const NnCpuOpContext &c0 = contexts[0];
    const NnCpuOpContext &c1 = contexts[1];
    const NnCpuOpContext &c2 = contexts[2];
    const NnCpuOpContext &c3 = contexts[3];
    if (c0.inputSize.floatType != F_32 || c0.outputSize.floatType != F_32) return false;
    if (c1.inputSize.floatType != F_32 || c2.weightSize.floatType != F_32 || c3.outputSize.floatType != F_Q80) return false;
    const NnInvRmsOpConfig *invCfg = (const NnInvRmsOpConfig *)c1.opConfig;
    const NnRmsNormOpConfig *rmsCfg = (const NnRmsNormOpConfig *)c2.opConfig;
    if (invCfg->nColumns != 1u || rmsCfg->nColumns != 1u) return false;
    const NnUint dim = c0.outputSize.x;
    if (dim % 32u != 0u || c1.inputSize.x != dim || c2.outputSize.x != dim || c3.outputSize.x != dim) return false;
    if (c0.output[0] != c1.input[0] || c0.output[0] != c2.input[0] || c2.output[0] != c3.input[0]) return false;

    const NnUint nSlices = c0.inputSize.x / dim;
    const float *w = (const float *)c2.weight;
    for (NnUint row = 0u; row < batchSize; row++) {
    const float *inSlices = (const float *)c0.input[row];
    float *x = (float *)c0.output[row];
    NnBlockQ80 *yq = (NnBlockQ80 *)c3.output[row];

    // Pass 1: x[i] += sum_sl(inSlices[sl*dim + i]) AND accumulate sum_sq in registers
    __m256 sq0 = _mm256_setzero_ps(), sq1 = _mm256_setzero_ps();
    for (NnUint i = 0u; i < dim; i += 16u) {
        __m256 a0 = _mm256_loadu_ps(x + i);
        __m256 a1 = _mm256_loadu_ps(x + i + 8u);
        for (NnUint sl = 0u; sl < nSlices; sl++) {
            const float *sp = inSlices + (NnSize)sl * dim + i;
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(sp));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(sp + 8u));
        }
        _mm256_storeu_ps(x + i, a0);
        _mm256_storeu_ps(x + i + 8u, a1);
        sq0 = _mm256_fmadd_ps(a0, a0, sq0);
        sq1 = _mm256_fmadd_ps(a1, a1, sq1);
    }
    const float sumSq = horizontalSum_avx2(_mm256_add_ps(sq0, sq1));
    const float invRms = 1.0f / sqrtf(sumSq / (float)dim + invCfg->epsilon);

    // Pass 2: norm + quantize directly to Q80 in registers (zero writes to yBuffer!)
    const __m256 invVec = _mm256_set1_ps(invRms);
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const NnUint nBlocks = dim / 32u;
    for (NnUint b = 0u; b < nBlocks; b++) {
        const NnUint off = b * 32u;
        const __m256 v0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + off + 0u), invVec), _mm256_loadu_ps(w + off + 0u));
        const __m256 v1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + off + 8u), invVec), _mm256_loadu_ps(w + off + 8u));
        const __m256 v2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + off + 16u), invVec), _mm256_loadu_ps(w + off + 16u));
        const __m256 v3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + off + 24u), invVec), _mm256_loadu_ps(w + off + 24u));
        __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, absMask), _mm256_and_ps(v1, absMask));
        __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, absMask), _mm256_and_ps(v3, absMask));
        __m256 maxAbs = _mm256_max_ps(m01, m23);
        __m128 m128 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(1, 1, 1, 1)));
        const float amax = _mm_cvtss_f32(m128);
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        yq[b].d = CONVERT_F32_TO_F16(d);
        const __m256 idVec = _mm256_set1_ps(id);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i p01 = _mm256_packs_epi32(i0, i1);
        const __m256i p23 = _mm256_packs_epi32(i2, i3);
        _mm256_storeu_si256((__m256i *)yq[b].qs, _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm));
    }
    } // for row
    return true;
#else
    (void)contexts; (void)nOps; (void)batchSize;
    return false;
#endif
}

// Parallel fused [matmul_w1, matmul_w3, silu(w1), mul(w1, w3), cast(F32->Q80)]:
// Each thread computes 32 rows (4 Q40x8 groups) of W1 and W3 into L1, runs AVX2 SiLU*W3, and quantizes to 1 Q80 block.
bool fusedW13ActQ80_Q80_Q40x8_Q80(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
#if defined(__AVX2__) && defined(__F16C__)
    if (batchSize == 0u || batchSize > 16u) return false;
    const NnCpuOpContext &cw1 = contexts[0];
    const NnCpuOpContext &cw3 = contexts[1];
    const NnCpuOpContext &ccast = contexts[4];
    if (!cw1.isMatmul || !cw1.weightRepacked || !cw3.isMatmul || !cw3.weightRepacked) return false;
    if (cw1.input[0] != cw3.input[0] || cw1.weightSize.x != cw3.weightSize.x || cw1.weightSize.y != cw3.weightSize.y) return false;
    const NnMatmulOpConfig *m1 = (const NnMatmulOpConfig *)cw1.opConfig;
    const NnMatmulOpConfig *m3 = (const NnMatmulOpConfig *)cw3.opConfig;
    if (m1->nExperts != 0u || m3->nExperts != 0u) return false;
    const NnUint d = cw1.weightSize.x;
    if (d % 32u != 0u || ccast.outputSize.floatType != F_Q80 || ccast.outputSize.x != d) return false;

    const NnUint nBlocksOut = d / 32u;
    SPLIT_THREADS(bStart, bEnd, nBlocksOut, nThreads, threadIndex);
    if (bStart >= bEnd) return true;

    const NnUint nb = cw1.weightSize.y / Q80_BLOCK_SIZE;
    const NnBlockQ40x8 *w1 = (const NnBlockQ40x8 *)cw1.weight;
    const NnBlockQ40x8 *w3 = (const NnBlockQ40x8 *)cw3.weight;
    const __m256 ones = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    auto quantizeSiluMul = [&](const float *buf1, const float *buf3, NnBlockQ80 *outBlk) {
        __m256 v[4];
        for (int t = 0; t < 4; t++) {
            const __m256 a = _mm256_loadu_ps(buf1 + t * 8);
            const __m256 c = _mm256_loadu_ps(buf3 + t * 8);
            const __m256 denom = _mm256_add_ps(ones, expf_avx2(_mm256_sub_ps(zero, a)));
            __m256 r = _mm256_rcp_ps(denom);
            r = _mm256_mul_ps(r, _mm256_fnmadd_ps(denom, r, _mm256_set1_ps(2.0f)));
            v[t] = _mm256_mul_ps(_mm256_mul_ps(a, r), c);
        }
        __m256 m01 = _mm256_max_ps(_mm256_and_ps(v[0], absMask), _mm256_and_ps(v[1], absMask));
        __m256 m23 = _mm256_max_ps(_mm256_and_ps(v[2], absMask), _mm256_and_ps(v[3], absMask));
        __m256 maxAbs = _mm256_max_ps(m01, m23);
        __m128 m128 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(1, 1, 1, 1)));
        const float amax = _mm_cvtss_f32(m128);
        const float dScale = amax / 127.0f;
        const float id = (dScale != 0.0f) ? 1.0f / dScale : 0.0f;
        outBlk->d = CONVERT_F32_TO_F16(dScale);
        const __m256 idVec = _mm256_set1_ps(id);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v[0], idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v[1], idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v[2], idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v[3], idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i p01 = _mm256_packs_epi32(i0, i1);
        const __m256i p23 = _mm256_packs_epi32(i2, i3);
        _mm256_storeu_si256((__m256i *)outBlk->qs, _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm));
    };

    if (batchSize == 1u) {
        const NnBlockQ80 *x = (const NnBlockQ80 *)cw1.input[0];
        float xdStack[1024];
        int32_t xbiasStack[1024];
        std::vector<float> xdHeap;
        std::vector<int32_t> xbiasHeap;
        float *xd = xdStack;
        int32_t *xbias = xbiasStack;
        if (nb > 1024u) { xdHeap.resize(nb); xbiasHeap.resize(nb); xd = xdHeap.data(); xbias = xbiasHeap.data(); }
        for (NnUint j = 0u; j < nb; j++) {
            xd[j] = CONVERT_F16_TO_F32(x[j].d);
            xbias[j] = q80BlockSum8_avx2(&x[j]);
        }
        NnBlockQ80 *outQ = (NnBlockQ80 *)ccast.output[0];
        float buf1[32], buf3[32];
        for (NnUint b = bStart; b < bEnd; b++) {
            const NnUint g0 = b * 4u;
            matmulRepackedCore_Q80_Q40x8_F32(buf1 - (NnSize)g0 * 8u, x, xd, xbias, w1, nb, g0, g0 + 4u);
            matmulRepackedCore_Q80_Q40x8_F32(buf3 - (NnSize)g0 * 8u, x, xd, xbias, w3, nb, g0, g0 + 4u);
            quantizeSiluMul(buf1, buf3, &outQ[b]);
        }
        return true;
    }

    // Batched path (2..16 rows, e.g. speculative verification): unpack each W1/W3 weight block ONCE across all rows!
    const NnBlockQ80 *xs[16];
    float xdBuf[16 * 512];
    int32_t xbBuf[16 * 512];
    std::vector<float> xdVec;
    std::vector<int32_t> xbVec;
    float *xdMem = xdBuf;
    int32_t *xbMem = xbBuf;
    if (nb > 512u) { xdVec.resize((NnSize)batchSize * nb); xbVec.resize((NnSize)batchSize * nb); xdMem = xdVec.data(); xbMem = xbVec.data(); }
    const float *xds[16];
    const int32_t *xbs[16];
    for (NnUint m = 0u; m < batchSize; m++) {
        xs[m] = (const NnBlockQ80 *)cw1.input[m];
        float *dp = xdMem + (NnSize)m * nb;
        int32_t *bp = xbMem + (NnSize)m * nb;
        for (NnUint j = 0u; j < nb; j++) {
            dp[j] = CONVERT_F16_TO_F32(xs[m][j].d);
            bp[j] = q80BlockSum8_avx2(&xs[m][j]);
        }
        xds[m] = dp;
        xbs[m] = bp;
    }
    float buf1[16][32], buf3[16][32];
    float *outs1[16], *outs3[16];
    for (NnUint b = bStart; b < bEnd; b++) {
        const NnUint g0 = b * 4u;
        for (NnUint k = 0u; k < 4u; k++) {
            for (NnUint m = 0u; m < batchSize; m++) { outs1[m] = &buf1[m][k * 8u]; outs3[m] = &buf3[m][k * 8u]; }
            matmulRepackedMultiPre_Q80_Q40x8_F32(w1 + (NnSize)(g0 + k) * nb, nb, xs, xds, xbs, outs1, batchSize);
            matmulRepackedMultiPre_Q80_Q40x8_F32(w3 + (NnSize)(g0 + k) * nb, nb, xs, xds, xbs, outs3, batchSize);
        }
        for (NnUint m = 0u; m < batchSize; m++)
            quantizeSiluMul(buf1[m], buf3[m], &((NnBlockQ80 *)ccast.output[m])[b]);
    }
    return true;
#else
    (void)contexts; (void)nThreads; (void)threadIndex; (void)batchSize;
    return false;
#endif
}

#if defined(__AVX2__) && defined(__F16C__)
static inline float q40RowDot_avx2(const NnBlockQ40 *wRow, const NnBlockQ80 *x, const float *xd, const int32_t *xbias, NnUint nb) {
    const __m128i m4b128 = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    float biasAcc0 = 0.0f, biasAcc1 = 0.0f;
    for (NnUint j = 0u; j < nb; j++) {
        const __m128i q = _mm_loadu_si128((const __m128i *)wRow[j].qs);
        const __m128i lo = _mm_and_si128(q, m4b128);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m4b128);
        const __m256i w8 = _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
        const __m256i xq = _mm256_loadu_si256((const __m256i *)x[j].qs);
        const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w8, xq), ones16);
        const float sc = CONVERT_F16_TO_F32(wRow[j].d) * xd[j];
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(sc), acc);
        if (j & 1u) biasAcc1 += (float)xbias[j] * sc;
        else biasAcc0 += (float)xbias[j] * sc;
    }
    return horizontalSum_avx2(acc) - (biasAcc0 + biasAcc1);
}

__attribute__((noinline))
static void matmulGroupBatched_Q80_Q40_F32(NnCpuOpContext *contexts, NnUint nOps, NnUint nb,
    NnUint uStart, NnUint uEnd, NnUint rStart, NnUint rEnd, NnUint batchSize) {
    const NnBlockQ80 *xs[16];
    float xdStack[4096];
    int32_t xbStack[4096];
    std::vector<float> xdHeap;
    std::vector<int32_t> xbHeap;
    float *xdBuf = xdStack;
    int32_t *xbBuf = xbStack;
    if ((NnSize)batchSize * nb > 4096u) { xdHeap.resize((NnSize)batchSize * nb); xbHeap.resize((NnSize)batchSize * nb); xdBuf = xdHeap.data(); xbBuf = xbHeap.data(); }
    const float *xds[16];
    const int32_t *xbs[16];
    for (NnUint m = 0u; m < batchSize; m++) {
        xs[m] = (const NnBlockQ80 *)contexts[0].input[m];
        float *dm = xdBuf + (NnSize)m * nb;
        int32_t *bm = xbBuf + (NnSize)m * nb;
        for (NnUint j = 0u; j < nb; j++) {
            dm[j] = CONVERT_F16_TO_F32(xs[m][j].d);
            bm[j] = q80BlockSum8_avx2(&xs[m][j]);
        }
        xds[m] = dm;
        xbs[m] = bm;
    }
    NnUint gBase = 0u, rBase = 0u;
    for (NnUint k = 0u; k < nOps; k++) {
        const NnCpuOpContext &c = contexts[k];
        if (c.weightRepacked) {
            const NnUint ng = c.weightSize.x / 8u;
            const NnUint lo = std::max(uStart, gBase), hi = std::min(uEnd, gBase + ng);
            for (NnUint g = lo; g < hi; g++) {
                const NnUint lg = g - gBase;
                float *outs[16];
                for (NnUint m = 0u; m < batchSize; m++) outs[m] = &((float *)c.output[m])[lg * 8u];
                matmulRepackedMultiPre_Q80_Q40x8_F32(&((const NnBlockQ40x8 *)c.weight)[(NnSize)lg * nb], nb, xs, xds, xbs, outs, batchSize);
            }
            gBase += ng;
        } else {
            const NnUint nr = c.weightSize.x;
            const NnUint lo = std::max(rStart, rBase), hi = std::min(rEnd, rBase + nr);
            for (NnUint r = lo; r < hi; r++) {
                const NnUint lr = r - rBase;
                const NnBlockQ40 *wRow = &((const NnBlockQ40 *)c.weight)[(NnSize)lr * nb];
                for (NnUint m = 0u; m < batchSize; m++)
                    ((float *)c.output[m])[lr] = q40RowDot_avx2(wRow, xs[m], xds[m], xbs[m], nb);
            }
            rBase += nr;
        }
    }
}
#endif

bool matmulGroupForward_Q80_Q40_F32(NnCpuOpContext *contexts, NnUint nOps, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
#if defined(__AVX2__) && defined(__F16C__)
    if (batchSize == 0u || batchSize > 16u || nOps < 2u) return false;
    const NnByte *sharedX0 = contexts[0].input[0];
    const NnUint sharedN = contexts[0].weightSize.y;
    if (sharedN % Q80_BLOCK_SIZE != 0u) return false;
    NnUint totalGroups = 0u;
    NnUint totalSmallRows = 0u;
    for (NnUint k = 0u; k < nOps; k++) {
        const NnCpuOpContext &c = contexts[k];
        if (!c.isMatmul) return false;
        const NnMatmulOpConfig *cfg = (const NnMatmulOpConfig *)c.opConfig;
        if (cfg->nActiveExperts != 0u || cfg->nExperts != 0u || cfg->batchMode != BATCH_MODE_ALL) return false;
        if (c.input[0] != sharedX0 || c.weightSize.y != sharedN) return false;
        if (c.weightRepacked) {
            totalGroups += c.weightSize.x / 8u;
        } else if (batchSize > 1u && c.weightSize.floatType == F_Q40 && c.inputSize.floatType == F_Q80 && c.weightSize.x < 8u) {
            totalSmallRows += c.weightSize.x;
        } else {
            return false;
        }
    }
    SPLIT_THREADS(uStart, uEnd, totalGroups, nThreads, threadIndex);
    const NnUint rSlice = totalSmallRows / nThreads;
    const NnUint rRest = totalSmallRows % nThreads;
    const NnUint rStart = threadIndex * rSlice + (threadIndex < rRest ? threadIndex : rRest);
    const NnUint rEnd = rStart + rSlice + (threadIndex < rRest ? 1u : 0u);
    if (uStart >= uEnd && rStart >= rEnd) return true;
    const NnUint nb = sharedN / Q80_BLOCK_SIZE;
    if (batchSize > 1u) {
        matmulGroupBatched_Q80_Q40_F32(contexts, nOps, nb, uStart, uEnd, rStart, rEnd, batchSize);
        return true;
    }
    const NnBlockQ80 *sharedX = (const NnBlockQ80 *)sharedX0;
    float xdStack[1024];
    int32_t xbiasStack[1024];
    std::vector<float> xdHeap;
    std::vector<int32_t> xbiasHeap;
    float *xd = xdStack;
    int32_t *xbias = xbiasStack;
    if (nb > 1024u) { xdHeap.resize(nb); xbiasHeap.resize(nb); xd = xdHeap.data(); xbias = xbiasHeap.data(); }
    for (NnUint j = 0u; j < nb; j++) {
        xd[j] = CONVERT_F16_TO_F32(sharedX[j].d);
        xbias[j] = q80BlockSum8_avx2(&sharedX[j]);
    }
    NnUint gBase = 0u, rBase = 0u;
    for (NnUint k = 0u; k < nOps; k++) {
        const NnCpuOpContext &c = contexts[k];
        if (c.weightRepacked) {
            const NnUint ng = c.weightSize.x / 8u;
            const NnUint lo = std::max(uStart, gBase), hi = std::min(uEnd, gBase + ng);
            if (lo < hi)
                matmulRepackedCore_Q80_Q40x8_F32((float *)c.output[0], sharedX, xd, xbias,
                    (const NnBlockQ40x8 *)c.weight, nb, lo - gBase, hi - gBase);
            gBase += ng;
        } else {
            const NnUint nr = c.weightSize.x;
            const NnUint lo = std::max(rStart, rBase), hi = std::min(rEnd, rBase + nr);
            for (NnUint r = lo; r < hi; r++) {
                const NnUint lr = r - rBase;
                ((float *)c.output[0])[lr] = q40RowDot_avx2(&((const NnBlockQ40 *)c.weight)[(NnSize)lr * nb], sharedX, xd, xbias, nb);
            }
            rBase += nr;
        }
    }
    return true;
#else
    (void)contexts; (void)nOps; (void)nThreads; (void)threadIndex; (void)batchSize;
    return false;
#endif
}

static void siluForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    assert(context->weightSize.nBytes == 0);
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);

    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        for (NnUint y = 0u; y < batchSize; y++) {
            float *output = (float *)context->output[z * context->outputSize.y + y];
            silu_F32(output, context->outputSize.x, nThreads, threadIndex);
            const NnSiluOpCodeConfig *config = (const NnSiluOpCodeConfig *)context->opConfig;
            if (config != nullptr && config->fusedMulBufferIndexPlus1 > 0u) {
                // Same SPLIT_THREADS range as silu_F32, so each thread only touches its own elements.
                const float *m = (const float *)context->buffers[config->fusedMulBufferIndexPlus1 - 1u];
                mul_F32(output, output, &m[context->outputSize.x * (z * context->inputSize.y + y)],
                    context->outputSize.x, nThreads, threadIndex);
            }
        }
    }
}

static void geluForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    assert(context->weightSize.nBytes == 0);
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);

    ASSERT_EQ(context->inputSize.z, context->outputSize.z);

    for (NnUint z = 0u; z < context->outputSize.z; z++) {
        for (NnUint batchIndex = 0; batchIndex < batchSize; batchIndex++) {
            float *output = (float *)context->output[z * context->outputSize.y + batchIndex];
            gelu_F32(output, context->outputSize.x, nThreads, threadIndex);
        }
    }
}

static void initRopeForward_F32(NnCpuOpContext *context) {
    const NnRopeOpConfig *config = (NnRopeOpConfig *)context->opConfig;
    if (context->bufferFlags[config->ropeCacheBufferIndex] == 1)
        return;
    context->bufferFlags[config->ropeCacheBufferIndex] = 1;

    float *cache = (float *)context->buffers[config->ropeCacheBufferIndex];
    fullfillRopeCache(config, cache);
}

static void ropeForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnRopeOpConfig *config = (NnRopeOpConfig *)context->opConfig;
    const NnRopeSlice *slice = &config->slice;
    const float *positions = (float *)context->pipes[config->positionPipeIndex];
    const float *cache = (float *)context->buffers[config->ropeCacheBufferIndex];
    const bool isQ = config->isQ == 1;

    for (NnUint batchIndex = 0; batchIndex < batchSize; batchIndex++) {
        float *x = (float *)context->input[batchIndex];
        const NnUint pos = (NnUint)positions[batchIndex];
        if (config->type == ROPE_LLAMA || config->type == ROPE_LLAMA3_1)
            ropeLlama_F32(x, cache, isQ, pos, slice, nThreads, threadIndex);
        else if (config->type == ROPE_FALCON)
            ropeFalcon_F32(x, cache, isQ, pos, slice, nThreads, threadIndex);
        else
            throw std::runtime_error("Unsupported rope type");
    }
}

static void initPartialRopeForward_F32(NnCpuOpContext *context) {
    const NnPartialRopeOpConfig *config = (NnPartialRopeOpConfig *)context->opConfig;
    const NnRopeSlice *slice = &config->slice;
    const NnUint expectedDim = config->isQ == 1u ? slice->qDim0 : slice->kvDim0;
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->inputSize.x, expectedDim);
    ASSERT_EQ(context->outputSize.x, expectedDim);
    ASSERT_EQ(context->inputSize.x % slice->headDim, 0u);
    assert(config->rotaryDim > 0u && config->rotaryDim <= slice->headDim);
    ASSERT_EQ(config->rotaryDim % 2u, 0u);

    NnBufferConfig *cacheConfig = &context->bufferConfigs[config->ropeCacheBufferIndex];
    ASSERT_EQ(cacheConfig->size.floatType, F_32);
    assert(cacheConfig->size.x >= config->rotaryDim);
    assert(cacheConfig->size.y >= slice->seqLen);

    if (context->bufferFlags[config->ropeCacheBufferIndex] == 1u)
        return;
    context->bufferFlags[config->ropeCacheBufferIndex] = 1u;

    float *cache = (float *)context->buffers[config->ropeCacheBufferIndex];
    std::memset(cache, 0, cacheConfig->size.nBytes);
    const NnUint rotaryHalf = config->rotaryDim / 2u;
    for (NnUint position = 0u; position < slice->seqLen; position++) {
        float *positionCache = &cache[position * cacheConfig->size.x];
        for (NnUint i = 0u; i < rotaryHalf; i++) {
            const float frequency = 1.0f / powf(
                slice->ropeTheta, 2.0f * (float)i / (float)config->rotaryDim);
            const float angle = (float)position * frequency;
            positionCache[i] = cosf(angle);
            positionCache[rotaryHalf + i] = sinf(angle);
        }
    }
}

static void partialRopeForward_F32_F32(
    NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnPartialRopeOpConfig *config = (NnPartialRopeOpConfig *)context->opConfig;
    const NnBufferConfig *cacheConfig = &context->bufferConfigs[config->ropeCacheBufferIndex];
    const float *cache = (float *)context->buffers[config->ropeCacheBufferIndex];
    const float *positions = (float *)context->pipes[config->positionPipeIndex];
    const NnUint nHeads = context->inputSize.x / config->slice.headDim;

    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const NnUint position = floatToUintInRange(
            positions[batchIndex], 0u, config->slice.seqLen,
            "PARTIAL_ROPE position must be inside the context");
        partialRope_F32(
            (float *)context->output[batchIndex],
            (float *)context->input[batchIndex],
            &cache[position * cacheConfig->size.x],
            nHeads, config->slice.headDim, config->rotaryDim,
            nThreads, threadIndex);
    }
}

static void initMultiHeadAttSplit(const NnMultiHeadAttOpConfig *config);

static void initMultiHeadAttForward(NnCpuOpContext *context) {
    const NnMultiHeadAttOpConfig *config = (NnMultiHeadAttOpConfig *)context->opConfig;

    assert(context->weightSize.nBytes == 0);
    ASSERT_EQ(context->outputSize.x, config->qSliceD0);
    ASSERT_EQ(context->outputSize.y, context->nBatches);
    NnSize3D *querySize = &context->bufferConfigs[config->queryBufferIndex].size;
    ASSERT_EQ(querySize->x, config->qSliceD0);
    NnSize3D *posSize = &context->pipeConfigs[config->positionPipeIndex].size;
    ASSERT_EQ(posSize->x, 1);
    ASSERT_EQ(posSize->y, context->nBatches);
    assert(config->attentionMask == ATTENTION_MASK_CAUSAL ||
        config->attentionMask == ATTENTION_MASK_BIDIRECTIONAL);
    initMultiHeadAttSplit(config);
}

// Split-K attention for one token: each thread scores a range of positions for all local heads and keeps
// (max, sum, weighted V) partials; the last thread to finish combines them (flash-decoding style).
// Rows of a small batch (speculative verification) also use split attention, each row with its own
// partials and arrival counter, so results match single-token decoding exactly.
#define ATT_SPLIT_MAX_ROWS 16u
#define ATT_SPLIT_MAX_THREADS 128u
static std::vector<float> gAttPartials;
static std::atomic_uint gAttArrived[ATT_SPLIT_MAX_ROWS];

static inline NnSize attPartialStride(NnUint hd) {
    return ((NnSize)hd + 2u + 15u) & ~(NnSize)15u;
}

static void initMultiHeadAttSplit(const NnMultiHeadAttOpConfig *config) {
    const NnSize stride = attPartialStride(config->headDim);
    const NnSize need = (NnSize)ATT_SPLIT_MAX_ROWS * ATT_SPLIT_MAX_THREADS * config->nHeads0 * stride + 16u;
    if (gAttPartials.size() < need)
        gAttPartials.resize(need);
}

static inline float attWeightsLen(float *scores, const NnUint len, const float m) {
    NnUint i = 0u;
    float sum = 0.0f;
#if defined(__AVX2__)
    static const bool vectorExp = envSet("DLLAMA_ATT_VEC_EXP");
    if (vectorExp) {
        const __m256 mv = _mm256_set1_ps(m);
        __m256 sv = _mm256_setzero_ps();
        for (; i + 8u <= len; i += 8u) {
            const __m256 w = expf_avx2(_mm256_sub_ps(_mm256_loadu_ps(&scores[i]), mv));
            _mm256_storeu_ps(&scores[i], w);
            sv = _mm256_add_ps(sv, w);
        }
        sum = horizontalSum_avx2(sv);
    }
#endif
    for (; i < len; i++) {
        const float w = expf(scores[i] - m);
        scores[i] = w;
        sum += w;
    }
    return sum;
}

static bool multiHeadAttSplit_F32(NnUint nThreads, NnUint threadIndex, NnCpuOpContext *context, const NnMultiHeadAttOpConfig *config,
    float *y, const float *q, float *att, const float *keyCache, const float *valueCache,
    const NnUint attentionLength, const NnUint row, const std::int32_t *posList = nullptr) {
    (void)context;
    const NnUint hd = config->headDim;
    const NnUint nH = config->nHeads0;
    const NnSize stride = attPartialStride(hd);
    if (nThreads > ATT_SPLIT_MAX_THREADS || row >= ATT_SPLIT_MAX_ROWS || hd > 512u)
        return false;
    uintptr_t rawAddr = (uintptr_t)gAttPartials.data();
    float *alignedBase = (float *)((rawAddr + 63u) & ~(uintptr_t)63u);
    float *rowPartials = &alignedBase[(NnSize)row * ATT_SPLIT_MAX_THREADS * nH * stride];
    const NnUint kvMul = config->nHeads / config->nKvHeads;
    const float scale = 1.0f / sqrtf((float)hd);
    SPLIT_THREADS(tStart, tEnd, attentionLength, nThreads, threadIndex);
    const NnUint len = tEnd > tStart ? tEnd - tStart : 0u;
    float *mine = &rowPartials[(NnSize)threadIndex * nH * stride];
    float localScores[2048];
    for (NnUint h = 0; h < nH; h++) {
        float *p = &mine[h * stride];
        float *acc = p + 2;
        if (len == 0u) {
            p[0] = -INFINITY;
            p[1] = 0.0f;
            continue;
        }
        const float *hQ = &q[h * hd];
        const NnUint kvIndex = h / kvMul;
        float *scores = len <= 2048u ? localScores : (&att[h * config->seqLen] + tStart);
        float m = -INFINITY;
#if defined(__AVX2__) && defined(__F16C__)
        if (config->kvF16) {
            const std::uint16_t *hK16 = (const std::uint16_t *)keyCache + (NnSize)kvIndex * config->seqLen * hd;
            const std::uint16_t *hV16 = (const std::uint16_t *)valueCache + (NnSize)kvIndex * config->seqLen * hd;
            if (hd == 64u && posList == nullptr) {
                const __m256 sv = _mm256_set1_ps(scale);
                const __m256 q0 = _mm256_mul_ps(_mm256_loadu_ps(hQ + 0), sv);
                const __m256 q1 = _mm256_mul_ps(_mm256_loadu_ps(hQ + 8), sv);
                const __m256 q2 = _mm256_mul_ps(_mm256_loadu_ps(hQ + 16), sv);
                const __m256 q3 = _mm256_mul_ps(_mm256_loadu_ps(hQ + 24), sv);
                const __m256 q4 = _mm256_mul_ps(_mm256_loadu_ps(hQ + 32), sv);
                const __m256 q5 = _mm256_mul_ps(_mm256_loadu_ps(hQ + 40), sv);
                const __m256 q6 = _mm256_mul_ps(_mm256_loadu_ps(hQ + 48), sv);
                const __m256 q7 = _mm256_mul_ps(_mm256_loadu_ps(hQ + 56), sv);
                NnUint idx = 0u;
                for (; idx + 1u < len; idx += 2u) {
                    const std::uint16_t *k0 = &hK16[(NnSize)(tStart + idx) * 64u];
                    const std::uint16_t *k1 = k0 + 64u;
                    __m256 a0 = _mm256_mul_ps(q0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 0))));
                    __m256 a1 = _mm256_mul_ps(q1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 8))));
                    __m256 b0 = _mm256_mul_ps(q0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k1 + 0))));
                    __m256 b1 = _mm256_mul_ps(q1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k1 + 8))));
                    a0 = _mm256_fmadd_ps(q2, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 16))), a0);
                    a1 = _mm256_fmadd_ps(q3, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 24))), a1);
                    b0 = _mm256_fmadd_ps(q2, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k1 + 16))), b0);
                    b1 = _mm256_fmadd_ps(q3, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k1 + 24))), b1);
                    a0 = _mm256_fmadd_ps(q4, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 32))), a0);
                    a1 = _mm256_fmadd_ps(q5, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 40))), a1);
                    b0 = _mm256_fmadd_ps(q4, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k1 + 32))), b0);
                    b1 = _mm256_fmadd_ps(q5, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k1 + 40))), b1);
                    a0 = _mm256_fmadd_ps(q6, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 48))), a0);
                    a1 = _mm256_fmadd_ps(q7, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 56))), a1);
                    b0 = _mm256_fmadd_ps(q6, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k1 + 48))), b0);
                    b1 = _mm256_fmadd_ps(q7, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k1 + 56))), b1);
                    const float sc0 = horizontalSum_avx2(_mm256_add_ps(a0, a1));
                    const float sc1 = horizontalSum_avx2(_mm256_add_ps(b0, b1));
                    scores[idx] = sc0;
                    scores[idx + 1u] = sc1;
                    m = std::max(m, std::max(sc0, sc1));
                }
                if (idx < len) {
                    const std::uint16_t *k0 = &hK16[(NnSize)(tStart + idx) * 64u];
                    __m256 a0 = _mm256_mul_ps(q0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 0))));
                    __m256 a1 = _mm256_mul_ps(q1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 8))));
                    a0 = _mm256_fmadd_ps(q2, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 16))), a0);
                    a1 = _mm256_fmadd_ps(q3, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 24))), a1);
                    a0 = _mm256_fmadd_ps(q4, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 32))), a0);
                    a1 = _mm256_fmadd_ps(q5, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 40))), a1);
                    a0 = _mm256_fmadd_ps(q6, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 48))), a0);
                    a1 = _mm256_fmadd_ps(q7, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0 + 56))), a1);
                    const float sc0 = horizontalSum_avx2(_mm256_add_ps(a0, a1));
                    scores[idx] = sc0;
                    m = std::max(m, sc0);
                }
                const float sum16 = attWeightsLen(scores, len, m);
                __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
                __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
                __m256 v4 = _mm256_setzero_ps(), v5 = _mm256_setzero_ps();
                __m256 v6 = _mm256_setzero_ps(), v7 = _mm256_setzero_ps();
                for (NnUint i = 0u; i < len; i++) {
                    const __m256 wv = _mm256_set1_ps(scores[i]);
                    const std::uint16_t *v = &hV16[(NnSize)(tStart + i) * 64u];
                    v0 = _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + 0))), v0);
                    v1 = _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + 8))), v1);
                    v2 = _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + 16))), v2);
                    v3 = _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + 24))), v3);
                    v4 = _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + 32))), v4);
                    v5 = _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + 40))), v5);
                    v6 = _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + 48))), v6);
                    v7 = _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + 56))), v7);
                }
                _mm256_storeu_ps(acc + 0, v0);  _mm256_storeu_ps(acc + 8, v1);
                _mm256_storeu_ps(acc + 16, v2); _mm256_storeu_ps(acc + 24, v3);
                _mm256_storeu_ps(acc + 32, v4); _mm256_storeu_ps(acc + 40, v5);
                _mm256_storeu_ps(acc + 48, v6); _mm256_storeu_ps(acc + 56, v7);
                p[0] = m;
                p[1] = sum16;
                continue;
            }
            std::memset(acc, 0, hd * sizeof(float));
            for (NnUint idx = 0u; idx < len; idx++) {
                const NnUint tPos = posList != nullptr ? (NnUint)posList[tStart + idx] : (tStart + idx);
                const std::uint16_t *k = &hK16[(NnSize)tPos * hd];
                __m256 u0 = _mm256_setzero_ps(), u1 = _mm256_setzero_ps();
                __m256 u2 = _mm256_setzero_ps(), u3 = _mm256_setzero_ps();
                NnUint i = 0u;
                for (; i + 32u <= hd; i += 32u) {
                    u0 = _mm256_fmadd_ps(_mm256_loadu_ps(&hQ[i]), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&k[i])), u0);
                    u1 = _mm256_fmadd_ps(_mm256_loadu_ps(&hQ[i + 8u]), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&k[i + 8u])), u1);
                    u2 = _mm256_fmadd_ps(_mm256_loadu_ps(&hQ[i + 16u]), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&k[i + 16u])), u2);
                    u3 = _mm256_fmadd_ps(_mm256_loadu_ps(&hQ[i + 24u]), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&k[i + 24u])), u3);
                }
                for (; i < hd; i += 8u)
                    u0 = _mm256_fmadd_ps(_mm256_loadu_ps(&hQ[i]), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&k[i])), u0);
                const float sc = horizontalSum_avx2(_mm256_add_ps(_mm256_add_ps(u0, u1), _mm256_add_ps(u2, u3))) * scale;
                scores[idx] = sc;
                m = std::max(m, sc);
            }
            const float sum16 = attWeightsLen(scores, len, m);
            for (NnUint idx = 0u; idx < len; idx++) {
                const float w = scores[idx];
                if (w == 0.0f) continue;
                const __m256 wv = _mm256_set1_ps(w);
                const NnUint tPos = posList != nullptr ? (NnUint)posList[tStart + idx] : (tStart + idx);
                const std::uint16_t *v = &hV16[(NnSize)tPos * hd];
                NnUint i = 0u;
                for (; i + 32u <= hd; i += 32u) {
                    _mm256_storeu_ps(&acc[i],       _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&v[i])),       _mm256_loadu_ps(&acc[i])));
                    _mm256_storeu_ps(&acc[i + 8u],  _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&v[i + 8u])),  _mm256_loadu_ps(&acc[i + 8u])));
                    _mm256_storeu_ps(&acc[i + 16u], _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&v[i + 16u])), _mm256_loadu_ps(&acc[i + 16u])));
                    _mm256_storeu_ps(&acc[i + 24u], _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&v[i + 24u])), _mm256_loadu_ps(&acc[i + 24u])));
                }
                for (; i < hd; i += 8u)
                    _mm256_storeu_ps(&acc[i], _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&v[i])), _mm256_loadu_ps(&acc[i])));
            }
            p[0] = m;
            p[1] = sum16;
            continue;
        }
#endif
        std::memset(acc, 0, hd * sizeof(float));
        const float *hK = &keyCache[kvIndex * hd];
        const float *hV = &valueCache[kvIndex * hd];
        for (NnUint idx = 0u; idx < len; idx++) {
            const NnUint tPos = posList != nullptr ? (NnUint)posList[tStart + idx] : (tStart + idx);
            const float sc = dotProduct_F32(hQ, &hK[(NnSize)tPos * config->kvDim0], hd) * scale;
            scores[idx] = sc;
            m = std::max(m, sc);
        }
        const float sum = attWeightsLen(scores, len, m);
        for (NnUint idx = 0u; idx < len; idx++) {
            const float w = scores[idx];
            if (w == 0.0f) continue;
            const NnUint tPos = posList != nullptr ? (NnUint)posList[tStart + idx] : (tStart + idx);
            const float *v = &hV[(NnSize)tPos * config->kvDim0];
            NnUint i = 0;
#if defined(__AVX2__)
            const __m256 wv = _mm256_set1_ps(w);
            for (; i + 8 <= hd; i += 8)
                _mm256_storeu_ps(&acc[i], _mm256_fmadd_ps(wv, _mm256_loadu_ps(&v[i]), _mm256_loadu_ps(&acc[i])));
#endif
            for (; i < hd; i++)
                acc[i] += w * v[i];
        }
        p[0] = m;
        p[1] = sum;
    }
    if (gAttArrived[row].fetch_add(1u, std::memory_order_acq_rel) != nThreads - 1u)
        return true;
    for (NnUint h = 0; h < nH; h++) {
        float M = -INFINITY;
        for (NnUint c = 0; c < nThreads; c++)
            M = std::max(M, rowPartials[((NnSize)c * nH + h) * stride]);
        float S = 0.0f;
        float *hY = &y[h * hd];
#if defined(__AVX2__)
        if (hd == 64u) {
            __m256 y0 = _mm256_setzero_ps(), y1 = _mm256_setzero_ps();
            __m256 y2 = _mm256_setzero_ps(), y3 = _mm256_setzero_ps();
            __m256 y4 = _mm256_setzero_ps(), y5 = _mm256_setzero_ps();
            __m256 y6 = _mm256_setzero_ps(), y7 = _mm256_setzero_ps();
            for (NnUint c = 0; c < nThreads; c++) {
                const float *p = &rowPartials[((NnSize)c * nH + h) * stride];
                if (p[1] == 0.0f) continue;
                const float f = expf(p[0] - M);
                S += p[1] * f;
                const __m256 fv = _mm256_set1_ps(f);
                const float *pa = p + 2;
                y0 = _mm256_fmadd_ps(fv, _mm256_loadu_ps(pa + 0), y0);
                y1 = _mm256_fmadd_ps(fv, _mm256_loadu_ps(pa + 8), y1);
                y2 = _mm256_fmadd_ps(fv, _mm256_loadu_ps(pa + 16), y2);
                y3 = _mm256_fmadd_ps(fv, _mm256_loadu_ps(pa + 24), y3);
                y4 = _mm256_fmadd_ps(fv, _mm256_loadu_ps(pa + 32), y4);
                y5 = _mm256_fmadd_ps(fv, _mm256_loadu_ps(pa + 40), y5);
                y6 = _mm256_fmadd_ps(fv, _mm256_loadu_ps(pa + 48), y6);
                y7 = _mm256_fmadd_ps(fv, _mm256_loadu_ps(pa + 56), y7);
            }
            const __m256 invv = _mm256_set1_ps(1.0f / S);
            _mm256_storeu_ps(hY + 0,  _mm256_mul_ps(y0, invv));
            _mm256_storeu_ps(hY + 8,  _mm256_mul_ps(y1, invv));
            _mm256_storeu_ps(hY + 16, _mm256_mul_ps(y2, invv));
            _mm256_storeu_ps(hY + 24, _mm256_mul_ps(y3, invv));
            _mm256_storeu_ps(hY + 32, _mm256_mul_ps(y4, invv));
            _mm256_storeu_ps(hY + 40, _mm256_mul_ps(y5, invv));
            _mm256_storeu_ps(hY + 48, _mm256_mul_ps(y6, invv));
            _mm256_storeu_ps(hY + 56, _mm256_mul_ps(y7, invv));
            continue;
        }
#endif
        std::memset(hY, 0, hd * sizeof(float));
        for (NnUint c = 0; c < nThreads; c++) {
            const float *p = &rowPartials[((NnSize)c * nH + h) * stride];
            if (p[1] == 0.0f) continue;
            const float f = expf(p[0] - M);
            S += p[1] * f;
            NnUint i = 0;
#if defined(__AVX2__)
            const __m256 fv = _mm256_set1_ps(f);
            for (; i + 8u <= hd; i += 8u)
                _mm256_storeu_ps(&hY[i], _mm256_fmadd_ps(fv, _mm256_loadu_ps(&p[2 + i]), _mm256_loadu_ps(&hY[i])));
#endif
            for (; i < hd; i++)
                hY[i] += f * p[2 + i];
        }
        const float inv = 1.0f / S;
        NnUint i = 0;
#if defined(__AVX2__)
        const __m256 invv = _mm256_set1_ps(inv);
        for (; i + 8u <= hd; i += 8u)
            _mm256_storeu_ps(&hY[i], _mm256_mul_ps(_mm256_loadu_ps(&hY[i]), invv));
#endif
        for (; i < hd; i++)
            hY[i] *= inv;
    }
    gAttArrived[row].store(0u, std::memory_order_release);
    return true;
}

// Batched dense split-K attention for small batches (MTP verification): reads each KV vector ONCE
// across all batchSize rows and all local Q heads sharing that KV head.
static void multiHeadAttSplitBatchedDense_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize,
    NnCpuOpContext *context, const NnMultiHeadAttOpConfig *config,
    const float *positions, const float *query, float *att,
    const float *keyCache, const float *valueCache) {
    const NnUint hd = config->headDim;
    const NnUint nH = config->nHeads0;
    const NnSize stride = attPartialStride(hd);
    uintptr_t rawAddr = (uintptr_t)gAttPartials.data();
    float *alignedBase = (float *)((rawAddr + 63u) & ~(uintptr_t)63u);
    const NnUint kvMul = config->nHeads / config->nKvHeads;
    const float scale = 1.0f / sqrtf((float)hd);

    NnUint rowLen[ATT_SPLIT_MAX_ROWS];
    NnUint maxLen = 0u;
    for (NnUint b = 0u; b < batchSize; b++) {
        rowLen[b] = (NnUint)positions[b] + 1u;
        if (rowLen[b] > maxLen) maxLen = rowLen[b];
    }

    SPLIT_THREADS(tStart, tEnd, maxLen, nThreads, threadIndex);
    const NnUint len = tEnd > tStart ? tEnd - tStart : 0u;

    for (NnUint h0 = 0u; h0 < nH; ) {
        const NnUint kvIndex = h0 / kvMul;
        NnUint h1 = h0 + 1u;
        while (h1 < nH && h1 / kvMul == kvIndex) h1++;

        float mLocal[ATT_SPLIT_MAX_ROWS][32];
        for (NnUint b = 0u; b < batchSize; b++) {
            for (NnUint h = h0; h < h1; h++) {
                float *p = &alignedBase[((NnSize)b * ATT_SPLIT_MAX_THREADS + threadIndex) * nH * stride + h * stride];
                mLocal[b][h - h0] = -INFINITY;
                p[0] = -INFINITY;
                p[1] = 0.0f;
                if (tStart < rowLen[b])
                    std::memset(p + 2, 0, hd * sizeof(float));
            }
        }

        if (len > 0u) {
            const NnUint nGroupH = h1 - h0;
            float localScoresBuf[8192];
            const bool useLocal = ((NnSize)batchSize * nGroupH * len <= 8192u);
            auto scorePtr = [&](NnUint b, NnUint h) -> float * {
                return useLocal
                    ? &localScoresBuf[((NnSize)b * nGroupH + (h - h0)) * len]
                    : &att[((NnSize)b * nH + h) * config->seqLen + tStart];
            };
            float kvTmp[512];
#if defined(__AVX2__) && defined(__F16C__)
            const std::uint16_t *hK16 = config->kvF16 ? ((const std::uint16_t *)keyCache + (NnSize)kvIndex * config->seqLen * hd) : nullptr;
            const std::uint16_t *hV16 = config->kvF16 ? ((const std::uint16_t *)valueCache + (NnSize)kvIndex * config->seqLen * hd) : nullptr;
#endif
            const float *hK32 = config->kvF16 ? nullptr : &keyCache[kvIndex * hd];
            const float *hV32 = config->kvF16 ? nullptr : &valueCache[kvIndex * hd];

            // Pass 1: load each K[t] once (F16->F32 once), dot against all active (b, h)
            for (NnUint idx = 0u; idx < len; idx++) {
                const NnUint t = tStart + idx;
                const float *kVec = nullptr;
#if defined(__AVX2__) && defined(__F16C__)
                if (config->kvF16) {
                    const std::uint16_t *k16 = &hK16[(NnSize)t * hd];
                    for (NnUint i = 0u; i < hd; i += 8u)
                        _mm256_storeu_ps(&kvTmp[i], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&k16[i])));
                    kVec = kvTmp;
                } else
#endif
                {
                    kVec = &hK32[(NnSize)t * config->kvDim0];
                }
                for (NnUint b = 0u; b < batchSize; b++) {
                    if (t >= rowLen[b]) continue;
                    const float *qRow = &query[(NnSize)b * config->qSliceD0];
                    for (NnUint h = h0; h < h1; h++) {
                        const float sc = dotProduct_F32(&qRow[h * hd], kVec, hd) * scale;
                        scorePtr(b, h)[idx] = sc;
                        if (sc > mLocal[b][h - h0]) mLocal[b][h - h0] = sc;
                    }
                }
            }

            // Softmax weights per (b, h) over its valid slice
            for (NnUint b = 0u; b < batchSize; b++) {
                const NnUint bEnd = std::min(tEnd, rowLen[b]);
                if (bEnd <= tStart) continue;
                const NnUint bLen = bEnd - tStart;
                for (NnUint h = h0; h < h1; h++) {
                    float *p = &alignedBase[((NnSize)b * ATT_SPLIT_MAX_THREADS + threadIndex) * nH * stride + h * stride];
                    float *scores = scorePtr(b, h);
                    p[0] = mLocal[b][h - h0];
                    p[1] = attWeightsLen(scores, bLen, p[0]);
                }
            }

            // Pass 2: load each V[t] once (F16->F32 once), accumulate into all active (b, h)
            for (NnUint idx = 0u; idx < len; idx++) {
                const NnUint t = tStart + idx;
                const float *vVec = nullptr;
                bool vLoaded = false;
                for (NnUint b = 0u; b < batchSize; b++) {
                    if (t >= rowLen[b]) continue;
                    for (NnUint h = h0; h < h1; h++) {
                        const float w = scorePtr(b, h)[idx];
                        if (w == 0.0f) continue;
                        if (!vLoaded) {
#if defined(__AVX2__) && defined(__F16C__)
                            if (config->kvF16) {
                                const std::uint16_t *v16 = &hV16[(NnSize)t * hd];
                                for (NnUint i = 0u; i < hd; i += 8u)
                                    _mm256_storeu_ps(&kvTmp[i], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&v16[i])));
                                vVec = kvTmp;
                            } else
#endif
                            {
                                vVec = &hV32[(NnSize)t * config->kvDim0];
                            }
                            vLoaded = true;
                        }
                        float *acc = &alignedBase[((NnSize)b * ATT_SPLIT_MAX_THREADS + threadIndex) * nH * stride + h * stride + 2];
                        NnUint i = 0u;
#if defined(__AVX2__)
                        const __m256 wv = _mm256_set1_ps(w);
                        for (; i + 32u <= hd; i += 32u) {
                            _mm256_storeu_ps(&acc[i],       _mm256_fmadd_ps(wv, _mm256_loadu_ps(&vVec[i]),       _mm256_loadu_ps(&acc[i])));
                            _mm256_storeu_ps(&acc[i + 8u],  _mm256_fmadd_ps(wv, _mm256_loadu_ps(&vVec[i + 8u]),  _mm256_loadu_ps(&acc[i + 8u])));
                            _mm256_storeu_ps(&acc[i + 16u], _mm256_fmadd_ps(wv, _mm256_loadu_ps(&vVec[i + 16u]), _mm256_loadu_ps(&acc[i + 16u])));
                            _mm256_storeu_ps(&acc[i + 24u], _mm256_fmadd_ps(wv, _mm256_loadu_ps(&vVec[i + 24u]), _mm256_loadu_ps(&acc[i + 24u])));
                        }
                        for (; i + 8u <= hd; i += 8u)
                            _mm256_storeu_ps(&acc[i], _mm256_fmadd_ps(wv, _mm256_loadu_ps(&vVec[i]), _mm256_loadu_ps(&acc[i])));
#endif
                        for (; i < hd; i++)
                            acc[i] += w * vVec[i];
                    }
                }
            }
        }
        h0 = h1;
    }

    if (gAttArrived[0].fetch_add(1u, std::memory_order_acq_rel) != nThreads - 1u)
        return;

    for (NnUint b = 0u; b < batchSize; b++) {
        float *rowPartials = &alignedBase[(NnSize)b * ATT_SPLIT_MAX_THREADS * nH * stride];
        float *y = (float *)context->output[b];
        for (NnUint h = 0u; h < nH; h++) {
            float M = -INFINITY;
            for (NnUint c = 0u; c < nThreads; c++)
                M = std::max(M, rowPartials[((NnSize)c * nH + h) * stride]);
            float S = 0.0f;
            float *hY = &y[h * hd];
            std::memset(hY, 0, hd * sizeof(float));
            for (NnUint c = 0u; c < nThreads; c++) {
                const float *p = &rowPartials[((NnSize)c * nH + h) * stride];
                if (p[1] == 0.0f) continue;
                const float f = expf(p[0] - M);
                S += p[1] * f;
                NnUint i = 0u;
#if defined(__AVX2__)
                const __m256 fv = _mm256_set1_ps(f);
                for (; i + 8u <= hd; i += 8u)
                    _mm256_storeu_ps(&hY[i], _mm256_fmadd_ps(fv, _mm256_loadu_ps(&p[2 + i]), _mm256_loadu_ps(&hY[i])));
#endif
                for (; i < hd; i++)
                    hY[i] += f * p[2 + i];
            }
            const float inv = 1.0f / S;
            NnUint i = 0u;
#if defined(__AVX2__)
            const __m256 invv = _mm256_set1_ps(inv);
            for (; i + 8u <= hd; i += 8u)
                _mm256_storeu_ps(&hY[i], _mm256_mul_ps(_mm256_loadu_ps(&hY[i]), invv));
#endif
            for (; i < hd; i++)
                hY[i] *= inv;
        }
    }
    gAttArrived[0].store(0u, std::memory_order_release);
}

// --- Qwen4 QSA Sparse Attention Indexer ---
struct Qwen4IdxBarrier {
    alignas(64) std::atomic<NnUint> arrived{0u};
    alignas(64) std::atomic<NnUint> gen{0u};
    void wait(NnUint nThreads) {
        if (nThreads <= 1u) return;
        const NnUint g = gen.load(std::memory_order_relaxed);
        if (arrived.fetch_add(1u, std::memory_order_acq_rel) == nThreads - 1u) {
            arrived.store(0u, std::memory_order_relaxed);
            gen.store(g + 1u, std::memory_order_release);
        } else {
            while (gen.load(std::memory_order_acquire) == g) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            }
        }
    }
};

// Batched sparse split-K attention for small batches (MTP verification above 2051 tokens):
// merges at 4-token pool granularity (4x fewer merge ops), keeps scores in L1 stack buffer
// (zero cold att buffer touches), and reads each unique KV vector ONCE across all rows.
struct SparseSpan {
    NnUint startPos;
    std::uint16_t count;
    std::uint16_t mask;
};
static Qwen4IdxBarrier gSparseAttBar;
static std::vector<SparseSpan> gSparseSpans;
static NnUint gSparseSpanLen = 0u;

static inline float dotProductFast_F32(const float *a, const float *b, NnUint n) {
#if defined(__AVX2__)
    __m256 u0 = _mm256_setzero_ps(), u1 = _mm256_setzero_ps();
    __m256 u2 = _mm256_setzero_ps(), u3 = _mm256_setzero_ps();
    NnUint i = 0u;
    for (; i + 32u <= n; i += 32u) {
        u0 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i]),       _mm256_loadu_ps(&b[i]),       u0);
        u1 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i + 8u]),  _mm256_loadu_ps(&b[i + 8u]),  u1);
        u2 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i + 16u]), _mm256_loadu_ps(&b[i + 16u]), u2);
        u3 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i + 24u]), _mm256_loadu_ps(&b[i + 24u]), u3);
    }
    for (; i + 8u <= n; i += 8u)
        u0 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]), u0);
    float s = horizontalSum_avx2(_mm256_add_ps(_mm256_add_ps(u0, u1), _mm256_add_ps(u2, u3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    return dotProduct_F32(a, b, n);
#endif
}

static void multiHeadAttSplitBatchedSparse_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize,
    NnCpuOpContext *context, const NnMultiHeadAttOpConfig *config,
    const float *positions, const float *query, float *att,
    const float *keyCache, const float *valueCache, const std::int32_t *sparseSel) {
    const NnUint hd = config->headDim;
    const NnUint nH = config->nHeads0;
    const NnSize stride = attPartialStride(hd);
    uintptr_t rawAddr = (uintptr_t)gAttPartials.data();
    float *alignedBase = (float *)((rawAddr + 63u) & ~(uintptr_t)63u);
    const NnUint kvMul = config->nHeads / config->nKvHeads;
    const float scale = 1.0f / sqrtf((float)hd);

    if (threadIndex == 0u) {
        NnUint curs[ATT_SPLIT_MAX_ROWS];
        NnUint lens[ATT_SPLIT_MAX_ROWS];
        const std::int32_t *lists[ATT_SPLIT_MAX_ROWS];
        NnUint totalCap = 0u;
        for (NnUint b = 0u; b < batchSize; b++) {
            curs[b] = 0u;
            const std::int32_t nSel = sparseSel[(NnSize)b * config->sparseStride];
            if (nSel > 0) {
                lens[b] = (NnUint)nSel;
                lists[b] = &sparseSel[(NnSize)b * config->sparseStride + 1u];
            } else {
                lens[b] = (NnUint)positions[b] + 1u;
                lists[b] = nullptr;
            }
            totalCap += lens[b];
        }
        if (gSparseSpans.size() < totalCap)
            gSparseSpans.resize(totalCap);
        NnUint sLen = 0u;
        while (true) {
            NnUint minPos = UINT32_MAX;
            for (NnUint b = 0u; b < batchSize; b++) {
                if (curs[b] < lens[b]) {
                    const NnUint p = lists[b] != nullptr ? (NnUint)lists[b][curs[b]] : curs[b];
                    if (p < minPos) minPos = p;
                }
            }
            if (minPos == UINT32_MAX) break;
            std::uint16_t mask = 0u;
            bool allPool4 = (minPos % 4u == 0u);
            for (NnUint b = 0u; b < batchSize; b++) {
                if (curs[b] < lens[b]) {
                    const NnUint p = lists[b] != nullptr ? (NnUint)lists[b][curs[b]] : curs[b];
                    if (p == minPos) {
                        mask |= (std::uint16_t)(1u << b);
                        if (allPool4) {
                            if (curs[b] + 4u > lens[b]) allPool4 = false;
                            else if (lists[b] != nullptr && (NnUint)lists[b][curs[b] + 3u] != minPos + 3u) allPool4 = false;
                        }
                    } else if (allPool4 && p < minPos + 4u) {
                        allPool4 = false;
                    }
                }
            }
            const NnUint step = allPool4 ? 4u : 1u;
            for (NnUint b = 0u; b < batchSize; b++) {
                if (mask & (1u << b)) curs[b] += step;
            }
            gSparseSpans[sLen++] = SparseSpan{minPos, (std::uint16_t)step, mask};
        }
        gSparseSpanLen = sLen;
    }

    gSparseAttBar.wait(nThreads);

    const NnUint sLen = gSparseSpanLen;
    const SparseSpan *spans = gSparseSpans.data();

    SPLIT_THREADS(sStart, sEnd, sLen, nThreads, threadIndex);
    NnUint localMaxTok = 0u;
    for (NnUint si = sStart; si < sEnd; si++) localMaxTok += spans[si].count;

    for (NnUint h0 = 0u; h0 < nH; ) {
        const NnUint kvIndex = h0 / kvMul;
        NnUint h1 = h0 + 1u;
        while (h1 < nH && h1 / kvMul == kvIndex) h1++;
        const NnUint nGroupH = h1 - h0;

        float mLocal[ATT_SPLIT_MAX_ROWS][32];
        NnUint bCnt[ATT_SPLIT_MAX_ROWS];
        for (NnUint b = 0u; b < batchSize; b++) {
            bCnt[b] = 0u;
            for (NnUint h = h0; h < h1; h++) {
                float *p = &alignedBase[((NnSize)b * ATT_SPLIT_MAX_THREADS + threadIndex) * nH * stride + h * stride];
                mLocal[b][h - h0] = -INFINITY;
                p[0] = -INFINITY;
                p[1] = 0.0f;
                std::memset(p + 2, 0, hd * sizeof(float));
            }
        }

        if (localMaxTok > 0u) {
            float localScoresBuf[8192];
            const bool useLocal = ((NnSize)batchSize * nGroupH * localMaxTok <= 8192u);
            const NnSize attBaseOff = (NnSize)sStart * 4u;
            auto scorePtr = [&](NnUint b, NnUint h) -> float * {
                return useLocal
                    ? &localScoresBuf[((NnSize)b * nGroupH + (h - h0)) * localMaxTok]
                    : &att[((NnSize)b * nH + h) * config->seqLen + attBaseOff];
            };
            float kvTmp[512];
#if defined(__AVX2__) && defined(__F16C__)
            const std::uint16_t *hK16 = config->kvF16 ? ((const std::uint16_t *)keyCache + (NnSize)kvIndex * config->seqLen * hd) : nullptr;
            const std::uint16_t *hV16 = config->kvF16 ? ((const std::uint16_t *)valueCache + (NnSize)kvIndex * config->seqLen * hd) : nullptr;
#endif
            const float *hK32 = config->kvF16 ? nullptr : &keyCache[kvIndex * hd];
            const float *hV32 = config->kvF16 ? nullptr : &valueCache[kvIndex * hd];

            for (NnUint si = sStart; si < sEnd; si++) {
                const NnUint basePos = spans[si].startPos;
                const NnUint cnt = spans[si].count;
                const std::uint16_t mask = spans[si].mask;
                for (NnUint c = 0u; c < cnt; c++) {
                    const NnUint t = basePos + c;
                    const float *kVec = nullptr;
#if defined(__AVX2__) && defined(__F16C__)
                    if (config->kvF16) {
                        const std::uint16_t *k16 = &hK16[(NnSize)t * hd];
                        for (NnUint i = 0u; i < hd; i += 8u)
                            _mm256_storeu_ps(&kvTmp[i], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&k16[i])));
                        kVec = kvTmp;
                    } else
#endif
                    {
                        kVec = &hK32[(NnSize)t * config->kvDim0];
                    }
                    std::uint16_t m = mask;
                    while (m) {
                        const NnUint b = (NnUint)__builtin_ctz(m);
                        m &= (std::uint16_t)(m - 1u);
                        const NnUint slot = bCnt[b]++;
                        const float *qRow = &query[(NnSize)b * config->qSliceD0];
                        for (NnUint h = h0; h < h1; h++) {
                            const float sc = dotProductFast_F32(&qRow[h * hd], kVec, hd) * scale;
                            scorePtr(b, h)[slot] = sc;
                            if (sc > mLocal[b][h - h0]) mLocal[b][h - h0] = sc;
                        }
                    }
                }
            }

            for (NnUint b = 0u; b < batchSize; b++) {
                if (bCnt[b] == 0u) continue;
                for (NnUint h = h0; h < h1; h++) {
                    float *p = &alignedBase[((NnSize)b * ATT_SPLIT_MAX_THREADS + threadIndex) * nH * stride + h * stride];
                    float *scores = scorePtr(b, h);
                    p[0] = mLocal[b][h - h0];
                    p[1] = attWeightsLen(scores, bCnt[b], p[0]);
                }
            }

            NnUint bCur[ATT_SPLIT_MAX_ROWS];
            for (NnUint b = 0u; b < batchSize; b++) bCur[b] = 0u;
            for (NnUint si = sStart; si < sEnd; si++) {
                const NnUint basePos = spans[si].startPos;
                const NnUint cnt = spans[si].count;
                const std::uint16_t mask = spans[si].mask;
                for (NnUint c = 0u; c < cnt; c++) {
                    const NnUint t = basePos + c;
                    const float *vVec = nullptr;
                    bool vLoaded = false;
                    std::uint16_t m = mask;
                    while (m) {
                        const NnUint b = (NnUint)__builtin_ctz(m);
                        m &= (std::uint16_t)(m - 1u);
                        const NnUint slot = bCur[b]++;
                        for (NnUint h = h0; h < h1; h++) {
                            const float w = scorePtr(b, h)[slot];
                            if (w == 0.0f) continue;
                            if (!vLoaded) {
#if defined(__AVX2__) && defined(__F16C__)
                                if (config->kvF16) {
                                    const std::uint16_t *v16 = &hV16[(NnSize)t * hd];
                                    for (NnUint i = 0u; i < hd; i += 8u)
                                        _mm256_storeu_ps(&kvTmp[i], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&v16[i])));
                                    vVec = kvTmp;
                                } else
#endif
                                {
                                    vVec = &hV32[(NnSize)t * config->kvDim0];
                                }
                                vLoaded = true;
                            }
                            float *acc = &alignedBase[((NnSize)b * ATT_SPLIT_MAX_THREADS + threadIndex) * nH * stride + h * stride + 2];
                            NnUint i = 0u;
#if defined(__AVX2__)
                            const __m256 wv = _mm256_set1_ps(w);
                            for (; i + 32u <= hd; i += 32u) {
                                _mm256_storeu_ps(&acc[i],       _mm256_fmadd_ps(wv, _mm256_loadu_ps(&vVec[i]),       _mm256_loadu_ps(&acc[i])));
                                _mm256_storeu_ps(&acc[i + 8u],  _mm256_fmadd_ps(wv, _mm256_loadu_ps(&vVec[i + 8u]),  _mm256_loadu_ps(&acc[i + 8u])));
                                _mm256_storeu_ps(&acc[i + 16u], _mm256_fmadd_ps(wv, _mm256_loadu_ps(&vVec[i + 16u]), _mm256_loadu_ps(&acc[i + 16u])));
                                _mm256_storeu_ps(&acc[i + 24u], _mm256_fmadd_ps(wv, _mm256_loadu_ps(&vVec[i + 24u]), _mm256_loadu_ps(&acc[i + 24u])));
                            }
                            for (; i + 8u <= hd; i += 8u)
                                _mm256_storeu_ps(&acc[i], _mm256_fmadd_ps(wv, _mm256_loadu_ps(&vVec[i]), _mm256_loadu_ps(&acc[i])));
#endif
                            for (; i < hd; i++)
                                acc[i] += w * vVec[i];
                        }
                    }
                }
            }
        }
        h0 = h1;
    }

    if (gAttArrived[0].fetch_add(1u, std::memory_order_acq_rel) != nThreads - 1u)
        return;

    for (NnUint b = 0u; b < batchSize; b++) {
        float *rowPartials = &alignedBase[(NnSize)b * ATT_SPLIT_MAX_THREADS * nH * stride];
        float *y = (float *)context->output[b];
        for (NnUint h = 0u; h < nH; h++) {
            float M = -INFINITY;
            for (NnUint c = 0u; c < nThreads; c++)
                M = std::max(M, rowPartials[((NnSize)c * nH + h) * stride]);
            float S = 0.0f;
            float *hY = &y[h * hd];
            std::memset(hY, 0, hd * sizeof(float));
            for (NnUint c = 0u; c < nThreads; c++) {
                const float *p = &rowPartials[((NnSize)c * nH + h) * stride];
                if (p[1] == 0.0f) continue;
                const float f = expf(p[0] - M);
                S += p[1] * f;
                NnUint i = 0u;
#if defined(__AVX2__)
                const __m256 fv = _mm256_set1_ps(f);
                for (; i + 8u <= hd; i += 8u)
                    _mm256_storeu_ps(&hY[i], _mm256_fmadd_ps(fv, _mm256_loadu_ps(&p[2 + i]), _mm256_loadu_ps(&hY[i])));
#endif
                for (; i < hd; i++)
                    hY[i] += f * p[2 + i];
            }
            const float inv = 1.0f / S;
            NnUint i = 0u;
#if defined(__AVX2__)
            const __m256 invv = _mm256_set1_ps(inv);
            for (; i + 8u <= hd; i += 8u)
                _mm256_storeu_ps(&hY[i], _mm256_mul_ps(_mm256_loadu_ps(&hY[i]), invv));
#endif
            for (; i < hd; i++)
                hY[i] *= inv;
        }
    }
    gAttArrived[0].store(0u, std::memory_order_release);
}

static void multiHeadAttForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnMultiHeadAttOpConfig *config = (NnMultiHeadAttOpConfig *)context->opConfig;
    const float *positions = (float *)context->pipes[config->positionPipeIndex];
    float *query = (float *)context->buffers[config->queryBufferIndex];
    float *keyCache = (float *)context->buffers[config->keyCacheBufferIndex];
    float *valueCache = (float *)context->buffers[config->valueCacheBufferIndex];
    float *att = (float *)context->buffers[config->attBufferIndex];
    const std::int32_t *sparseSel = config->sparseSelBufferIndexPlus1 > 0u
        ? (const std::int32_t *)context->buffers[config->sparseSelBufferIndexPlus1 - 1u]
        : nullptr;

    static const bool splitDisabled = envSet("DLLAMA_NO_ATT_SPLIT");
    if (batchSize <= ATT_SPLIT_MAX_ROWS && config->attentionMask != ATTENTION_MASK_BIDIRECTIONAL && !splitDisabled &&
        nThreads <= ATT_SPLIT_MAX_THREADS) {
        bool anySparse = false;
        if (sparseSel != nullptr) {
            for (NnUint b = 0u; b < batchSize; b++) {
                if (sparseSel[(NnSize)b * config->sparseStride] > 0) {
                    anySparse = true;
                    break;
                }
            }
        }
        if (batchSize >= 2u && !anySparse && config->headDim <= 512u && config->nHeads0 <= 32u) {
            multiHeadAttSplitBatchedDense_F32(nThreads, threadIndex, batchSize, context, config,
                positions, query, att, keyCache, valueCache);
            return;
        }
        if (batchSize >= 2u && anySparse && sparseSel != nullptr && config->headDim <= 512u && config->nHeads0 <= 32u) {
            multiHeadAttSplitBatchedSparse_F32(nThreads, threadIndex, batchSize, context, config,
                positions, query, att, keyCache, valueCache, sparseSel);
            return;
        }
        for (NnUint b = 0u; b < batchSize; b++) {
            const NnUint pos = (NnUint)positions[b];
            assert(pos < config->seqLen);
            const std::int32_t *posList = nullptr;
            NnUint attLen = pos + 1u;
            if (sparseSel != nullptr) {
                const std::int32_t nSel = sparseSel[(NnSize)b * config->sparseStride];
                if (nSel > 0) {
                    attLen = (NnUint)nSel;
                    posList = &sparseSel[(NnSize)b * config->sparseStride + 1u];
                }
            }
            multiHeadAttSplit_F32(nThreads, threadIndex, context, config,
                (float *)context->output[b], &query[(NnSize)b * config->qSliceD0],
                &att[(NnSize)b * config->nHeads0 * config->seqLen],
                keyCache, valueCache, attLen, b, posList);
        }
        return;
    }

    if (config->attentionMask == ATTENTION_MASK_BIDIRECTIONAL) {
        for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++)
            assert((NnUint)positions[batchIndex] == batchIndex);
    }

    // Large batch (prefill): parallelize across (batchIndex, h0) so all threads stay busy even when nHeads0 is small (e.g. 2 on 8 nodes).
    const NnUint nH = config->nHeads0;
    const NnUint hd = config->headDim;
    const NnUint kvMul = config->nHeads / config->nKvHeads;
    const float scale = 1.0f / sqrtf((float)hd);
    const NnUint totalWork = batchSize * nH;
    SPLIT_THREADS(wStart, wEnd, totalWork, nThreads, threadIndex);
    for (NnUint w = wStart; w < wEnd; w++) {
        const NnUint batchIndex = w / nH;
        const NnUint h0 = w % nH;
        float *y = (float *)context->output[batchIndex];
        const float *q = &query[(NnSize)batchIndex * config->qSliceD0];
        const NnUint pos = (NnUint)positions[batchIndex];
        assert(pos < config->seqLen);

        const std::int32_t *posList = nullptr;
        NnUint attLen = config->attentionMask == ATTENTION_MASK_BIDIRECTIONAL ? batchSize : (pos + 1u);
        if (sparseSel != nullptr && config->attentionMask != ATTENTION_MASK_BIDIRECTIONAL) {
            const std::int32_t nSel = sparseSel[(NnSize)batchIndex * config->sparseStride];
            if (nSel > 0) {
                attLen = (NnUint)nSel;
                posList = &sparseSel[(NnSize)batchIndex * config->sparseStride + 1u];
            }
        }

        const float *hQ = &q[h0 * hd];
        const NnUint kvIndex = h0 / kvMul;
        float *hAtt = &att[((NnSize)batchIndex * nH + h0) * config->seqLen];
        float *hY = &y[h0 * hd];
        std::memset(hY, 0, hd * sizeof(float));

#if defined(__AVX2__) && defined(__F16C__)
        if (config->kvF16) {
            const std::uint16_t *hKc = (const std::uint16_t *)keyCache + (NnSize)kvIndex * config->seqLen * hd;
            const std::uint16_t *hVc = (const std::uint16_t *)valueCache + (NnSize)kvIndex * config->seqLen * hd;
            float m = -INFINITY;
            for (NnUint idx = 0u; idx < attLen; idx++) {
                const NnUint t = posList != nullptr ? (NnUint)posList[idx] : idx;
                const std::uint16_t *k = &hKc[(NnSize)t * hd];
                __m256 u0 = _mm256_setzero_ps(), u1 = _mm256_setzero_ps();
                __m256 u2 = _mm256_setzero_ps(), u3 = _mm256_setzero_ps();
                NnUint i = 0u;
                for (; i + 32u <= hd; i += 32u) {
                    u0 = _mm256_fmadd_ps(_mm256_loadu_ps(&hQ[i]),       _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&k[i])),       u0);
                    u1 = _mm256_fmadd_ps(_mm256_loadu_ps(&hQ[i + 8u]),  _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&k[i + 8u])),  u1);
                    u2 = _mm256_fmadd_ps(_mm256_loadu_ps(&hQ[i + 16u]), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&k[i + 16u])), u2);
                    u3 = _mm256_fmadd_ps(_mm256_loadu_ps(&hQ[i + 24u]), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&k[i + 24u])), u3);
                }
                for (; i < hd; i += 8u)
                    u0 = _mm256_fmadd_ps(_mm256_loadu_ps(&hQ[i]), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&k[i])), u0);
                const float sc = horizontalSum_avx2(_mm256_add_ps(_mm256_add_ps(u0, u1), _mm256_add_ps(u2, u3))) * scale;
                hAtt[idx] = sc;
                if (sc > m) m = sc;
            }
            const float invSum = 1.0f / attWeightsLen(hAtt, attLen, m);
            for (NnUint idx = 0u; idx < attLen; idx++) {
                const float w = hAtt[idx] * invSum;
                if (w == 0.0f) continue;
                const __m256 wv = _mm256_set1_ps(w);
                const NnUint t = posList != nullptr ? (NnUint)posList[idx] : idx;
                const std::uint16_t *v = &hVc[(NnSize)t * hd];
                NnUint i = 0u;
                for (; i + 32u <= hd; i += 32u) {
                    _mm256_storeu_ps(&hY[i],       _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&v[i])),       _mm256_loadu_ps(&hY[i])));
                    _mm256_storeu_ps(&hY[i + 8u],  _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&v[i + 8u])),  _mm256_loadu_ps(&hY[i + 8u])));
                    _mm256_storeu_ps(&hY[i + 16u], _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&v[i + 16u])), _mm256_loadu_ps(&hY[i + 16u])));
                    _mm256_storeu_ps(&hY[i + 24u], _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&v[i + 24u])), _mm256_loadu_ps(&hY[i + 24u])));
                }
                for (; i < hd; i += 8u)
                    _mm256_storeu_ps(&hY[i], _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&v[i])), _mm256_loadu_ps(&hY[i])));
            }
            continue;
        }
#endif
        const float *hKc = &keyCache[kvIndex * hd];
        const float *hVc = &valueCache[kvIndex * hd];
        float m = -INFINITY;
        for (NnUint idx = 0u; idx < attLen; idx++) {
            const NnUint t = posList != nullptr ? (NnUint)posList[idx] : idx;
            const float sc = dotProduct_F32(hQ, &hKc[(NnSize)t * config->kvDim0], hd) * scale;
            hAtt[idx] = sc;
            if (sc > m) m = sc;
        }
        const float invSum = 1.0f / attWeightsLen(hAtt, attLen, m);
        for (NnUint idx = 0u; idx < attLen; idx++) {
            const float w = hAtt[idx] * invSum;
            if (w == 0.0f) continue;
            const NnUint t = posList != nullptr ? (NnUint)posList[idx] : idx;
            const float *v = &hVc[(NnSize)t * config->kvDim0];
            NnUint i = 0u;
#if defined(__AVX2__)
            const __m256 wv = _mm256_set1_ps(w);
            for (; i + 8u <= hd; i += 8u)
                _mm256_storeu_ps(&hY[i], _mm256_fmadd_ps(wv, _mm256_loadu_ps(&v[i]), _mm256_loadu_ps(&hY[i])));
#endif
            for (; i < hd; i++)
                hY[i] += w * v[i];
        }
    }
}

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

static void initMulForward(NnCpuOpContext *context) {
    assert(context->weightSize.nBytes == 0);
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);
    ASSERT_EQ(context->inputSize.z, context->outputSize.z);
}

static void mulForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnMulOpCodeConfig *config = (NnMulOpCodeConfig *)context->opConfig;
    const float *multiplier = (float *)context->buffers[config->multiplierBufferIndex];

    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        const NnUint zOffset = z * context->inputSize.y;
        for (NnUint y = 0u; y < batchSize; y++) {
            mul_F32(
                (float *)context->output[zOffset + y],
                (float *)context->input[zOffset + y],
                &multiplier[context->outputSize.x * (zOffset + y)],
                context->outputSize.x,
                nThreads,
                threadIndex);
        }
    }
}

static void initSigmoidMulForward(NnCpuOpContext *context) {
    const NnSigmoidMulOpConfig *config = (NnSigmoidMulOpConfig *)context->opConfig;
    const NnBufferConfig *multiplierConfig = &context->bufferConfigs[config->multiplierBufferIndex];
    assert(context->weightSize.nBytes == 0u);
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);
    ASSERT_EQ(context->inputSize.z, context->outputSize.z);
    ASSERT_EQ(multiplierConfig->size.floatType, F_32);
    ASSERT_EQ(multiplierConfig->size.x, context->inputSize.x);
    ASSERT_EQ(multiplierConfig->size.y, context->inputSize.y);
    ASSERT_EQ(multiplierConfig->size.z, context->inputSize.z);
}

static void sigmoidMulForward_F32_F32(
    NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnSigmoidMulOpConfig *config = (NnSigmoidMulOpConfig *)context->opConfig;
    const float *multiplier = (float *)context->buffers[config->multiplierBufferIndex];
    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        const NnUint zOffset = z * context->inputSize.y;
        for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
            const NnUint index = zOffset + batchIndex;
            sigmoidMul_F32(
                (float *)context->output[index],
                (float *)context->input[index],
                &multiplier[index * context->inputSize.x],
                context->inputSize.x, nThreads, threadIndex);
        }
    }
}

static void scaleForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnScaleOpCodeConfig *config = (NnScaleOpCodeConfig *)context->opConfig;
    const float *scale = (float *)context->buffers[config->scaleBufferIndex];

    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        for (NnUint y = 0u; y < batchSize; y++) {
            const NnUint index = z * context->inputSize.y + y;
            const float s = scale[index];
            const float *i = (float *)context->input[index];
            float *o = (float *)context->output[index];
            scale_F32(i, o, s, context->inputSize.x, nThreads, threadIndex);
        }
    }
}

static void initCastForward(NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);
    ASSERT_EQ(context->inputSize.z, context->outputSize.z);
}

static void castForward_ANY(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnCastOpCodeConfig *config = (NnCastOpCodeConfig *)context->opConfig;
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);
    const NnUint rowBytes = getBytes(context->outputSize.floatType, context->outputSize.x);

    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        const NnUint zOffset = z * context->inputSize.y;
        for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
            copy_UNK(
                context->output[zOffset + y],
                context->input[zOffset + y],
                rowBytes,
                nThreads,
                threadIndex);
        }
    }
}

static void castForward_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_Q80);

    const NnCastOpCodeConfig *config = (NnCastOpCodeConfig *)context->opConfig;
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);
    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        const NnUint zOffset = z * context->inputSize.y;
        for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
            quantizeF32toQ80(
                (float *)context->input[zOffset + y],
                (NnBlockQ80 *)context->output[zOffset + y],
                context->outputSize.x,
                nThreads,
                threadIndex);
        }
    }
}

static void castForward_Q80_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_Q80);
    ASSERT_EQ(context->outputSize.floatType, F_32);

    const NnCastOpCodeConfig *config = (NnCastOpCodeConfig *)context->opConfig;
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);
    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        const NnUint zOffset = z * context->inputSize.y;
        for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
            dequantizeQ80toF32(
                (NnBlockQ80 *)context->input[zOffset + y],
                (float *)context->output[zOffset + y],
                context->outputSize.x,
                nThreads,
                threadIndex);
        }
    }
}

static void initRepeatZForward(NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);
    ASSERT_EQ(context->inputSize.z, 1u);
    assert(context->inputSize.z <= context->outputSize.z);
    assert(context->inputSize.z > 0u);
}

static void repeatZForward_Q80_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_Q80);
    ASSERT_EQ(context->outputSize.floatType, F_Q80);
    const NnSize rowBytes = getBytes(F_Q80, context->outputSize.x);
    const NnUint total = context->outputSize.z * batchSize;
    SPLIT_THREADS(start, end, total, nThreads, threadIndex);
    for (NnUint idx = start; idx < end; idx++) {
        const NnUint z = idx / batchSize;
        const NnUint y = idx % batchSize;
        std::memcpy(context->output[z * context->outputSize.y + y], context->input[y], rowBytes);
    }
}

static void repeatZForward_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_Q80);
    for (NnUint z = 0u; z < context->outputSize.z; z++) {
        for (NnUint y = 0u; y < batchSize; y++) {
            NnByte *output = context->output[z * context->outputSize.y + y];
            // Quantize every slice directly. Copying slice 0 raced: its blocks are written by other threads in
            // this same step (quantize splits by blocks, copy by bytes), so for thread counts that do not divide
            // the block count evenly (e.g. 17-24 for dim 2048) experts got partly stale input.
            quantizeF32toQ80(
                (float *)context->input[y],
                (NnBlockQ80 *)output,
                context->outputSize.x,
                nThreads,
                threadIndex);
        }
    }
}

static void initShiftForward(NnCpuOpContext *context) {
    ASSERT_EQ(context->hasInputContinuousMemory, true);
    ASSERT_EQ(context->hasOutputContinuousMemory, true);
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->inputSize.z, 1u);
    ASSERT_EQ(context->outputSize.y, 1u);
    assert(context->inputSize.x > 0u);
    const NnShiftOpCodeConfig *config = (NnShiftOpCodeConfig *)context->opConfig;
    if (config->f16 && config->seqLen > 0u) {
        assert(context->outputSize.nBytes >= (NnSize)config->seqLen * context->inputSize.x * sizeof(std::uint16_t));
    } else {
        assert(context->outputSize.x % context->inputSize.x == 0u);
    }
}

static void shiftForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->hasInputContinuousMemory, true);
    ASSERT_EQ(context->hasOutputContinuousMemory, true);
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.y, 1);

    const NnShiftOpCodeConfig *config = (NnShiftOpCodeConfig *)context->opConfig;
    const float *indexes = (float *)context->pipes[config->indexPipeIndex];
    const NnSize dimBytes = getBytes(F_32, context->inputSize.x);
    const NnUint nSlots = (config->f16 && config->seqLen > 0u) ? config->seqLen : (context->outputSize.x / context->inputSize.x);
    NnByte *output = context->output[0];

#if defined(__AVX2__) && defined(__F16C__)
    if (config->f16) {
        if (threadIndex != 0u) return;
        const NnUint dim = context->inputSize.x;
        const NnUint hd = config->headDim;
        for (NnUint batchIndex = 0; batchIndex < batchSize; batchIndex++) {
            const NnSize index = floatToUintInRange(indexes[batchIndex], 0u, nSlots, "SHIFT position must be an integer inside the output");
            const float *in = (const float *)context->input[batchIndex];
            if (hd > 0u && dim % hd == 0u) {
                const NnUint nKvH = dim / hd;
                for (NnUint h = 0u; h < nKvH; h++) {
                    const float *hin = in + (NnSize)h * hd;
                    std::uint16_t *hout = (std::uint16_t *)output + ((NnSize)h * nSlots + index) * hd;
                    NnUint i = 0u;
                    for (; i + 8u <= hd; i += 8u)
                        _mm_storeu_si128((__m128i *)&hout[i], _mm256_cvtps_ph(_mm256_loadu_ps(&hin[i]), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                    for (; i < hd; i++)
                        hout[i] = _cvtss_sh(hin[i], _MM_FROUND_TO_NEAREST_INT);
                }
            } else {
                std::uint16_t *out = (std::uint16_t *)output + index * dim;
                NnUint i = 0u;
                for (; i + 8u <= dim; i += 8u)
                    _mm_storeu_si128((__m128i *)&out[i], _mm256_cvtps_ph(_mm256_loadu_ps(&in[i]), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                for (; i < dim; i++)
                    out[i] = _cvtss_sh(in[i], _MM_FROUND_TO_NEAREST_INT);
            }
        }
        return;
    }
#endif
    for (NnUint batchIndex = 0; batchIndex < batchSize; batchIndex++) {
        const NnSize index = floatToUintInRange(
            indexes[batchIndex], 0u, nSlots,
            "SHIFT position must be an integer inside the output");
        copy_UNK(
            &output[index * dimBytes],
            context->input[batchIndex],
            dimBytes,
            nThreads,
            threadIndex);
    }
}

static void initCausalConv1dForward(NnCpuOpContext *context) {
    const NnCausalConv1DOpConfig *config = (NnCausalConv1DOpConfig *)context->opConfig;
    const NnBufferConfig *stateConfig = &context->bufferConfigs[config->stateBufferIndex];
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->weightSize.floatType, F_32);
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);
    ASSERT_EQ(context->inputSize.z, context->outputSize.z);
    ASSERT_EQ(context->weightSize.x, config->kernelSize);
    ASSERT_EQ(context->weightSize.y, context->inputSize.x);
    ASSERT_EQ(context->weightSize.z, 1u);
    ASSERT_EQ(stateConfig->size.floatType, F_32);
    assert(stateConfig->size.x >= config->kernelSize);
    ASSERT_EQ(stateConfig->size.y, context->inputSize.x);
    ASSERT_EQ(stateConfig->size.z, 1u);
}

static void causalConv1dForward_F32_F32_F32(
    NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnCausalConv1DOpConfig *config = (NnCausalConv1DOpConfig *)context->opConfig;
    const float *positions = (float *)context->pipes[config->positionPipeIndex];
    float *state = (float *)context->buffers[config->stateBufferIndex];
    const float *weight = (float *)context->weight;
    const NnUint ringSize = context->bufferConfigs[config->stateBufferIndex].size.x;

    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const NnUint position = floatToUintInRange(
            positions[batchIndex], 0u, UINT32_MAX,
            "CAUSAL_CONV1D position must be a non-negative integer");
        causalConv1d_F32(
            (float *)context->output[batchIndex],
            (float *)context->input[batchIndex],
            state, weight, context->inputSize.x, config->kernelSize, ringSize, position,
            config->applySilu == 1u, nThreads, threadIndex);
    }
}

static void initGatedDeltaNetForward(NnCpuOpContext *context) {
    const NnGatedDeltaNetOpConfig *config = (NnGatedDeltaNetOpConfig *)context->opConfig;
    const NnBufferConfig *keyConfig = &context->bufferConfigs[config->keyBufferIndex];
    const NnBufferConfig *valueConfig = &context->bufferConfigs[config->valueBufferIndex];
    const NnBufferConfig *aConfig = &context->bufferConfigs[config->aBufferIndex];
    const NnBufferConfig *bConfig = &context->bufferConfigs[config->bBufferIndex];
    const NnBufferConfig *stateConfig = &context->bufferConfigs[config->recurrentStateBufferIndex];

    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->weightSize.floatType, F_32);
    assert(config->nKeyHeads > 0u && config->nValueHeads >= config->nKeyHeads);
    ASSERT_EQ(config->nValueHeads % config->nKeyHeads, 0u);
    ASSERT_EQ(context->inputSize.x, config->nKeyHeads * config->keyHeadDim);
    ASSERT_EQ(context->outputSize.x, config->nValueHeads * config->valueHeadDim);
    ASSERT_EQ(keyConfig->size.x, context->inputSize.x);
    ASSERT_EQ(valueConfig->size.x, context->outputSize.x);
    ASSERT_EQ(aConfig->size.x, config->nValueHeads);
    ASSERT_EQ(bConfig->size.x, config->nValueHeads);
    ASSERT_EQ(context->weightSize.x, config->nValueHeads);
    ASSERT_EQ(context->weightSize.y, 2u);
    ASSERT_EQ(stateConfig->size.floatType, F_32);
    ASSERT_EQ(stateConfig->size.x, config->valueHeadDim);
    ASSERT_EQ(stateConfig->size.y, (config->nStateSlots == 0u ? config->keyHeadDim : config->nStateSlots * config->keyHeadDim + 1u));
    ASSERT_EQ(stateConfig->size.z, config->nValueHeads);
    assert(config->nStateSlots != 1u && config->nStateSlots <= config->valueHeadDim);
}

static void gatedDeltaNetForward_F32_F32_F32(
    NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnGatedDeltaNetOpConfig *config = (NnGatedDeltaNetOpConfig *)context->opConfig;
    const float *positions = (float *)context->pipes[config->positionPipeIndex];
    const float *key = (float *)context->buffers[config->keyBufferIndex];
    const float *value = (float *)context->buffers[config->valueBufferIndex];
    const float *a = (float *)context->buffers[config->aBufferIndex];
    const float *b = (float *)context->buffers[config->bBufferIndex];
    float *state = (float *)context->buffers[config->recurrentStateBufferIndex];
    const float *aLog = (float *)context->weight;
    const float *dtBias = &aLog[config->nValueHeads];

    const NnUint keyBatchSize = config->nKeyHeads * config->keyHeadDim;
    const NnUint valueBatchSize = config->nValueHeads * config->valueHeadDim;
    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const NnUint position = floatToUintInRange(
            positions[batchIndex], 0u, UINT32_MAX,
            "GATED_DELTA_NET position must be a non-negative integer");
        gatedDeltaNet_F32(
            (float *)context->output[batchIndex],
            (float *)context->input[batchIndex],
            &key[batchIndex * keyBatchSize],
            &value[batchIndex * valueBatchSize],
            &a[batchIndex * config->nValueHeads],
            &b[batchIndex * config->nValueHeads],
            state, aLog, dtBias,
            config->nKeyHeads, config->nValueHeads,
            config->keyHeadDim, config->valueHeadDim,
            position, config->nStateSlots, nThreads, threadIndex);
    }
}

static void softmaxForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    assert(*context->input == *context->output);

    for (NnUint y = threadIndex; y < batchSize; y += nThreads)
        softmax_F32(
            (float *)context->output[y],
            context->outputSize.x);
}

static void initMoeGateForward(NnCpuOpContext *context) {
    const NnMoeGateOpCodeConfig *config = (NnMoeGateOpCodeConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.z, 1u);
    ASSERT_EQ(context->inputSize.y, context->nBatches);
    assert(context->inputSize.x >= config->k);
    ASSERT_EQ(context->outputSize.z, config->k);
    ASSERT_EQ(context->outputSize.y, context->nBatches);
    ASSERT_EQ(context->outputSize.x, 1u);
}

static void moeGateForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnMoeGateOpCodeConfig *config = (NnMoeGateOpCodeConfig *)context->opConfig;
    float *indexes = (float *)context->buffers[config->indexesBufferIndex];

    std::vector<NnUint> pos(config->k);
    std::vector<float> val(config->k);
    for (NnUint y = threadIndex; y < batchSize; y += nThreads) {
        float *input = (float *)context->input[y];

        // Single pass top-k (sorted descending, ties keep the lower index) instead of sorting all experts.
        NnUint count = 0u;
        for (NnUint i = 0u; i < context->inputSize.x; i++) {
            const float v = input[i];
            if (count == config->k && !(v > val[count - 1u]))
                continue;
            NnUint j = count < config->k ? count++ : config->k - 1u;
            while (j > 0u && val[j - 1u] < v) {
                val[j] = val[j - 1u];
                pos[j] = pos[j - 1u];
                j--;
            }
            val[j] = v;
            pos[j] = i;
        }

        if (config->inputIsLogits) {
            // softmax over all experts then renormalizing over the top k equals softmax over the top k logits
            assert(config->normTopk == 1u);
            float sum = 0.0f;
            const float maxLogit = val[0];
            for (NnUint k = 0u; k < config->k; k++) {
                val[k] = expf(val[k] - maxLogit);
                sum += val[k];
            }
            for (NnUint k = 0u; k < config->k; k++) {
                indexes[y * config->k + k] = (float)pos[k];
                *(float *)context->output[k * context->outputSize.y + y] = val[k] / sum;
            }
            continue;
        }

        float sum;
        if (config->normTopk == 1u) {
            sum = 0.0f;
            for (NnUint i = 0u; i < config->k; i++)
                sum += input[pos[i]];
        } else {
            sum = 1.0f;
        }

        for (NnUint k = 0u; k < config->k; k++) {
            const NnUint p = pos[k];
            indexes[y * config->k + k] = (float)p;

            // (nActiveExperts, nBatches, 1)
            float *output = (float *)context->output[k * context->outputSize.y + y];
            *output = input[p] / sum;
        }

        DEBUG_VECTOR(context, "indexes", (&indexes[y * config->k]));
    }
}

// device

void printCpuInstructionSet() {
    printf("🧠 CPU:");
#if defined(__ARM_NEON)
    printf(" neon");
#if defined(__ARM_FEATURE_DOTPROD)
    printf(" dotprod");
#endif
#if defined(__ARM_FP16_FORMAT_IEEE)
    printf(" fp16");
#endif
#endif
#if defined(__AVX2__)
    printf(" avx2");
#endif
#if defined(__AVX512F__)
    printf(" avx512f");
#endif
    printf("\n");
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

bool fusedHcNormCast_F32_Q80(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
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

bool fusedHcMixCast_F32_Q80(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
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

bool fusedMoeMergeAddCast_F32_Q80(NnCpuOpContext *contexts, NnUint nThreads, NnUint threadIndex, NnUint batchSize) {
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

NnCpuOpForwardInit getCpuOpForwardInit(NnOpCode code, NnOpQuantType quantType) {
    if (code == OP_HC_HISTORY) return initHcHistoryForward;
    if (code == OP_HC_PAIR) return initHcPairForward;
    if (code == OP_HC_STACK) return initHcStackForward;
    if (code == OP_HC_NORM) return initHcNormForward;
    if (code == OP_HC_MIX) return initHcMixForward;
    if (code == OP_HC_COMBINE) return initHcCombineForward;
    if (code == OP_NGRAM_EMBED) return initNgramEmbedForward;
    if (code == OP_PLE_GATE) return initPleGateForward;
    if (code == OP_DILATED_CONV1D) return initDilatedConv1dForward;
    if (code == OP_EMBEDDING)
        return initEmbeddingForward;
    if (code == OP_INV_RMS)
        return initInvRmsForward;
    if (code == OP_RMS_NORM)
        return initRmsNormForward_ANY_F32_F32;
    if (code == OP_RMS_NORM_ZERO_CENTERED)
        return initRmsNormForward_ANY_F32_F32;
    if (code == OP_ROPE)
        return initRopeForward_F32;
    if (code == OP_PARTIAL_ROPE)
        return initPartialRopeForward_F32;
    if (code == OP_MULTIHEAD_ATT)
        return initMultiHeadAttForward;
    if (code == OP_MATMUL)
        return initMatmulForward;
    if (code == OP_MUL)
        return initMulForward;
    if (code == OP_SIGMOID_MUL)
        return initSigmoidMulForward;
    if (code == OP_CAST)
        return initCastForward;
    if (code == OP_REPEAT_Z)
        return initRepeatZForward;
    if (code == OP_SHIFT)
        return initShiftForward;
    if (code == OP_CAUSAL_CONV1D)
        return initCausalConv1dForward;
    if (code == OP_GATED_DELTA_NET)
        return initGatedDeltaNetForward;
    if (code == OP_MOE_GATE)
        return initMoeGateForward;
    if (code == OP_QWEN4_INDEXER)
        return initQwen4IndexerForward;
    if (code == OP_DSV4_HC_FLAT_NORM)
        return initDsv4HcFlatNormForward;
    if (code == OP_DSV4_HC_SINKHORN)
        return initDsv4HcSinkhornForward;
    if (code == OP_DSV4_HC_PRE)
        return initDsv4HcPreForward;
    if (code == OP_DSV4_HC_POST)
        return initDsv4HcPostForward;
    if (code == OP_DSV4_ROPE)
        return initDsv4RopeForward;
    if (code == OP_DSV4_KV_WRITE)
        return initDsv4KvWriteForward;
    if (code == OP_DSV4_SWA_ATT)
        return initDsv4SwaAttForward;
    if (code == OP_DSV4_GROUP_MATMUL)
        return initDsv4GroupMatmulForward;
    if (code == OP_DSV4_MOE_GATE)
        return initDsv4MoeGateForward;
    if (code == OP_DSV4_SWIGLU_CLAMP)
        return initDsv4SwigluClampForward;
    if (code == OP_DSV4_ENGRAM_EMBED)
        return initDsv4EngramEmbedForward;
    if (code == OP_DSV4_ENGRAM_GATE)
        return initDsv4EngramGateForward;
    return nullptr;
}

NnCpuOpForward getCpuOpForward(NnOpCode code, NnOpQuantType quantType) {
    if (code == OP_HC_HISTORY && quantType == F32_F32_F32) return hcHistoryForward_F32_F32;
    if (code == OP_HC_PAIR && quantType == F32_F32_F32) return hcPairForward_F32_F32;
    if (code == OP_HC_STACK && quantType == F32_F32_F32) return hcStackForward_F32_F32;
    if (code == OP_HC_NORM && quantType == F32_F32_F32) return hcNormForward_F32_F32_F32;
    if (code == OP_HC_MIX && quantType == F32_F32_F32) return hcMixForward_F32_F32;
    if (code == OP_HC_COMBINE && quantType == F32_F32_F32) return hcCombineForward_F32_F32;
    if (code == OP_HC_COMBINE && quantType == Q80_Q80_F32) return hcCombineForward_Q80_F32;
    if (code == OP_SCALE_SILU && quantType == F32_F32_F32) return scaleSiluForward_F32_F32;
    if (code == OP_SIGMOID && quantType == F32_F32_F32) return sigmoidForward_F32_F32;
    if (code == OP_NGRAM_EMBED && quantType == F32_Q40_F32) return ngramEmbedForward_F32_Q40_F32;
    if (code == OP_PLE_GATE && quantType == F32_F32_F32) return pleGateForward_F32_F32;
    if (code == OP_DILATED_CONV1D && quantType == F32_F32_F32) return dilatedConv1dForward_F32_F32_F32;
    if (code == OP_MERGE_ADD) {
        if (quantType == F32_F32_F32) return mergeAddForward_F32_F32;
        if (quantType == Q80_Q80_F32) return mergeAddForward_Q80_F32;
    }
    if (code == OP_MERGE_SUM) {
        if (quantType == F32_F32_F32) return mergeSumForward_F32_F32;
    }
    if (code == OP_EMBEDDING) {
        if (quantType == F32_F32_F32) return embeddingForward_F32_F32_F32;
        if (quantType == F32_F32_Q80) return embeddingForward_F32_F32_Q80;
        if (quantType == F32_Q80_F32) return embeddingForward_F32_Q80_F32;
    }
    if (code == OP_INV_RMS) {
        if (quantType == F32_F32_F32) return invRmsForward_F32_F32;
    }
    if (code == OP_RMS_NORM) {
        if (quantType == F32_F32_F32) return rmsNormForward_F32_F32_F32;
        if (quantType == Q80_F32_F32) return rmsNormForward_Q80_F32_F32;
    }
    if (code == OP_RMS_NORM_ZERO_CENTERED) {
        if (quantType == F32_F32_F32) return rmsNormZeroCenteredForward_F32_F32_F32;
    }
    if (code == OP_MATMUL) {
        if (quantType == F32_F32_F32) return matmulForward_F32_F32_F32;
        if (quantType == Q80_Q40_F32) return matmulForward_Q80_Q40_F32;
        if (quantType == Q80_MXFP4_F32) return matmulForward_Q80_MXFP4_F32;
        if (quantType == Q80_Q80_F32) return matmulForward_Q80_Q80_F32;
    }
    if (code == OP_ROPE) {
        if (quantType == F32_F32_F32) return ropeForward_F32_F32;
    }
    if (code == OP_PARTIAL_ROPE) {
        if (quantType == F32_F32_F32) return partialRopeForward_F32_F32;
    }
    if (code == OP_MULTIHEAD_ATT) {
        if (quantType == F32_F32_F32) return multiHeadAttForward_F32_F32;
    }
    if (code == OP_GELU) {
        if (quantType == F32_F32_F32) return geluForward_F32_F32_F32;
    }
    if (code == OP_SILU) {
        if (quantType == F32_F32_F32) return siluForward_F32_F32;
    }
    if (code == OP_MUL) {
        if (quantType == F32_F32_F32) return mulForward_F32_F32;
    }
    if (code == OP_SIGMOID_MUL) {
        if (quantType == F32_F32_F32) return sigmoidMulForward_F32_F32;
    }
    if (code == OP_SCALE) {
        if (quantType == F32_F32_F32) return scaleForward_F32_F32;
    }
    if (code == OP_CAST) {
        if (quantType == F32_F32_F32) return castForward_ANY;
        if (quantType == F32_F32_Q80) return castForward_F32_Q80;
        if (quantType == Q80_Q80_Q80) return castForward_ANY;
        if (quantType == Q80_Q80_F32) return castForward_Q80_F32;
    }
    if (code == OP_REPEAT_Z) {
        if (quantType == F32_F32_Q80) return repeatZForward_F32_Q80;
        if (quantType == Q80_Q80_Q80) return repeatZForward_Q80_Q80;
    }
    if (code == OP_SHIFT) {
        if (quantType == F32_F32_F32) return shiftForward_F32_F32;
    }
    if (code == OP_CAUSAL_CONV1D) {
        if (quantType == F32_F32_F32) return causalConv1dForward_F32_F32_F32;
    }
    if (code == OP_GATED_DELTA_NET) {
        if (quantType == F32_F32_F32) return gatedDeltaNetForward_F32_F32_F32;
    }
    if (code == OP_SOFTMAX) {
        if (quantType == F32_F32_F32) return softmaxForward_F32_F32;
    }
    if (code == OP_MOE_GATE) {
        if (quantType == F32_F32_F32) return moeGateForward_F32_F32;
    }
    if (code == OP_QWEN4_INDEXER) {
        if (quantType == F32_F32_F32) return qwen4IndexerForward_F32_F32_F32;
    }
    if (code == OP_DSV4_HC_FLAT_NORM) {
        if (quantType == F32_F32_F32) return dsv4HcFlatNormForward_F32_F32;
    }
    if (code == OP_DSV4_HC_SINKHORN) {
        if (quantType == F32_F32_F32) return dsv4HcSinkhornForward_F32_F32_F32;
    }
    if (code == OP_DSV4_HC_PRE) {
        if (quantType == F32_F32_F32) return dsv4HcPreForward_F32_F32;
    }
    if (code == OP_DSV4_HC_POST) {
        if (quantType == F32_F32_F32) return dsv4HcPostForward_F32_F32;
        if (quantType == Q80_Q80_F32) return dsv4HcPostForward_Q80_F32;
    }
    if (code == OP_DSV4_ROPE) {
        if (quantType == F32_F32_F32) return dsv4RopeForward_F32_F32;
    }
    if (code == OP_DSV4_KV_WRITE) {
        if (quantType == F32_F32_F32) return dsv4KvWriteForward_F32_F32;
    }
    if (code == OP_DSV4_SWA_ATT) {
        if (quantType == F32_F32_F32) return dsv4SwaAttForward_F32_F32_F32;
    }
    if (code == OP_DSV4_GROUP_MATMUL) {
        if (quantType == Q80_Q80_F32) return dsv4GroupMatmulForward_Q80_Q80_F32;
        if (quantType == Q80_Q40_F32) return dsv4GroupMatmulForward_Q80_Q40_F32;
    }
    if (code == OP_DSV4_MOE_GATE) {
        if (quantType == F32_F32_F32) return dsv4MoeGateForward_F32_F32_F32;
    }
    if (code == OP_DSV4_SWIGLU_CLAMP) {
        if (quantType == F32_F32_F32) return dsv4SwigluClampForward_F32_F32;
    }
    if (code == OP_DSV4_ENGRAM_EMBED) {
        if (quantType == F32_F32_Q80) return dsv4EngramEmbedForward_F32_F32_Q80;
    }
    if (code == OP_DSV4_ENGRAM_GATE) {
        if (quantType == F32_F32_F32) return dsv4EngramGateForward_F32_F32_F32;
    }
    return nullptr;
}
