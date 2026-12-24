#ifndef NN_CPU_OPS_INTERNAL_HPP
#define NN_CPU_OPS_INTERNAL_HPP

#include "nn-cpu-ops.hpp"
#include "nn-quants.hpp"
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#if defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif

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

struct NnSpinBarrier {
    alignas(64) std::atomic<NnUint> arrived{0u};
    alignas(64) std::atomic<NnUint> gen{0u};
    void wait(NnUint nThreads) {
        if (nThreads <= 1u) return;
        const NnUint g = gen.load(std::memory_order_acquire);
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

inline float nnSigmoid_F32(const float x) { return 1.0f / (1.0f + std::exp(-x)); }

inline bool nnEnvSet(const char *name) {
    const char *v = std::getenv(name);
    return v != nullptr && v[0] == 49; // ascii 1
}

inline NnUint nnFloatToUintInRange(const float value, const NnUint begin, const NnUint end, const char *error) {
    const double number = (double)value;
    if (!std::isfinite(value) || std::floor(value) != value ||
        number < (double)begin || number >= (double)end)
        throw std::runtime_error(error);
    return (NnUint)value;
}

#if defined(__AVX2__)
inline float nnHorizontalSum_avx2(const __m256 x) {
    const __m128 hi = _mm256_extractf128_ps(x, 1);
    const __m128 lo = _mm256_castps256_ps128(x);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

inline int32_t nnHorizontalSumI32_avx2(const __m256i values) {
    const __m128i lo = _mm256_castsi256_si128(values);
    const __m128i hi = _mm256_extracti128_si256(values, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
}

inline __m256 nnExpf_avx2(__m256 x) {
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
    __m256 poly = _mm256_fmadd_ps(c4, f, c3);
    poly = _mm256_fmadd_ps(poly, f, c2);
    poly = _mm256_fmadd_ps(poly, f, c1);
    poly = _mm256_fmadd_ps(poly, f, c0);
    __m256i exp_bits = _mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(poly, _mm256_castsi256_ps(exp_bits));
}
#endif

float nnInvRms_F32(const float *x, const unsigned int size, const float epsilon);
float nnDotProduct_F32(const float *a, const float *b, const unsigned int size);
void nnMatmul_Q80_Q40_F32(float *output, const NnBlockQ80 *x, const NnBlockQ40 *w,
    const NnUint n, const NnUint d, const NnUint nThreads, const NnUint threadIndex);
void nnMatmul_Q80_Q80_F32(float *output, const NnBlockQ80 *x, const NnBlockQ80 *w,
    const NnUint n, const NnUint d, const NnUint nThreads, const NnUint threadIndex);
#if defined(__AVX2__) && defined(__F16C__)
void nnMatmulRepacked_Q80_Q40x8_F32(float *output, const NnBlockQ80 *x, const NnBlockQ40x8 *w,
    const NnUint n, const NnUint start, const NnUint end);
void nnMatmulRepacked_Q80_Q80x8_F32(float *output, const NnBlockQ80 *x, const NnBlockQ80x8 *w,
    const NnUint n, const NnUint start, const NnUint end);
void nnMatmulRepacked_Q80_MXFP4x8_F32(float *output, const NnBlockQ80 *x, const NnBlockMXFP4x8 *w,
    const NnUint n, const NnUint start, const NnUint end);
int32_t nnQ80BlockSum8_avx2(const NnBlockQ80 *x);
int32_t nnQ80BlockSum12_avx2(const NnBlockQ80 *x);
void nnMatmulRepackedCore_Q80_Q40x8_F32(float *output, const NnBlockQ80 *x, const float *xd, const int32_t *xbias,
    const NnBlockQ40x8 *w, const NnUint nb, const NnUint start, const NnUint end);
void nnMatmulRepackedCore_Q80_MXFP4x8_F32(float *output, const NnBlockQ80 *x, const float *xd, const int32_t *xbias,
    const NnBlockMXFP4x8 *w, const NnUint nb, const NnUint start, const NnUint end);
void nnMatmulRepackedCore_Q80_Q80x8_F32(float *output, const NnBlockQ80 *x, const float *xd,
    const NnBlockQ80x8 *w, const NnUint nb, const NnUint start, const NnUint end);
void nnMatmulRepackedMultiPre_Q80_Q80x8_F32(const NnBlockQ80x8 *b, const NnUint nb,
    const NnBlockQ80 *const *xs, const float *const *xds, float *const *outs, const NnUint M);
void nnMatmulRepackedMultiPre_Q80_MXFP4x8_F32(const NnBlockMXFP4x8 *b, const NnUint nb,
    const NnBlockQ80 *const *xs, const float *const *xds, const int32_t *const *xbiass,
    float *const *outs, const NnUint M);
void nnMatmulRepackedMultiPre_Q80_Q40x8_F32(const NnBlockQ40x8 *b, const NnUint nb,
    const NnBlockQ80 *const *xs, const float *const *xds, const int32_t *const *xbiass,
    float *const *outs, const NnUint M);
#endif

#endif
