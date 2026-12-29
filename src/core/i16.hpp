// Copied from plink4r branch claude/project-thread-35o0q3 (ba8a9cc), gcorreml/src/i16.hpp, less its line on the source
// of the code; la_kernel.cpp renames its namespace per ISA copy.
// Basic functions: products of two int16 vectors with float32 accumulation, and int16 quantisation.
// int16 x int16 uses the multiply-add instruction of the build's instruction set (pmaddwd: SSE2, the x86-64
// baseline; vpmaddwd: AVX2, AVX-512): each pair a_2i b_2i + a_2i+1 b_2i+1 is formed in int32 and converted to float32
// at once, so the int32 never holds more than one pair; with |a|, |b| <= 32767 (quantisation never writes -32768,
// clamp16 removes it from data read from files) a pair is at most 2 * 32767^2 < 2^31. The float32 sums are reduced at
// the end; the callers apply the scales. (AVX-512 VNNI's vpdpwssd adds the pair into a running int32, which could
// overflow, so it is not used.) The instruction set is the build class's (-march), not a run-time switch.
#pragma once
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace gcorreml {

constexpr int Q16 = 32767;  // largest |int16| written by the quantisers (PartitionPRS's provisional spec: change it here only)

// int16 of x / s, rounded, clamped to [-Q16, Q16]
inline std::int16_t q16(float x, float inv_s) {
  const float v = std::nearbyint(x * inv_s);
  return (std::int16_t)std::max(-(float)Q16, std::min((float)Q16, v));
}
// scale of n float values: largest |x| / Q16 (1 when all are 0)
inline float scale16(const float* x, std::size_t n) {
  float mx = 0;
  for (std::size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(x[i]));
  return mx > 0 ? mx / Q16 : 1.0f;
}
// x (n floats) to int16 with its own scale (returned)
inline float quant16(const float* x, std::size_t n, std::int16_t* q) {
  const float s = scale16(x, n), inv = 1.0f / s;
  for (std::size_t i = 0; i < n; ++i) q[i] = q16(x[i], inv);
  return s;
}
// -32768 (possible in files written elsewhere) to -32767
inline void clamp16(std::int16_t* q, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) if (q[i] == -32768) q[i] = -32767;
}

// sum_i a_i b_i, int16 x int16, float32 accumulation
inline float dot_i16(const std::int16_t* a, const std::int16_t* b, int n) {
  int i = 0;
  float s = 0;
#if defined(__AVX512BW__)
  __m512 acc = _mm512_setzero_ps();
  for (; i + 32 <= n; i += 32) {
    const __m512i p = _mm512_madd_epi16(_mm512_loadu_si512((const void*)(a + i)), _mm512_loadu_si512((const void*)(b + i)));
    acc = _mm512_add_ps(acc, _mm512_cvtepi32_ps(p));
  }
  s = _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__)
  __m256 acc = _mm256_setzero_ps();
  for (; i + 16 <= n; i += 16) {
    const __m256i p = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)(a + i)), _mm256_loadu_si256((const __m256i*)(b + i)));
    acc = _mm256_add_ps(acc, _mm256_cvtepi32_ps(p));
  }
  alignas(32) float t[8];
  _mm256_store_ps(t, acc);
  for (int j = 0; j < 8; ++j) s += t[j];
#else
  __m128 acc = _mm_setzero_ps();
  for (; i + 8 <= n; i += 8) {
    const __m128i p = _mm_madd_epi16(_mm_loadu_si128((const __m128i*)(a + i)), _mm_loadu_si128((const __m128i*)(b + i)));
    acc = _mm_add_ps(acc, _mm_cvtepi32_ps(p));
  }
  alignas(16) float t[4];
  _mm_store_ps(t, acc);
  for (int j = 0; j < 4; ++j) s += t[j];
#endif
  for (; i < n; ++i) s += (float)((std::int32_t)a[i] * (std::int32_t)b[i]);
  return s;
}

// Products of int16 matrices, C = A B' (A: ma rows, B: nb rows, n entries a row, both row-major), each entry the sum
// dot_i16 forms: the same vector lanes in the same order, the same reduction and the same scalar tail, so an entry equals
// dot_i16(a_i, b_j, n) bit for bit. Register block: MR rows of A by 4 rows of B (AVX-512: MR = 4, 16 accumulators of
// the 32 zmm; AVX2 and SSE2: MR = 3, 12 of the 16 ymm / xmm), the MR vectors of A loaded once per step for MR * 4
// products. Cache block: the rows of B are taken GEMM_I16_NB at a time, a tile of B kept in L2 while every row of A
// passes over it; n is not split (that would change the sums), so callers keep n per call to a slice (<= 2048 entries).
constexpr int GEMM_I16_NB = 128;
#if defined(__AVX512BW__)
constexpr int GEMM_I16_MR = 4;
#define GCORREML_I16_W 32
#define GCORREML_I16_VI __m512i
#define GCORREML_I16_VF __m512
#define GCORREML_I16_LOAD(p) _mm512_loadu_si512((const void*)(p))
#define GCORREML_I16_ZERO() _mm512_setzero_ps()
#define GCORREML_I16_FMA(acc, x, y) acc = _mm512_add_ps(acc, _mm512_cvtepi32_ps(_mm512_madd_epi16(x, y)))
inline float gcorreml_i16_reduce(__m512 v) { return _mm512_reduce_add_ps(v); }
#elif defined(__AVX2__)
constexpr int GEMM_I16_MR = 3;
#define GCORREML_I16_W 16
#define GCORREML_I16_VI __m256i
#define GCORREML_I16_VF __m256
#define GCORREML_I16_LOAD(p) _mm256_loadu_si256((const __m256i*)(p))
#define GCORREML_I16_ZERO() _mm256_setzero_ps()
#define GCORREML_I16_FMA(acc, x, y) acc = _mm256_add_ps(acc, _mm256_cvtepi32_ps(_mm256_madd_epi16(x, y)))
inline float gcorreml_i16_reduce(__m256 v) {
  alignas(32) float t[8];
  _mm256_store_ps(t, v);
  float s = 0;
  for (int j = 0; j < 8; ++j) s += t[j];
  return s;
}
#else
constexpr int GEMM_I16_MR = 3;
#define GCORREML_I16_W 8
#define GCORREML_I16_VI __m128i
#define GCORREML_I16_VF __m128
#define GCORREML_I16_LOAD(p) _mm_loadu_si128((const __m128i*)(p))
#define GCORREML_I16_ZERO() _mm_setzero_ps()
#define GCORREML_I16_FMA(acc, x, y) acc = _mm_add_ps(acc, _mm_cvtepi32_ps(_mm_madd_epi16(x, y)))
inline float gcorreml_i16_reduce(__m128 v) {
  alignas(16) float t[4];
  _mm_store_ps(t, v);
  float s = 0;
  for (int j = 0; j < 4; ++j) s += t[j];
  return s;
}
#endif

// one register block: c[r * ldc + q] = a_r . b_q for r < GEMM_I16_MR, q < 4
inline void gemm_i16_block(const std::int16_t* const* a, const std::int16_t* const* b, int n, float* c, std::size_t ldc) {
  GCORREML_I16_VF acc[GEMM_I16_MR][4];
#pragma GCC unroll 4
  for (int r = 0; r < GEMM_I16_MR; ++r)
#pragma GCC unroll 4
    for (int q = 0; q < 4; ++q) acc[r][q] = GCORREML_I16_ZERO();
  int i = 0;
  for (; i + GCORREML_I16_W <= n; i += GCORREML_I16_W) {
    GCORREML_I16_VI va[GEMM_I16_MR];
#pragma GCC unroll 4
    for (int r = 0; r < GEMM_I16_MR; ++r) va[r] = GCORREML_I16_LOAD(a[r] + i);
#pragma GCC unroll 4
    for (int q = 0; q < 4; ++q) {
      const GCORREML_I16_VI vb = GCORREML_I16_LOAD(b[q] + i);
#pragma GCC unroll 4
      for (int r = 0; r < GEMM_I16_MR; ++r) GCORREML_I16_FMA(acc[r][q], va[r], vb);
    }
  }
  float s[GEMM_I16_MR][4];
#pragma GCC unroll 4
  for (int r = 0; r < GEMM_I16_MR; ++r)
#pragma GCC unroll 4
    for (int q = 0; q < 4; ++q) s[r][q] = gcorreml_i16_reduce(acc[r][q]);
  for (; i < n; ++i)
    for (int r = 0; r < GEMM_I16_MR; ++r) {
      const std::int32_t x = a[r][i];
      for (int q = 0; q < 4; ++q) s[r][q] += (float)(x * b[q][i]);
    }
  for (int r = 0; r < GEMM_I16_MR; ++r)
    for (int q = 0; q < 4; ++q) c[ldc * r + q] = s[r][q];
}
#undef GCORREML_I16_W
#undef GCORREML_I16_VI
#undef GCORREML_I16_VF
#undef GCORREML_I16_LOAD
#undef GCORREML_I16_ZERO
#undef GCORREML_I16_FMA

// C[i * ldc + j] = A_i . B_j for i < ma, j < nb (A_i = A + lda * i, B_j = B + ldb * j, n entries); single-threaded,
// callers split the work. The rows left over by the register block (ma mod MR, nb mod 4) are dot_i16.
inline void gemm_abt_i16(const std::int16_t* A, std::size_t lda, int ma, const std::int16_t* B, std::size_t ldb, int nb,
                         int n, float* C, std::size_t ldc) {
  for (int j0 = 0; j0 < nb; j0 += GEMM_I16_NB) {
    const int j1 = std::min(nb, j0 + GEMM_I16_NB);
    int i = 0;
    for (; i + GEMM_I16_MR <= ma; i += GEMM_I16_MR) {
      const std::int16_t* a[GEMM_I16_MR];
      for (int r = 0; r < GEMM_I16_MR; ++r) a[r] = A + lda * (i + r);
      int j = j0;
      for (; j + 4 <= j1; j += 4) {
        const std::int16_t* b[4] = {B + ldb * j, B + ldb * (j + 1), B + ldb * (j + 2), B + ldb * (j + 3)};
        gemm_i16_block(a, b, n, C + ldc * i + j, ldc);
      }
      for (; j < j1; ++j)
        for (int r = 0; r < GEMM_I16_MR; ++r) C[ldc * (i + r) + j] = dot_i16(a[r], B + ldb * j, n);
    }
    for (; i < ma; ++i)
      for (int j = j0; j < j1; ++j) C[ldc * i + j] = dot_i16(A + lda * i, B + ldb * j, n);
  }
}

}  // namespace gcorreml
