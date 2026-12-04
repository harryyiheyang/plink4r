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

// out[r] = sum_i a_i b_r[i] for four vectors b_0..b_3 (a loaded once per step)
inline void dot4_i16(const std::int16_t* a, const std::int16_t* b0, const std::int16_t* b1, const std::int16_t* b2,
                     const std::int16_t* b3, int n, float* out) {
  int i = 0;
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#if defined(__AVX512BW__)
  __m512 c0 = _mm512_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
  for (; i + 32 <= n; i += 32) {
    const __m512i va = _mm512_loadu_si512((const void*)(a + i));
    c0 = _mm512_add_ps(c0, _mm512_cvtepi32_ps(_mm512_madd_epi16(va, _mm512_loadu_si512((const void*)(b0 + i)))));
    c1 = _mm512_add_ps(c1, _mm512_cvtepi32_ps(_mm512_madd_epi16(va, _mm512_loadu_si512((const void*)(b1 + i)))));
    c2 = _mm512_add_ps(c2, _mm512_cvtepi32_ps(_mm512_madd_epi16(va, _mm512_loadu_si512((const void*)(b2 + i)))));
    c3 = _mm512_add_ps(c3, _mm512_cvtepi32_ps(_mm512_madd_epi16(va, _mm512_loadu_si512((const void*)(b3 + i)))));
  }
  s0 = _mm512_reduce_add_ps(c0); s1 = _mm512_reduce_add_ps(c1); s2 = _mm512_reduce_add_ps(c2); s3 = _mm512_reduce_add_ps(c3);
#elif defined(__AVX2__)
  __m256 c0 = _mm256_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
  for (; i + 16 <= n; i += 16) {
    const __m256i va = _mm256_loadu_si256((const __m256i*)(a + i));
    c0 = _mm256_add_ps(c0, _mm256_cvtepi32_ps(_mm256_madd_epi16(va, _mm256_loadu_si256((const __m256i*)(b0 + i)))));
    c1 = _mm256_add_ps(c1, _mm256_cvtepi32_ps(_mm256_madd_epi16(va, _mm256_loadu_si256((const __m256i*)(b1 + i)))));
    c2 = _mm256_add_ps(c2, _mm256_cvtepi32_ps(_mm256_madd_epi16(va, _mm256_loadu_si256((const __m256i*)(b2 + i)))));
    c3 = _mm256_add_ps(c3, _mm256_cvtepi32_ps(_mm256_madd_epi16(va, _mm256_loadu_si256((const __m256i*)(b3 + i)))));
  }
  alignas(32) float t[8];
  _mm256_store_ps(t, c0); for (int j = 0; j < 8; ++j) s0 += t[j];
  _mm256_store_ps(t, c1); for (int j = 0; j < 8; ++j) s1 += t[j];
  _mm256_store_ps(t, c2); for (int j = 0; j < 8; ++j) s2 += t[j];
  _mm256_store_ps(t, c3); for (int j = 0; j < 8; ++j) s3 += t[j];
#else
  __m128 c0 = _mm_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
  for (; i + 8 <= n; i += 8) {
    const __m128i va = _mm_loadu_si128((const __m128i*)(a + i));
    c0 = _mm_add_ps(c0, _mm_cvtepi32_ps(_mm_madd_epi16(va, _mm_loadu_si128((const __m128i*)(b0 + i)))));
    c1 = _mm_add_ps(c1, _mm_cvtepi32_ps(_mm_madd_epi16(va, _mm_loadu_si128((const __m128i*)(b1 + i)))));
    c2 = _mm_add_ps(c2, _mm_cvtepi32_ps(_mm_madd_epi16(va, _mm_loadu_si128((const __m128i*)(b2 + i)))));
    c3 = _mm_add_ps(c3, _mm_cvtepi32_ps(_mm_madd_epi16(va, _mm_loadu_si128((const __m128i*)(b3 + i)))));
  }
  alignas(16) float t[4];
  _mm_store_ps(t, c0); for (int j = 0; j < 4; ++j) s0 += t[j];
  _mm_store_ps(t, c1); for (int j = 0; j < 4; ++j) s1 += t[j];
  _mm_store_ps(t, c2); for (int j = 0; j < 4; ++j) s2 += t[j];
  _mm_store_ps(t, c3); for (int j = 0; j < 4; ++j) s3 += t[j];
#endif
  for (; i < n; ++i) {
    const std::int32_t x = a[i];
    s0 += (float)(x * b0[i]); s1 += (float)(x * b1[i]); s2 += (float)(x * b2[i]); s3 += (float)(x * b3[i]);
  }
  out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

// out[r] = a . row(r) for rows r0..r1-1 of an int16 row-major matrix (ld entries per row), four at a time
inline void dot_rows_i16(const std::int16_t* a, const std::int16_t* rows, std::size_t ld, int r0, int r1, int n, float* out) {
  int r = r0;
  for (; r + 4 <= r1; r += 4)
    dot4_i16(a, rows + ld * r, rows + ld * (r + 1), rows + ld * (r + 2), rows + ld * (r + 3), n, out + (r - r0));
  for (; r < r1; ++r) out[r - r0] = dot_i16(a, rows + ld * r, n);
}

}  // namespace gcorreml
