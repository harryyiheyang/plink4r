// Dense linear-algebra kernels compiled once per instruction set and chosen at run time (la_dispatch.h).
//
// Eigen picks its SIMD width at preprocessing time from __AVX2__ / __FMA__ / __AVX512F__, which R's default
// package flags never define, so Eigen products in ordinary translation units run on SSE2. This file is
// compiled four times by src/Makevars (generic flags, -mavx2 -mfma, AVX-512, and AVX-512 with VNNI), each copy with
// PLINK4R_LA_ISA set and with the Eigen namespace renamed to Eigen_<isa> (and that of i16.hpp, gcorreml, to
// gcorreml_<isa>), so that the copies of every Eigen template are distinct symbols and the linker never mixes them
// (no ODR clash between ISA copies). Only Eigen and plain arrays are used here (no std containers, no Rcpp): nothing
// in this file is an inline function shared with the rest of the package.
#ifndef PLINK4R_LA_ISA
#error "PLINK4R_LA_ISA must be defined (generic, avx2, avx512 or avx512vnni)"
#endif
#define PLINK4R_CAT2(a, b) a##b
#define PLINK4R_CAT(a, b) PLINK4R_CAT2(a, b)
#define Eigen PLINK4R_CAT(Eigen_, PLINK4R_LA_ISA)
#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include "la_dispatch.h"
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif
#if defined(__SSE2__)
#define gcorreml PLINK4R_CAT(gcorreml_, PLINK4R_LA_ISA)
#include "i16.hpp"
#endif

namespace {

using MatF = Eigen::MatrixXf;
using VecF = Eigen::VectorXf;
using MapM = Eigen::Map<MatF>;
using MapCM = Eigen::Map<const MatF>;
using MapCV = Eigen::Map<const VecF>;

void set_err(char* err, const char* msg) { if (err) std::snprintf(err, 256, "%s", msg); }

// Column slices of an m-column output, shared out by OpenMP over `threads`; every slice is a serial Eigen
// call (the package is built with EIGEN_DONT_PARALLELIZE, so Eigen never starts threads of its own).
template <class F>
void by_columns(int m, int threads, F f) {
  const int W = 64, ns = (m + W - 1) / W;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
  for (int s = 0; s < ns; ++s) f(s * W, (s + 1) * W < m ? W : m - s * W);
}

// Copies the strict lower triangle of C (m x m) to the upper, by column slices; each slice writes its own rows.
void mirror_lower(MapM& C, int m, int threads) {
  by_columns(m, threads, [&](int c0, int nc) {
    for (int c = c0; c < c0 + nc; ++c)
      for (int r = c + 1; r < m; ++r) C(c, r) = C(r, c);
  });
}

// C_S = I - delta (R_SS + delta I)^{-1} over the working rows S (rows[0..nrows-1]), R = U diag(lam) U'.
// S = the whole block: U diag(lam / (lam + delta)) U'. Otherwise two exact routes, the cheaper one by
// min(|S|, k):
//   k <= |S| (Woodbury): C_S = U_S G U_S', G = (delta Lam^{-1} + U_S'U_S)^{-1} (k x k, double Cholesky
//     G = L^{-T} L^{-1}); V = U_S L^{-T}; C_S = V V' (lower triangle, then mirrored). With every row and an
//     orthonormal U this is U diag(lam / (lam + delta)) U'. delta must be > 0.
//   |S| < k (direct): Cholesky of R_SS + delta I (|S| x |S|), then C = I - delta (R_SS + delta I)^{-1}.
// Products are split into column slices shared out by OpenMP; each slice is a serial Eigen call.
int build_C(const float* U, int ld_m, int k, const float* lambda, double delta, const int* rows, int nrows,
            float* Cout, int threads, char* err) {
  using MatD = Eigen::MatrixXd;
  MapCM Uf(U, ld_m, k);
  MapCV lam(lambda, k);
  const int m = nrows;
  const int T = threads > 0 ? threads : 1;
  if (m <= 0) { set_err(err, "no working rows"); return 1; }
  if (!(delta > 0)) { set_err(err, "delta must be > 0"); return 1; }
  MapM C(Cout, m, m);
  bool whole = m == ld_m;
  for (int r = 0; whole && r < m; ++r) whole = rows[r] == r;
  if (whole) {
    // every row of the block: C = U diag(lam / (lam + delta)) U' (exact for orthonormal U; for an int16 panel
    // the fill moves by ~1e-3, two orders below the imputation RMSE), the cheapest form
    VecF w(k);
    for (int j = 0; j < k; ++j) w[j] = lam[j] / (lam[j] + static_cast<float>(delta));
    const MatF UW = Uf * w.asDiagonal();
    // lower triangle only (half the flops of the full product), then mirrored
    by_columns(m, T, [&](int c0, int nc) {
      C.block(c0, c0, m - c0, nc).noalias() = UW.bottomRows(m - c0) * Uf.middleRows(c0, nc).transpose();
    });
    mirror_lower(C, m, T);
    return 0;
  }
  MatF US(m, k);
  for (int r = 0; r < m; ++r) US.row(r) = Uf.row(rows[r]);
  if (k <= m) {
    // G0 = U_S'U_S (k x k) in double: I - C has entries of order delta / lam_max, so C needs more than float
    // accuracy in G (a float U_S'U_S moved the fill by ~1e-4).
    const MatD USd = US.cast<double>();
    MatD G0(k, k);
    by_columns(k, T, [&](int c0, int nc) { G0.middleCols(c0, nc).noalias() = USd.transpose() * USd.middleCols(c0, nc); });
    MatF V(m, k);
    for (int j = 0; j < k; ++j) { const double l = lam[j]; G0(j, j) += delta / (l > 1e-30 ? l : 1e-30); }
    Eigen::LLT<MatD> llt(G0);
    if (llt.info() != Eigen::Success) { set_err(err, "Cholesky of delta / lam + U_S'U_S failed"); return 1; }
    // V' = L^{-1} U_S', column slices of U_S' (= row slices of U_S)
    by_columns(m, T, [&](int r0, int nr) {
      MatD Y = USd.middleRows(r0, nr).transpose();
      llt.matrixL().solveInPlace(Y);
      V.middleRows(r0, nr) = Y.transpose().cast<float>();
    });
    by_columns(m, T, [&](int c0, int nc) {
      C.block(c0, c0, m - c0, nc).noalias() = V.bottomRows(m - c0) * V.middleRows(c0, nc).transpose();
    });
    mirror_lower(C, m, T);
  } else {
    const MatF UL = US * lam.asDiagonal();
    MatF Rw(m, m);
    by_columns(m, T, [&](int c0, int nc) { Rw.middleCols(c0, nc).noalias() = UL * US.middleRows(c0, nc).transpose(); });
    Rw.diagonal().array() += static_cast<float>(delta);
    Eigen::LLT<MatF> llt(Rw);
    if (llt.info() != Eigen::Success) { set_err(err, "Cholesky of R_SS + delta I failed"); return 1; }
    by_columns(m, T, [&](int c0, int nc) {
      MatF E = MatF::Zero(m, nc);
      for (int c = 0; c < nc; ++c) E(c0 + c, c) = 1.0f;
      llt.solveInPlace(E);
      C.middleCols(c0, nc) = -static_cast<float>(delta) * E;
      for (int c = 0; c < nc; ++c) C(c0 + c, c0 + c) += 1.0f;
    });
  }
  return 0;
}

// Route D of a window over >= 2 blocks of a run (impute_ld_chainD.h): copy of the direct branch of build_C, from a dense R
// (m x m, column-major; delta is added to its diagonal in place): Cholesky of R + delta I, then the solve by column slices,
// C = I - delta (R + delta I)^{-1}.
int build_C_chainD(float* R, int m, double delta, float* Cout, int threads, char* err) {
  const int T = threads > 0 ? threads : 1;
  if (m <= 0) { set_err(err, "no working rows"); return 1; }
  if (!(delta > 0)) { set_err(err, "delta must be > 0"); return 1; }
  MapM Rw(R, m, m), C(Cout, m, m);
  Rw.diagonal().array() += static_cast<float>(delta);
  Eigen::LLT<MatF> llt(Rw);
  if (llt.info() != Eigen::Success) { set_err(err, "Cholesky of R_SS + delta I failed"); return 1; }
  by_columns(m, T, [&](int c0, int nc) {
    MatF E = MatF::Zero(m, nc);
    for (int c = 0; c < nc; ++c) E(c0 + c, c) = 1.0f;
    llt.solveInPlace(E);
    C.middleCols(c0, nc) = -static_cast<float>(delta) * E;
    for (int c = 0; c < nc; ++c) C(c0 + c, c0 + c) += 1.0f;
  });
  return 0;
}

#if defined(__SSE2__)
constexpr int kGramSlice = 512;  // working rows per float32 sum of an int16 Gram (i16.hpp); the slices are added in double
constexpr int kGramTile = 128;   // latents a side of a tile of an int16 Gram (i16.hpp gemm_abt_i16: one cache block of B)

// Route L: C = I - delta (R + delta I)^{-1} over the working rows of a run of nb >= 2 consecutive blocks
// (impute_ld_chainL.h build_impute_ld_chainL), R = G M G': G = blockdiag(G_t), G_t = Q_t' diag(d_t) (n_t x k_t; Q_t the int16
// of U_t on the working rows of block t, k_t x n_t row-major; d_t = scale sqrt(lambda)), M the Markov chain of the
// whitened latents with lag-1 blocks H_t = H_{t,t+1} (k_t x k_{t+1}). The Woodbury route of build_C (k <= |S|) in the
// K = sum k_t latents, block by block:
//   C = G A^{-1} G',  A = delta M^{-1} + blockdiag(G_t'G_t)  (K x K, block tridiagonal)
//   M^{-1}: (t,t) = [t < nb-1] X_t H_t' + ([t > 0] ? N_{t-1}^{-1} : I),  (t,t+1) = -X_t;  N_t = I - H_t'H_t, X_t = H_t N_t^{-1}
//   A = L L':  L_tt = chol(A_tt - L_{t,t-1} L_{t,t-1}'),  L_{t+1,t}' = L_tt^{-1} A_{t,t+1}
//   W = L^{-1} G' (block forward substitution, by row slices of G);  C = W'W (lower triangle, then mirrored).
// G_t'G_t = diag(d_t) Q_t Q_t' diag(d_t): int16 x int16 products (i16.hpp gemm_abt_i16) on tiles of kGramTile latents and
// slices of kGramSlice working rows, the slices added in double. N_t, A and L are double; W and C float. Returns 0, or 1
// on error (also when the Cholesky of an N_t or of a block of A fails: M not positive definite in double).
int build_C_chainL(int nb, const int* k, const int* n, const std::int16_t* const* Q, const float* const* d,
                   const double* const* H, double delta, float* Cout, int threads, char* err) {
  using MatD = Eigen::MatrixXd;
  using MapD = Eigen::Map<MatD>;
  using MapCD = Eigen::Map<const MatD>;
  const int T = threads > 0 ? threads : 1;
  if (nb < 2) { set_err(err, "build_C_chainL needs >= 2 blocks"); return 1; }
  if (!(delta > 0)) { set_err(err, "delta must be > 0"); return 1; }
  // offsets of block t in the latents (ko), in the working rows (mo), of L_tt in Lb (lo) and of L_{t+1,t}' in Xb (xo)
  Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 1> ko(nb + 1), mo(nb + 1), lo(nb + 1), xo(nb);
  ko[0] = mo[0] = lo[0] = xo[0] = 0;
  for (int t = 0; t < nb; ++t) {
    if (k[t] <= 0 || n[t] < 0) { set_err(err, "bad block sizes"); return 1; }
    ko[t + 1] = ko[t] + k[t]; mo[t + 1] = mo[t] + n[t];
    lo[t + 1] = lo[t] + static_cast<Eigen::Index>(k[t]) * k[t];
    if (t + 1 < nb) xo[t + 1] = xo[t] + static_cast<Eigen::Index>(k[t]) * k[t + 1];
  }
  const int K = static_cast<int>(ko[nb]), m = static_cast<int>(mo[nb]);
  if (m <= 0) { set_err(err, "no working rows"); return 1; }
  Eigen::VectorXd Lb(lo[nb]), Xb(xo[nb - 1]);
  MatD Ni;  // N_{t-1}^{-1}
  for (int t = 0; t < nb; ++t) {
    const int kt = k[t], nt = n[t], k1 = t + 1 < nb ? k[t + 1] : 0;
    MatD A = MatD::Zero(kt, kt);
    if (nt > 0) {  // G_t'G_t, lower triangle by tiles of kGramTile x kGramTile latents, then mirrored
      const std::int16_t* q = Q[t];
      const int nbt = (kt + kGramTile - 1) / kGramTile;
#ifdef _OPENMP
#pragma omp parallel num_threads(T)
#endif
      {
        VecF buf(static_cast<Eigen::Index>(kGramTile) * kGramTile);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int p = 0; p < nbt * nbt; ++p) {
          const int bi = p / nbt, bj = p % nbt;
          if (bj > bi) continue;  // tile (bi, bj): rows i of tile bi, columns j of tile bj, j <= i
          const int i0 = bi * kGramTile, j0 = bj * kGramTile;
          const int mi = std::min(kGramTile, kt - i0), mj = std::min(kGramTile, kt - j0);
          for (int c0 = 0; c0 < nt; c0 += kGramSlice) {
            gcorreml::gemm_abt_i16(q + static_cast<std::ptrdiff_t>(i0) * nt + c0, static_cast<std::size_t>(nt), mi,
                                   q + static_cast<std::ptrdiff_t>(j0) * nt + c0, static_cast<std::size_t>(nt), mj,
                                   std::min(kGramSlice, nt - c0), buf.data(), static_cast<std::size_t>(mj));
            for (int i = 0; i < mi; ++i)
              for (int j = 0; j < mj && j0 + j <= i0 + i; ++j) A(i0 + i, j0 + j) += buf[static_cast<Eigen::Index>(i) * mj + j];
          }
        }
      }
      for (int i = 0; i < kt; ++i)
        for (int j = i; j < kt; ++j) A(i, j) = A(j, i) *= static_cast<double>(d[t][i]) * d[t][j];
    }
    if (t > 0) A += delta * Ni;
    else A.diagonal().array() += delta;
    MatD Xt;  // X_t' = N_t^{-1} H_t' (k1 x kt)
    if (k1) {
      MapCD Ht(H[t], kt, k1);
      MatD N = MatD::Identity(k1, k1);
      by_columns(k1, T, [&](int c0, int nc) { N.middleCols(c0, nc).noalias() -= Ht.transpose() * Ht.middleCols(c0, nc); });
      Eigen::LLT<MatD> ln(N);
      if (ln.info() != Eigen::Success) { set_err(err, "M not positive definite (Cholesky of I - H'H failed)"); return 1; }
      Xt.resize(k1, kt);
      by_columns(kt, T, [&](int c0, int nc) {
        MatD Y = Ht.middleRows(c0, nc).transpose();
        ln.solveInPlace(Y);
        Xt.middleCols(c0, nc) = Y;
      });
      Ni.resize(k1, k1);
      by_columns(k1, T, [&](int c0, int nc) {
        MatD E = MatD::Zero(k1, nc);
        for (int c = 0; c < nc; ++c) E(c0 + c, c) = 1.0;
        ln.solveInPlace(E);
        Ni.middleCols(c0, nc) = E;
      });
      by_columns(kt, T, [&](int c0, int nc) {
        A.middleCols(c0, nc).noalias() += (delta * Xt.transpose()) * Ht.middleRows(c0, nc).transpose();
      });
    }
    if (t > 0) {
      MapCD Lx(Xb.data() + xo[t - 1], k[t - 1], kt);
      by_columns(kt, T, [&](int c0, int nc) { A.middleCols(c0, nc).noalias() -= Lx.transpose() * Lx.middleCols(c0, nc); });
    }
    Eigen::LLT<MatD> lt(A);
    if (lt.info() != Eigen::Success) { set_err(err, "M not positive definite (Cholesky of delta M^-1 + G'G failed)"); return 1; }
    MapD(Lb.data() + lo[t], kt, kt) = lt.matrixLLT();
    if (k1) {
      MapD Lx(Xb.data() + xo[t], kt, k1);
      by_columns(k1, T, [&](int c0, int nc) {
        MatD Y = (-delta) * Xt.middleRows(c0, nc).transpose();
        lt.matrixL().solveInPlace(Y);
        Lx.middleCols(c0, nc) = Y;
      });
    }
  }
  // V = W' (m x K): row a = L^{-1} G'_a; a working row of block s has zeros in the latents of blocks < s
  MatF V(m, K);
  by_columns(m, T, [&](int r0, int nr) {
    int s = 0;
    for (int r = r0; r < r0 + nr;) {
      while (mo[s + 1] <= r) ++s;
      const int ks = k[s], ns = n[s], i0 = r - static_cast<int>(mo[s]);
      const int w = std::min(r0 + nr, static_cast<int>(mo[s + 1])) - r;
      MatD Y(ks, w);
      for (int j = 0; j < ks; ++j) {
        const std::int16_t* qj = Q[s] + static_cast<std::ptrdiff_t>(j) * ns + i0;
        const double dj = d[s][j];
        for (int i = 0; i < w; ++i) Y(j, i) = qj[i] * dj;
      }
      V.block(r, 0, w, ko[s]).setZero();
      for (int t = s; t < nb; ++t) {
        if (t > s) Y = -(MapCD(Xb.data() + xo[t - 1], k[t - 1], k[t]).transpose() * Y);
        MapCD(Lb.data() + lo[t], k[t], k[t]).triangularView<Eigen::Lower>().solveInPlace(Y);
        V.block(r, ko[t], w, k[t]) = Y.transpose().cast<float>();
      }
      r += w;
    }
  });
  MapM C(Cout, m, m);
  by_columns(m, T, [&](int c0, int nc) {
    int s = 0;
    while (mo[s + 1] <= c0) ++s;
    const Eigen::Index k0 = ko[s];  // rows c0 .. of V are 0 in the latents before block s
    C.block(c0, c0, m - c0, nc).noalias() = V.block(c0, k0, m - c0, K - k0) * V.block(c0, k0, nc, K - k0).transpose();
  });
  mirror_lower(C, m, T);
  return 0;
}
#define PLINK4R_LA_CHAINL build_C_chainL
#else
#define PLINK4R_LA_CHAINL nullptr
#endif

// Out (M x N, leading dim ldo) = A (M x K, leading dim lda) * B (K x N, leading dim ldb); single thread.
void sgemm_nn(const float* A, int M, int K, int lda, const float* B, int N, int ldb, float* Out, int ldo) {
  Eigen::Map<const MatF, 0, Eigen::OuterStride<>> a(A, M, K, Eigen::OuterStride<>(lda));
  Eigen::Map<const MatF, 0, Eigen::OuterStride<>> b(B, K, N, Eigen::OuterStride<>(ldb));
  Eigen::Map<MatF, 0, Eigen::OuterStride<>> o(Out, M, N, Eigen::OuterStride<>(ldo));
  o.noalias() = a * b;
}

void dgemm_tn(const double* A, int K, int M, int lda, const double* B, int N, int ldb, double* Out, int ldo,
              int beta) {
  using MatD = Eigen::MatrixXd;
  Eigen::Map<const MatD, 0, Eigen::OuterStride<>> a(A, K, M, Eigen::OuterStride<>(lda));
  Eigen::Map<const MatD, 0, Eigen::OuterStride<>> b(B, K, N, Eigen::OuterStride<>(ldb));
  Eigen::Map<MatD, 0, Eigen::OuterStride<>> o(Out, M, N, Eigen::OuterStride<>(ldo));
  if (beta) o.noalias() += a.transpose() * b;
  else o.noalias() = a.transpose() * b;
}

// Exact products of small integers (|value| <= 127) held as words: a column of K values is stored as ceil(K /
// IGEMM_RPW) int32 words, word w holding rows IGEMM_RPW w .. IGEMM_RPW w + IGEMM_RPW - 1 (the first in the lowest
// bits; rows past K 0): int8 quads (IGEMM_RPW 4) for vpdpbusd on AVX-512 VNNI; int16 pairs (IGEMM_RPW 2) for pmaddwd
// on AVX-512, AVX2 and SSE2 and for the scalar loop. (Measured on one Xeon, n = 20000, 2000 x 2000 columns, 4
// threads: int16 pairs as fast as float FMA on AVX-512 and AVX2 at half the bytes; int8 quads 1.3x faster than either
// on VNNI.) A buffer of words is row-major over the columns: word (w, m) at X[w * ld + m].
//
// igemm_pack: the words of nj columns of rows values (V: column t at V + t * ldv, int16) into X (ld words per row).
// igemm_tn: Out (M x N, ldo) = A' B over KW word rows, single thread. A GEMM in the usual form: the word rows are
// taken in chunks of kIgemmKc, each copied into contiguous panels of A and B; a register tile of IGEMM_MV vectors of
// IGEMM_W columns of A x IGEMM_NB columns of B holds its sums in int32 lanes: per word row, the vectors of A times
// the broadcast word of each column of B (sse2 / avx2: 2 x 6 = 12 accumulators of 16 registers; avx512: 2 x 12 = 24
// of 32). vpdpbusd takes unsigned bytes on one side: A is read as a + 128 (its sign bits flipped) and 128 times the
// column sums of B are taken off at the end. A tile's sums are added to Out at the end of each chunk. The edge tiles
// read up to kIgemmPad columns past column M of A and N of B (their results are dropped), so the caller's buffers
// hold those columns. Without SSE2 (not x86) it is the scalar loop. The caller bounds K * 255 * max|B| below 2^31.
constexpr int kIgemmKc = 128;  // word rows per chunk (panels of 16 KB per 32 columns)

#if defined(__AVX512BW__)
#define IGEMM_W 16
#define IGEMM_MV 2
#define IGEMM_NB 12
using IVec = __m512i;
inline IVec iload(const std::int32_t* p) { return _mm512_loadu_si512(reinterpret_cast<const void*>(p)); }
inline void istore(std::int32_t* p, IVec v) { _mm512_storeu_si512(reinterpret_cast<void*>(p), v); }
inline IVec iadd(IVec a, IVec b) { return _mm512_add_epi32(a, b); }
#if defined(__AVX512VNNI__)
#define IGEMM_RPW 4
using AVec = __m512i;
inline AVec aload(const std::int32_t* p) { return _mm512_xor_si512(iload(p), _mm512_set1_epi8(static_cast<char>(0x80))); }
inline AVec abcast(std::int32_t x) { return _mm512_set1_epi32(x); }
inline AVec amadd(AVec acc, AVec a, AVec b) { return _mm512_dpbusd_epi32(acc, a, b); }
inline AVec azero() { return _mm512_setzero_si512(); }
inline IVec ato_int(AVec v) { return v; }
#else
#define IGEMM_RPW 2
using AVec = __m512i;
inline AVec aload(const std::int32_t* p) { return iload(p); }
inline AVec abcast(std::int32_t x) { return _mm512_set1_epi32(x); }
inline AVec amadd(AVec acc, AVec a, AVec b) { return _mm512_add_epi32(acc, _mm512_madd_epi16(a, b)); }
inline AVec azero() { return _mm512_setzero_si512(); }
inline IVec ato_int(AVec v) { return v; }
#endif
#elif defined(__AVX2__)
#define IGEMM_W 8
#define IGEMM_MV 2
#define IGEMM_NB 6
#define IGEMM_RPW 2
using IVec = __m256i;
inline IVec iload(const std::int32_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
inline void istore(std::int32_t* p, IVec v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v); }
inline IVec iadd(IVec a, IVec b) { return _mm256_add_epi32(a, b); }
using AVec = __m256i;
inline AVec aload(const std::int32_t* p) { return iload(p); }
inline AVec abcast(std::int32_t x) { return _mm256_set1_epi32(x); }
inline AVec amadd(AVec acc, AVec a, AVec b) { return _mm256_add_epi32(acc, _mm256_madd_epi16(a, b)); }
inline AVec azero() { return _mm256_setzero_si256(); }
inline IVec ato_int(AVec v) { return v; }
#elif defined(__SSE2__)
#define IGEMM_W 4
#define IGEMM_MV 2
#define IGEMM_NB 6
#define IGEMM_RPW 2
using IVec = __m128i;
inline IVec iload(const std::int32_t* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
inline void istore(std::int32_t* p, IVec v) { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v); }
inline IVec iadd(IVec a, IVec b) { return _mm_add_epi32(a, b); }
using AVec = __m128i;
inline AVec aload(const std::int32_t* p) { return iload(p); }
inline AVec abcast(std::int32_t x) { return _mm_set1_epi32(x); }
inline AVec amadd(AVec acc, AVec a, AVec b) { return _mm_add_epi32(acc, _mm_madd_epi16(a, b)); }
inline AVec azero() { return _mm_setzero_si128(); }
inline IVec ato_int(AVec v) { return v; }
#else
#define IGEMM_RPW 2
#endif

// igemm_frac_xtx / igemm_frac_xty of the table: the sum of the D nonzero fractions of the two sides (X'X: twice its
// own) where igemm_tn and popcounts plus sparse D cost the same, for X'X and for A'B. Measured on one Xeon (4 cores),
// n = 20000, 2000 columns a side, dosage PGEN and BED with filled missing cells on the 0.01 grid, D 0 to 3% a side:
// X'X / A'B VNNI 0.017 / 0.007, AVX-512 0.047 / 0.04, AVX2 0.08 / 0.065; SSE2 only (no SIMD popcounts) the grid
// kernel is always faster, also for hard calls without D (2x). X'X takes a higher value: its grid kernel decodes as many columns for half the products.
// Without SSE2 (not x86) igemm_tn is a scalar loop, not measured: the grid kernel is never taken.
#if defined(__AVX512VNNI__)
constexpr double kIgemmFracXtx = 0.017, kIgemmFracXty = 0.007;
#elif defined(__AVX512BW__)
constexpr double kIgemmFracXtx = 0.047, kIgemmFracXty = 0.04;
#elif defined(__AVX2__)
constexpr double kIgemmFracXtx = 0.08, kIgemmFracXty = 0.065;
#elif defined(__SSE2__)
constexpr double kIgemmFracXtx = -1.0, kIgemmFracXty = -1.0;  // also hard calls without D
#else
constexpr double kIgemmFracXtx = 1e300, kIgemmFracXty = 1e300;
#endif

// The register tile is fully unrolled, so that its accumulators stay in registers at -O2.
#define IGEMM_UNROLL _Pragma("GCC unroll 16")

// Value r (0 .. IGEMM_RPW - 1) of word x.
inline int iword_at(std::int32_t x, int r) {
#if IGEMM_RPW == 4
  return static_cast<std::int8_t>((static_cast<std::uint32_t>(x) >> (8 * r)) & 0xffu);
#else
  return static_cast<std::int16_t>((static_cast<std::uint32_t>(x) >> (16 * r)) & 0xffffu);
#endif
}

void igemm_pack(const std::int16_t* V, int ldv, int nj, int rows, std::int32_t* X, int ld) {
  const int nw = (rows + IGEMM_RPW - 1) / IGEMM_RPW;
  for (int w = 0; w < nw; ++w) {
    std::int32_t* o = X + static_cast<std::ptrdiff_t>(w) * ld;
    for (int t = 0; t < nj; ++t) {
      const std::int16_t* v = V + static_cast<std::ptrdiff_t>(t) * ldv;
      std::uint32_t x = 0;
      for (int r = 0; r < IGEMM_RPW; ++r) {
        const int k = IGEMM_RPW * w + r;
        const std::uint32_t u = k < rows ? static_cast<std::uint32_t>(static_cast<std::uint16_t>(v[k])) : 0u;
        x |= (IGEMM_RPW == 4 ? (u & 0xffu) : u) << ((32 / IGEMM_RPW) * r);
      }
      o[t] = static_cast<std::int32_t>(x);
    }
  }
}

void igemm_tn(const std::int32_t* A, int KW, int M, int lda, const std::int32_t* B, int N, int ldb, std::int32_t* Out,
              int ldo) {
  for (int n = 0; n < N; ++n) std::fill(Out + static_cast<std::ptrdiff_t>(n) * ldo, Out + static_cast<std::ptrdiff_t>(n) * ldo + M, 0);
#if defined(IGEMM_W)
  constexpr int MT = IGEMM_MV * IGEMM_W, NT = IGEMM_NB;
  const int Mp = (M + MT - 1) / MT * MT, Np = (N + NT - 1) / NT * NT;
  // per chunk, A and B copied into contiguous panels: tile column block after block, each block q-major (MT or NT
  // words per word row), so that a register tile streams two contiguous runs
  thread_local Eigen::Matrix<std::int32_t, Eigen::Dynamic, 1> pa, pb;
  if (pa.size() < static_cast<Eigen::Index>(Mp) * kIgemmKc) pa.resize(static_cast<Eigen::Index>(Mp) * kIgemmKc);
  if (pb.size() < static_cast<Eigen::Index>(Np) * kIgemmKc) pb.resize(static_cast<Eigen::Index>(Np) * kIgemmKc);
  for (int q0 = 0; q0 < KW; q0 += kIgemmKc) {
    const int kc = std::min(KW, q0 + kIgemmKc) - q0;
    for (int m0 = 0; m0 < Mp; m0 += MT)
      for (int q = 0; q < kc; ++q)
        std::memcpy(pa.data() + static_cast<std::ptrdiff_t>(m0) * kc + static_cast<std::ptrdiff_t>(q) * MT,
                    A + static_cast<std::ptrdiff_t>(q0 + q) * lda + m0, sizeof(std::int32_t) * MT);
    for (int n0 = 0; n0 < Np; n0 += NT)
      for (int q = 0; q < kc; ++q)
        std::memcpy(pb.data() + static_cast<std::ptrdiff_t>(n0) * kc + static_cast<std::ptrdiff_t>(q) * NT,
                    B + static_cast<std::ptrdiff_t>(q0 + q) * ldb + n0, sizeof(std::int32_t) * NT);
    for (int m0 = 0; m0 < M; m0 += MT)
      for (int n0 = 0; n0 < N; n0 += NT) {
        AVec acc[IGEMM_MV][IGEMM_NB];
        IGEMM_UNROLL
        for (int v = 0; v < IGEMM_MV; ++v)
          IGEMM_UNROLL
          for (int y = 0; y < IGEMM_NB; ++y) acc[v][y] = azero();
        const std::int32_t* ap = pa.data() + static_cast<std::ptrdiff_t>(m0) * kc;
        const std::int32_t* bp = pb.data() + static_cast<std::ptrdiff_t>(n0) * kc;
        for (int q = 0; q < kc; ++q, ap += MT, bp += NT) {
          AVec av[IGEMM_MV];
          IGEMM_UNROLL
          for (int v = 0; v < IGEMM_MV; ++v) av[v] = aload(ap + v * IGEMM_W);
          IGEMM_UNROLL
          for (int y = 0; y < IGEMM_NB; ++y) {
            const AVec bv = abcast(bp[y]);
            IGEMM_UNROLL
            for (int v = 0; v < IGEMM_MV; ++v) acc[v][y] = amadd(acc[v][y], av[v], bv);
          }
        }
        if (m0 + MT <= M && n0 + NT <= N) {
          IGEMM_UNROLL
          for (int y = 0; y < IGEMM_NB; ++y) {
            std::int32_t* o = Out + static_cast<std::ptrdiff_t>(n0 + y) * ldo + m0;
            IGEMM_UNROLL
            for (int v = 0; v < IGEMM_MV; ++v) istore(o + v * IGEMM_W, iadd(iload(o + v * IGEMM_W), ato_int(acc[v][y])));
          }
        } else {  // edge tile (computed on the padding columns): through a buffer, the outputs inside M x N only
          alignas(64) std::int32_t t[MT];
          for (int y = 0; y < IGEMM_NB && n0 + y < N; ++y) {
            for (int v = 0; v < IGEMM_MV; ++v) istore(t + v * IGEMM_W, ato_int(acc[v][y]));
            std::int32_t* o = Out + static_cast<std::ptrdiff_t>(n0 + y) * ldo;
            for (int x = 0; x < MT && m0 + x < M; ++x) o[m0 + x] += t[x];
          }
        }
      }
  }
#if defined(__AVX512VNNI__)
  for (int n = 0; n < N; ++n) {  // A was read as a + 128: take off 128 sum(b)
    std::int32_t cs = 0;
    for (int q = 0; q < KW; ++q) {
      const std::int32_t b = B[static_cast<std::ptrdiff_t>(q) * ldb + n];
      for (int r = 0; r < IGEMM_RPW; ++r) cs += iword_at(b, r);
    }
    std::int32_t* o = Out + static_cast<std::ptrdiff_t>(n) * ldo;
    for (int m = 0; m < M; ++m) o[m] -= 128 * cs;
  }
#endif
#else
  for (int n = 0; n < N; ++n)
    for (int m = 0; m < M; ++m) {
      std::int32_t s = 0;
      for (int q = 0; q < KW; ++q) {
        const std::int32_t a = A[static_cast<std::ptrdiff_t>(q) * lda + m], b = B[static_cast<std::ptrdiff_t>(q) * ldb + n];
        for (int r = 0; r < IGEMM_RPW; ++r) s += iword_at(a, r) * iword_at(b, r);
      }
      Out[m + static_cast<std::ptrdiff_t>(n) * ldo] = s;
    }
#endif
}

// diag(L^-1 X)'s column squared norms: out[j] = |L^-1 X_j|^2 for a lower Cholesky factor L.
template <class LLT, class M>
void inv_norms(const LLT& llt, const M& X, float* out) {
  MatF Y = X;
  llt.matrixL().solveInPlace(Y);
  for (int j = 0; j < Y.cols(); ++j) out[j] = Y.col(j).squaredNorm();
}

// Summary-statistics imputation of one block (z_M = w' z_O, w = (R_OO + delta I)^{-1} R_OM, R = U diag(lam) U'),
// solved in the smallest exact space, with the imputation quality INFO: the null variance of the imputed z
// relative to the SNP's own,
//   INFO_j = w_j' R_OO w_j / R_jj   (0..1; = R_jO (R_OO + delta I)^{-1} R_Oj / R_jj only at delta = 0).
// typed: increasing 0-based rows (nt); missing: the other rows (nm), increasing. Returns the method
// (1 missing-SNP space, 2 eigen space, 3 typed space), 0 when nothing is missing, -1 on error.
int sumstat_block(const float* U, int m, int k, const float* lambda, const int* typed, int nt, const float* z,
                  const int* miss, int nm, float d, float* zout, float* info, char* err) {
  if (nm == 0) return 0;
  MapCM Uf(U, m, k);
  MapCV lam(lambda, k);
  VecF Rjj(nm);
  for (int i = 0; i < nm; ++i) Rjj[i] = (Uf.row(miss[i]).array().square() * lam.transpose().array()).sum();
  const int method = (nm <= nt && nm <= k) ? 1 : (k < nt ? 2 : 3);
  if (method == 1) {
    VecF zf = VecF::Zero(m);
    for (int i = 0; i < nt; ++i) zf[typed[i]] = z[i];
    const VecF dO = Uf.transpose() * zf;
    MatF UM(nm, k);
    for (int i = 0; i < nm; ++i) UM.row(i) = Uf.row(miss[i]);
    const VecF w = lam.array() / (lam.array() + d);
    const VecF rhs = UM * (w.array() * dO.array()).matrix();
    MatF UMW = UM * w.asDiagonal();  // U_M W
    {
      const VecF sw = w.array().sqrt();
      MatF UMs = UM * sw.asDiagonal();
      MatF S = MatF::Identity(nm, nm);
      S.noalias() -= UMs * UMs.transpose();
      UMs.resize(0, 0);
      Eigen::LLT<Eigen::Ref<MatF>, Eigen::Lower> llt(S);
      if (llt.info() != Eigen::Success) { set_err(err, "Cholesky failed (missing-SNP system)"); return -1; }
      const VecF sol = llt.solve(rhs);
      for (int i = 0; i < nm; ++i) zout[i] = sol[i];
      // S = delta (R + delta I)^{-1}_MM, so R_MO (R_OO + delta I)^{-1} R_OM = R_MM + delta I - delta S^{-1} (= q),
      // and w = (R_OO + delta I)^{-1} R_OM = U_O W U_M' S^{-1}, so with G = S^{-1} U_M W and U_O' U_O = I - U_M' U_M:
      // |w_j|^2 = |G_j.|^2 - |U_M G_j.'|^2 and w_j' R_OO w_j = q_j - delta |w_j|^2.
      VecF sinv(nm);
      inv_norms(llt, MatF::Identity(nm, nm), sinv.data());
      const MatF G = llt.solve(UMW);
      const MatF P = UM * G.transpose();
      for (int i = 0; i < nm; ++i)
        info[i] = Rjj[i] + d - d * sinv[i] - d * (G.row(i).squaredNorm() - P.col(i).squaredNorm());
    }
  } else {
    MatF UO(nt, k);
    VecF zo(nt);
    for (int i = 0; i < nt; ++i) { UO.row(i) = Uf.row(typed[i]); zo[i] = z[i]; }
    MatF UMt(k, nm);  // U_M'
    for (int i = 0; i < nm; ++i) UMt.col(i) = Uf.row(miss[i]).transpose();
    VecF c;
    if (method == 2) {
      const VecF sl = lam.array().sqrt();
      for (int j = 0; j < k; ++j) UO.col(j) *= sl[j];
      MatF S = (UO.transpose() * UO) / d;
      S.diagonal().array() += 1.0f;
      Eigen::LLT<Eigen::Ref<MatF>, Eigen::Lower> llt(S);
      if (llt.info() != Eigen::Success) { set_err(err, "Cholesky failed (eigen-space system)"); return -1; }
      const VecF a = llt.solve((UO.transpose() * zo) / d);
      c = sl.array() * a.array();
      // R_Oj = UO_s v_j with v_j = lam^{1/2} u_j and w_j = UO_s K^{-1} v_j, K = delta S: w_j' R_OO w_j =
      // |UO_s' UO_s K^{-1} v_j|^2 = |v_j - S^{-1} v_j|^2.
      const MatF V = sl.asDiagonal() * UMt;
      const MatF T = llt.solve(V);
      for (int i = 0; i < nm; ++i) info[i] = (V.col(i) - T.col(i)).squaredNorm();
    } else {
      MatF R = UO * lam.asDiagonal() * UO.transpose();
      R.diagonal().array() += d;
      Eigen::LLT<Eigen::Ref<MatF>, Eigen::Lower> llt(R);
      if (llt.info() != Eigen::Success) { set_err(err, "Cholesky failed (typed system)"); return -1; }
      const VecF s = llt.solve(zo);
      c = lam.array() * (UO.transpose() * s).array();
      // w_j = A^{-1} R_Oj, A = R_OO + delta I = L L': w_j' R_OO w_j = |L^{-1} R_Oj|^2 - delta |w_j|^2.
      MatF Y = UO * (lam.asDiagonal() * UMt);  // R_OM
      llt.matrixL().solveInPlace(Y);
      for (int i = 0; i < nm; ++i) info[i] = Y.col(i).squaredNorm();
      llt.matrixU().solveInPlace(Y);
      for (int i = 0; i < nm; ++i) info[i] -= d * Y.col(i).squaredNorm();
    }
    for (int i = 0; i < nm; ++i) zout[i] = Uf.row(miss[i]).dot(c);
  }
  for (int i = 0; i < nm; ++i) {
    float r = Rjj[i] > 0 ? info[i] / Rjj[i] : 0.0f;
    info[i] = r < 0 ? 0.0f : (r > 1 ? 1.0f : r);
  }
  return method;
}

constexpr double kFlipSlack = 1.001;  // widens the screening bound of flip_block: U'U = I holds to the int16 rounding of U

// Flip check of one block: the typed SNPs whose z has the sign opposite to its prediction from the other typed SNPs
// of the block, far outside the error of that prediction. R = U diag(lam) U' (U'U = I), O the typed rows, M the
// others, Q = (R_OO + delta I)^{-1}. The leave-one-out prediction of every typed SNP comes from Q at once:
//   z_j - zhat_j = (Q z)_j / Q_jj,   var(z_j - zhat_j) = 1 / Q_jj,   t_j = (Q z)_j / Q_jj^{1/2}.
// A SNP is a candidate when z_j zhat_j < 0, |t_j| > t_min and |z_j| > z_min. One candidate is dropped at a time,
// the one of largest |t| (a flipped SNP bends the prediction of its neighbours), and Q is then that of the typed
// SNPs left: Q <- Q - q_j q_j' / Q_jj off row and column j, so with c = q_j / Q_jj^{1/2}:
//   Q z <- Q z - c (Q z)_j / Q_jj^{1/2},   diag(Q) <- diag(Q) - c^2.
// The column q_j of the current Q is its column in the first Q less the c of the SNPs dropped before, c c_j each.
//
// Q is never formed and no nt-sized system is solved: Q = (I - U_O B U_O') / delta for a k x k operator B, in
// the cheaper of two exact spaces (as sumstat_block), W = diag(lam / (lam + delta)):
//   missing-SNP space (few untyped rows): S = I - U_M W U_M' = L L' (the system of the imputation),
//     B = W + W U_M' S^{-1} U_M W;
//   eigen space: V = U_O diag(lam^{1/2}), V'V + delta I = L L', B = diag(lam^{1/2}) (L L')^{-1} diag(lam^{1/2}).
// Q z = (z - U_O B U_O'z) / delta costs two products with U. Q_jj = (1 - u_j'B u_j) / delta costs one product
// with U_M and one solve with L per SNP, and is taken only for the SNPs that pass a screen from Q z alone: since
// 1 / Q_jj <= R_jj + delta, a candidate has z_j (Qz)_j > 0, |(Qz)_j| (R_jj + delta) > |z_j| and
// |(Qz)_j| (R_jj + delta)^{1/2} > t_min. At most max_drop SNPs are dropped.
// order (nt): 0 for a SNP kept, else its rank among the dropped (1 = first). zhat, t (nt): of a dropped SNP when it
// was dropped (0 for a SNP kept). Returns the number dropped, -1 on error.
int flip_block(const float* U, int m, int k, const float* lambda, const int* typed, int nt, const float* z, float d,
               float t_min, float z_min, int max_drop, int* order, float* zhat, float* t, char* err) {
  for (int i = 0; i < nt; ++i) { order[i] = 0; zhat[i] = 0.0f; t[i] = 0.0f; }
  if (nt < 2) return 0;
  MapCM Uf(U, m, k);
  MapCV lam(lambda, k);
  const int nm = m - nt;
  const VecF w = lam.array() / (lam.array() + d);
  const VecF sl = lam.array().sqrt();
  const double M = nm, K = k, T = nt;
  const bool miss_space = M * M * K / 2 + M * M * M / 3 <= T * K * K + K * K * K / 3;
  MatF UM;  // missing-SNP space: U_M (nm x k)
  MatF S;   // the factor L of the system of the space taken, in the lower triangle
  if (miss_space) {
    if (nm > 0) {
      UM.resize(nm, k);
      for (int i = 0, j = 0, r = 0; r < m; ++r) {
        if (j < nt && typed[j] == r) ++j;
        else UM.row(i++) = Uf.row(r);
      }
      const VecF sw = w.array().sqrt();
      const MatF UMs = UM * sw.asDiagonal();
      S = MatF::Zero(nm, nm);
      S.selfadjointView<Eigen::Lower>().rankUpdate(UMs, -1.0f);
      S.diagonal().array() += 1.0f;
      Eigen::LLT<Eigen::Ref<MatF>, Eigen::Lower> llt(S);
      if (llt.info() != Eigen::Success) { set_err(err, "Cholesky failed (missing-SNP system)"); return -1; }
    }
  } else {
    MatF V(nt, k);
    for (int i = 0; i < nt; ++i) V.row(i) = Uf.row(typed[i]);
    for (int j = 0; j < k; ++j) V.col(j) *= sl[j];
    Eigen::MatrixXd Sd = Eigen::MatrixXd::Zero(k, k);
    Sd.selfadjointView<Eigen::Lower>().rankUpdate(V.transpose().cast<double>());
    Sd.diagonal().array() += d;
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>, Eigen::Lower> llt(Sd);
    if (llt.info() != Eigen::Success) { set_err(err, "Cholesky failed (eigen-space system)"); return -1; }
    S = Sd.cast<float>();
  }
  const MatF& Sc = S;
  const auto L = Sc.triangularView<Eigen::Lower>();
  const auto applyB = [&](const VecF& u) -> VecF {  // B u
    if (miss_space) {
      VecF r = w.cwiseProduct(u);
      if (nm > 0) {
        VecF x = UM * r;
        L.solveInPlace(x);
        L.transpose().solveInPlace(x);
        r.noalias() += w.cwiseProduct(UM.transpose() * x);
      }
      return r;
    }
    VecF v = sl.cwiseProduct(u);
    L.solveInPlace(v);
    L.transpose().solveInPlace(v);
    return sl.cwiseProduct(v);
  };
  const auto quadB = [&](int i) -> double {  // u_i' B u_i, u_i the row of U of typed SNP i
    const VecF u = Uf.row(typed[i]).transpose();
    if (miss_space) {
      const VecF wu = w.cwiseProduct(u);
      double s = wu.cast<double>().dot(u.cast<double>());
      if (nm > 0) {
        VecF x = UM * wu;
        L.solveInPlace(x);
        s += x.cast<double>().squaredNorm();
      }
      return s;
    }
    VecF v = sl.cwiseProduct(u);
    L.solveInPlace(v);
    return v.cast<double>().squaredNorm();
  };
  VecF zo(nt);
  Eigen::VectorXd g(nt), bound(nt), q0(nt), csum = Eigen::VectorXd::Zero(nt);
  {
    VecF zf = VecF::Zero(m);  // z on the typed rows, 0 on the others: U'zf = U_O'z
    for (int i = 0; i < nt; ++i) { zo[i] = z[i]; zf[typed[i]] = z[i]; }
    const VecF UBb = Uf * applyB(Uf.transpose() * zf);
    const VecF rjj = Uf.array().square().matrix() * lam;
    for (int i = 0; i < nt; ++i) {
      const int r = typed[i];
      g[i] = (static_cast<double>(zo[i]) - UBb[r]) / d;
      bound[i] = kFlipSlack * (static_cast<double>(rjj[r]) + d);  // >= 1 / Q_ii, of the first Q and of every later one
      q0[i] = -1;                                                  // Q_ii of the first Q, taken when first needed
    }
  }
  MatF C(nt, 0);  // the c of the SNPs dropped, one column each
  int nd = 0;
  while (nd < max_drop) {
    int best = -1;
    double bt = t_min, bz = 0;
    for (int i = 0; i < nt; ++i) {
      const double zi = zo[i], gi = g[i], ag = std::abs(gi);
      if (order[i] || !(std::abs(zi) > z_min) || !(zi * gi > 0)) continue;
      if (!(ag * bound[i] > std::abs(zi)) || !(ag * std::sqrt(bound[i]) > std::abs(bt))) continue;
      if (q0[i] < 0) q0[i] = (1.0 - quadB(i)) / d;
      const double q = q0[i] - csum[i];
      if (!(q > 0)) continue;
      const double zh = zi - gi / q, ti = gi / std::sqrt(q);
      if (zi * zh < 0 && std::abs(ti) > std::abs(bt)) { best = i; bt = ti; bz = zh; }
    }
    if (best < 0) break;
    order[best] = ++nd;
    zhat[best] = static_cast<float>(bz);
    t[best] = static_cast<float>(bt);
    const VecF Ub = Uf * applyB(Uf.row(typed[best]).transpose());
    VecF q(nt);
    for (int i = 0; i < nt; ++i) q[i] = -Ub[typed[i]] / d;
    q[best] += 1.0f / d;
    if (nd > 1) q.noalias() -= C * C.row(best).transpose();
    const double qjj = q[best];
    if (!(qjj > 0)) { set_err(err, "the diagonal of Q is not positive"); return -1; }
    const VecF c = q / static_cast<float>(std::sqrt(qjj));
    const double gj = g[best] / std::sqrt(qjj);
    for (int i = 0; i < nt; ++i) { g[i] -= c[i] * gj; csum[i] += static_cast<double>(c[i]) * c[i]; }
    C.conservativeResize(Eigen::NoChange, nd);
    C.col(nd - 1) = c;
  }
  return nd;
}

// Conditional weights of one block: the effects B_M of the panel rows the target lacks, predicted from the rows O
// that receive weight (target rows without a weight of their own; R = U diag(lam) U', A = R + d I):
//   Delta_O = (R_OO + d I)^{-1} R_OM B_M,   lost_c = B_M' (R_MM - R_MO (R_OO + d I)^{-1} R_OM) B_M (column c),
//   lost0_c = B_M' R_MM B_M (the variance lost without the move), total_c = b' R b with b = B_M + Bk on the rows
//   outside O (Bk: the weights kept as they are, on target rows that have one; they enter only total).
// M is every row outside O: Bk and B are zero on rows that carry no such weight.
// Everything is on the standardized scale. Solved in the smallest exact space; with W = diag(lam / (lam + d))
// and t = U_M' B_M (k x q), Delta_O = U_O c for a k x q matrix c:
//   1 missing-SNP space (nm <= no, nm <= k): S = I - U_M W U_M' = d (A^{-1})_MM, s = S^{-1} B_M,
//     c = W U_M' s, lost = d (B_M' s - B_M' B_M)   (A_MM - A_MO A_OO^{-1} A_OM = d S^{-1});
//   2 eigen space (k < no): H = U_O' U_O, K = d I + L^{1/2} H L^{1/2} (k x k), c = L^{1/2} K^{-1} L^{1/2} t,
//     lost = t' L t - t' L H c;
//   3 typed space: A_OO = U_O L U_O' + d I (no x no), x = U_O L t, Delta_O = A_OO^{-1} x, lost = t' L t - x' Delta_O.
// Route 1 uses (R + d I)^{-1} = (I - U W U') / d, exact for orthonormal U: on the int16 plink4r layout it is accurate
// to the quantisation (relative error ~1e-3 at d = 0.01, growing as d falls); routes 2 and 3 use U as stored.
// The small systems are double (a small d makes S and K ill-conditioned in float). U stays float; rows of U_O are
// taken in slices of `slice` rows, so no no x k double copy is made.
// obs, miss: increasing 0-based eigen rows (no, nm; together every row of the block); B, Bk: nm x q (column-major);
// slice: rows of U_O per double slice. Writes dout (no x q), lost, lost0, total (q each). Returns the method, 0 when
// nm == 0 or no == 0 (dout = 0, lost = lost0), -1 on error.
int cond_weight_block(const float* U, int m, int k, const float* lambda, const int* obs, int no, const int* miss,
                      int nm, const double* B, const double* Bk, int q, double d, int slice, double* dout,
                      double* lost, double* lost0, double* total, char* err) {
  using MatD = Eigen::MatrixXd;
  using VecD = Eigen::VectorXd;
  using MapCMD = Eigen::Map<const MatD>;
  if (slice < 1) slice = 1;
  if (!(d > 0)) { set_err(err, "delta must be > 0"); return -1; }
  MapCM Uf(U, m, k);
  const VecD lam = MapCV(lambda, k).cast<double>();
  Eigen::Map<MatD> D(dout, no, q);
  D.setZero();
  MapCMD Bm(B, nm, q), Bkm(Bk, nm, q);
  // U_O c (no x q), by row slices of U_O
  auto uo = [&](const MatD& c) {
    for (int r0 = 0; r0 < no; r0 += slice) {
      const int nr = std::min(slice, no - r0);
      MatD Us(nr, k);
      for (int i = 0; i < nr; ++i) Us.row(i) = Uf.row(obs[r0 + i]).cast<double>();
      D.middleRows(r0, nr).noalias() = Us * c;
    }
  };
  MatD UM(nm, k);
  for (int i = 0; i < nm; ++i) UM.row(i) = Uf.row(miss[i]).cast<double>();
  const MatD t = UM.transpose() * Bm;  // k x q
  const MatD tl = lam.asDiagonal() * t;
  const MatD tf = t + UM.transpose() * Bkm;
  for (int c = 0; c < q; ++c) {
    total[c] = (tf.col(c).array().square() * lam.array()).sum();
    lost0[c] = t.col(c).dot(tl.col(c));  // B_M' R_MM B_M
    lost[c] = lost0[c];
  }
  if (nm == 0 || no == 0) return 0;
  const int method = (nm <= no && nm <= k) ? 1 : (k < no ? 2 : 3);
  if (method == 1) {
    const VecD w = lam.array() / (lam.array() + d);
    MatD S = MatD::Identity(nm, nm);
    S.noalias() -= UM * w.asDiagonal() * UM.transpose();
    Eigen::LLT<MatD> llt(S);
    if (llt.info() != Eigen::Success) { set_err(err, "Cholesky failed (missing-SNP system)"); return -1; }
    const MatD s = llt.solve(MatD(Bm));
    const MatD c = w.asDiagonal() * (UM.transpose() * s);
    uo(c);
    for (int j = 0; j < q; ++j) lost[j] = d * (Bm.col(j).dot(s.col(j)) - Bm.col(j).squaredNorm());
  } else if (method == 2) {
    MatD H = MatD::Zero(k, k);
    for (int r0 = 0; r0 < no; r0 += slice) {
      const int nr = std::min(slice, no - r0);
      MatD Us(nr, k);
      for (int i = 0; i < nr; ++i) Us.row(i) = Uf.row(obs[r0 + i]).cast<double>();
      H.selfadjointView<Eigen::Lower>().rankUpdate(Us.transpose());
    }
    H.triangularView<Eigen::StrictlyUpper>() = H.transpose();
    const VecD sl = lam.array().sqrt();
    MatD K = sl.asDiagonal() * H * sl.asDiagonal();
    K.diagonal().array() += d;
    Eigen::LLT<MatD> llt(K);
    if (llt.info() != Eigen::Success) { set_err(err, "Cholesky failed (eigen-space system)"); return -1; }
    const MatD c = sl.asDiagonal() * llt.solve(sl.asDiagonal() * t);
    const MatD Htl = H * tl;
    uo(c);
    for (int j = 0; j < q; ++j) lost[j] -= Htl.col(j).dot(c.col(j));
  } else {
    MatD UO(no, k);
    for (int i = 0; i < no; ++i) UO.row(i) = Uf.row(obs[i]).cast<double>();
    MatD A = UO * lam.asDiagonal() * UO.transpose();
    A.diagonal().array() += d;
    Eigen::LLT<MatD> llt(A);
    if (llt.info() != Eigen::Success) { set_err(err, "Cholesky failed (typed system)"); return -1; }
    const MatD x = UO * tl;
    D = llt.solve(x);
    for (int j = 0; j < q; ++j) lost[j] -= x.col(j).dot(D.col(j));
  }
  return method;
}

// sum_l col[l] * (het_l + 2 hom_l): bit b of byte q of het / hom is row 8q + b. Per ISA copy: 16 lanes under
// AVX-512 (two bytes as a lane mask), 8 under AVX2 (one byte expanded to lane masks), else scalar. Several
// independent accumulators (het and hom apart) so the loop is not bound by the latency of one add chain.
float plane_dot(const float* col, const unsigned char* het, const unsigned char* hom, int nbyte) {
#if defined(__AVX512F__)
  __m512 h0 = _mm512_setzero_ps(), h1 = h0, h2 = h0, h3 = h0, o0 = h0, o1 = h0, o2 = h0, o3 = h0;
  const int nq = nbyte / 2;
  int q = 0;
  for (; q + 4 <= nq; q += 4) {  // 64 rows: 8 bytes of each plane
    std::uint64_t hb, ob;
    std::memcpy(&hb, het + 2 * q, 8); std::memcpy(&ob, hom + 2 * q, 8);
    const float* c = col + 16 * q;
    h0 = _mm512_mask_add_ps(h0, static_cast<__mmask16>(hb), h0, _mm512_loadu_ps(c));
    h1 = _mm512_mask_add_ps(h1, static_cast<__mmask16>(hb >> 16), h1, _mm512_loadu_ps(c + 16));
    h2 = _mm512_mask_add_ps(h2, static_cast<__mmask16>(hb >> 32), h2, _mm512_loadu_ps(c + 32));
    h3 = _mm512_mask_add_ps(h3, static_cast<__mmask16>(hb >> 48), h3, _mm512_loadu_ps(c + 48));
    o0 = _mm512_mask_add_ps(o0, static_cast<__mmask16>(ob), o0, _mm512_loadu_ps(c));
    o1 = _mm512_mask_add_ps(o1, static_cast<__mmask16>(ob >> 16), o1, _mm512_loadu_ps(c + 16));
    o2 = _mm512_mask_add_ps(o2, static_cast<__mmask16>(ob >> 32), o2, _mm512_loadu_ps(c + 32));
    o3 = _mm512_mask_add_ps(o3, static_cast<__mmask16>(ob >> 48), o3, _mm512_loadu_ps(c + 48));
  }
  for (; q < nq; ++q) {
    unsigned short h16, o16;
    std::memcpy(&h16, het + 2 * q, 2); std::memcpy(&o16, hom + 2 * q, 2);
    const __m512 c = _mm512_loadu_ps(col + 16 * q);
    h0 = _mm512_mask_add_ps(h0, h16, h0, c);
    o0 = _mm512_mask_add_ps(o0, o16, o0, c);
  }
  const __m512 h = _mm512_add_ps(_mm512_add_ps(h0, h1), _mm512_add_ps(h2, h3));
  const __m512 o = _mm512_add_ps(_mm512_add_ps(o0, o1), _mm512_add_ps(o2, o3));
  return _mm512_reduce_add_ps(_mm512_add_ps(h, _mm512_add_ps(o, o)));
#elif defined(__AVX2__)
  const __m256i bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  auto lanes = [&](unsigned char b) {
    return _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(b), bits), bits));
  };
  __m256 h0 = _mm256_setzero_ps(), h1 = h0, o0 = h0, o1 = h0;
  int q = 0;
  for (; q + 2 <= nbyte; q += 2) {
    const __m256 c0 = _mm256_loadu_ps(col + 8 * q), c1 = _mm256_loadu_ps(col + 8 * q + 8);
    h0 = _mm256_add_ps(h0, _mm256_and_ps(c0, lanes(het[q])));
    h1 = _mm256_add_ps(h1, _mm256_and_ps(c1, lanes(het[q + 1])));
    o0 = _mm256_add_ps(o0, _mm256_and_ps(c0, lanes(hom[q])));
    o1 = _mm256_add_ps(o1, _mm256_and_ps(c1, lanes(hom[q + 1])));
  }
  for (; q < nbyte; ++q) {
    const __m256 c = _mm256_loadu_ps(col + 8 * q);
    h0 = _mm256_add_ps(h0, _mm256_and_ps(c, lanes(het[q])));
    o0 = _mm256_add_ps(o0, _mm256_and_ps(c, lanes(hom[q])));
  }
  const __m256 hs = _mm256_add_ps(h0, h1), os = _mm256_add_ps(o0, o1);
  const __m256 acc = _mm256_add_ps(hs, _mm256_add_ps(os, os));
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
  s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
#else
  float acc = 0;
  for (int q = 0; q < nbyte; ++q) {
    const unsigned char h = het[q], o = hom[q];
    if ((h | o) == 0) continue;
    for (int b = 0; b < 8; ++b) acc += col[8 * q + b] * static_cast<float>(((h >> b) & 1) + 2 * ((o >> b) & 1));
  }
  return acc;
#endif
}

}  // namespace

#define PLINK4R_LA_TABLE PLINK4R_CAT(plink4r_la_, PLINK4R_LA_ISA)
#define PLINK4R_STR2(x) #x
#define PLINK4R_STR(x) PLINK4R_STR2(x)
extern const plink4r::LaFns PLINK4R_LA_TABLE;
const plink4r::LaFns PLINK4R_LA_TABLE = {build_C, build_C_chainD, PLINK4R_LA_CHAINL, sgemm_nn, sumstat_block, flip_block, cond_weight_block, plane_dot, dgemm_tn, igemm_pack, igemm_tn, IGEMM_RPW, kIgemmFracXtx, kIgemmFracXty, PLINK4R_STR(PLINK4R_LA_ISA)};
