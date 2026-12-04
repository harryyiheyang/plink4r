// kernels stored in int16 (kern16.hpp), built by int16 x int16 products with float32 accumulation (i16.hpp), as PartitionPRS
// (2026-12-04) [PI: "隔壁更新了工具：cpu是int16-->fp32，我们跟着"].
// Middle layer: the single-trait additive model of one LD block (its fit: fit_strat_mcp.hpp, MCP penalty). Per SNP j the effect variance is
//   s_j = v_0 + sum_k A_jk v_k,   v_0 > 0 (baseline, every SNP), v_k >= 0 (annotation k, A_jk >= 0),
// annotations not centred; per block w ~ N(0, V), V = Y diag(s) Y' + e I = v_0 F_0 + sum_k v_k F_k + e I with the
// parameter-free kernels F_0 = Y Y', F_k = Y diag(A_k) Y' built once (add_kernels). theta = [v_0, v_1..v_K, e].
#ifndef GCORREML_ADD_TERMS_HPP
#define GCORREML_ADD_TERMS_HPP

#include <immintrin.h>
#include <cmath>
#include <limits>
#include <omp.h>
#include <vector>
#include "linalg.hpp"
#include "y16.hpp"
#include "kern16.hpp"

extern "C" {
void spotrf_(const char* uplo, const int* n, float* a, const int* lda, int* info);
void spotri_(const char* uplo, const int* n, float* a, const int* lda, int* info);
int strsm_(const char* side, const char* uplo, const char* transa, const char* diag, const int* m, const int* n,
            const float* alpha, const float* a, const int* lda, float* b, const int* ldb);
int strsv_(const char* uplo, const char* trans, const char* diag, const int* n, const float* a, const int* lda,
            float* x, const int* incx);
}

namespace gcorreml {

struct AddBlock {
  Y16 Y;                                // k x m, 16-bit (dropped once the kernels are built)
  VectorXd w;                           // k whitened scores
  std::vector<std::vector<int>> idx;    // per annotation: SNPs with A_jk > 0
  std::vector<std::vector<float>> val;  // their A_jk
  // the kernels [PI: "我们这里预存不久好了嘛？"]: V = v_0 F_0 + sum_c v_c F_c + e I, F_0 = Y Y',
  // F_c = Y diag(A_c) Y' (k x k), parameter-free, built once (add_kernels); F_c is kept dense (SymI16, int16 with a
  // scale per row and column, lower triangle) when annotation c has at least dense_min SNPs in the block, otherwise as
  // its factor G_c = Y[:, S_c] diag(sqrt A_c) (ColsI16, k x |S_c|, F_c = G_c G_c') [PI: "批准下三角"; "反复用的矩阵一律存
  // int16，int16 乘 int16、float32 累加，不用 FP16"]
  SymI16 F0;
  std::vector<SymI16> Fd;               // per annotation (empty when kept as a factor)
  // the dense kernels as used by the fit (make_packr, after reading): one scaling r shared by the block
  // (r_l = sqrt(F0_ll)), F_lj = r_l r_j g_j q_lj, lower triangle packed by columns (SymI16::off), one scale g_j per
  // column; F0 / Fd (as read, SymI16) are emptied then [PI: "同意更新"]
  struct PackR { int k = 0; std::vector<float> g; std::vector<std::int16_t> q; };
  std::vector<float> r;
  PackR F0r;
  std::vector<PackR> Fdr;
  std::vector<ColsI16> Gc;              // per annotation (empty when kept dense)
};

// F = P P' of the rows of P (r x n, row-major int16 with row scales) as a SymI16: F(l, j) = s_l s_j P_l . P_j
inline SymI16 gram_rows(const RowsI16& P) {
  const int r = P.r, n = P.c;
  std::vector<float> diag(r);
  for (int l = 0; l < r; ++l) diag[l] = P.s[l] * P.s[l] * gcorreml::dot_i16(P.row(l), P.row(l), n);
  return SymI16::build(r, diag.data(), [&](int j, float* col) {
    gcorreml::dot_rows_i16(P.row(j), P.q.data(), (std::size_t)n, j, r, n, col);
    for (int l = j; l < r; ++l) col[l - j] *= P.s[l] * P.s[j];
  });
}

// Builds the kernels of a block from its Y and drops Y. dense_min: see AddBlock.
inline void add_kernels(AddBlock& bd, int dense_min) {
  const int k = bd.Y.k, m = bd.Y.m, K = static_cast<int>(bd.idx.size());
  gcorreml::clamp16(bd.Y.q.data(), bd.Y.q.size());
  RowsI16 Y;  // Y itself: row c = eigenvector c over the SNPs (q[j + m c]), scale f_c
  Y.r = k; Y.c = m; Y.s = bd.Y.f; Y.q = std::move(bd.Y.q);
  bd.F0 = gram_rows(Y);
  bd.Fd.assign(K, SymI16());
  bd.Gc.assign(K, ColsI16());
  std::vector<float> buf;
  for (int c = 0; c < K; ++c) {
    const int nc = static_cast<int>(bd.idx[c].size());
    if (nc == 0) continue;
    if (nc >= dense_min) {  // G = Y[:, S] diag(sqrt a) by rows (requantised per row unless every a is 1)
      bool unit = true;
      for (float a : bd.val[c]) unit = unit && a == 1.0f;
      RowsI16 G;
      G.r = k; G.c = nc; G.s.resize(k); G.q.resize(static_cast<std::size_t>(k) * nc);
      buf.resize(nc);
      for (int l = 0; l < k; ++l) {
        const std::int16_t* yl = Y.row(l);
        std::int16_t* gl = G.q.data() + static_cast<std::size_t>(nc) * l;
        if (unit) {
          for (int t = 0; t < nc; ++t) gl[t] = yl[bd.idx[c][t]];
          G.s[l] = Y.s[l];
        } else {
          for (int t = 0; t < nc; ++t) buf[t] = Y.s[l] * std::sqrt(bd.val[c][t]) * static_cast<float>(yl[bd.idx[c][t]]);
          G.s[l] = gcorreml::quant16(buf.data(), nc, gl);
        }
      }
      bd.Fd[c] = gram_rows(G);
    } else {  // the factor by columns, one column (SNP) at a time
      ColsI16& G = bd.Gc[c];
      G.r = k; G.c = nc; G.s.resize(nc); G.q.resize(static_cast<std::size_t>(k) * nc);
      buf.resize(k);
      for (int t = 0; t < nc; ++t) {
        const int j = bd.idx[c][t];
        const float sa = std::sqrt(bd.val[c][t]);
        for (int l = 0; l < k; ++l) buf[l] = sa * Y.s[l] * static_cast<float>(Y.q[static_cast<std::size_t>(m) * l + j]);
        G.s[t] = gcorreml::quant16(buf.data(), k, G.q.data() + static_cast<std::size_t>(k) * t);
      }
    }
  }
  bd.Y = Y16();
}

// a SymI16 F as PackR with the block's r
inline AddBlock::PackR to_packr(const SymI16& F, const std::vector<float>& r) {
  AddBlock::PackR G;
  const int k = F.n;
  G.k = k; G.g.resize(k); G.q.resize(static_cast<std::size_t>(k) * (k + 1) / 2);
  std::vector<float> col(k);
  for (int j = 0; j < k; ++j) {
    const std::size_t o = SymI16::off(k, j);
    const int len = k - j;
    for (int l = 0; l < len; ++l) col[l] = F.at(o + l, j + l, j) / (r[j + l] * r[j]);
    G.g[j] = quant16(col.data(), len, G.q.data() + o);
  }
  return G;
}
inline void make_packr(AddBlock& bd) {
  const int k = bd.F0.n;
  bd.r.resize(k);
  for (int l = 0; l < k; ++l) bd.r[l] = std::sqrt(std::max(bd.F0.at(SymI16::off(k, l), l, l), 1e-30f));
  bd.F0r = to_packr(bd.F0, bd.r); bd.F0 = SymI16();
  bd.Fdr.assign(bd.Fd.size(), AddBlock::PackR());
  for (std::size_t c = 0; c < bd.Fd.size(); ++c)
    if (!bd.Fd[c].empty()) { bd.Fdr[c] = to_packr(bd.Fd[c], bd.r); bd.Fd[c] = SymI16(); }
}
// z[i] += a qa[i] + b qb[i] (i < n), int16 x int16 pairs (pmaddwd) into float32
inline void axpy2_i16(const std::int16_t* qa, const std::int16_t* qb, std::int16_t a, std::int16_t b, int n, float* z) {
  int i = 0;
#if defined(__AVX2__)
  const __m256i ab = _mm256_set1_epi32(static_cast<std::int32_t>(static_cast<std::uint16_t>(a)) |
                                       (static_cast<std::int32_t>(static_cast<std::uint16_t>(b)) << 16));
  for (; i + 16 <= n; i += 16) {
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qa + i));
    const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb + i));
    const __m256 lo = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_unpacklo_epi16(x, y), ab));  // rows 0-3, 8-11
    const __m256 hi = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_unpackhi_epi16(x, y), ab));  // rows 4-7, 12-15
    _mm256_storeu_ps(z + i, _mm256_add_ps(_mm256_loadu_ps(z + i), _mm256_permute2f128_ps(lo, hi, 0x20)));
    _mm256_storeu_ps(z + i + 8, _mm256_add_ps(_mm256_loadu_ps(z + i + 8), _mm256_permute2f128_ps(lo, hi, 0x31)));
  }
#endif
  for (; i < n; ++i) z[i] += static_cast<float>(static_cast<std::int32_t>(qa[i]) * a + static_cast<std::int32_t>(qb[i]) * b);
}

namespace detail {

struct AddTerms {
  double ll = 0;
  VectorXd sc;  // K + 2
  MatrixXd I;   // (K + 2) x (K + 2), average information
  double t_fac = 0, t_all = 0;  // seconds: Cholesky + inverse, the whole block
};

// One block at theta from the kernels: V = v_0 F_0 + sum_c v_c F_c + e I; one Cholesky L and V^{-1}; t = V^{-1} w.
//   log L = -1/2 (log det V + w' t);  score_x = -1/2 (tr(V^{-1} F_x) - t' F_x t)  (F_e = I);
//   average information AI = R'R / 2, R_x = L^{-1} F_x t [PI: "用平均Fishering"].
// Per pass: O(k^3) for L and V^{-1} plus O(k^2) per dense kernel and O(k^2 |S_c|) per factor kernel; no k^2 m term.
// active (optional, one flag per annotation): annotations not flagged (v = 0) get no score and no AI row (zero), the
// saving of a selection fit (fit_strat_mcp.hpp); without it every annotation is computed.
inline AddTerms add_terms(const AddBlock& bd, const VectorXd& th, const std::vector<char>* active = nullptr) {
  const int k = static_cast<int>(bd.w.size()), K = static_cast<int>(bd.Fdr.size()), np = K + 2, ie = K + 1;
  const float onef = 1.f;
  const int inc = 1;
  AddTerms r;
  const double t_in = omp_get_wtime();
  r.sc = VectorXd::Zero(np);
  const double e = th[ie];
  // V (lower triangle used): dense kernels added, factor kernels one column at a time
  MatrixXf V(k, k);
  using FMap = Eigen::Map<Eigen::VectorXf>;
  Eigen::VectorXf col(k);
  // lower triangle of V += a F
  auto add_sym = [&](const AddBlock::PackR& F, float a, bool first) {
    for (int j = 0; j < k; ++j) {
      const int len = k - j;
      const std::int16_t* p = F.q.data() + SymI16::off(k, j);
      const float aj = a * F.g[j] * bd.r[j];
      const float* rr = bd.r.data() + j;
      float* v = V.data() + static_cast<std::size_t>(j) * k + j;
      if (first) for (int l = 0; l < len; ++l) v[l] = aj * rr[l] * static_cast<float>(p[l]);
      else for (int l = 0; l < len; ++l) v[l] += aj * rr[l] * static_cast<float>(p[l]);
    }
  };
  // column t of a ColsI16 into col
  auto fac_col = [&](const ColsI16& G, int t) {
    const std::int16_t* p = G.col(t);
    for (int l = 0; l < k; ++l) col[l] = G.s[t] * static_cast<float>(p[l]);
  };
  add_sym(bd.F0r, static_cast<float>(th[0]), true);
  for (int c = 0; c < K; ++c) {
    const float vc = static_cast<float>(th[1 + c]);
    if (vc == 0.f) continue;
    if (bd.Fdr[c].k > 0) {
      add_sym(bd.Fdr[c], vc, false);
    } else if (bd.Gc[c].cols() > 0) {  // lower triangle of V += v_c g g' for every column g
      for (int t = 0; t < bd.Gc[c].cols(); ++t) {
        fac_col(bd.Gc[c], t);
        for (int j = 0; j < k; ++j) {
          const float a = vc * col[j];
          if (a != 0.f) FMap(V.data() + static_cast<std::size_t>(j) * k + j, k - j) += a * col.segment(j, k - j);
        }
      }
    }
  }
  V.diagonal().array() += static_cast<float>(e);
  int info = 0;
  const double t_f = omp_get_wtime();
  spotrf_("L", &k, V.data(), &k, &info);
  if (info != 0) { r.ll = -std::numeric_limits<double>::infinity(); return r; }
  double logdet = 0;
  for (int i = 0; i < k; ++i) logdet += 2.0 * std::log(static_cast<double>(V(i, i)));
  Eigen::VectorXf a = bd.w.cast<float>();
  strsv_("L", "N", "N", &k, V.data(), &k, a.data(), &inc);   // L^{-1} w
  r.ll = -0.5 * (logdet + a.cast<double>().squaredNorm());
  Eigen::VectorXf t = a;
  strsv_("L", "T", "N", &k, V.data(), &k, t.data(), &inc);   // t = V^{-1} w
  MatrixXf Vi = V;
  spotri_("L", &k, Vi.data(), &k, &info);                      // V^{-1} (lower)
  r.t_fac = omp_get_wtime() - t_f;
  // <V^{-1}, F> over the full symmetric matrices from their lower triangles; F_x t from the lower triangle
  // one sweep over a packed kernel: tr(V^{-1} F) (full symmetric, from the lower triangles) and F t
  // P = R V^{-1} R (lower, packed, one scale per column) and u = R t quantized once per pass;
  // tr(V^{-1} F) = sum_j g_j p_j (2 q_j . P_j - q_jj P_jj) and F t = R (G u): per column j the contiguous part
  // g_j us (q_j . u) and the other half, rows below j, by column pairs (axpy2_i16, v = g o u quantized per kernel)
  std::vector<std::int16_t> Pq(static_cast<std::size_t>(k) * (k + 1) / 2), uq(k), vq(k);
  std::vector<float> ps(k), buf(k), vb(k), zf(k);
  for (int j = 0; j < k; ++j) {
    const int len = k - j;
    for (int l = 0; l < len; ++l) buf[l] = bd.r[j + l] * bd.r[j] * Vi(j + l, j);
    ps[j] = quant16(buf.data(), len, Pq.data() + SymI16::off(k, j));
  }
  for (int l = 0; l < k; ++l) buf[l] = bd.r[l] * t[l];
  const float us = quant16(buf.data(), k, uq.data());
  auto sweep_dense = [&](const AddBlock::PackR& F, double& tr, Eigen::VectorXf& y) {
    double s = 0;
    std::fill(zf.begin(), zf.end(), 0.0f);
    for (int l = 0; l < k; ++l) vb[l] = F.g[l] * us * static_cast<float>(uq[l]);
    const float vs = quant16(vb.data(), k, vq.data());
    for (int j = 0; j < k; ++j) {
      const std::int16_t* qj = F.q.data() + SymI16::off(k, j);
      const std::int16_t* pj = Pq.data() + SymI16::off(k, j);
      const int len = k - j;
      s += static_cast<double>(F.g[j] * ps[j]) *
           (2.0 * dot_i16(qj, pj, len) - static_cast<double>(qj[0]) * static_cast<double>(pj[0]));
      zf[j] += F.g[j] * us * dot_i16(qj, uq.data() + j, len);
    }
    // rows below the diagonal: z_i += sum_{j < i} q_ij v_j, two columns at a time (raw int sums, scaled by vs)
    std::vector<float>& acc = buf;
    std::fill(acc.begin(), acc.end(), 0.0f);
    int j = 0;
    for (; j + 1 < k; j += 2) {
      const std::int16_t* qa = F.q.data() + SymI16::off(k, j);       // column j from row j
      const std::int16_t* qb = F.q.data() + SymI16::off(k, j + 1);   // column j + 1 from row j + 1
      acc[j + 1] += static_cast<float>(static_cast<std::int32_t>(qa[1]) * vq[j]);
      axpy2_i16(qa + 2, qb + 1, vq[j], vq[j + 1], k - j - 2, acc.data() + j + 2);
    }
    for (; j < k; ++j) {
      const std::int16_t* qa = F.q.data() + SymI16::off(k, j);
      for (int l = 1; l < k - j; ++l) acc[j + l] += static_cast<float>(static_cast<std::int32_t>(qa[l]) * vq[j]);
    }
    y.resize(k);
    for (int l = 0; l < k; ++l) y[l] = bd.r[l] * (zf[l] + vs * acc[l]);
    tr = s;
  };
  MatrixXf R(k, np);
  auto term = [&](int x, double tr, const Eigen::VectorXf& Ft) {
    r.sc[x] = -0.5 * (tr - static_cast<double>(t.dot(Ft)));
    R.col(x) = Ft;
  };
  Eigen::VectorXf Ft(k);
  double tr = 0;
  sweep_dense(bd.F0r, tr, Ft);
  term(0, tr, Ft);
  for (int c = 0; c < K; ++c) {
    if (active && !(*active)[c]) {
      r.sc[1 + c] = 0;
      R.col(1 + c).setZero();
    } else if (bd.Fdr[c].k > 0) {
      sweep_dense(bd.Fdr[c], tr, Ft);
      term(1 + c, tr, Ft);
    } else if (bd.Gc[c].cols() > 0) {
      // tr(V^{-1} G G') = sum over columns g of |L^{-1} g|^2; F t = sum_g g (g' t); one column at a time
      double trz = 0;
      Ft.setZero(k);
      for (int u = 0; u < bd.Gc[c].cols(); ++u) {
        fac_col(bd.Gc[c], u);
        Ft += col.dot(t) * col;
        strsv_("L", "N", "N", &k, V.data(), &k, col.data(), &inc);
        trz += static_cast<double>(col.squaredNorm());
      }
      term(1 + c, trz, Ft);
    } else {
      r.sc[1 + c] = 0;
      R.col(1 + c).setZero();
    }
  }
  double trVi = 0;
  for (int i = 0; i < k; ++i) trVi += Vi(i, i);
  term(ie, trVi, t);
  // R_x = L^{-1} F_x t
  strsm_("L", "L", "N", "N", &k, &np, &onef, V.data(), &k, R.data(), &k);
  r.I = 0.5 * (R.transpose() * R).cast<double>();
  r.t_all = omp_get_wtime() - t_in;
  return r;
}

}  // namespace detail
}  // namespace gcorreml
#endif
