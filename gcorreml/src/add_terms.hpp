// Middle layer: the single-trait additive model of one LD block (its fit: fit_strat_mcp.hpp, MCP penalty). Per SNP j the effect variance is
//   s_j = v_0 + sum_k A_jk v_k,   v_0 > 0 (baseline, every SNP), v_k >= 0 (annotation k, A_jk >= 0),
// annotations not centred; per block w ~ N(0, V), V = Y diag(s) Y' + e I = v_0 F_0 + sum_k v_k F_k + e I with the
// parameter-free kernels F_0 = Y Y', F_k = Y diag(A_k) Y' built once (add_kernels). theta = [v_0, v_1..v_K, e].
#ifndef GCORREML_ADD_TERMS_HPP
#define GCORREML_ADD_TERMS_HPP

#include <cmath>
#include <limits>
#include <omp.h>
#include <vector>
#include "linalg.hpp"
#include "y16.hpp"
#include "band16.hpp"

extern "C" {
int ssyrk_(const char* uplo, const char* trans, const int* n, const int* k, const float* alpha, const float* a,
            const int* lda, const float* beta, float* c, const int* ldc);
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
  // F_c = Y diag(A_c) Y' (k x k), parameter-free, built once (add_kernels); F_c is kept as a 16-bit k x k matrix
  // when annotation c has at least dense_min SNPs in the block, otherwise as its factor G_c = Y[:, S_c] diag(sqrt A_c)
  // (k x |S_c|, F_c = G_c G_c'); dense kernels keep their lower triangle only (Sym16) [PI: "批准下三角"]
  Sym16 F0;
  std::vector<Sym16> Fd;                // per annotation (empty when kept as a factor)
  std::vector<MatrixXf> Gc;             // per annotation (empty when kept dense)
};

// Builds the kernels of a block from its Y and drops Y. dense_min: see AddBlock.
inline void add_kernels(AddBlock& bd, int dense_min) {
  const int k = bd.Y.k, K = static_cast<int>(bd.idx.size());
  MatrixXf Y;
  bd.Y.to_float(Y);
  MatrixXf F(k, k);
  F.noalias() = Y * Y.transpose();
  bd.F0 = Sym16::from(F);
  bd.Fd.assign(K, Sym16());
  bd.Gc.assign(K, MatrixXf());
  for (int c = 0; c < K; ++c) {
    const int nc = static_cast<int>(bd.idx[c].size());
    if (nc == 0) continue;
    MatrixXf G(k, nc);
    for (int t = 0; t < nc; ++t) G.col(t) = std::sqrt(bd.val[c][t]) * Y.col(bd.idx[c][t]);
    if (nc >= dense_min) {
      F.noalias() = G * G.transpose();
      bd.Fd[c] = Sym16::from(F);
    } else {
      bd.Gc[c] = std::move(G);
    }
  }
  bd.Y = Y16();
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
  const int k = static_cast<int>(bd.w.size()), K = static_cast<int>(bd.Fd.size()), np = K + 2, ie = K + 1;
  const float onef = 1.f;
  const int inc = 1;
  AddTerms r;
  const double t_in = omp_get_wtime();
  r.sc = VectorXd::Zero(np);
  const double e = th[ie];
  // V (lower triangle used): dense kernels added, factor kernels by syrk
  MatrixXf V(k, k);
  // lower triangle of V += a F (F packed)
  // the column loops go through Eigen maps (half -> float conversion, axpy and dot products vectorised)
  using HalfMap = Eigen::Map<const Eigen::Matrix<Eigen::half, Eigen::Dynamic, 1>>;
  using FMap = Eigen::Map<Eigen::VectorXf>;
  Eigen::VectorXf col(k);
  auto add_sym = [&](const Sym16& F, float a, bool first) {
    const float as = a * F.inv_scale;
    const Eigen::half* p = F.h.data();
    for (int j = 0; j < k; ++j) {
      const int len = k - j;
      FMap v(V.data() + static_cast<std::size_t>(j) * k + j, len);
      col.head(len) = HalfMap(p, len).cast<float>();
      if (first) v = as * col.head(len); else v += as * col.head(len);
      p += len;
    }
  };
  add_sym(bd.F0, static_cast<float>(th[0]), true);
  for (int c = 0; c < K; ++c) {
    const float vc = static_cast<float>(th[1 + c]);
    if (vc == 0.f) continue;
    if (!bd.Fd[c].empty()) {
      add_sym(bd.Fd[c], vc, false);
    } else if (bd.Gc[c].cols() > 0) {
      const int nc = static_cast<int>(bd.Gc[c].cols());
      ssyrk_("L", "N", &k, &nc, &vc, bd.Gc[c].data(), &k, &onef, V.data(), &k);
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
  auto sweep_dense = [&](const Sym16& F, double& tr, Eigen::VectorXf& y) {
    y.setZero(k);
    const Eigen::half* p = F.h.data();
    double s = 0;
    for (int j = 0; j < k; ++j) {
      const int len = k - j;
      col.head(len) = HalfMap(p, len).cast<float>();
      p += len;
      const auto f = col.head(len);
      const Eigen::Map<const Eigen::VectorXf> vi(Vi.data() + static_cast<std::size_t>(j) * k + j, len);
      // column j of the lower triangle: diagonal once, below it twice (symmetry)
      const float sj = f.dot(vi) - 0.5f * f[0] * vi[0];
      y.segment(j + 1, len - 1) += t[j] * f.tail(len - 1);
      y[j] += f.dot(t.segment(j, len));
      s += static_cast<double>(sj);
    }
    tr = 2.0 * s * F.inv_scale;
    y *= F.inv_scale;
  };
  MatrixXf R(k, np);
  auto term = [&](int x, double tr, const Eigen::VectorXf& Ft) {
    r.sc[x] = -0.5 * (tr - static_cast<double>(t.dot(Ft)));
    R.col(x) = Ft;
  };
  Eigen::VectorXf Ft(k);
  double tr = 0;
  sweep_dense(bd.F0, tr, Ft);
  term(0, tr, Ft);
  for (int c = 0; c < K; ++c) {
    if (active && !(*active)[c]) {
      r.sc[1 + c] = 0;
      R.col(1 + c).setZero();
    } else if (!bd.Fd[c].empty()) {
      sweep_dense(bd.Fd[c], tr, Ft);
      term(1 + c, tr, Ft);
    } else if (bd.Gc[c].cols() > 0) {
      // tr(V^{-1} G G') = |L^{-1} G|_F^2; F t = G (G' t)
      MatrixXf Z = bd.Gc[c];
      const int nc = static_cast<int>(Z.cols());
      strsm_("L", "L", "N", "N", &k, &nc, &onef, V.data(), &k, Z.data(), &k);
      term(1 + c, static_cast<double>(Z.cast<double>().squaredNorm()), bd.Gc[c] * (bd.Gc[c].transpose() * t));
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
