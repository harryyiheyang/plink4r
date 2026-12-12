// Route D of the LD fill over a window of >= 2 consecutive panel blocks of one run (genotype_fill_chainD.cpp): the dense
// R_SS of the working rows (chain_R), then C, the scaled columns a_lj and A_j from it (build_impute_ld_chainD: copy of
// impute_kernel.h build_impute_ld, edited: R given, C by la_kernel.cpp build_C_chainD, the direct route).
//
// With G_t = U_t[S_t, ] diag(sqrt(lambda_t)) of block t on its working rows S_t (possibly none) and H_t = H_{t,t+1}
// (k_t x k_{t+1}; ld_cross_bin.h), the whitened latents of the blocks form a Markov chain, Cov(z_s, z_t) = P_st =
// H_s H_{s+1} ... H_{t-1} (s < t), so
//   R[S_s, S_s] = G_s G_s',  R[S_s, S_t] = G_s P_st G_t'  (s < t),  R[S_t, S_s] = R[S_s, S_t]'.
// Per block s with working rows: B = G_s, then B = B H_{t-1} for t = s+1 .. T-1 and R[S_s, S_t] = B G_t' where S_t is
// not empty; the lower block triangle is mirrored from the upper. A block without working rows only carries the chain
// (its eigen block gives k_t, its H the step). No factor of M is formed.
//
// Float throughout (as U is); the products go through la().sgemm_nn in column slices under OpenMP (ordinary Eigen in
// this translation unit runs on SSE2). Errors are thrown as std::runtime_error.
#ifndef PLINK4R_IMPUTE_LD_CHAIND_H
#define PLINK4R_IMPUTE_LD_CHAIND_H

#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "eigen_bin.h"
#include "impute_kernel.h"
#include "la_dispatch.h"

namespace plink4r {
namespace jc {

// G_t = U_t[rows, ] diag(sqrt(lambda_t)), float (|rows| x k_t)
inline Eigen::MatrixXf rows_factor(const EigenBlock& E, const std::vector<int>& rows) {
  const int n = static_cast<int>(rows.size()), k = E.k;
  Eigen::MatrixXf G(n, k);
  for (int j = 0; j < k; ++j) {
    const float s = static_cast<float>(std::sqrt(std::max(0.0, static_cast<double>(E.lambda[j]))));
    for (int i = 0; i < n; ++i) G(i, j) = E.U(rows[i], j) * s;
  }
  return G;
}

// out (leading dimension ldo) = A W, A n x k, W k x nc, in column slices of W
inline void mul(const Eigen::MatrixXf& A, const Eigen::MatrixXf& W, float* out, int ldo, int T) {
  const int n = static_cast<int>(A.rows()), k = static_cast<int>(A.cols()), nc = static_cast<int>(W.cols());
  const auto sgemm = la().sgemm_nn;
  const int S = 64, ns = (nc + S - 1) / S;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
#endif
  for (int s = 0; s < ns; ++s) {
    const int c0 = s * S, w = std::min(S, nc - c0);
    sgemm(A.data(), n, k, n, W.data() + static_cast<std::size_t>(c0) * k, w, k, out + static_cast<std::size_t>(c0) * ldo, ldo);
  }
}

}  // namespace jc

// E: the eigen blocks of the window, consecutive (read with the same thresh); H[t]: H_{t,t+1} cut to k_t x k_{t+1};
// rows[t]: the working rows of block t (0-based eigen rows, increasing, may be empty). Returns R (m x m, m = sum
// |rows[t]|), rows ordered block by block.
inline Eigen::MatrixXf chain_R(const std::vector<EigenBlock>& E, const std::vector<Eigen::MatrixXf>& H,
                               const std::vector<std::vector<int>>& rows, int T) {
  const int nb = static_cast<int>(E.size());
  if (nb < 2 || static_cast<int>(H.size()) != nb - 1 || static_cast<int>(rows.size()) != nb)
    throw std::runtime_error("chain_R needs T >= 2 blocks, T - 1 H and T row sets");
  std::vector<int> off(nb + 1, 0);
  for (int t = 0; t < nb; ++t) {
    if (t < nb - 1 && (H[t].rows() != E[t].k || H[t].cols() != E[t + 1].k))
      throw std::runtime_error("H " + std::to_string(t + 1) + " of the window does not match the eigenpairs of its blocks");
    for (int r : rows[t]) if (r < 0 || r >= E[t].m) throw std::runtime_error("rows out of range");
    off[t + 1] = off[t] + static_cast<int>(rows[t].size());
  }
  const int m = off[nb];
  if (m == 0) throw std::runtime_error("no working rows");
  std::vector<Eigen::MatrixXf> Gt(nb);  // G_t' (k_t x |S_t|)
  for (int t = 0; t < nb; ++t) if (!rows[t].empty()) Gt[t] = jc::rows_factor(E[t], rows[t]).transpose();
  Eigen::MatrixXf R(m, m);
  for (int s = 0; s < nb; ++s) {
    const int ns = static_cast<int>(rows[s].size());
    if (ns == 0) continue;
    Eigen::MatrixXf B = Gt[s].transpose();
    jc::mul(B, Gt[s], R.data() + off[s] + static_cast<std::size_t>(off[s]) * m, m, T);  // G_s G_s'
    for (int t = s + 1; t < nb && off[t] < m; ++t) {
      Eigen::MatrixXf Bn(ns, E[t].k);
      jc::mul(B, H[t - 1], Bn.data(), ns, T);  // G_s P_st
      B.swap(Bn);
      if (!rows[t].empty()) jc::mul(B, Gt[t], R.data() + off[s] + static_cast<std::size_t>(off[t]) * m, m, T);
    }
  }
  std::vector<int> end(m);  // first row after the block of each row
  for (int t = 0; t < nb; ++t) std::fill(end.begin() + off[t], end.begin() + off[t + 1], off[t + 1]);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) num_threads(T)
#endif
  for (int c = 0; c < m; ++c)
    for (int r = end[c]; r < m; ++r) R(r, c) = R(c, r);
  return R;
}

// R: the dense R_SS of the working rows (chain_R; overwritten and released once C is formed); vi, af, sign: per working
// row (column, frequency of its counted allele in (0,1), +1 / -1).
inline ImputeLD build_impute_ld_chainD(Eigen::MatrixXf& R, const std::vector<int>& vi, const std::vector<double>& af,
                                       const std::vector<int>& sign, double delta, int T) {
  using Eigen::MatrixXf;
  ImputeLD L;
  const int m = static_cast<int>(R.rows());
  if (R.cols() != m) throw std::runtime_error("R must be square");
  if (m == 0) throw std::runtime_error("no working rows (no panel SNP of the window is a column of the geno object)");
  if (!(delta > 0)) throw std::runtime_error("delta must be > 0");
  L.m = m;
  if (static_cast<int>(vi.size()) != m || static_cast<int>(af.size()) != m || static_cast<int>(sign.size()) != m)
    throw std::runtime_error("rows / var_idx / af / sign differ in length");
  L.vi = vi;
  L.mu.assign(m, 0.0f); L.sd.assign(m, 1.0f); L.isd.assign(m, 0.0f);
  for (int j = 0; j < m; ++j) {
    if (vi[j] < 0) throw std::runtime_error("negative var_idx at working row " + std::to_string(j + 1));
    if (sign[j] != 1 && sign[j] != -1) throw std::runtime_error("sign must be +1 or -1");
    const double p = af[j];
    if (!(p > 0 && p < 1))
      throw std::runtime_error("af must be in (0,1) for every working row (row " + std::to_string(j + 1) + ")");
    L.mu[j] = static_cast<float>(2 * p);
    L.sd[j] = static_cast<float>(sign[j] * std::sqrt(2 * p * (1 - p)));
    L.isd[j] = 1.0f / L.sd[j];
  }
  const int mp = (m + 15) / 16 * 16;  // padded rows for the 16-wide plane dot
  L.mp = mp;
  MatrixXf& C = L.C;
  C.resize(m, m);
  {
    char err[256] = {0};
    if (la().build_C_chainD(R.data(), m, delta, C.data(), T, err) != 0) throw std::runtime_error(err);
  }
  R.resize(0, 0);
  MatrixXf& Aw = L.Aw;
  Aw = MatrixXf::Zero(mp, m);  // a_lj, padded rows are 0
  L.Aj.assign(m, 0.0f);
  const std::vector<float>& isd = L.isd;
  const std::vector<float>& mu = L.mu;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) num_threads(T)
#endif
  for (int j = 0; j < m; ++j) {
    float s = 0;
    for (int l = 0; l < m; ++l) { const float v = C(l, j) * isd[l]; Aw(l, j) = v; }
    for (int l = 0; l < m; ++l) s += Aw(l, j) * mu[l];
    L.Aj[j] = -s;
  }
  return L;
}

}  // namespace plink4r
#endif
