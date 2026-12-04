// Route L of the LD fill over a window of >= 2 consecutive panel blocks of one run (genotype_fill_chainL.cpp): C, the
// scaled columns a_lj and A_j in the K = sum k_t latents of the blocks (build_impute_ld_chainL: copy of impute_kernel.h
// build_impute_ld, edited: the blocks and the H of the window, C by la_kernel.cpp build_C_chainL; plink4r int16 layout).
// Errors are thrown as std::runtime_error.
#ifndef PLINK4R_IMPUTE_LD_CHAINL_H
#define PLINK4R_IMPUTE_LD_CHAINL_H

#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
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

// E: the eigen blocks first .. last of the window (read_eigen_block_q16, the same thresh); H[t] = H_{t,t+1} cut to
// k_t x k_{t+1}; rows[t]: the working rows of block t (0-based eigen rows, increasing, may be empty); vi, af, sign: per
// working row, block by block (column, frequency of its counted allele in (0,1), +1 / -1). Q_t = the stored q of U_t on
// rows[t] (-32768 read as -32767, as i16.hpp clamp16); d_t = scale sqrt(lambda).
inline ImputeLD build_impute_ld_chainL(const std::vector<EigenBlockQ16>& E, const std::vector<Eigen::MatrixXd>& H,
                                       const std::vector<std::vector<int>>& rows, const std::vector<int>& vi,
                                       const std::vector<double>& af, const std::vector<int>& sign, double delta, int T) {
  using Eigen::MatrixXf;
  ImputeLD L;
  const int nb = static_cast<int>(E.size());
  if (!la().build_C_chainL) throw std::runtime_error("route L needs SSE2");
  if (nb < 2 || static_cast<int>(H.size()) != nb - 1 || static_cast<int>(rows.size()) != nb)
    throw std::runtime_error("build_impute_ld_chainL needs T >= 2 blocks, T - 1 H and T row sets");
  std::vector<int> k(nb), n(nb);
  std::vector<std::vector<std::int16_t>> q(nb);
  std::vector<std::vector<float>> d(nb);
  std::vector<const std::int16_t*> qp(nb);
  std::vector<const float*> dp(nb);
  std::vector<const double*> hp(nb - 1);
  int m = 0;
  for (int t = 0; t < nb; ++t) {
    const EigenBlockQ16& e = E[t];
    k[t] = e.k; n[t] = static_cast<int>(rows[t].size()); m += n[t];
    if (t + 1 < nb && (H[t].rows() != e.k || H[t].cols() != E[t + 1].k))
      throw std::runtime_error("H " + std::to_string(t + 1) + " of the window does not match the eigenpairs of its blocks");
    q[t].resize(static_cast<std::size_t>(k[t]) * n[t]);
    d[t].resize(k[t]);
    for (int j = 0; j < k[t]; ++j) {
      const float s = e.scale[j];
      d[t][j] = static_cast<float>(s * std::sqrt(std::max(0.0, static_cast<double>(e.lambda[j]))));
      const std::int16_t* c = e.q.data() + static_cast<std::size_t>(j) * e.m;
      std::int16_t* o = q[t].data() + static_cast<std::size_t>(j) * n[t];
      for (int i = 0; i < n[t]; ++i) o[i] = std::max<std::int16_t>(-32767, c[rows[t][i]]);
    }
    qp[t] = q[t].data(); dp[t] = d[t].data();
    if (t + 1 < nb) hp[t] = H[t].data();
  }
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
    if (la().build_C_chainL(nb, k.data(), n.data(), qp.data(), dp.data(), hp.data(), delta, C.data(), T, err) != 0)
      throw std::runtime_error(err);
  }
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
