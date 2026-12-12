// Bottom layer: the Markov (maximum-determinant) completion of a chain's whitened LD, given by its factor.
// The panel stores, for consecutive blocks of one chromosome, Rt(i,i) = I and Rt(i,i+1) = H_{i,i+1}; beyond the
// adjacent block nothing is stored [PI: "我可能以后都不存3x3"; "只有2x2没3x3"]. The completion whose inverse is zero
// beyond the band (blocks conditionally independent given the one between) is a first-order Markov chain over
// blocks: block t given the one before it, x_t = B_t x_{t-1} + innovation, Cov(innovation) = C_t, with
//   B_t = Rt(t, t-1) Rt(t-1, t-1)^{-1},   C_t = Rt(t, t) - B_t Rt(t-1, t).
// Its precision is Omega = Phi' Phi with Phi block lower-bidiagonal, row t = M_t^{-1} [-B_t, I], C_t = M_t M_t'
// [PI: "如果Omega是存LL'"]: Omega is kept as its factor Phi (P0[t] = M_t^{-1}, P1[t] = -M_t^{-1} B_t on block t-1),
// so Phi' Phi is positive semi-definite by construction, also after rounding, and every step factors one matrix of
// one block. log det of the completion = sum_t log det C_t = sum of the log dets of the 2-block windows minus those
// of the single blocks they share.
// FP32 throughout [PI's call: "全部用你说的FP16计算，FP32累加，尽量降低内存"].
#ifndef GCORREML_BAND_OMEGA_HPP
#define GCORREML_BAND_OMEGA_HPP

#include <functional>
#include <string>
#include "band_chol.hpp"
#include "linalg.hpp"
#include "omp_err.hpp"

namespace gcorreml {

struct BandFactor {
  std::vector<int> k, off;
  std::vector<MatrixXf> P0, P1;      // P0[t]: k_t x k_t (lower); P1[t]: k_t x k_{t-1} (t >= 1)
  double logdet_completion = 0;      // log det of the completed whitened LD
  int n() const { return static_cast<int>(k.size()); }
  int dim() const { return off.back(); }

  // Omega = Phi' Phi as a block band (band_chol.hpp layout)
  BandMat omega() const {
    const int nb = n();
    BandMat A;
    A.resize(k);
    for (int i = 0; i < nb; ++i) {
      A.D[i].noalias() = P0[i].transpose() * P0[i];
      if (i + 1 < nb) {
        A.D[i].noalias() += P1[i + 1].transpose() * P1[i + 1];
        A.L1[i].noalias() = P0[i + 1].transpose() * P1[i + 1];
      }
    }
    return A;
  }
};

// Omega X = Phi' (Phi X) (X: dim x r).
inline MatrixXf factor_symv(const BandFactor& F, const MatrixXf& X) {
  const int nb = F.n();
  MatrixXf Y(X.rows(), X.cols());
  for (int t = 0; t < nb; ++t) {
    auto yt = Y.middleRows(F.off[t], F.k[t]);
    yt.noalias() = F.P0[t] * X.middleRows(F.off[t], F.k[t]);
    if (t >= 1) yt.noalias() += F.P1[t] * X.middleRows(F.off[t - 1], F.k[t - 1]);
  }
  MatrixXf Z = MatrixXf::Zero(X.rows(), X.cols());
  for (int t = 0; t < nb; ++t) {
    const auto yt = Y.middleRows(F.off[t], F.k[t]);
    Z.middleRows(F.off[t], F.k[t]).noalias() += F.P0[t].transpose() * yt;
    if (t >= 1) Z.middleRows(F.off[t - 1], F.k[t - 1]).noalias() += F.P1[t].transpose() * yt;
  }
  return Z;
}

// hblk(i, i + 1): the stored k_i x k_{i+1} block Rt(i,i+1) of the chain (FP32; called from several threads).
// ridge: added to the diagonal of the whitened LD (0 = the stored LD as is); jitter: numerical fallback of the
// factorizations (potrf_lower). Every block t needs only the block before it, so the blocks run in parallel
// (threads), each with LAPACK (spotrf, strsm, ssyrk) on one 2 x 2 window.
inline BandFactor markov_factor(const std::vector<int>& k, const std::function<MatrixXf(int, int)>& hblk,
                                double ridge, double jitter = 1e-6, int threads = 1) {
  const int nb = static_cast<int>(k.size());
  BandFactor F;
  F.k = k;
  F.off.assign(nb + 1, 0);
  for (int i = 0; i < nb; ++i) F.off[i + 1] = F.off[i] + k[i];
  F.P0.resize(nb);
  F.P1.resize(nb);
  std::vector<double> ld(nb, 0.0);
  const float d = static_cast<float>(1.0 + ridge);
  OmpErr oe;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
  for (int t = 0; t < nb; ++t) oe.run([&] {
    const int kt = k[t];
    MatrixXf C = MatrixXf::Identity(kt, kt) * d;
    MatrixXf Bt;  // B_t' = Rt(t-1,t-1)^{-1} Rt(t-1,t) = H_{t-1,t} / d  (k_{t-1} x kt)
    if (t >= 1) {
      MatrixXf Z = hblk(t - 1, t) / std::sqrt(d);
      syrk_lower_t(Z, C, -1.f, 1.f);          // C_t = d I - H' H / d (lower)
      Bt = Z / std::sqrt(d);
    }
    C.triangularView<Eigen::StrictlyUpper>() = C.transpose().triangularView<Eigen::StrictlyUpper>();
    potrf_lower(C, jitter);                   // C_t = M M'
    ld[t] = 2.0 * C.diagonal().cast<double>().array().log().sum();
    MatrixXf P0 = MatrixXf::Identity(kt, kt);
    trsm_left_lower(C, P0, false);            // M^{-1}
    F.P0[t] = std::move(P0);
    if (t >= 1) {
      MatrixXf Pp = -Bt.transpose();          // -B_t (kt x k_{t-1})
      trsm_left_lower(C, Pp, false);          // -M^{-1} B_t
      F.P1[t] = std::move(Pp);
    }
  });
  oe.rethrow();
  for (int t = 0; t < nb; ++t) F.logdet_completion += ld[t];
  return F;
}

}  // namespace gcorreml
#endif
