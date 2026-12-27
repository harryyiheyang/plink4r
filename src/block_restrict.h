// Exact block LD of the SNPs that carry a z-score (layer above eigen_int16.h; used by sbayesrc_outlier.cpp and
// sbayesrc_noisedelta.cpp).
// A block read with some rows left out is X_O = Lambda^{1/2} U_O' (k x |O|): R_OO = X_O' X_O still holds, but the rows of
// U_O are no longer orthonormal, so Lambda^{-1/2} U_O' bhat_O is not whitened. With the eigendecomposition
// X_O X_O' = Q S^2 Q' (k x k), R_OO = V S^2 V', V = X_O' Q S^{-1}: the block is replaced by X = Q' X_O with eigenvalues S^2,
// in which bhat_O ~ N(R_OO beta_O, R_OO / n) is whitened exactly; the SNPs without data leave the model.
// The latent coordinates turn with it, z -> Q' z, so a cross factor H_ab = Cov(z_a, z_b) becomes Q_a' H_ab Q_b.
// Leaving out rows makes some eigenvalues smaller than any the panel stores: directions below floor * (smallest stored
// eigenvalue of the block) are dropped. A block with all its rows is not touched.
// The stored directions beyond the largest cutoff of the fit are never used, so they are left out first.
#ifndef PLINK4R_BLOCK_RESTRICT_H
#define PLINK4R_BLOCK_RESTRICT_H

#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "eigen_int16.h"

namespace plink4r {

// B: as read by read_block16(); cut: the largest eigen variance cutoff of the fit; returns Q (k at cut x new k), or a
// 0 x 0 matrix when the block has all its rows.
// slice: SNPs converted to floating point at a time.
inline Eigen::MatrixXf restrict_block16(Block16& B, double floor, double cut, int slice = 1024) {
  if (B.nk == B.m) return Eigen::MatrixXf();
  if (!(floor > 0)) throw std::runtime_error("miss_floor must be > 0");
  using RowMat16 = Eigen::Matrix<int16_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const int m = B.nk;
  int k = B.ld;
  if (cut < B.file_cut) {
    double cum = 0;
    for (k = 0; k < B.ld && cum < cut * B.sum_lambda; ++k) cum += B.lambda[k];
    B.file_cut = static_cast<float>(cut);
  }
  const Eigen::Map<const RowMat16, 0, Eigen::OuterStride<>> q(B.Q.data(), m, k, Eigen::OuterStride<>(B.ld));
  const Eigen::Map<const Eigen::VectorXf> c(B.c.data(), k);
  Eigen::MatrixXd G = Eigen::MatrixXd::Zero(k, k);
  for (int j = 0; j < m; j += slice) {
    const int s = std::min(slice, m - j);
    const Eigen::MatrixXd Xt = q.middleRows(j, s).cast<double>() * c.cast<double>().asDiagonal();
    G.selfadjointView<Eigen::Lower>().rankUpdate(Xt.transpose());
  }
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(G);
  if (es.info() != Eigen::Success) throw std::runtime_error("eigendecomposition of the restricted block failed");
  double lmin = 0, lsum = 0;
  for (int t = 0; t < k; ++t) {
    if (B.lambda[t] > 0) { lsum += B.lambda[t]; lmin = lmin > 0 ? std::min(lmin, B.lambda[t]) : B.lambda[t]; }
  }
  int kn = 0;
  while (kn < k && es.eigenvalues()[k - 1 - kn] >= floor * lmin && es.eigenvalues()[k - 1 - kn] > 0) ++kn;
  if (kn == 0) throw std::runtime_error("no direction left in the restricted block");
  Eigen::MatrixXf Q(k, kn);
  for (int t = 0; t < kn; ++t) Q.col(t) = es.eigenvectors().col(k - 1 - t).cast<float>();
  // X' = X_O' Q (m x kn), then int16 per direction as in the file format
  const Eigen::MatrixXf cQ = c.asDiagonal() * Q;
  Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> X(m, kn);
  for (int j = 0; j < m; j += slice) {
    const int s = std::min(slice, m - j);
    X.middleRows(j, s).noalias() = q.middleRows(j, s).cast<float>() * cQ;
  }
  Eigen::VectorXf sc = X.cwiseAbs().colwise().maxCoeff().transpose() / 32767.f;
  B.Q.assign((std::size_t)m * kn, 0);
  for (int j = 0; j < m; ++j)
    for (int t = 0; t < kn; ++t)
      if (sc[t] > 0) B.Q[(std::size_t)j * kn + t] = (int16_t)std::min(std::max(std::nearbyint(X(j, t) / sc[t]), -32767.f), 32767.f);
  B.c.assign(sc.data(), sc.data() + kn);
  B.sum_lambda *= G.trace() / lsum;  // variance of the block before truncation, SNPs left out not counted
  B.lambda.resize(kn);
  for (int t = 0; t < kn; ++t) B.lambda[t] = es.eigenvalues()[k - 1 - t];
  B.ld = kn;
  B.m = m;
  return Q;
}

// H (ka x kb stored, h = q * sc[col]) of two blocks with stored eigen dimensions la, lb: Qa' H Qb, a 0 x 0 Q being the identity
template <class Cross>
void restrict_cross(Cross& H, int la, int lb, const Eigen::MatrixXf& Qa, const Eigen::MatrixXf& Qb) {
  if (Qa.size() == 0 && Qb.size() == 0) return;
  using Mat16 = Eigen::Matrix<int16_t, Eigen::Dynamic, Eigen::Dynamic>;
  const Eigen::Map<const Mat16> q(H.q.data(), H.ka, H.kb);
  const Eigen::Map<const Eigen::VectorXf> s(H.sc.data(), H.kb);
  Eigen::MatrixXf D = q.topLeftCorner(la, lb).template cast<float>() * s.head(lb).asDiagonal();
  if (Qa.size() > 0) D = (Qa.transpose() * D).eval();
  if (Qb.size() > 0) D = (D * Qb).eval();
  H.ka = (int)D.rows();
  H.kb = (int)D.cols();
  H.q.assign((std::size_t)H.ka * H.kb, 0);
  H.sc.assign(H.kb, 0.f);
  for (int j = 0; j < H.kb; ++j) {
    const float mx = D.col(j).cwiseAbs().maxCoeff() / 32767.f;
    H.sc[j] = mx;
    if (mx > 0) for (int i = 0; i < H.ka; ++i)
      H.q[(std::size_t)j * H.ka + i] = (int16_t)std::min(std::max(std::nearbyint(D(i, j) / mx), -32767.f), 32767.f);
  }
}

}  // namespace plink4r
#endif
