// Bottom layer: symmetric block-banded matrices of block bandwidth 2 (a chain of blocks where block i
// couples to i+1 and i+2) and their Cholesky factor, solves, log-determinant and selected inverse.
// Storage is the lower band: D[i] = A(i,i), L1[i] = A(i+1,i), L2[i] = A(i+2,i).
#ifndef GCORREML_BAND_CHOL_HPP
#define GCORREML_BAND_CHOL_HPP

#include <Eigen/Dense>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace gcorreml {

using Eigen::MatrixXd;
using Eigen::VectorXd;

struct BandMat {
  std::vector<int> k;                 // block sizes
  std::vector<int> off;               // block offsets in the stacked vector (size n + 1)
  std::vector<MatrixXd> D, L1, L2;    // D[i]: k_i x k_i; L1[i]: k_{i+1} x k_i; L2[i]: k_{i+2} x k_i
  int n() const { return static_cast<int>(k.size()); }
  int dim() const { return off.back(); }
  void resize(const std::vector<int>& ks) {
    k = ks;
    const int nb = static_cast<int>(k.size());
    off.assign(nb + 1, 0);
    for (int i = 0; i < nb; ++i) off[i + 1] = off[i] + k[i];
    D.assign(nb, MatrixXd());
    L1.assign(std::max(nb - 1, 0), MatrixXd());
    L2.assign(std::max(nb - 2, 0), MatrixXd());
    for (int i = 0; i < nb; ++i) D[i] = MatrixXd::Zero(k[i], k[i]);
    for (int i = 0; i + 1 < nb; ++i) L1[i] = MatrixXd::Zero(k[i + 1], k[i]);
    for (int i = 0; i + 2 < nb; ++i) L2[i] = MatrixXd::Zero(k[i + 2], k[i]);
  }
};

// Y = A X for symmetric banded A (X: dim x r).
inline MatrixXd band_symv(const BandMat& A, const MatrixXd& X) {
  const int nb = A.n();
  MatrixXd Y = MatrixXd::Zero(X.rows(), X.cols());
  for (int i = 0; i < nb; ++i) {
    const auto xi = X.middleRows(A.off[i], A.k[i]);
    Y.middleRows(A.off[i], A.k[i]).noalias() += A.D[i].selfadjointView<Eigen::Lower>() * xi;
    if (i + 1 < nb) {
      Y.middleRows(A.off[i + 1], A.k[i + 1]).noalias() += A.L1[i] * xi;
      Y.middleRows(A.off[i], A.k[i]).noalias() += A.L1[i].transpose() * X.middleRows(A.off[i + 1], A.k[i + 1]);
    }
    if (i + 2 < nb) {
      Y.middleRows(A.off[i + 2], A.k[i + 2]).noalias() += A.L2[i] * xi;
      Y.middleRows(A.off[i], A.k[i]).noalias() += A.L2[i].transpose() * X.middleRows(A.off[i + 2], A.k[i + 2]);
    }
  }
  return Y;
}

// In place: A -> its lower Cholesky factor L (same band). D[i] holds L_ii (lower triangle).
// Returns false when A is not positive definite.
inline bool band_chol(BandMat& A) {
  const int nb = A.n();
  for (int i = 0; i < nb; ++i) {
    MatrixXd S = A.D[i];
    if (i >= 1) S.noalias() -= A.L1[i - 1] * A.L1[i - 1].transpose();
    if (i >= 2) S.noalias() -= A.L2[i - 2] * A.L2[i - 2].transpose();
    Eigen::LLT<MatrixXd> llt(S);
    if (llt.info() != Eigen::Success) return false;
    A.D[i] = llt.matrixL();
    const auto Li = A.D[i].triangularView<Eigen::Lower>();
    if (i + 1 < nb) {
      MatrixXd B = A.L1[i];
      if (i >= 1) B.noalias() -= A.L2[i - 1] * A.L1[i - 1].transpose();  // L(i+1,i-1) L(i,i-1)'
      A.L1[i] = Li.solve(B.transpose()).transpose();  // B L_ii^{-T}
    }
    if (i + 2 < nb) A.L2[i] = Li.solve(A.L2[i].transpose()).transpose();
  }
  return true;
}

inline double band_logdet(const BandMat& L) {
  double s = 0;
  for (int i = 0; i < L.n(); ++i) s += 2.0 * L.D[i].diagonal().array().log().sum();
  return s;
}

// X <- L^{-T} X (L from band_chol): with A = L L', Cov(L^{-T} g) = A^{-1} for g ~ N(0, I).
inline void band_solve_lt(const BandMat& L, MatrixXd& X) {
  const int nb = L.n();
  for (int i = nb - 1; i >= 0; --i) {
    auto xi = X.middleRows(L.off[i], L.k[i]);
    if (i + 1 < nb) xi.noalias() -= L.L1[i].transpose() * X.middleRows(L.off[i + 1], L.k[i + 1]);
    if (i + 2 < nb) xi.noalias() -= L.L2[i].transpose() * X.middleRows(L.off[i + 2], L.k[i + 2]);
    L.D[i].triangularView<Eigen::Lower>().transpose().solveInPlace(xi);
  }
}

// X <- A^{-1} X with A = L L' (L from band_chol).
inline void band_solve(const BandMat& L, MatrixXd& X) {
  const int nb = L.n();
  for (int i = 0; i < nb; ++i) {  // forward: L y = x
    auto xi = X.middleRows(L.off[i], L.k[i]);
    if (i >= 1) xi.noalias() -= L.L1[i - 1] * X.middleRows(L.off[i - 1], L.k[i - 1]);
    if (i >= 2) xi.noalias() -= L.L2[i - 2] * X.middleRows(L.off[i - 2], L.k[i - 2]);
    L.D[i].triangularView<Eigen::Lower>().solveInPlace(xi);
  }
  band_solve_lt(L, X);
}

// Dense copy of a symmetric banded matrix (for small chains and checks).
inline MatrixXd band_dense(const BandMat& A) {
  MatrixXd M = MatrixXd::Zero(A.dim(), A.dim());
  for (int i = 0; i < A.n(); ++i) {
    M.block(A.off[i], A.off[i], A.k[i], A.k[i]) = A.D[i].selfadjointView<Eigen::Lower>();
    if (i + 1 < A.n()) {
      M.block(A.off[i + 1], A.off[i], A.k[i + 1], A.k[i]) = A.L1[i];
      M.block(A.off[i], A.off[i + 1], A.k[i], A.k[i + 1]) = A.L1[i].transpose();
    }
    if (i + 2 < A.n()) {
      M.block(A.off[i + 2], A.off[i], A.k[i + 2], A.k[i]) = A.L2[i];
      M.block(A.off[i], A.off[i + 2], A.k[i], A.k[i + 2]) = A.L2[i].transpose();
    }
  }
  return M;
}

// Selected inverse: the band of Z = A^{-1} (same storage as A; D[i] full symmetric), from the factor
// by the block Takahashi recursion  Z(j,i) = (delta_ji L_ii^{-T} - sum_{m=i+1}^{i+2} Z(j,m) L(m,i)) L_ii^{-1}.
inline BandMat band_selinv(const BandMat& L) {
  const int nb = L.n();
  BandMat Z;
  Z.resize(L.k);
  auto zget = [&](int r, int c) -> MatrixXd {  // band block Z(r,c), |r-c| <= 2
    if (r == c) return Z.D[r];
    if (r > c) return r - c == 1 ? Z.L1[c] : Z.L2[c];
    return (c - r == 1 ? Z.L1[r] : Z.L2[r]).transpose();
  };
  for (int i = nb - 1; i >= 0; --i) {
    const auto Li = L.D[i].triangularView<Eigen::Lower>();
    // off-diagonal blocks Z(j,i), j = i+2 then i+1
    for (int j = std::min(i + 2, nb - 1); j > i; --j) {
      MatrixXd acc = MatrixXd::Zero(L.k[j], L.k[i]);
      if (i + 1 < nb) acc.noalias() -= zget(j, i + 1) * L.L1[i];
      if (i + 2 < nb) acc.noalias() -= zget(j, i + 2) * L.L2[i];
      MatrixXd Zji = Li.transpose().solve(acc.transpose()).transpose();  // acc L_ii^{-1}
      if (j - i == 1) Z.L1[i] = Zji; else Z.L2[i] = Zji;
    }
    // diagonal block Z(i,i) = (L_ii^{-T} - sum_m Z(i,m) L(m,i)) L_ii^{-1}
    MatrixXd Linv = Li.solve(MatrixXd::Identity(L.k[i], L.k[i]));
    MatrixXd acc = Linv.transpose();
    if (i + 1 < nb) acc.noalias() -= Z.L1[i].transpose() * L.L1[i];
    if (i + 2 < nb) acc.noalias() -= Z.L2[i].transpose() * L.L2[i];
    MatrixXd Zii = acc * Linv;
    Z.D[i] = 0.5 * (Zii + Zii.transpose());
  }
  return Z;
}

}  // namespace gcorreml
#endif
