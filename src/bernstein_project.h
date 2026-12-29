// The transformation as a nuisance of the scans of a Gaussian transformation model h(y) = X beta + e, e ~ N(0, 1), of
// unrelated samples: from the null model of h(y) at the fit (L1 = [V | r], V an orthonormal basis of X) to the one whose
// information of a variant also pays for the estimated transformation (bernstein_null.cpp has the algebra).
#ifndef PLINK4R_BERNSTEIN_PROJECT_H
#define PLINK4R_BERNSTEIN_PROJECT_H
#include <RcppEigen.h>
#include <algorithm>
#include "null_object.h"

namespace plink4r {

// Ct (n x q): the derivatives of h in its free parameters, projected off X; Df (n x q): those of log h'; H = Ct'Ct + Df'Df.
// L1 becomes [V | Ct R^-1 | r], H = R'R.
inline void add_transformation(NullModel& F, const Eigen::MatrixXd& Ct, const Eigen::MatrixXd& Df,
                               const Eigen::MatrixXd& H) {
  const std::size_t N = F.n;
  const int p = F.p, q = static_cast<int>(Ct.cols());
  const Eigen::LLT<Eigen::MatrixXd> R(H);
  if (R.info() != Eigen::Success) Rcpp::stop("the information of the transformation is singular");
  Eigen::MatrixXd Ri = Eigen::MatrixXd::Identity(q, q);
  R.matrixU().solveInPlace(Ri);
  F.L1.resize(N * (p + q + 1));
  std::copy(F.L1.begin() + p * N, F.L1.begin() + (p + 1) * N, F.L1.begin() + (p + q) * N);
  Eigen::Map<Eigen::MatrixXd>(F.L1.data() + p * N, F.n, q).noalias() = Ct * Ri;
  F.Dr.resize(N * q);
  Eigen::Map<Eigen::MatrixXd>(F.Dr.data(), F.n, q).noalias() = Df * Ri;
  F.p = p + q;
  F.sandwich = true;
  std::vector<double>().swap(F.Vb);
}

}  // namespace plink4r
#endif
