// The coefficients of a variant from its score and information, their variances and Wald tests.
#ifndef PLINK4R_COEF_FIT_H
#define PLINK4R_COEF_FIT_H
#include <RcppEigen.h>

namespace plink4r {

struct CoefFit {
  Eigen::VectorXd beta;  // A^-1 c
  Eigen::MatrixXd V;     // A^-1; times the residual variance where the model has one (the caller's step)
  Eigen::MatrixXd Vr;    // A^-1 B A^-1, with B
};

// A (S x S) must be identified (identified.h). B: nullptr without the sandwich variance.
inline CoefFit fit_coefficients(const double* A, const double* c, const double* B, int S) {
  using Mat = Eigen::Map<const Eigen::MatrixXd>;
  CoefFit f;
  const Eigen::LDLT<Eigen::MatrixXd> ldlt(Mat(A, S, S));
  f.V = ldlt.solve(Eigen::MatrixXd::Identity(S, S));
  f.beta = f.V * Eigen::Map<const Eigen::VectorXd>(c, S);
  if (B) f.Vr = f.V * Mat(B, S, S) * f.V;
  return f;
}

// The Wald chi-square of coefficients from .. from + q - 1 with covariance V.
inline double wald(const Eigen::VectorXd& beta, const Eigen::MatrixXd& V, int from, int q) {
  const Eigen::VectorXd b = beta.segment(from, q);
  return b.dot(V.block(from, from, q, q).ldlt().solve(b));
}

}  // namespace plink4r
#endif
