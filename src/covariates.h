// The covariates of a null model: a basis of their span, and the matrix without its aliased columns.
#ifndef PLINK4R_COVARIATES_H
#define PLINK4R_COVARIATES_H
#include <RcppEigen.h>
#include <algorithm>
#include <vector>

namespace plink4r {

constexpr double kRankTol = 1.4901161193847656e-08;  // sqrt(DBL_EPSILON), as mgcv: singular values, relative to the largest

struct Basis {
  int k = 0;              // rank
  std::vector<double> V;  // n x k, orthonormal
};

// An orthonormal basis of the columns of A (thin SVD; singular values below kRankTol x the largest dropped).
inline Basis column_basis(const Eigen::MatrixXd& A) {
  const Eigen::BDCSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU);
  const Eigen::VectorXd& sig = svd.singularValues();
  Basis b;
  while (b.k < sig.size() && sig[b.k] > 0 && sig[b.k] >= kRankTol * sig[0]) ++b.k;
  if (b.k == 0) Rcpp::stop("The covariate matrix is zero.");
  b.V.assign(svd.matrixU().data(), svd.matrixU().data() + static_cast<std::size_t>(A.rows()) * b.k);
  return b;
}

// The columns keep (0-based) of X (n rows): X itself when they are all its p columns, else a copy held by `store`.
inline const double* take_columns(const double* X, std::size_t n, int p, const std::vector<int>& keep,
                                  std::vector<double>& store) {
  if (static_cast<int>(keep.size()) == p) return X;
  std::vector<double> out(n * keep.size());
  for (std::size_t c = 0; c < keep.size(); ++c) std::copy(X + keep[c] * n, X + (keep[c] + 1) * n, &out[c * n]);
  store.swap(out);
  return store.data();
}

// 0-based columns as R counts them.
inline Rcpp::IntegerVector one_based(const std::vector<int>& keep) {
  Rcpp::IntegerVector k(keep.begin(), keep.end());
  return k + 1;
}

}  // namespace plink4r
#endif
