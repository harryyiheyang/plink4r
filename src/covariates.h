// The covariates of a null model: a basis of their span, and the matrix without its aliased columns.
#ifndef PLINK4R_COVARIATES_H
#define PLINK4R_COVARIATES_H
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include "host.h"
#include "identified.h"

namespace plink4r {

constexpr double kRankTol = 1.4901161193847656e-08;  // sqrt(DBL_EPSILON): what must be left of a column, as a length

struct Basis {
  int k = 0;              // rank
  std::vector<double> V;  // n x k, orthonormal
};

// An orthonormal basis of the columns of A: every column is scaled to length 1, so the unit a covariate is measured in
// plays no part, then the QR decomposition, column by column (Gram-Schmidt, twice), without the columns of which the
// earlier ones leave at most kRankTol.
inline Basis column_basis(Eigen::MatrixXd A) {
  Basis b;
  Eigen::VectorXd a;
  for (Eigen::Index j = 0; j < A.cols(); ++j) {
    const double len = A.col(j).norm();
    if (!(len > 0)) continue;
    a = A.col(j) / len;
    for (int pass = 0; pass < 2 && b.k > 0; ++pass) {
      const Eigen::VectorXd m = A.leftCols(b.k).transpose() * a;
      a.noalias() -= A.leftCols(b.k) * m;
    }
    const double left = a.squaredNorm();
    if (aliased(left, 1.0, kRankTol * kRankTol)) continue;
    A.col(b.k++) = a / std::sqrt(left);
  }
  if (b.k == 0) plink4r::stop("The covariate matrix is zero.");
  b.V.assign(A.data(), A.data() + static_cast<std::size_t>(A.rows()) * b.k);
  return b;
}

// The models that have their own intercept expect it as the first column of X.
inline void require_intercept(const Rcpp::NumericMatrix& X) {
  for (int i = 0; i < X.nrow(); ++i)
    if (X(i, 0) != 1.0) plink4r::stop("the first column of X must be the intercept");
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
