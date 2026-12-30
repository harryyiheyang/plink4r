// The linear null model of unrelated samples: least squares, reduced to what a scan needs (null_from_fit.cpp).
#include <Eigen/Dense>
#include "covariates.h"
#include "null_models.h"

namespace plink4r {

LinearFit linear_null(const View<double>& y, const MatrixView<double>& X) {
  if (X.nrow() != y.size()) stop("y / X do not match");
  using Mat = Eigen::Map<const Eigen::MatrixXd>;
  const int n = X.nrow();
  LinearFit f;
  f.keep = column_basis(Mat(X.begin(), n, X.ncol())).keep;
  std::vector<double> store;
  const Mat A(take_columns(X.begin(), n, X.ncol(), f.keep, store), n, f.keep.size());
  const Eigen::Map<const Eigen::VectorXd> yv(y.begin(), n);
  const Eigen::VectorXd beta = A.householderQr().solve(yv), resid = yv - A * beta;
  f.beta.assign(beta.data(), beta.data() + beta.size());
  f.null = null_unpenalised(X, {resid.data(), n}, {}, "gaussian", 0.0);
  return f;
}

}  // namespace plink4r
