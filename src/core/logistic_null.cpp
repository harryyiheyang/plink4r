// The logistic null model of unrelated samples: maximum likelihood by iteratively reweighted least squares, reduced to
// what a scan needs (null_from_fit.cpp). Start, bounds of the means and the test of convergence are those of glm() in R:
// means (y + 1/2) / 2, held DBL_EPSILON from 0 and 1, and a relative change of the deviance below tol. So a covariate
// level with only cases or no case, whose coefficient has no finite estimate, ends the iterations too: there the deviance
// settles.
#include <Eigen/Dense>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include "covariates.h"
#include "null_models.h"

namespace plink4r {

LogisticFit logistic_null(const View<double>& y, const MatrixView<double>& X, int max_iter, double tol, double mu_min) {
  if (X.nrow() != y.size()) stop("y / X do not match");
  using Mat = Eigen::Map<const Eigen::MatrixXd>;
  const int n = X.nrow();
  double cases = 0;
  for (double v : y) {
    if (v != 0 && v != 1) stop("a logistic phenotype must be 0 or 1");
    cases += v;
  }
  if (cases == 0 || cases == n) stop("the phenotype has one class only");
  LogisticFit f;
  f.keep = column_basis(Mat(X.begin(), n, X.ncol())).keep;
  std::vector<double> store;
  const Mat A(take_columns(X.begin(), n, X.ncol(), f.keep, store), n, f.keep.size());
  const Eigen::Map<const Eigen::ArrayXd> yv(y.begin(), n);
  Eigen::ArrayXd mu = (yv + 0.5) / 2, eta = (mu / (1 - mu)).log();
  Eigen::VectorXd beta;
  const auto deviance = [&]() { return -2 * (yv > 0.5).select(mu.log(), (-mu).log1p()).sum(); };
  double dev = deviance();
  while (!f.converged && f.iterations < max_iter) {
    ++f.iterations;
    const Eigen::ArrayXd w = mu * (1 - mu), s = w.sqrt();
    beta = (A.array().colwise() * s).matrix().householderQr().solve((s * (eta + (yv - mu) / w)).matrix());
    if (!beta.allFinite()) stop("the logistic null model cannot be fitted");
    eta = (A * beta).array();
    mu = (1 / (1 + (-eta).exp())).min(1 - DBL_EPSILON).max(DBL_EPSILON);
    const double before = dev;
    dev = deviance();
    f.converged = std::fabs(dev - before) < tol * (std::fabs(dev) + 0.1);
  }
  f.beta.assign(beta.data(), beta.data() + beta.size());
  const Eigen::VectorXd resid = (yv - mu).matrix();
  f.null = null_unpenalised(X, {resid.data(), n}, {mu.data(), n}, "binomial", mu_min);
  return f;
}

}  // namespace plink4r
