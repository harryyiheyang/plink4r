// The null model of a scan (null_object.h) from a model that has been fitted elsewhere, of unrelated samples: a fit gives
// its residuals y - mu, its weights w = mu (1 - mu) (logistic; w empty: 1, linear) and its design; nothing is fitted here.
//   Unpenalised (null_unpenalised_cpp; lm, glm): Q = W V, V'WV = I, V a basis of the design (covariates.h).
//   Penalised (null_penalised_cpp; gam, bam): the covariance of the coefficients is Vp = s2 (X'WX + S)^-1, S the penalty at
//   the smoothing parameters of the fit, and Q = W X R, R R' = Vp / s2. This is generalised least squares with the
//   smooths as Gaussian random effects of that precision: P y = W (y - mu).
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include "covariates.h"
#include "dense_ops.h"
#include "null_object.h"

namespace {

std::vector<double> bounded_weights(const Rcpp::NumericVector& w, double w_min) {
  std::vector<double> o(w.begin(), w.end());
  for (double& x : o) x = std::max(x, w_min);
  return o;
}

Rcpp::List made(const Rcpp::XPtr<plink4r::NullModel>& null) {
  return Rcpp::List::create(Rcpp::Named("null") = null, Rcpp::Named("rank") = null->p);
}

}  // namespace

// X: n x p design; resid: y - mu; w: empty (linear) or n weights, held at w_min at least. The linear model estimates its
// residual variance on n - rank degrees of freedom. Returns the null model and the rank of X.
// [[Rcpp::export]]
Rcpp::List null_unpenalised_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericVector& resid,
                                const Rcpp::NumericVector& w, double w_min) {
  const int n = X.nrow();
  const std::size_t N = n;
  const bool linear = w.size() == 0;
  if (resid.size() != n || (!linear && w.size() != n)) Rcpp::stop("X / resid / w do not match");
  Rcpp::XPtr<plink4r::NullModel> null = plink4r::new_null(n);
  plink4r::NullModel& M = *null;
  const std::vector<double> om = bounded_weights(w, w_min);
  std::vector<double> sw(N, 1.0);
  for (std::size_t i = 0; i < om.size(); ++i) sw[i] = std::sqrt(om[i]);
  Eigen::MatrixXd A(n, X.ncol());
  plink4r::scale_rows(X.begin(), sw.data(), N, X.ncol(), A.data());
  plink4r::Basis B = plink4r::column_basis(std::move(A));
  if (n <= B.k) Rcpp::stop("more covariates than samples");
  for (double& s : sw) s = 1.0 / s;
  plink4r::scale_rows(B.V.data(), sw.data(), N, B.k, B.V.data());
  M.set_unrelated(std::move(B.V), om, resid.begin());
  // X' r = 0 to rounding, where the fit stopped at its own tolerance
  double* r = M.L1.data() + N * M.p;
  std::vector<double> m(M.p);
  for (int c = 0; c < M.p; ++c) m[c] = plink4r::dot(&M.Vb[c * N], r, n);
  plink4r::subtract_combination(r, M.Q(), m.data(), n, M.p);
  if (linear) {
    M.rr = plink4r::dot(r, r, n);
    M.df = static_cast<double>(n - M.p);
    M.sandwich = true;
  }
  return made(null);
}

// X: n x p, the columns of all terms; Vp: p x p covariance of the coefficients; s2: the residual variance (1 for a
// logistic model); resid, w, w_min: as above; yPy: y'(y - mu), and its degrees of freedom are yPy / s2: those on which
// the fit itself estimated s2 (linear only).
// [[Rcpp::export]]
Rcpp::List null_penalised_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericMatrix& Vp, double s2,
                              const Rcpp::NumericVector& resid, const Rcpp::NumericVector& w, double w_min, double yPy) {
  const int n = X.nrow(), p = X.ncol();
  const bool linear = w.size() == 0;
  if (resid.size() != n || (!linear && w.size() != n) || Vp.nrow() != p || Vp.ncol() != p)
    Rcpp::stop("X / Vp / resid / w do not match");
  if (!(s2 > 0)) Rcpp::stop("the residual variance of the fit is not positive");
  // R = D U L^1/2 from the correlations D^-1 Vp D^-1 = U L U': the units of the columns play no part
  Eigen::MatrixXd C = Eigen::Map<const Eigen::MatrixXd>(Vp.begin(), p, p);
  Eigen::ArrayXd d = C.diagonal().array().max(0.0).sqrt();
  const Eigen::ArrayXd di = (d > 0).select(1.0 / d, 0.0);
  C = di.matrix().asDiagonal() * C * di.matrix().asDiagonal();
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(C);
  int first = 0;  // eigenvalues in increasing order; those that are rounding errors are left out
  while (first < p && !(es.eigenvalues()[first] > 1e-14 * p)) ++first;
  const int q = p - first;
  if (q < 1) Rcpp::stop("the covariance of the coefficients is zero");
  const Eigen::MatrixXd R = (d / std::sqrt(s2)).matrix().asDiagonal() * es.eigenvectors().rightCols(q) *
                            es.eigenvalues().tail(q).cwiseSqrt().asDiagonal();
  std::vector<double> V(static_cast<std::size_t>(n) * q);
  Eigen::Map<Eigen::MatrixXd>(V.data(), n, q).noalias() = Eigen::Map<const Eigen::MatrixXd>(X.begin(), n, p) * R;
  Rcpp::XPtr<plink4r::NullModel> null = plink4r::new_null(n);
  null->set_unrelated(std::move(V), bounded_weights(w, w_min), resid.begin());
  std::vector<double>().swap(null->Vb);
  if (linear) {
    null->rr = yPy;
    null->df = yPy / s2;
    null->sandwich = true;
  }
  return made(null);
}
