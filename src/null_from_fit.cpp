// The null model of a scan (null_object.h) from a model that has been fitted elsewhere, of unrelated samples: a fit gives
// its residuals y - mu, its weights w (logistic: mu (1 - mu); w empty: 1, linear) and its design; nothing is fitted here.
//   Unpenalised (null_unpenalised_cpp; lm, glm): Q = W V, V'WV = I, V a basis of the design (covariates.h).
//   Penalised (null_penalised_cpp; gam, bam): the covariance of the coefficients is Vp = s2 (X'WX + S)^-1, S the penalty at
//   the smoothing parameters of the fit, and Q = W X R, R R' = Vp / s2. This is generalised least squares with the
//   smooths as Gaussian random effects of that precision: P y = W (y - mu).
//   Cox (null_unpenalised_cpp; coxph): the Poisson form of the Cox likelihood (cox_null.cpp), mu the expected events, w = mu.
//   Transformation (null_transformation_cpp; tram::BoxCox): h(y) = X beta + e, e ~ N(0, 1), given the basis of h and its
//   coefficients; what a scan needs is that of bernstein_null.cpp.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include "host.h"
#include "bernstein_project.h"
#include "covariates.h"
#include "dense_ops.h"
#include "null_object.h"

namespace {

// The means of a model of events, their variances held at w_min at least.
void set_events(plink4r::NullModel& M, plink4r::NullModel::Events events, const Rcpp::NumericVector& mu, double w_min) {
  M.events = events;
  M.mu.assign(mu.begin(), mu.end());
  for (double& m : M.mu) {
    m = std::max(m, w_min);
    if (events == plink4r::NullModel::kBinary) m = std::min(m, 1.0 - w_min);
  }
}
std::vector<double> event_weights(const plink4r::NullModel& M) {
  std::vector<double> w(M.mu.size());
  for (std::size_t i = 0; i < w.size(); ++i) w[i] = M.event_variance(M.mu[i]);
  return w;
}
plink4r::NullModel::Events events_of(const std::string& family) {
  if (family == "gaussian") return plink4r::NullModel::kNone;
  if (family == "binomial") return plink4r::NullModel::kBinary;
  if (family == "cox") return plink4r::NullModel::kCount;
  plink4r::stop("unknown family");
}

// X' r = 0 to rounding, where the fit stopped at its own tolerance.
void take_out_covariates(plink4r::NullModel& M) {
  const std::size_t N = M.n;
  double* r = M.L1.data() + N * M.p;
  std::vector<double> m(M.p);
  for (int c = 0; c < M.p; ++c) m[c] = plink4r::dot(&M.Vb[c * N], r, M.n);
  plink4r::subtract_combination(r, M.Q(), m.data(), M.n, M.p);
}

Rcpp::List made(const Rcpp::XPtr<plink4r::NullModel>& null) {
  return Rcpp::List::create(Rcpp::Named("null") = null, Rcpp::Named("rank") = null->p);
}

}  // namespace

// X: n x p design; resid: y - mu; mu: the means of a logistic ("binomial") or Cox ("cox") model, which give the weights
// (mu held at mu_min at least, and at most 1 - mu_min), empty for a linear one ("gaussian"). The linear model estimates its
// residual variance on n - rank degrees of freedom. Returns the null model and the rank of X.
// [[Rcpp::export]]
Rcpp::List null_unpenalised_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericVector& resid,
                                const Rcpp::NumericVector& mu, const std::string& family, double mu_min) {
  const int n = X.nrow();
  const std::size_t N = n;
  const plink4r::NullModel::Events events = events_of(family);
  const bool linear = events == plink4r::NullModel::kNone;
  if (resid.size() != n || (!linear && mu.size() != n)) plink4r::stop("X / resid / mu do not match");
  Rcpp::XPtr<plink4r::NullModel> null = plink4r::new_null(n);
  plink4r::NullModel& M = *null;
  if (!linear) set_events(M, events, mu, mu_min);
  const std::vector<double> om = event_weights(M);
  std::vector<double> sw(N, 1.0);
  for (std::size_t i = 0; i < om.size(); ++i) sw[i] = std::sqrt(om[i]);
  Eigen::MatrixXd A(n, X.ncol());
  plink4r::scale_rows(X.begin(), sw.data(), N, X.ncol(), A.data());
  plink4r::Basis B = plink4r::column_basis(std::move(A));
  if (n <= B.k) plink4r::stop("more covariates than samples");
  for (double& s : sw) s = 1.0 / s;
  plink4r::scale_rows(B.V.data(), sw.data(), N, B.k, B.V.data());
  M.set_unrelated(std::move(B.V), om, resid.begin());
  take_out_covariates(M);
  if (linear) {
    M.rr = plink4r::dot(M.r(), M.r(), n);
    M.df = static_cast<double>(n - M.p);
    M.sandwich = true;
  }
  return made(null);
}

// X: n x p, the columns of all terms; Vp: p x p covariance of the coefficients; s2: the residual variance (1 for a
// logistic model); resid, mu, family, mu_min: as above; yPy: y'(y - mu), and its degrees of freedom are yPy / s2: those on which
// the fit itself estimated s2 (linear only).
// [[Rcpp::export]]
Rcpp::List null_penalised_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericMatrix& Vp, double s2,
                              const Rcpp::NumericVector& resid, const Rcpp::NumericVector& mu,
                              const std::string& family, double mu_min, double yPy) {
  const int n = X.nrow(), p = X.ncol();
  const plink4r::NullModel::Events events = events_of(family);
  const bool linear = events == plink4r::NullModel::kNone;
  if (resid.size() != n || (!linear && mu.size() != n) || Vp.nrow() != p || Vp.ncol() != p)
    plink4r::stop("X / Vp / resid / mu do not match");
  if (!(s2 > 0)) plink4r::stop("the residual variance of the fit is not positive");
  // R = D U L^1/2 from the correlations D^-1 Vp D^-1 = U L U': the units of the columns play no part
  Eigen::MatrixXd C = Eigen::Map<const Eigen::MatrixXd>(Vp.begin(), p, p);
  Eigen::ArrayXd d = C.diagonal().array().max(0.0).sqrt();
  const Eigen::ArrayXd di = (d > 0).select(1.0 / d, 0.0);
  C = di.matrix().asDiagonal() * C * di.matrix().asDiagonal();
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(C);
  int first = 0;  // eigenvalues in increasing order; those that are rounding errors are left out
  while (first < p && !(es.eigenvalues()[first] > 1e-14 * p)) ++first;
  const int q = p - first;
  if (q < 1) plink4r::stop("the covariance of the coefficients is zero");
  const Eigen::MatrixXd R = (d / std::sqrt(s2)).matrix().asDiagonal() * es.eigenvectors().rightCols(q) *
                            es.eigenvalues().tail(q).cwiseSqrt().asDiagonal();
  std::vector<double> V(static_cast<std::size_t>(n) * q);
  Eigen::Map<Eigen::MatrixXd>(V.data(), n, q).noalias() = Eigen::Map<const Eigen::MatrixXd>(X.begin(), n, p) * R;
  Rcpp::XPtr<plink4r::NullModel> null = plink4r::new_null(n);
  if (!linear) set_events(*null, events, mu, mu_min);
  null->set_unrelated(std::move(V), event_weights(*null), resid.begin());
  if (!linear) null->Ve.swap(null->Vb);
  std::vector<double>().swap(null->Vb);
  if (linear) {
    null->rr = yPy;
    null->df = yPy / s2;
    null->sandwich = true;
  }
  return made(null);
}

// X: n x p with the intercept; C, D (n x q): the values and derivatives in y of the increments of h that are not on their
// bound 0, delta (q) their estimates: h(y) = C delta (its constant is the intercept's), h'(y) = D delta.
// [[Rcpp::export]]
Rcpp::List null_transformation_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericMatrix& C, const Rcpp::NumericMatrix& D,
                                   const Rcpp::NumericVector& delta) {
  const int n = X.nrow(), q = C.ncol();
  if (C.nrow() != n || D.nrow() != n || D.ncol() != q || delta.size() != q) plink4r::stop("X / C / D / delta do not match");
  const Eigen::Map<const Eigen::MatrixXd> Cm(C.begin(), n, q), Dm(D.begin(), n, q);
  const Eigen::Map<const Eigen::VectorXd> d(delta.begin(), q);
  const Eigen::VectorXd h = Cm * d;
  const Eigen::ArrayXd slope = Dm * d;
  if (!(slope > 0).all()) plink4r::stop("the transformation of the fit does not increase at every phenotype");
  Rcpp::XPtr<plink4r::NullModel> null = plink4r::new_null(n);
  plink4r::NullModel& M = *null;
  plink4r::Basis B = plink4r::column_basis(Eigen::Map<const Eigen::MatrixXd>(X.begin(), n, X.ncol()));
  if (n <= B.k + q) plink4r::stop("more parameters than samples");
  M.set_unrelated(std::move(B.V), {}, h.data());
  take_out_covariates(M);
  Eigen::MatrixXd Ct = Cm;
  const int k = M.p;
  {
    const Eigen::Map<const Eigen::MatrixXd> V(M.Vb.data(), n, k);
    for (int pass = 0; pass < 2; ++pass) {  // the second pass removes the rounding error of the first
      const Eigen::MatrixXd VC = V.transpose() * Ct;
      Ct.noalias() -= V * VC;
    }
  }
  plink4r::add_transformation(M, Ct, (Dm.array().colwise() / slope).matrix());
  return Rcpp::List::create(Rcpp::Named("null") = null, Rcpp::Named("rank") = k);
}
