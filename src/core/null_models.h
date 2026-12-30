// The estimators of the null models of the scans, one file per model. Each returns its estimates and, unless `proj` is
// false, the null model as a scan reads it (null_object.h). Common arguments:
//   X         n x p covariates; where the model has its own intercept it is the first column
//   kin       off-diagonal kinship entries; kdiag: the diagonal
//   rank_tol  columns of X that are a linear combination of earlier ones to this tolerance are left out; keep: the 0-based
//             columns used
//   h_max     upper end of the search for h, or the largest h at which H(h) is positive definite when that is smaller
//             (h_bound); m2l, m2l_0: the criterion at the estimate and at h = 0; evals: its evaluations; max_eval: at most
//             that many per Brent search
//   Vp        the covariance of the coefficients of a penalised fit without kinship (gam), whose smoothing parameters are
//             kept (kin_sparse.h, set_penalty); empty for none
#ifndef PLINK4R_NULL_MODELS_H
#define PLINK4R_NULL_MODELS_H

#include <memory>
#include <string>
#include <vector>
#include "kin_sparse.h"
#include "null_object.h"
#include "view.h"

namespace plink4r {

using NullPtr = std::unique_ptr<NullModel>;

// ---- null_from_fit.cpp: from a model fitted elsewhere, of unrelated samples; the rank of X is null->p.
// resid: y - mu; mu: the means of a logistic ("binomial") or Cox ("cox") model, which give the weights (mu held at mu_min at
// least, and at most 1 - mu_min), empty for a linear one ("gaussian"). The linear model estimates its residual variance on
// n - rank degrees of freedom.
NullPtr null_unpenalised(const MatrixView<double>& X, const View<double>& resid, const View<double>& mu,
                         const std::string& family, double mu_min);
// X: the columns of all terms; s2: the residual variance (1 for a logistic model); yPy: y'(y - mu), and its degrees of
// freedom are yPy / s2: those on which the fit itself estimated s2 (linear only).
NullPtr null_penalised(const MatrixView<double>& X, const MatrixView<double>& Vp, double s2, const View<double>& resid,
                       const View<double>& mu, const std::string& family, double mu_min, double yPy);
// C, D (n x q): the values and derivatives in y of the increments of h that are not on their bound 0, delta (q) their
// estimates: h(y) = C delta (its constant is the intercept's), h'(y) = D delta. rank: that of X alone.
NullPtr null_transformation(const MatrixView<double>& X, const MatrixView<double>& C, const MatrixView<double>& D,
                            const View<double>& delta, int& rank);

// ---- linear_null.cpp: least squares of unrelated samples, the residual variance estimated on n - rank degrees of freedom.
struct LinearFit {
  std::vector<double> beta;
  std::vector<int> keep;
  NullPtr null;
};
LinearFit linear_null(const View<double>& y, const MatrixView<double>& X);

// ---- logistic_null.cpp: logistic regression of unrelated samples. y: 0 / 1; max_iter: iterations; tol: relative change of
// the deviance at which they end; mu_min: as null_unpenalised().
struct LogisticFit {
  int iterations = 0;
  bool converged = false;
  std::vector<double> beta;
  std::vector<int> keep;
  NullPtr null;
};
LogisticFit logistic_null(const View<double>& y, const MatrixView<double>& X, int max_iter, double tol, double mu_min);

// ---- cox_null.cpp
// beta: the intercept first (the log of the factor by which the Poisson fit rescales the baseline); base_time: the distinct
// event times, increasing; base_cumhaz: the cumulative baseline hazard there; iterations: scoring steps made.
struct CoxFit {
  double m2l = 0;
  int iterations = 0;
  bool converged = false;
  std::vector<double> beta, base_time, base_cumhaz;
  std::vector<int> keep;
  NullPtr null;
};
// time, status: follow-up times and event indicators 0 / 1. max_iter: scoring steps; mu_eps: lower bound of the expected
// events; f_tol: relative change of the criterion at which the steps end.
CoxFit cox_null(const View<double>& time, const View<double>& status, const MatrixView<double>& X, int max_iter, double mu_eps,
                double f_tol, double rank_tol, bool proj);

// ---- bernstein_null.cpp and reml_tau_bernstein.cpp
// delta: the increments of the transformation; a, b: its support; loglik: of y; hy: the transformed phenotype, without a
// constant; iterations: Newton steps in all. With a kinship: h (= rho) and the search for it.
struct BernsteinFit {
  std::vector<double> delta, beta, hy;
  double a = 0, b = 0, loglik = 0, h = 0, h_bound = 0, m2l = 0, m2l_0 = 0;
  int iterations = 0, evals = 0;
  bool converged = false;
  std::vector<int> keep;
  NullPtr null;
};
// order: the degree M; tail: a and b are the quantiles tail and 1 - tail of y; max_iter: Newton steps; tol: the fit has
// converged when the next step is expected to raise the log-likelihood by less than tol.
BernsteinFit bernstein_null(const View<double>& y, const MatrixView<double>& X, int order, double tail, int max_iter, double tol,
                            double rank_tol, bool proj);
// h_tol: Brent tolerance on rho.
BernsteinFit reml_tau_bernstein(const View<double>& y, const MatrixView<double>& X, const KinPairs& kin, double kdiag, int order,
                                double tail, int max_iter, double tol, double h_max, double h_tol, int max_eval,
                                double rank_tol, bool proj);

// ---- reml_tau_gaussian.cpp
// s2g, s2e: the variance components; h = s2g / (s2g + s2e).
struct GaussianTau {
  double s2g = 0, s2e = 0, h = 0, h_bound = 0, m2l = 0, m2l_0 = 0;
  int evals = 0;
  std::vector<double> beta;
  std::vector<int> keep;
  NullPtr null;
};
// tol: Brent tolerance on h. Vp, s2_fit: the penalised fit and its residual variance.
GaussianTau reml_tau_gaussian(const View<double>& y, const MatrixView<double>& X, const KinPairs& kin, double kdiag, double h_max,
                              double tol, int max_eval, double rank_tol, const MatrixView<double>& Vp, double s2_fit, bool proj);

// ---- reml_tau_binomial.cpp
// iterations: scoring steps made.
struct BinomialTau {
  double h = 0, h_bound = 0, m2l = 0, m2l_0 = 0;
  int iterations = 0, evals = 0;
  bool converged = false;
  std::vector<double> beta;
  std::vector<int> keep;
  NullPtr null;
};
// y: 0 / 1. max_iter: scoring steps per value of h; mu_eps: fitted probabilities are kept in [mu_eps, 1 - mu_eps];
// start_iter, h_window, f_tol: the search (see the file). eta0: the linear predictors of a fit without kinship to start from,
// empty for none.
BinomialTau reml_tau_binomial(const View<double>& y, const MatrixView<double>& X, const KinPairs& kin, double kdiag, double h_max,
                              double tol, int max_iter, int max_eval, double mu_eps, int start_iter, double h_window,
                              double f_tol, double rank_tol, const MatrixView<double>& Vp, const View<double>& eta0, bool proj);

// ---- reml_tau_cox.cpp
// beta: the n_interval interval intercepts, then the covariates; base_time: the ends of the intervals; base_cumhaz: the
// cumulative baseline hazard there; keep: the intercept among them.
struct CoxTau {
  double h = 0, h_bound = 0, m2l = 0, m2l_0 = 0;
  int iterations = 0, evals = 0, n_interval = 0;
  bool converged = false;
  std::vector<double> beta, base_time, base_cumhaz;
  std::vector<int> keep;
  NullPtr null;
};
// time, status: as cox_null(); the interval indicators take the place of the intercept of X; the kinship has a unit diagonal.
// n_interval: intervals of the life table (fewer when there are fewer distinct event times); max_iter: iterations; mu_eps: the
// record probabilities are kept in [mu_eps, 1 - mu_eps]; beta0: coefficients of the covariates to start from (empty: 0).
CoxTau reml_tau_cox(const View<double>& time, const View<double>& status, const MatrixView<double>& X, const KinPairs& kin,
                    int n_interval, double h_max, double tol, int max_iter, int max_eval, double mu_eps, double f_tol,
                    double rank_tol, const View<double>& beta0, bool proj);

}  // namespace plink4r
#endif
