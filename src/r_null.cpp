// R's entries to the null models of the scans (core/null_models.h). keep: 1-based columns of X used; null: the external
// pointer of the plink4r::NullModel.
#include "null_models.h"
#include "r_types.h"

using plink4r::numeric;
using plink4r::one_based;
using plink4r::owned;
using plink4r::view;

static plink4r::KinPairs pairs(const Rcpp::IntegerVector& ki, const Rcpp::IntegerVector& kj, const Rcpp::NumericVector& kv) {
  return {view(ki), view(kj), view(kv)};
}

// [[Rcpp::export]]
Rcpp::List null_unpenalised_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericVector& resid,
                                const Rcpp::NumericVector& mu, const std::string& family, double mu_min) {
  const auto null = owned(plink4r::null_unpenalised(view(X), view(resid), view(mu), family, mu_min));
  return Rcpp::List::create(Rcpp::Named("null") = null, Rcpp::Named("rank") = null->p);
}

// [[Rcpp::export]]
Rcpp::List null_penalised_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericMatrix& Vp, double s2,
                              const Rcpp::NumericVector& resid, const Rcpp::NumericVector& mu,
                              const std::string& family, double mu_min, double yPy) {
  const auto null = owned(plink4r::null_penalised(view(X), view(Vp), s2, view(resid), view(mu), family, mu_min, yPy));
  return Rcpp::List::create(Rcpp::Named("null") = null, Rcpp::Named("rank") = null->p);
}

// [[Rcpp::export]]
Rcpp::List null_transformation_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericMatrix& C, const Rcpp::NumericMatrix& D,
                                   const Rcpp::NumericVector& delta) {
  int rank = 0;
  const auto null = owned(plink4r::null_transformation(view(X), view(C), view(D), view(delta), rank));
  return Rcpp::List::create(Rcpp::Named("null") = null, Rcpp::Named("rank") = rank);
}

// [[Rcpp::export]]
Rcpp::List cox_null_cpp(const Rcpp::NumericVector& time, const Rcpp::NumericVector& status,
                        const Rcpp::NumericMatrix& X, int max_iter, double mu_eps, double f_tol, double rank_tol,
                        bool proj) {
  plink4r::CoxFit f = plink4r::cox_null(view(time), view(status), view(X), max_iter, mu_eps, f_tol, rank_tol, proj);
  const auto null = owned(std::move(f.null));
  return Rcpp::List::create(
      Rcpp::Named("m2l") = f.m2l, Rcpp::Named("iterations") = f.iterations, Rcpp::Named("converged") = f.converged,
      Rcpp::Named("beta") = numeric(f.beta), Rcpp::Named("keep") = one_based(f.keep),
      Rcpp::Named("base_time") = numeric(f.base_time), Rcpp::Named("base_cumhaz") = numeric(f.base_cumhaz),
      Rcpp::Named("null") = null);
}

// [[Rcpp::export]]
Rcpp::List bernstein_null_cpp(const Rcpp::NumericVector& y, const Rcpp::NumericMatrix& X, int order, double tail,
                              int max_iter, double tol, double rank_tol, bool proj) {
  plink4r::BernsteinFit f = plink4r::bernstein_null(view(y), view(X), order, tail, max_iter, tol, rank_tol, proj);
  const auto null = owned(std::move(f.null));
  return Rcpp::List::create(
      Rcpp::Named("delta") = numeric(f.delta), Rcpp::Named("support") = Rcpp::NumericVector::create(f.a, f.b),
      Rcpp::Named("loglik") = f.loglik, Rcpp::Named("beta") = numeric(f.beta), Rcpp::Named("keep") = one_based(f.keep),
      Rcpp::Named("iterations") = f.iterations, Rcpp::Named("converged") = f.converged, Rcpp::Named("hy") = numeric(f.hy),
      Rcpp::Named("null") = null);
}

// tau = s2g.
// [[Rcpp::export]]
Rcpp::List reml_tau_gaussian_cpp(const Rcpp::NumericVector& y, const Rcpp::NumericMatrix& X,
                                 const Rcpp::IntegerVector& ki, const Rcpp::IntegerVector& kj,
                                 const Rcpp::NumericVector& kv, double kdiag, double h_max, double tol,
                                 int max_eval, double rank_tol, const Rcpp::NumericMatrix& Vp,
                                 double s2_fit, bool proj) {
  plink4r::GaussianTau f = plink4r::reml_tau_gaussian(view(y), view(X), pairs(ki, kj, kv), kdiag, h_max, tol, max_eval, rank_tol,
                                                    view(Vp), s2_fit, proj);
  const auto null = owned(std::move(f.null));
  return Rcpp::List::create(
      Rcpp::Named("tau") = f.s2g, Rcpp::Named("s2e") = f.s2e, Rcpp::Named("h") = f.h, Rcpp::Named("h_bound") = f.h_bound,
      Rcpp::Named("m2l") = f.m2l, Rcpp::Named("m2l_0") = f.m2l_0, Rcpp::Named("evals") = f.evals,
      Rcpp::Named("beta") = numeric(f.beta), Rcpp::Named("keep") = one_based(f.keep),
      Rcpp::Named("n_related") = null->K.nr, Rcpp::Named("pairs") = static_cast<double>(null->K.pairs),
      Rcpp::Named("null") = null);
}

// tau = h.
// [[Rcpp::export]]
Rcpp::List reml_tau_binomial_cpp(const Rcpp::NumericVector& y, const Rcpp::NumericMatrix& X,
                                 const Rcpp::IntegerVector& ki, const Rcpp::IntegerVector& kj,
                                 const Rcpp::NumericVector& kv, double kdiag, double h_max, double tol,
                                 int max_iter, int max_eval, double mu_eps, int start_iter,
                                 double h_window, double f_tol, double rank_tol,
                                 const Rcpp::NumericMatrix& Vp, const Rcpp::NumericVector& eta0, bool proj) {
  plink4r::BinomialTau f =
      plink4r::reml_tau_binomial(view(y), view(X), pairs(ki, kj, kv), kdiag, h_max, tol, max_iter, max_eval, mu_eps, start_iter,
                                 h_window, f_tol, rank_tol, view(Vp), view(eta0), proj);
  const auto null = owned(std::move(f.null));
  return Rcpp::List::create(
      Rcpp::Named("tau") = f.h, Rcpp::Named("h_bound") = f.h_bound, Rcpp::Named("m2l") = f.m2l, Rcpp::Named("m2l_0") = f.m2l_0,
      Rcpp::Named("iterations") = f.iterations, Rcpp::Named("evals") = f.evals, Rcpp::Named("converged") = f.converged,
      Rcpp::Named("beta") = numeric(f.beta), Rcpp::Named("keep") = one_based(f.keep),
      Rcpp::Named("n_related") = null->K.nr, Rcpp::Named("pairs") = static_cast<double>(null->K.pairs),
      Rcpp::Named("null") = null);
}

// tau = h.
// [[Rcpp::export]]
Rcpp::List reml_tau_cox_cpp(const Rcpp::NumericVector& time, const Rcpp::NumericVector& status,
                            const Rcpp::NumericMatrix& X, const Rcpp::IntegerVector& ki,
                            const Rcpp::IntegerVector& kj, const Rcpp::NumericVector& kv, int n_interval,
                            double h_max, double tol, int max_iter, int max_eval, double mu_eps, double f_tol,
                            double rank_tol, const Rcpp::NumericVector& beta0, bool proj) {
  plink4r::CoxTau f = plink4r::reml_tau_cox(view(time), view(status), view(X), pairs(ki, kj, kv), n_interval, h_max, tol, max_iter,
                                          max_eval, mu_eps, f_tol, rank_tol, view(beta0), proj);
  const auto null = owned(std::move(f.null));
  return Rcpp::List::create(
      Rcpp::Named("tau") = f.h, Rcpp::Named("h_bound") = f.h_bound, Rcpp::Named("m2l") = f.m2l, Rcpp::Named("m2l_0") = f.m2l_0,
      Rcpp::Named("iterations") = f.iterations, Rcpp::Named("evals") = f.evals, Rcpp::Named("converged") = f.converged,
      Rcpp::Named("beta") = numeric(f.beta), Rcpp::Named("keep") = one_based(f.keep),
      Rcpp::Named("n_interval") = f.n_interval, Rcpp::Named("base_time") = numeric(f.base_time),
      Rcpp::Named("base_cumhaz") = numeric(f.base_cumhaz), Rcpp::Named("n_related") = null->K.nr,
      Rcpp::Named("pairs") = static_cast<double>(null->K.pairs), Rcpp::Named("null") = null);
}

// h = rho.
// [[Rcpp::export]]
Rcpp::List reml_tau_bernstein_cpp(const Rcpp::NumericVector& y, const Rcpp::NumericMatrix& X,
                                  const Rcpp::IntegerVector& ki, const Rcpp::IntegerVector& kj,
                                  const Rcpp::NumericVector& kv, double kdiag, int order, double tail, int max_iter,
                                  double tol, double h_max, double h_tol, int max_eval, double rank_tol, bool proj) {
  plink4r::BernsteinFit f = plink4r::reml_tau_bernstein(view(y), view(X), pairs(ki, kj, kv), kdiag, order, tail, max_iter, tol,
                                                      h_max, h_tol, max_eval, rank_tol, proj);
  const auto null = owned(std::move(f.null));
  return Rcpp::List::create(
      Rcpp::Named("delta") = numeric(f.delta), Rcpp::Named("support") = Rcpp::NumericVector::create(f.a, f.b),
      Rcpp::Named("loglik") = f.loglik, Rcpp::Named("h") = f.h, Rcpp::Named("h_bound") = f.h_bound, Rcpp::Named("m2l") = f.m2l,
      Rcpp::Named("m2l_0") = f.m2l_0, Rcpp::Named("evals") = f.evals, Rcpp::Named("beta") = numeric(f.beta),
      Rcpp::Named("keep") = one_based(f.keep), Rcpp::Named("iterations") = f.iterations,
      Rcpp::Named("converged") = f.converged, Rcpp::Named("hy") = numeric(f.hy), Rcpp::Named("n_related") = null->K.nr,
      Rcpp::Named("pairs") = static_cast<double>(null->K.pairs), Rcpp::Named("null") = null);
}
