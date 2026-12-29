// REML of the variance components of a linear mixed model with a sparse kinship,
//   y = X beta + b + e,  b ~ N(0, s2g K),  e ~ N(0, s2e I),
// by one Brent search over h = s2g / (s2g + s2e): with H(h) = (1 - h) I + h K and V = s2 H, s2 is profiled out
// (s2 = y' P_H y / (n - p)) and
//   -2 l_R(h) = log|H| + log|X' H^-1 X| + (n - p) log(y' P_H y) + const.
// X'X, X'y, y'y are formed once; an evaluation at h factorises the related samples' block of H and solves with
// their rows only (kin_sparse.h). Returns the estimates and the null model for the association stream.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <cmath>
#include <vector>
#include "host.h"
#include "brent.h"
#include "covariates.h"
#include "null_object.h"

// y: n; X: n x p (with the intercept); ki, kj, kv: off-diagonal kinship entries (0-based samples, each pair
// once); kdiag: the diagonal of K. h is searched on [0, h_max], or up to the largest h at which
// H(h) is positive definite when that is smaller (h_bound). Columns of X that are a linear combination of
// earlier ones (rank_tol) are left out. Vp, s2_fit: the covariance of the
// coefficients and the residual variance of a penalised fit without kinship (gam), whose smoothing parameters are kept: the
// smooths are then random effects with their variance in proportion to s2 (kin_sparse.h, set_penalty; n - p above becomes
// n - p + rank S); empty for none. proj: also the null model for the association stream.
// Returns s2g (= tau), s2e, h, the -2 REML log-likelihood at h and at 0 (same constant), beta, keep (1-based
// columns of X used) and null (external pointer to the plink4r::NullModel; V^-1 = H^-1 / s2).
// [[Rcpp::export]]
Rcpp::List reml_tau_gaussian_cpp(const Rcpp::NumericVector& y, const Rcpp::NumericMatrix& X,
                                 const Rcpp::IntegerVector& ki, const Rcpp::IntegerVector& kj,
                                 const Rcpp::NumericVector& kv, double kdiag, double h_max, double tol,
                                 int max_eval, double rank_tol, const Rcpp::NumericMatrix& Vp,
                                 double s2_fit, bool proj) {
  const int n = y.size();
  int p = X.ncol();
  if (X.nrow() != n) plink4r::stop("y / X do not match");
  plink4r::require_pairs(ki, kj, kv);
  if (!(h_max > 0 && h_max < 1)) plink4r::stop("h_max must lie in (0, 1)");
  Rcpp::XPtr<plink4r::NullModel> null = plink4r::new_null(n, ki.begin(), kj.begin(), kv.begin(), ki.size(), kdiag);
  plink4r::NullModel& N = *null;
  const double* Xp = X.begin();
  std::vector<double> Xc;
  const std::vector<int> keep =
      plink4r::drop_aliased(N, Xp, p, Xc, rank_tol, Vp, s2_fit, [&]() { N.set_data(Xp, y.begin(), p); });
  if (n <= p) plink4r::stop("more covariates than samples");
  const double big = 1e300;
  const double h_top = N.h_bound(h_max, tol);  // H(h) is positive definite on [0, h_top]
  const double df = static_cast<double>(n - p + N.rank_S);
  auto m2l = [&](double h) {
    if (!N.solve(h) || !(N.quad > 0)) return big;
    return N.logdet + N.logdet_xox + df * std::log(N.quad);
  };
  const double f0 = m2l(0.0);
  if (f0 >= big) plink4r::stop("the null model without kinship cannot be fitted");
  plink4r::BrentResult br = plink4r::brent_min(m2l, 0.0, h_top, tol, tol * 1e-2, max_eval);
  double h = br.x, fh = br.fx;
  if (!(fh < f0)) { h = 0.0; fh = f0; }
  if (!N.solve(h)) plink4r::stop("V is not positive definite at the estimate");
  const double s2 = N.quad / df;
  if (proj) {
    N.project(Xp, y.begin(), nullptr, 1.0 / std::sqrt(s2));
    if (N.S.size()) std::vector<double>().swap(N.Vb);  // Q'z is not a projection
  }

  return Rcpp::List::create(
      Rcpp::Named("tau") = h * s2, Rcpp::Named("s2e") = (1.0 - h) * s2, Rcpp::Named("h") = h,
      Rcpp::Named("h_bound") = h_top, Rcpp::Named("m2l") = fh, Rcpp::Named("m2l_0") = f0, Rcpp::Named("evals") = br.evals + 1,
      Rcpp::Named("beta") = Rcpp::NumericVector(N.beta.data(), N.beta.data() + p), Rcpp::Named("keep") = plink4r::one_based(keep),
      Rcpp::Named("n_related") = N.K.nr, Rcpp::Named("pairs") = static_cast<double>(N.K.pairs),
      Rcpp::Named("null") = null);
}
