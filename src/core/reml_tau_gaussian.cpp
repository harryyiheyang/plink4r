// REML of the variance components of a linear mixed model with a sparse kinship,
//   y = X beta + b + e,  b ~ N(0, s2g K),  e ~ N(0, s2e I),
// by one Brent search over h = s2g / (s2g + s2e): with H(h) = (1 - h) I + h K and V = s2 H, s2 is profiled out
// (s2 = y' P_H y / (n - p)) and
//   -2 l_R(h) = log|H| + log|X' H^-1 X| + (n - p) log(y' P_H y) + const.
// X'X, X'y, y'y are formed once; an evaluation at h factorises the related samples' block of H and solves with
// their rows only (kin_sparse.h). Returns the estimates and the null model for the association stream.
#include <Eigen/Dense>
#include <cmath>
#include <vector>
#include "host.h"
#include "brent.h"
#include "covariates.h"
#include "null_models.h"
#include "null_object.h"

namespace plink4r {

GaussianTau reml_tau_gaussian(const View<double>& y, const MatrixView<double>& X, const KinPairs& kin, double kdiag, double h_max,
                              double tol, int max_eval, double rank_tol, const MatrixView<double>& Vp, double s2_fit, bool proj) {
  const int n = y.size();
  int p = X.ncol();
  if (X.nrow() != n) stop("y / X do not match");
  kin.check();
  if (!(h_max > 0 && h_max < 1)) stop("h_max must lie in (0, 1)");
  NullPtr null = new_null(n, kin.i.begin(), kin.j.begin(), kin.v.begin(), kin.i.size(), kdiag);
  NullModel& N = *null;
  const double* Xp = X.begin();
  std::vector<double> Xc;
  const std::vector<int> keep =
      drop_aliased(N, Xp, p, Xc, rank_tol, Vp, s2_fit, [&]() { N.set_data(Xp, y.begin(), p); });
  if (n <= p) stop("more covariates than samples");
  const double big = 1e300;
  const double h_top = N.h_bound(h_max, tol);  // H(h) is positive definite on [0, h_top]
  const double df = static_cast<double>(n - p + N.rank_S);
  auto m2l = [&](double h) {
    if (!N.solve(h) || !(N.quad > 0)) return big;
    return N.logdet + N.logdet_xox + df * std::log(N.quad);
  };
  const double f0 = m2l(0.0);
  if (f0 >= big) stop("the null model without kinship cannot be fitted");
  BrentResult br = brent_min(m2l, 0.0, h_top, tol, tol * 1e-2, max_eval);
  double h = br.x, fh = br.fx;
  if (!(fh < f0)) { h = 0.0; fh = f0; }
  if (!N.solve(h)) stop("V is not positive definite at the estimate");
  const double s2 = N.quad / df;
  if (proj) {
    N.project(Xp, y.begin(), nullptr, 1.0 / std::sqrt(s2));
    if (N.S.size()) std::vector<double>().swap(N.Vb);  // Q'z is not a projection
  }

  GaussianTau fit;
  fit.s2g = h * s2; fit.s2e = (1.0 - h) * s2; fit.h = h; fit.h_bound = h_top; fit.m2l = fh; fit.m2l_0 = f0;
  fit.evals = br.evals + 1; fit.beta.assign(N.beta.data(), N.beta.data() + p); fit.keep = keep; fit.null = std::move(null);
  return fit;
}

}  // namespace plink4r
