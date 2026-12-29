// The saddlepoint approximation of the tails of a score U with mean 0 (Lugannani and Rice 1980 in the form of
// Barndorff-Nielsen; for GWAS Dey et al. 2017, fastSPA), given its cumulant generating function K (cgf_binomial.h,
// cgf_poisson.h): with t the root of K'(t) = u, w = sign(t) sqrt(2 (t u - K(t))), v = t sqrt(K''(t)),
//   P(U >= u) = 1 - Phi(w + log(v / w) / w).
#ifndef PLINK4R_SPA_H
#define PLINK4R_SPA_H
#include <algorithm>
#include <cmath>
#include <limits>
#include "nmath/dist.h"
#include "increasing_root.h"

namespace plink4r {

// A cumulant generating function K gives K(t) by value(t), and K'(t), K''(t) by slope(t).

// The log of P(U >= u) (u > 0) or P(U <= u) (u < 0); NaN when the approximation fails.
// var: K''(0).
template <class Cgf>
double spa_log_tail(const Cgf& cgf, double u, double var) {
  const Root r = increasing_root([&](double t) { return cgf.slope(t); }, u, var);
  // u is an end of the range of U: its point mass; beyond it, less
  if (r.state == Root::kFlat) return std::min(0.0, cgf.value(r.t) - r.t * u);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  if (r.state == Root::kFailed) return nan;
  const double w2 = 2.0 * (r.t * u - cgf.value(r.t));
  if (!(w2 > 1e-8)) return nan;  // u next to the mean: the normal approximation is the better one
  const double w = std::sqrt(w2), v = std::fabs(r.t) * std::sqrt(r.at.K2);
  return p4r_pnorm5(w + std::log(v / w) / w, 0.0, 1.0, 0, 1);
}

// |z| of the normal distribution with the two-sided P of u: P(U >= |u|) + P(U <= -|u|). NaN when a tail fails.
template <class Cgf>
double spa_z(const Cgf& cgf, double u, double var) {
  const double a = spa_log_tail(cgf, std::fabs(u), var), b = spa_log_tail(cgf, -std::fabs(u), var);
  if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
  const double m = std::max(a, b);
  if (std::isinf(m)) return std::numeric_limits<double>::quiet_NaN();
  const double lp = std::min(0.0, m + std::log1p(std::exp(std::min(a, b) - m)));
  return -p4r_qnorm5(lp - M_LN2, 0.0, 1.0, 1, 1);
}

}  // namespace plink4r
#endif
