// The saddlepoint approximation of the tails of a score U with mean 0 (Lugannani and Rice 1980 in the form of
// Barndorff-Nielsen; for GWAS Dey et al. 2017, fastSPA), given its cumulant generating function K (cgf_binomial.h,
// cgf_poisson.h): with t the root of K'(t) = u, w = sign(t) sqrt(2 (t u - K(t))), v = t sqrt(K''(t)),
//   P(U >= u) = 1 - Phi(w + log(v / w) / w).
#ifndef PLINK4R_SPA_H
#define PLINK4R_SPA_H
#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace plink4r {

struct Cumulants { double K, K1, K2; };  // K, K', K'' at t

constexpr int kSpaIter = 200;       // steps of the root search
constexpr double kSpaTol = 1e-10;   // of the root: (u - K')^2 / K''
constexpr double kSpaFlat = 1e-12;  // K'' / K''(0) from which K' has reached its limit

// The log of P(U >= u) (u > 0) or P(U <= u) (u < 0); NaN when the approximation fails.
// var: K''(0).
template <class Cgf>
double spa_log_tail(const Cgf& cgf, double u, double var) {
  const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
  // Newton's method kept between the ends known so far; the root has the sign of u, K' increases
  const double sign = u > 0 ? 1.0 : -1.0;
  double lo = 0.0, hi = inf, t = std::fabs(u) / var;  // |t|
  Cumulants c{0, 0, var};
  bool found = false;
  for (int it = 0; it < kSpaIter && !found; ++it) {
    c = cgf(sign * t);
    if (!std::isfinite(c.K) || !std::isfinite(c.K1) || !std::isfinite(c.K2)) {
      hi = t;
      t = 0.5 * (lo + hi);
      continue;
    }
    const double left = sign * (u - c.K1);
    if (left * left <= kSpaTol * c.K2) { found = true; break; }
    if (left > 0) lo = t; else hi = t;
    if (left > 0 && c.K2 < kSpaFlat * var) return std::min(0.0, c.K - sign * t * u);  // u is an end of the range of U: its
                                                                                    // point mass; beyond it, less
    double next = t + left / c.K2;
    if (!(next > lo && next < hi)) next = std::isinf(hi) ? 2.0 * t : 0.5 * (lo + hi);
    t = next;
  }
  if (!found) return nan;
  const double w2 = 2.0 * (sign * t * u - c.K);
  if (!(w2 > 1e-8)) return nan;  // u next to the mean: the normal approximation is the better one
  const double w = std::sqrt(w2), v = t * std::sqrt(c.K2);
  return R::pnorm(w + std::log(v / w) / w, 0.0, 1.0, 0, 1);
}

// |z| of the normal distribution with the two-sided P of u: P(U >= |u|) + P(U <= -|u|). NaN when a tail fails.
template <class Cgf>
double spa_z(const Cgf& cgf, double u, double var) {
  const double a = spa_log_tail(cgf, std::fabs(u), var), b = spa_log_tail(cgf, -std::fabs(u), var);
  if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
  const double m = std::max(a, b);
  if (std::isinf(m)) return std::numeric_limits<double>::quiet_NaN();
  const double lp = std::min(0.0, m + std::log1p(std::exp(std::min(a, b) - m)));
  return -R::qnorm(lp - M_LN2, 0.0, 1.0, 1, 1);
}

}  // namespace plink4r
#endif
