// The root t of f(t) = u for an increasing f with f(0) = 0.
#ifndef PLINK4R_INCREASING_ROOT_H
#define PLINK4R_INCREASING_ROOT_H
#include <cmath>
#include <limits>

namespace plink4r {

struct Slope { double K1, K2; };  // f(t) and f'(t)

constexpr int kRootIter = 200;
constexpr double kRootTol = 1e-8;    // (u - f)^2 / f'
constexpr double kRootFlat = 1e-12;  // f' / f'(0) from which f has reached its limit

struct Root {
  enum { kFound, kFlat, kFailed } state;  // kFlat: f reached its limit before u; t is where that was seen
  double t;
  Slope at;
};

// Newton's method, kept between the ends known so far. slope0: f'(0).
template <class F>
Root increasing_root(const F& f, double u, double slope0) {
  const double inf = std::numeric_limits<double>::infinity();
  const double sign = u > 0 ? 1.0 : -1.0;  // that of the root
  double lo = 0.0, hi = inf, t = std::fabs(u) / slope0;
  for (int it = 0; it < kRootIter; ++it) {
    const Slope c = f(sign * t);
    if (!std::isfinite(c.K1) || !std::isfinite(c.K2)) {
      hi = t;
      t = 0.5 * (lo + hi);
      continue;
    }
    const double left = sign * (u - c.K1);
    if (left * left <= kRootTol * c.K2) return {Root::kFound, sign * t, c};
    if (left > 0 && c.K2 < kRootFlat * slope0) return {Root::kFlat, sign * t, c};
    if (left > 0) lo = t; else hi = t;
    double next = t + left / c.K2;
    if (!(next > lo && next < hi)) next = std::isinf(hi) ? 2.0 * t : 0.5 * (lo + hi);
    t = next;
  }
  return {Root::kFailed, sign * t, {0, 0}};
}

}  // namespace plink4r
#endif
