#ifndef GCORREML_LD_INTERCEPT_H
#define GCORREML_LD_INTERCEPT_H
// Plain LD score regression of capped z^2: E z_j^2 = e + s l_j, weights 1 / (l_j (e + s l_j)^2), iterated. It gives
// the noise e and the polygenic slope s = N h2 / M that the SuSiE step takes as its background.
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

struct LdLine { double e = 1, slope = 0; int iterations = 0; };

inline LdLine ld_intercept(const Rcpp::NumericVector& z, const Rcpp::NumericVector& ldscore, double z2_cap, double e_min,
                            int maxit, double tol) {
  const R_xlen_t M = z.size();
  double e = 1, s = 0;
  int it = 0;
  for (; it < maxit; ++it) {
    double w0 = 0, wx = 0, wxx = 0, wy = 0, wxy = 0;
    for (R_xlen_t j = 0; j < M; ++j) {
      if (!std::isfinite(z[j]) || !std::isfinite(ldscore[j])) continue;
      const double l = std::max(ldscore[j], 1.0), y = std::min(z[j] * z[j], z2_cap), f = e + s * l, w = 1 / (l * f * f);
      w0 += w; wx += w * l; wxx += w * l * l; wy += w * y; wxy += w * l * y;
    }
    const double d = w0 * wxx - wx * wx;
    if (!(d > 0)) throw std::runtime_error("the LD scores do not vary");
    double s1 = std::max((w0 * wxy - wx * wy) / d, 0.0), e1 = (wy - s1 * wx) / w0;
    if (e1 < e_min) { e1 = e_min; s1 = std::max((wxy - e1 * wx) / wxx, 0.0); }
    const double ch = std::fabs(e1 - e) + std::fabs(s1 - s) * wx / w0;
    e = e1; s = s1;
    if (ch < tol) { ++it; break; }
  }
  LdLine out; out.e = e; out.slope = s; out.iterations = it;
  return out;
}
#endif
