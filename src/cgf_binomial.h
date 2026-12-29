// The cumulant generating function of U = sum_i g_i (y_i - mu_i), y_i binary with mean mu_i: m samples one by one, then
// n0 samples (a real number) that share g0 and mu0, then a normal variable of variance rest.
#ifndef PLINK4R_CGF_BINOMIAL_H
#define PLINK4R_CGF_BINOMIAL_H
#include <cmath>
#include "spa.h"

namespace plink4r {

struct BinomialCgf {
  const double* g;
  const double* mu;
  int m;
  double n0, g0, mu0, rest;
  double value(double t) const {
    double K = 0.5 * t * t * rest;
    if (n0 > 0) K += n0 * log_mean(t * g0, mu0);
    for (int i = 0; i < m; ++i) K += log_mean(t * g[i], mu[i]);
    return K;
  }
  Slope slope(double t) const {
    Slope c{t * rest, rest};
    if (n0 > 0) add(c, t, g0, mu0, n0);
    for (int i = 0; i < m; ++i) add(c, t, g[i], mu[i], 1.0);
    return c;
  }

  // log E exp(a (y - mi))
  static double log_mean(double a, double mi) {
    return a > 0 ? a * (1.0 - mi) + std::log(mi + (1.0 - mi) * std::exp(-a)) : std::log1p(mi * std::expm1(a)) - a * mi;
  }
  // the mean of y under its distribution tilted by a: logit p = logit mi + a
  static double tilted_mean(double a, double mi) {
    const double e = std::exp(-std::fabs(a));
    return a > 0 ? mi / (mi + (1.0 - mi) * e) : mi * e / (1.0 - mi + mi * e);
  }

 private:
  static void add(Slope& c, double t, double gi, double mi, double times) {
    const double p = tilted_mean(t * gi, mi);
    c.K1 += times * gi * (p - mi);
    c.K2 += times * gi * gi * p * (1.0 - p);
  }
};

}  // namespace plink4r
#endif
