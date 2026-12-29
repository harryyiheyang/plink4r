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
  Cumulants operator()(double t) const {
    Cumulants c{0.5 * t * t * rest, t * rest, rest};
    if (n0 > 0) add(c, t, g0, mu0, n0);
    for (int i = 0; i < m; ++i) add(c, t, g[i], mu[i], 1.0);
    return c;
  }

 private:
  static void add(Cumulants& c, double t, double gi, double mi, double times) {
    const double a = t * gi, q = 1.0 - mi;
    double p, l;  // the mean of y_i tilted by a, and log E exp(a y_i)
    if (a > 0) {
      const double d = mi + q * std::exp(-a);
      p = mi / d; l = a + std::log(d);
    } else {
      const double e = mi * std::exp(a), d = q + e;
      p = e / d; l = std::log(d);
    }
    c.K += times * (l - a * mi);
    c.K1 += times * gi * (p - mi);
    c.K2 += times * gi * gi * p * (1.0 - p);
  }
};

}  // namespace plink4r
#endif
