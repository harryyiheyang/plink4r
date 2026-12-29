// The cumulant generating function of U = sum_i g_i (d_i - mu_i), d_i a Poisson count with mean mu_i (the Cox model: the
// events of sample i, mu_i those expected; cox_null.cpp): m samples one by one, then n0 samples that share g0
// and mu0, then a normal variable of variance rest (as cgf_binomial.h).
#ifndef PLINK4R_CGF_POISSON_H
#define PLINK4R_CGF_POISSON_H
#include <cmath>
#include "spa.h"

namespace plink4r {

struct PoissonCgf {
  const double* g;
  const double* mu;
  int m;
  double n0, g0, mu0, rest;
  double value(double t) const {
    double K = 0.5 * t * t * rest;
    if (n0 > 0) K += n0 * mu0 * (std::expm1(t * g0) - t * g0);
    for (int i = 0; i < m; ++i) K += mu[i] * (std::expm1(t * g[i]) - t * g[i]);
    return K;
  }
  Slope slope(double t) const {
    Slope c{t * rest, rest};
    if (n0 > 0) add(c, t, g0, n0 * mu0);
    for (int i = 0; i < m; ++i) add(c, t, g[i], mu[i]);
    return c;
  }

 private:
  static void add(Slope& c, double t, double gi, double mi) {
    const double e = mi * std::exp(t * gi);
    c.K1 += gi * (e - mi);
    c.K2 += gi * gi * e;
  }
};

}  // namespace plink4r
#endif
