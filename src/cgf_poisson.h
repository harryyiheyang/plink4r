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
  Cumulants operator()(double t) const {
    Cumulants c{0.5 * t * t * rest, t * rest, rest};
    if (n0 > 0) add(c, t, g0, n0 * mu0);
    for (int i = 0; i < m; ++i) add(c, t, g[i], mu[i]);
    return c;
  }

 private:
  static void add(Cumulants& c, double t, double gi, double mi) {
    const double a = t * gi, e = std::expm1(a);
    c.K += mi * (e - a);
    c.K1 += gi * mi * e;
    c.K2 += gi * gi * mi * (e + 1.0);
  }
};

}  // namespace plink4r
#endif
