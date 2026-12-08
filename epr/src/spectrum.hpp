// Bottom layer: the population variance along each sample eigenvector of a low-rank LD block, from the kept sample
// eigenvalues alone (Ledoit & Peche 2011; analytical form of Ledoit & Wolf 2020, Ann. Stat. 48:3043).
//
//   delta(lambda) = lambda / { [pi c lambda f(lambda)]^2 + [1 - c - pi c lambda Hf(lambda)]^2 },   c = r / n
//
// f is the density of the r kept (nonzero) sample eigenvalues and Hf its Hilbert transform, both estimated with the
// Epanechnikov kernel, whose Hilbert transform is closed form:
//   k(x)  = 3/(4 sqrt5) (1 - x^2/5)            on |x| <= sqrt5
//   Hk(x) = -3x/(10 pi) + 3/(4 sqrt5 pi) (1 - x^2/5) log|(sqrt5 - x)/(sqrt5 + x)|
//   f(x)  = (1/r) sum_j k((x - lambda_j)/h_j) / h_j,   h_j = lambda_j n^(-bw)
// Low rank [PI's call: "你为什么不能假设数据就是low-rank的"]: the p - r dropped eigenvalues are exact zeros; their
// point mass has Hilbert transform -1/(pi x), which turns c = p/n into c = r/n and leaves the formula on the r kept
// eigenvalues unchanged.
#ifndef EPR_SPECTRUM_HPP
#define EPR_SPECTRUM_HPP

#include <Eigen/Dense>
#include <cmath>
#include <stdexcept>

namespace epr {

using Eigen::VectorXd;

inline double epan_kernel(double x) {
  const double a = 1.0 - x * x / 5.0;
  return a > 0 ? 3.0 / (4.0 * std::sqrt(5.0)) * a : 0.0;
}

// Far from the kernel the two terms of the closed form cancel (each grows like x, their sum decays like 1/x) and the
// closed form loses all its digits, so for |x| > far the moment series is used instead:
//   Hk(x) = -(1/pi) sum_m mu_2m / x^(2m+1),   mu_2m = 3 5^m / ((2m+1)(2m+3))   (the even moments of k)
inline double epan_hilbert(double x, double far = 10.0) {
  const double s5 = std::sqrt(5.0), pi = 3.14159265358979323846;
  const double ax = std::abs(x);
  if (ax > far) {
    const double q = 5.0 / (x * x);
    double s = 0, t = 1.0;   // t = (5 / x^2)^m
    for (int m = 0; m < 60; ++m) {
      const double term = 3.0 * t / ((2.0 * m + 1.0) * (2.0 * m + 3.0));
      s += term;
      if (term < 1e-17 * s) break;
      t *= q;
    }
    return -s / (pi * x);
  }
  double v = -3.0 * x / (10.0 * pi);
  if (ax != s5) v += 3.0 / (4.0 * s5 * pi) * (1.0 - x * x / 5.0) * std::log(std::abs((s5 - x) / (s5 + x)));
  return v;
}

struct LwSpectrum {
  double c = 0;      // r / n
  VectorXd f, hf;    // density of the kept eigenvalues and its Hilbert transform, at each kept eigenvalue
  VectorXd delta;    // population variance along each sample eigenvector
};

// lam: the r kept sample eigenvalues (positive, any order); n: sample size of the panel; bw: bandwidth exponent.
inline LwSpectrum lw_spectrum(const VectorXd& lam, double n, double bw = 1.0 / 3.0) {
  const int r = static_cast<int>(lam.size());
  if (r < 1) throw std::runtime_error("lw_spectrum: no eigenvalues");
  if (!(n > r)) throw std::runtime_error("lw_spectrum: needs n > r");
  if (!(lam.minCoeff() > 0)) throw std::runtime_error("lw_spectrum: eigenvalues must be positive");
  const double pi = 3.14159265358979323846, hn = std::pow(n, -bw);
  LwSpectrum s;
  s.c = r / n;
  s.f.resize(r);
  s.hf.resize(r);
  s.delta.resize(r);
  for (int i = 0; i < r; ++i) {
    double f = 0, hf = 0;
    for (int j = 0; j < r; ++j) {
      const double h = lam[j] * hn, x = (lam[i] - lam[j]) / h;
      f += epan_kernel(x) / h;
      hf += epan_hilbert(x) / h;
    }
    f /= r;
    hf /= r;
    const double a = pi * s.c * lam[i] * f, b = 1.0 - s.c - pi * s.c * lam[i] * hf;
    s.f[i] = f;
    s.hf[i] = hf;
    s.delta[i] = lam[i] / (a * a + b * b);
  }
  return s;
}

}  // namespace epr

#endif
