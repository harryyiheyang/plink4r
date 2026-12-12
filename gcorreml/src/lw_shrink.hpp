// Bottom layer: analytical nonlinear shrinkage of a block's LD eigenvalues (Ledoit & Wolf 2020, Ann. Statist. 48(5):3043-3065,
// doi:10.1214/19-AOS1921), for the n_eff route [PI 2026-12-11: "在一条带上brent我是支持的，下界1000上界是本身面板参考40万"].
// Sample eigenvalues lam_1..lam_p of a block (the k stored ones, plus the p - k discarded ones filled as equal values carrying the
// rest of the trace p). Epanechnikov kernel K(u) = 3 / (4 sqrt5) (1 - u^2 / 5)_+ with local bandwidth h_j = lam_j h,
// h = n_panel^(-h_exp) (h_exp 1/3 as Ledoit-Wolf); density f(x) = (1/p) sum_j K((x - lam_j) / h_j) / h_j and its Hilbert transform
// Hf(x) = (1/pi) PV int f(t) / (t - x) dt, in closed form per kernel:
//   HK(u) = -3 u / (10 pi) + 3 / (4 sqrt5 pi) (1 - u^2 / 5) log|(sqrt5 - u) / (sqrt5 + u)|   [Hf(x) = (1/p) sum_j HK((x-lam_j)/h_j)/h_j]
// Shrunk eigenvalue (case c = p / n < 1): d(c) = lam / [(pi c lam f)^2 + (1 - c - pi c lam Hf)^2], and dd/dc analytically.
// f and Hf do not depend on c (the bandwidth uses the panel's n), so they are computed once per block; d(c) is O(k).
#ifndef GCORREML_LW_SHRINK_HPP
#define GCORREML_LW_SHRINK_HPP

#include <cmath>
#include <stdexcept>
#include <vector>

namespace gcorreml {

struct LwBlock {
  int p = 0;                 // SNPs in the block (trace of its LD)
  std::vector<double> lam;   // the k stored sample eigenvalues
  std::vector<double> f, hf; // f(lam_t), Hf(lam_t) at the stored eigenvalues
  double tail = 0;           // the value given to each of the p - k discarded eigenvalues
};

inline double lw_kernel(double u) {
  const double s5 = std::sqrt(5.0);
  return std::abs(u) < s5 ? 3.0 / (4.0 * s5) * (1.0 - u * u / 5.0) : 0.0;
}
inline double lw_hkernel(double u) {
  const double s5 = std::sqrt(5.0), pi = M_PI;
  const double r = std::abs(s5 - u) / std::abs(s5 + u);
  const double lg = (std::abs(u) == s5) ? 0.0 : std::log(r);
  return -3.0 * u / (10.0 * pi) + 3.0 / (4.0 * s5 * pi) * (1.0 - u * u / 5.0) * lg;
}

// lam: the k stored eigenvalues (any order); p: block size; n_panel: the panel's sample size; h_exp: bandwidth exponent
inline LwBlock lw_prepare(const std::vector<double>& lam, int p, double n_panel, double h_exp = 1.0 / 3.0) {
  LwBlock b;
  b.p = p;
  b.lam = lam;
  const int k = static_cast<int>(lam.size());
  if (k > p || p <= 0) throw std::runtime_error("lw_prepare: k > p");
  double kept = 0;
  for (double x : lam) kept += x;
  b.tail = p > k ? std::max(p - kept, 0.0) / (p - k) : 0.0;
  const double h = std::pow(n_panel, -h_exp);
  // kernel centres: the k stored values (weight 1 each) and the tail value (weight p - k)
  std::vector<double> cen(lam), wt(k, 1.0);
  if (p > k && b.tail > 0) { cen.push_back(b.tail); wt.push_back(static_cast<double>(p - k)); }
  b.f.assign(k, 0.0);
  b.hf.assign(k, 0.0);
  for (int t = 0; t < k; ++t) {
    double sf = 0, sh = 0;
    for (std::size_t j = 0; j < cen.size(); ++j) {
      const double hj = cen[j] * h, u = (lam[t] - cen[j]) / hj;
      sf += wt[j] * lw_kernel(u) / hj;
      sh += wt[j] * lw_hkernel(u) / hj;
    }
    b.f[t] = sf / p;
    b.hf[t] = sh / p;
  }
  return b;
}

// shrunk eigenvalues d_t(c) and their derivatives in c, c = p / n_eff < 1
inline void lw_shrunk(const LwBlock& b, double c, std::vector<double>& d, std::vector<double>* dd = nullptr) {
  if (!(c > 0 && c < 1)) throw std::runtime_error("lw_shrunk: c = p / n_eff must lie in (0, 1) (the closed form is the p < n case)");
  const int k = static_cast<int>(b.lam.size());
  d.resize(k);
  if (dd) dd->resize(k);
  for (int t = 0; t < k; ++t) {
    const double l = b.lam[t], pf = M_PI * l * b.f[t], ph = M_PI * l * b.hf[t];
    const double A = c * pf, Bt = 1.0 - c * (1.0 + ph), D = A * A + Bt * Bt;
    d[t] = l / D;
    if (dd) {
      const double dD = 2.0 * A * pf - 2.0 * Bt * (1.0 + ph);
      (*dd)[t] = -l * dD / (D * D);
    }
  }
}

}  // namespace gcorreml
#endif
