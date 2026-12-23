#ifndef GCORREML_IG_CS_PRIOR_H
#define GCORREML_IG_CS_PRIOR_H
// Log prior mass on the grid h (up to a constant) of h | u ~ IG(1 + k u, k u), u ~ scaled beta(1/2, 1/2), k = ((B - p) / p)^2:
// centred at 1, a spike at 1 for most blocks, p blocks expected away from it.
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <vector>

inline Eigen::ArrayXd ig_cs_log_prior(const Eigen::ArrayXd& h, double blocks, double p, int nodes) {
  const double k = std::pow((blocks - p) / p, 2), a = -std::log(k) - 12, b = 12;
  Eigen::ArrayXd out(h.size());
  std::vector<double> q(nodes);
  for (int j = 0; j < h.size(); ++j) {
    double mx = R_NegInf;
    for (int i = 0; i < nodes; ++i) {
      const double lu = a + (b - a) * i / (nodes - 1), ku = k * std::exp(lu), lw = lu - 1.5 * std::log1p(std::exp(lu));
      q[i] = lw + (1 + ku) * std::log(ku) - R::lgammafn(1 + ku) - (2 + ku) * std::log(h[j]) - ku / h[j];
      mx = std::max(mx, q[i]);
    }
    double s = 0; for (double x : q) s += std::exp(x - mx);
    out[j] = mx + std::log(s) + std::log(h[j]);
  }
  return out - out.maxCoeff();
}
#endif
