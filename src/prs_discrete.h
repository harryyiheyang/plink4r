#ifndef PLINK4R_PRS_DISCRETE_H
#define PLINK4R_PRS_DISCRETE_H
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>

namespace plink4r {
// Convert an entire row before drawing. A draw can return early, a posterior cannot.
inline double normalise_log_mass(double* p, int n) {
  const double hi = *std::max_element(p, p + n);
  if (!std::isfinite(hi)) throw std::runtime_error("no finite categorical mass");
  double sum = 0;
  for (int i = 0; i < n; ++i) { p[i] = std::exp(p[i] - hi); sum += p[i]; }
  if (!std::isfinite(sum)) throw std::runtime_error("non-finite categorical mass");
  for (int i = 0; i < n; ++i) p[i] /= sum;
  return hi + std::log(sum);
}

inline int categorical(const double* p, int n, double u) {
  int last = 0;
  for (int i = 0; i < n; ++i) {
    if (p[i] > 0) last = i;
    u -= p[i];
    if (u < 0) return i;
  }
  return last;
}

inline int draw_noise_row(const double* prior, const double* ll, double* p, int n, double u) {
  for (int i = 0; i < n; ++i) p[i] = std::log(prior[i]) + ll[i];
  normalise_log_mass(p, n);
  return categorical(p, n, u);
}

// Between noise updates, record the actual held state, including the warm start.
inline void add_noise_state(double* sum, const double* p, int n, int state, bool refreshed) {
  if (refreshed) for (int k = 0; k < n; ++k) sum[k] += p[k];
  else sum[state] += 1.;
}
}
#endif
