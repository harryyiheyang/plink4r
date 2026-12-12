// Bottom layer of the summary-statistics PRS methods: the noise of the whitened eigen data per eigen direction.
// gcorreml's single-trait model (intercept and tau2 of the tau2 fit at eigen cutoff 0.995): per LD block
//   w_t ~ N(signal_t, (e + tau2 / lambda_t) / n),  w = Lambda^{-1/2} U' b,
// so scaling direction t of the data and of the LD factor by s_t = 1 / sqrt(e + tau2 / lambda_t) returns the noise to
// I / n, the noise every method here assumes. e = 1, tau2 = 0 gives s_t = 1 exactly (the methods unchanged).
#ifndef PLINK4R_EIGEN_NOISE_H
#define PLINK4R_EIGEN_NOISE_H

#include <algorithm>
#include <cmath>

namespace plink4r {

// s_t for an eigenvalue lambda (floored at lam_floor)
inline float eigen_noise_scale(double lambda, double e, double tau2, double lam_floor = 1e-8) {
  return static_cast<float>(1.0 / std::sqrt(e + tau2 / std::max(lambda, lam_floor)));
}

}  // namespace plink4r
#endif
