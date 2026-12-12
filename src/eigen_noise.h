// Whitening of the eigen-space PRS likelihood by the gcorreml noise model Var(w_t) = (e + tau2 / lambda_t) / n
// (intercept e and tau2 estimated by gcorreml's tau2 model on the same panel and truncation, passed in as fixed
// numbers). Each eigen direction of the data (w) and of the design (V = U Lambda^{1/2} rows) is multiplied by
// scale(lambda_t) = 1 / sqrt(e + tau2 / lambda_t), after which the residual variance is 1/n per direction and the
// methods run unchanged. e = 1, tau2 = 0 is the old model; callers skip the scaling entirely then, so the default
// reproduces the previous results bit for bit.
#ifndef PLINK4R_EIGEN_NOISE_H
#define PLINK4R_EIGEN_NOISE_H

#include <cmath>

namespace plink4r {

struct EigenNoise {
  double e = 1.0, tau2 = 0.0;
  bool on() const { return e != 1.0 || tau2 != 0.0; }
  // lambda at or below the floor carries no data (w is zeroed there); the flat part alone applies.
  float scale(double lambda, double lam_floor = 1e-8) const {
    const double l = lambda > lam_floor ? lambda : lam_floor;
    return (float)(1.0 / std::sqrt(e + tau2 / l));
  }
};

}  // namespace plink4r
#endif
