// The coefficients of a variant (g, and its interactions) in a logistic model, held together by an anchor. A maximum
// likelihood estimate runs away when the carriers of a rare allele are all cases or hold no case, and the one step from the
// null model is then far off as well. The anchor adds imaginary samples whose outcome is what the null model expects: with
// gt_i the row of sample i in the columns of the variant without the covariates (event_score.h), mu0 the means of the null
// model, A = sum w gt gt' and h_i = w_i gt_i' A^-1 gt_i (over the samples they add up to the number of coefficients), beta
// solves
//   sum_i gt_i [y_i - mu_i(beta) + c h_i (mu0_i - mu_i(beta))] = 0,   logit mu_i(beta) = logit mu0_i + gt_i' beta:
// c imaginary samples per coefficient. At beta = 0 the anchor is 0, so the score test is not touched. (Firth's penalty is
// this with 1/2 in the place of mu0_i and c = 1, which pulls towards a risk of one half and raises the number of cases.)
#ifndef PLINK4R_ANCHOR_H
#define PLINK4R_ANCHOR_H
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include "cgf_binomial.h"

namespace plink4r {

constexpr int kAnchorIter = 100, kAnchorHalve = 40;
constexpr double kAnchorTol = 1e-12;  // the squared length of the last step, in standard errors

// beta is the minimum of the convex f(beta) = sum_i k_i K_i(gt_i' beta) + beta' rest beta / 2 - u' beta, k_i = 1 + c h_i,
// K_i the cumulant generating function of y_i - mu0_i.
struct AnchoredModel {
  Eigen::MatrixXd G;       // S x (m + 1): gt of m samples one by one, then of the n0 (a real number) that share theirs
  std::vector<double> mu;  // m + 1: their mu0
  double n0 = 0;
  Eigen::MatrixXd rest;    // information of the samples whose part is linear
  Eigen::MatrixXd A;       // S x S
  double c = 0;

  // step: the one-step estimate A^-1 u; also the result where the search fails.
  Eigen::VectorXd solve(const Eigen::VectorXd& step) const {
    const int S = static_cast<int>(A.rows()), m = static_cast<int>(G.cols());
    const Eigen::LLT<Eigen::MatrixXd> R(A);
    if (R.info() != Eigen::Success) return step;
    const Eigen::VectorXd u = A * step;
    Eigen::MatrixXd B = G;
    R.matrixL().solveInPlace(B);
    Eigen::ArrayXd k(m);
    for (int i = 0; i < m; ++i) k[i] = (i < m - 1 ? 1.0 : n0) * (1.0 + c * mu[i] * (1.0 - mu[i]) * B.col(i).squaredNorm());
    auto value = [&](const Eigen::VectorXd& b) {
      const Eigen::VectorXd a = G.transpose() * b;
      double f = 0.5 * b.dot(rest * b) - u.dot(b);
      for (int i = 0; i < m; ++i) f += k[i] * BinomialCgf::log_mean(a[i], mu[i]);
      return f;
    };
    Eigen::VectorXd b = Eigen::VectorXd::Zero(S), d, g;
    Eigen::MatrixXd I;
    double f = 0;
    for (int it = 0; it < kAnchorIter; ++it) {
      const Eigen::VectorXd a = G.transpose() * b;
      Eigen::ArrayXd v(m);
      g = u - rest * b;
      for (int i = 0; i < m; ++i) {
        const double p = BinomialCgf::tilted_mean(a[i], mu[i]);
        g -= k[i] * (p - mu[i]) * G.col(i);
        v[i] = k[i] * p * (1.0 - p);
      }
      B = (G.array().rowwise() * v.sqrt().transpose()).matrix();
      I = rest;
      I.noalias() += B * B.transpose();
      const Eigen::LLT<Eigen::MatrixXd> H(I);
      if (H.info() != Eigen::Success) return step;
      d = H.solve(g);
      const double gain = g.dot(d);
      if (!std::isfinite(gain)) return step;
      if (gain <= kAnchorTol) return b + d;
      double t = 1.0, fn = value(b + d);
      for (int q = 0; q < kAnchorHalve && !(fn <= f - 1e-4 * t * gain); ++q) { t *= 0.5; fn = value(b + t * d); }
      if (!(fn < f)) return gain < 1e-6 ? b : step;  // rounding error: as near as f tells
      b += t * d;
      f = fn;
    }
    return step;
  }
};

}  // namespace plink4r
#endif
