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
#include <Eigen/Dense>
#include <cmath>
#include <vector>

namespace plink4r {

constexpr int kAnchorIter = 100, kAnchorHalve = 40;
constexpr double kAnchorTol = 1e-8;  // the squared length of the last step, in standard errors

// beta is the minimum of the convex f(beta) = sum_i k_i K_i(gt_i' beta) + beta' rest beta / 2 - u' beta, k_i = 1 + c h_i,
// K_i the cumulant generating function of y_i - mu0_i.
struct AnchoredModel {
  std::vector<double> G;   // S x (m + 1): gt of m samples one by one, then of the n0 (a real number) that share theirs
  std::vector<double> mu;  // m + 1: their mu0
  double n0 = 0;
  Eigen::MatrixXd rest;    // information of the samples whose part is linear
  Eigen::MatrixXd A;       // S x S
  double c = 0;
  std::vector<double> k;   // k_i; kept, as G and mu, from one variant to the next (memory not asked for again)

  // step: the one-step estimate A^-1 u; also the result where the search fails.
  Eigen::VectorXd solve(const Eigen::VectorXd& step) {
    const int S = static_cast<int>(A.rows()), m = static_cast<int>(mu.size());
    const Eigen::LLT<Eigen::MatrixXd> R(A);
    if (R.info() != Eigen::Success) return step;
    const Eigen::VectorXd u = A * step;
    const Eigen::MatrixXd Ai = R.solve(Eigen::MatrixXd::Identity(S, S));
    k.resize(m);
    for (int i = 0; i < m; ++i) {
      const double* gi = G.data() + static_cast<std::size_t>(i) * S;
      double h = 0;
      for (int j = 0; j < S; ++j)
        for (int l = 0; l < S; ++l) h += gi[j] * Ai(l, j) * gi[l];
      k[i] = (i < m - 1 ? 1.0 : n0) * (1.0 + c * mu[i] * (1.0 - mu[i]) * h);
    }
    // f at b, minus its gradient g and its Hessian I (lower triangle), in one pass
    Eigen::VectorXd b = Eigen::VectorXd::Zero(S), g(S), gn(S), d;
    Eigen::MatrixXd I(S, S), In(S, S);
    auto at = [&](const Eigen::VectorXd& x, Eigen::VectorXd& gr, Eigen::MatrixXd& H) {
      gr = u - rest * x;
      H = rest;
      double f = 0.5 * x.dot(rest * x) - u.dot(x);
      for (int i = 0; i < m; ++i) {
        const double* gi = G.data() + static_cast<std::size_t>(i) * S;
        double a = 0;
        for (int j = 0; j < S; ++j) a += gi[j] * x[j];
        // p and K_i as BinomialCgf has them, off one exponential
        const double e = std::exp(-std::fabs(a)), q = 1.0 - mu[i], D = a > 0 ? mu[i] + q * e : q + mu[i] * e;
        const double p = a > 0 ? mu[i] / D : mu[i] * e / D, r = k[i] * (p - mu[i]), v = k[i] * p * (1.0 - p);
        f += k[i] * (std::log(D) + (a > 0 ? a * q : -a * mu[i]));
        for (int j = 0; j < S; ++j) {
          gr[j] -= r * gi[j];
          for (int l = j; l < S; ++l) H(l, j) += v * gi[j] * gi[l];
        }
      }
      return f;
    };
    // from the one-step estimate, which is next to beta for all but the rare variants, or from 0 where f is lower there
    double f = at(step, g, I);
    if (f < 0) b = step; else f = at(b, g, I);
    for (int it = 0; it < kAnchorIter; ++it) {
      const Eigen::LLT<Eigen::MatrixXd> H(I);
      if (H.info() != Eigen::Success) return step;
      d = H.solve(g);
      const double gain = g.dot(d);
      if (!std::isfinite(gain)) return step;
      if (gain <= kAnchorTol) return b + d;
      double t = 1.0, fn = at(b + d, gn, In);
      for (int q = 0; q < kAnchorHalve && !(fn <= f - 1e-4 * t * gain); ++q) { t *= 0.5; fn = at(b + t * d, gn, In); }
      if (!(fn < f)) return gain < 1e-6 ? b : step;  // rounding error: as near as f tells
      b += t * d;
      f = fn; g.swap(gn); I.swap(In);
    }
    return step;
  }
};

}  // namespace plink4r
#endif
