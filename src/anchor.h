// The coefficient of a variant in a logistic model, held by an anchor. A maximum likelihood estimate runs away when the
// carriers of a rare allele are all cases or hold no case, and the one step from the null model is then far off as well.
// The anchor adds c imaginary samples whose outcome is what the null model expects: with gt as in event_score.h, mu0 the
// means of the null model and h_i = w_i gt_i^2 / sum w gt^2 (they add up to 1), beta solves
//   sum_i gt_i [y_i - mu_i(beta) + c h_i (mu0_i - mu_i(beta))] = 0,   logit mu_i(beta) = logit mu0_i + beta gt_i.
// At beta = 0 the anchor is 0: the score test is not touched, and beta has the sign of the score. (Firth's penalty is this
// with 1/2 in the place of mu0_i and c = 1, which pulls towards a risk of one half and raises the number of cases.)
#ifndef PLINK4R_ANCHOR_H
#define PLINK4R_ANCHOR_H
#include <cmath>
#include "increasing_root.h"

namespace plink4r {

// What the model takes off the score at beta: m samples one by one, then n0 that share g0 and mu0, then those whose part
// is linear, of information rest (as cgf_binomial.h). var: sum w gt^2.
struct AnchoredScore {
  const double* g;
  const double* mu;
  int m;
  double n0, g0, mu0, rest, var, c;
  Slope operator()(double beta) const {
    Slope s{beta * rest, rest};
    if (n0 > 0) add(s, beta, g0, mu0, n0);
    for (int i = 0; i < m; ++i) add(s, beta, g[i], mu[i], 1.0);
    return s;
  }

 private:
  void add(Slope& s, double beta, double gi, double mi, double times) const {
    const double a = beta * gi, e = std::exp(-std::fabs(a));
    const double p = a > 0 ? mi / (mi + (1.0 - mi) * e) : mi * e / (1.0 - mi + mi * e);
    const double k = times * gi * (1.0 + c * mi * (1.0 - mi) * gi * gi / var);
    s.K1 += k * (p - mi);
    s.K2 += k * gi * p * (1.0 - p);
  }
};

// beta for the score whose one-step estimate is `step`; `step` itself where there is no solution.
inline double anchored_beta(const AnchoredScore& f, double step) {
  const Root r = increasing_root(f, step * f.var, f.var);
  return r.state == Root::kFound ? r.t : step;
}

}  // namespace plink4r
#endif
