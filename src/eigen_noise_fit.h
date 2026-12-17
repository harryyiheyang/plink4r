// Bottom layer of the summary-statistics PRS methods: the noise parameters (e, tau2) of the eigen data estimated from
// the residuals of a fit. Per kept eigen direction t (lambda_t, residual r_t = w_t - signal_t on the unscaled data):
//   n r_t ~ N(0, v_t),  v_t = e + tau2 / lambda_t,
//   l(e, tau2) = -1/2 sum_t [log v_t + y2_t / v_t],  y2_t = n E[r_t^2]
// (E over the beta of the fit: the sampled beta of a Gibbs draw, or the variational q, whose posterior-variance term
// must be in y2). The log v_t term is the normalising constant of the noise (the Jacobian of the whitening); without it
// the estimates are wrong. Fisher scoring finds the maximum with tau2 >= 0 and e >= e_floor; noise_mh draws (e, tau2)
// from l under a flat prior by an independence Metropolis-Hastings step whose proposal is a bivariate t (t_df degrees
// of freedom) centred at the maximum with scale I^{-1}: heavier tails than the likelihood, so a chain started far out
// (e.g. at gcorreml's values, many standard errors from the maximum) is not stuck there, as it is with a normal
// proposal.
#ifndef PLINK4R_EIGEN_NOISE_FIT_H
#define PLINK4R_EIGEN_NOISE_FIT_H

#include <cmath>
#include <random>
#include <limits>
#include <vector>

namespace plink4r {

struct NoiseLik {
  double ll = 0, ge = 0, gt = 0, iee = 0, iet = 0, itt = 0;  // log-likelihood, score, Fisher information
};

inline NoiseLik noise_lik(const std::vector<double>& y2, const std::vector<double>& lam, double e, double tau2) {
  NoiseLik o;
  for (std::size_t t = 0; t < y2.size(); ++t) {
    const double il = 1.0 / lam[t], v = e + tau2 * il, iv = 1.0 / v, a = y2[t] * iv * iv - iv, f = 0.5 * iv * iv;
    o.ll -= 0.5 * (std::log(v) + y2[t] * iv);
    o.ge += 0.5 * a;
    o.gt += 0.5 * a * il;
    o.iee += f;
    o.iet += f * il;
    o.itt += f * il * il;
  }
  return o;
}

// l over the directions [i0, i1) only (one LD block)
inline double noise_ll_range(const std::vector<double>& y2, const std::vector<double>& lam, std::size_t i0,
                             std::size_t i1, double e, double tau2) {
  double ll = 0;
  for (std::size_t t = i0; t < i1; ++t) { const double v = e + tau2 / lam[t]; ll -= 0.5 * (std::log(v) + y2[t] / v); }
  return ll;
}

// maximum of l by Fisher scoring (step halving until l does not decrease), tau2 >= 0 and e >= e_floor; returns the
// iterations used. On return e, tau2 hold the maximum.
inline int noise_mode(const std::vector<double>& y2, const std::vector<double>& lam, double& e, double& tau2,
                      double e_floor, int maxit, double tol, int max_halve = 60) {
  NoiseLik L = noise_lik(y2, lam, e, tau2);
  int it = 0;
  for (; it < maxit; ++it) {
    double de, dt;
    const bool at0 = tau2 <= 0 && L.gt <= 0;  // on the boundary with the score pointing out: e alone
    if (at0) { de = L.ge / L.iee; dt = 0; }
    else {
      const double det = L.iee * L.itt - L.iet * L.iet;
      de = (L.itt * L.ge - L.iet * L.gt) / det;
      dt = (L.iee * L.gt - L.iet * L.ge) / det;
    }
    double step = 1.0, e1 = e, t1 = tau2;
    NoiseLik L1;
    for (int h = 0; h < max_halve; ++h, step *= 0.5) {
      e1 = std::max(e + step * de, e_floor);
      t1 = std::max(tau2 + step * dt, 0.0);
      L1 = noise_lik(y2, lam, e1, t1);
      if (L1.ll >= L.ll - 1e-12 * std::fabs(L.ll)) break;
    }
    const double ch = std::fabs(e1 - e) / std::max(e, e_floor) + std::fabs(t1 - tau2) / std::max(tau2, 1e-12 + std::fabs(t1));
    e = e1; tau2 = t1; L = L1;
    if (ch < tol) { ++it; break; }
  }
  return it;
}

// one stochastic-approximation (SAEM / Robbins-Monro) step on (e, tau2): theta += a I(theta)^{-1} g(theta; y2), the score
// and Fisher information of l at the current theta from the residuals of the current draw (Fisher's identity: the root of
// the expected score is the maximum of the marginal likelihood, beta integrated out); a = 1 is one Fisher-scoring step,
// a decreasing a (sum a = inf, sum a^2 < inf) converges. tau2 >= 0 and e >= e_floor by projection.
inline void noise_sa_step(const std::vector<double>& y2, const std::vector<double>& lam, double& e, double& tau2,
                          double e_floor, double a) {
  const NoiseLik L = noise_lik(y2, lam, e, tau2);
  if (y2.empty()) return;
  double de, dt;
  const double det = L.iee * L.itt - L.iet * L.iet;
  // A single eigenvalue identifies e + tau2/lambda only. Hold tau2 fixed
  // and step in the identifiable direction when the Fisher matrix loses rank.
  if ((tau2 <= 0 && L.gt <= 0) || det <= std::numeric_limits<double>::epsilon() * L.iee * L.itt) {
    de = L.ge / L.iee;
    dt = 0;
  } else {
    de = (L.itt * L.ge - L.iet * L.gt) / det;
    dt = (L.iee * L.gt - L.iet * L.ge) / det;
  }
  e = std::max(e + a * de, e_floor);
  tau2 = std::max(tau2 + a * dt, 0.0);
}

// one independence MH draw of (e, tau2) | y2 under a flat prior on e >= e_floor, tau2 >= 0; proposal t_df(mode, I^{-1})
// at the maximum of l. Returns true when the proposal is accepted (e, tau2 updated).
inline bool noise_mh(const std::vector<double>& y2, const std::vector<double>& lam, double& e, double& tau2,
                     double e_floor, int maxit, double tol, double t_df, std::mt19937_64& eng) {
  double me = e, mt = tau2;
  noise_mode(y2, lam, me, mt, e_floor, maxit, tol);
  const NoiseLik Lm = noise_lik(y2, lam, me, mt);
  // covariance = I^{-1}; Cholesky of it for the draw, its inverse I for the proposal density
  const double det = Lm.iee * Lm.itt - Lm.iet * Lm.iet;
  const double cee = Lm.itt / det, cet = -Lm.iet / det, ctt = Lm.iee / det;
  const double l11 = std::sqrt(cee), l21 = cet / l11, l22 = std::sqrt(std::max(ctt - l21 * l21, 0.0));
  std::normal_distribution<double> N01;
  std::chi_squared_distribution<double> C(t_df);
  const double g = std::sqrt(t_df / C(eng)), z1 = N01(eng) * g, z2 = N01(eng) * g;
  const double pe = me + l11 * z1, pt = mt + l21 * z1 + l22 * z2;
  if (pe < e_floor || pt < 0) return false;
  auto logq = [&](double a, double b) {  // bivariate t density up to a constant
    const double x = a - me, y = b - mt;
    return -0.5 * (t_df + 2) * std::log1p((Lm.iee * x * x + 2 * Lm.iet * x * y + Lm.itt * y * y) / t_df);
  };
  const double lc = noise_lik(y2, lam, e, tau2).ll, lp = noise_lik(y2, lam, pe, pt).ll;
  const double la = lp - lc + logq(e, tau2) - logq(pe, pt);
  if (la >= 0 || std::uniform_real_distribution<double>(0.0, 1.0)(eng) < std::exp(la)) { e = pe; tau2 = pt; return true; }
  return false;
}

}  // namespace plink4r
#endif
