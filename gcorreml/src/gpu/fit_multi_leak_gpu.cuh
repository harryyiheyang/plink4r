// Middle layer, GPU: the joint AI-Newton fit of the multi-trait leakage model [PI 2026-12-11 "可以呀" to the likelihood;
// coordinator relays 05:33]. One cohort, S traits on one panel; per trait s and block b (dense, the existing pass):
//   w_sb ~ N(0, V_sb),  V_sb = sum_k v_sk F_bk + E_s I + T_s Lambda_b^{-1},
//   E_s = 1 + a + kappa sigma_s,  T_s = nu0 + nu1 sigma_s,  sigma_s = sum_k v_sk S_k / M  (= N_s h2_s / M),
// composite log-likelihood sum_s sum_b. Per trait the pass sees the linear component coefficients
// phi_s = (v_s0..v_sK, E_s, T_s); with J_s = d phi_s / d psi the trait's score and average information in the joint
// parameters psi = (v_1, ..., v_S, a, kappa, nu0, nu1) are J_s' sc and J_s' AI J_s (V is linear in phi), summed over traits;
// traits are linked only through (a, kappa, nu0, nu1). Bounds: v_s0 >= half its value per step (as the single-trait driver),
// v_sk >= 0 (k >= 1), kappa, nu0, nu1 >= 0, a free; a non-finite or lower log-likelihood halves the step. Standard errors:
// sandwich H^-1 J H^-1 over the free parameters, J clustered by block with every trait's score of a block pooled before
// the outer product, plus the neighbour cross products of the blocks.
#ifndef GCORREML_FIT_MULTI_LEAK_GPU_CUH
#define GCORREML_FIT_MULTI_LEAK_GPU_CUH

#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>
#include "add_terms_gpu.cuh"

namespace gcorreml {

struct MultiLeakOpts {
  int maxit = 100;
  double newton_tol = 1e-3;   // stop when the step's predicted gain is below this (nats)
  int cd_sweeps = 200;        // coordinate-descent sweeps of the bounded step direction
  int max_halvings = 10;      // step halvings before the fit stops
  bool fix_kappa = false, fix_nu1 = false, fix_nu0 = false;  // held at their start values (nested checks)
};

struct MultiLeakFit {
  Eigen::VectorXd psi;        // (v_1, ..., v_S, a, kappa, nu0, nu1)
  Eigen::MatrixXd cov;        // sandwich covariance (fixed parameters: 0)
  double ll = 0;
  int iters = 0, passes = 0;
  std::vector<double> ll_trait;
};

// set_trait(s): put trait s's whitened data on the device; S_k: [M, S_1..S_K]; nbr[b]: the blocks after b whose scores are
// correlated with b's
template <class Pass>
MultiLeakFit fit_multi_leak_gpu(Pass& dev, const std::function<void(int)>& set_trait, int S, int K, int B,
                                const Eigen::VectorXd& Sk, double M, const std::vector<std::vector<int>>& nbr,
                                const Eigen::VectorXd& psi0, const MultiLeakOpts& o) {
  using Eigen::MatrixXd;
  using Eigen::VectorXd;
  const int nv = K + 1, P = S * nv + 4, ia = S * nv, ik = ia + 1, in0 = ia + 2, in1 = ia + 3, nc = K + 3;
  auto iv = [&](int s, int k) { return s * nv + k; };
  std::vector<char> fixed(P, 0);
  fixed[ik] = o.fix_kappa; fixed[in0] = o.fix_nu0; fixed[in1] = o.fix_nu1;
  std::vector<int> fr;
  for (int i = 0; i < P; ++i) if (!fixed[i]) fr.push_back(i);
  MultiLeakFit out;
  out.ll_trait.assign(S, 0.0);
  auto sigma = [&](const VectorXd& p, int s) {
    double x = 0;
    for (int k = 0; k < nv; ++k) x += p[iv(s, k)] * Sk[k];
    return x / M;
  };
  // the trait's Jacobian d phi_s / d psi (nc x P)
  auto jac = [&](const VectorXd& p, int s) {
    MatrixXd Jm = MatrixXd::Zero(nc, P);
    const double sg = sigma(p, s);
    for (int k = 0; k < nv; ++k) {
      Jm(k, iv(s, k)) = 1.0;
      Jm(nv, iv(s, k)) = p[ik] * Sk[k] / M;
      Jm(nv + 1, iv(s, k)) = p[in1] * Sk[k] / M;
    }
    Jm(nv, ia) = 1.0; Jm(nv, ik) = sg;
    Jm(nv + 1, in0) = 1.0; Jm(nv + 1, in1) = sg;
    return Jm;
  };
  struct Eval { double ll = 0; VectorXd sc; MatrixXd H; MatrixXd G; std::vector<double> llt; };  // G: B x P block scores
  std::vector<detail::AddTerms> bt;
  auto evaluate = [&](const VectorXd& p, Eval& ev, bool need_blocks) {
    ev.ll = 0; ev.sc = VectorXd::Zero(P); ev.H = MatrixXd::Zero(P, P); ev.llt.assign(S, 0.0);
    if (need_blocks) ev.G = MatrixXd::Zero(B, P);
    for (int s = 0; s < S; ++s) {
      VectorXd phi(nc);
      for (int k = 0; k < nv; ++k) phi[k] = p[iv(s, k)];
      const double sg = sigma(p, s);
      phi[nv] = 1.0 + p[ia] + p[ik] * sg;
      phi[nv + 1] = p[in0] + p[in1] * sg;
      set_trait(s);
      dev.pass(phi, nullptr, bt);
      ++out.passes;
      const MatrixXd Jm = jac(p, s);
      VectorXd scp = VectorXd::Zero(nc);
      MatrixXd Ip = MatrixXd::Zero(nc, nc);
      for (int b = 0; b < B; ++b) {
        ev.llt[s] += bt[b].ll;
        scp += bt[b].sc;
        Ip += bt[b].I;
        if (need_blocks) ev.G.row(b) += (Jm.transpose() * bt[b].sc).transpose();
      }
      ev.ll += ev.llt[s];
      ev.sc += Jm.transpose() * scp;
      ev.H += Jm.transpose() * Ip * Jm;
    }
    return std::isfinite(ev.ll);
  };
  // bounded step direction: coordinate descent on sc'd - d'H d / 2 over the free parameters
  auto direction = [&](const VectorXd& p, const Eval& ev, double& gain) {
    VectorXd x = p;
    for (int sw = 0; sw < o.cd_sweeps; ++sw) {
      double mx = 0;
      for (int i : fr) {
        if (ev.H(i, i) <= 0) continue;
        const double g = ev.sc[i] - ev.H.row(i).dot(x - p);
        double xi = x[i] + g / ev.H(i, i);
        const bool base = i < ia && i % nv == 0;
        if (base) xi = std::max(xi, 0.5 * p[i]);
        else if (i < ia || i == ik || i == in0 || i == in1) xi = std::max(xi, 0.0);
        mx = std::max(mx, std::abs(xi - x[i]) * std::sqrt(ev.H(i, i)));
        x[i] = xi;
      }
      if (mx < 1e-10) break;
    }
    const VectorXd d = x - p;
    gain = ev.sc.dot(d) - 0.5 * d.dot(ev.H * d);
    return d;
  };
  VectorXd psi = psi0;
  Eval cur, trial;
  if (!evaluate(psi, cur, false)) throw std::runtime_error("multi_leak: log-likelihood not finite at the start values");
  for (int it = 0; it < o.maxit; ++it) {
    ++out.iters;
    double gain = 0;
    const VectorXd d = direction(psi, cur, gain);
    if (gain < o.newton_tol) break;
    bool ok = false;
    double f = 1.0;
    for (int h = 0; h <= o.max_halvings; ++h, f *= 0.5) {
      const VectorXd pn = psi + f * d;
      if (evaluate(pn, trial, false) && trial.ll > cur.ll) { psi = pn; std::swap(cur, trial); ok = true; break; }
    }
    if (!ok) break;
  }
  evaluate(psi, cur, true);
  out.psi = psi;
  out.ll = cur.ll;
  out.ll_trait = cur.llt;
  // sandwich over the free parameters
  const int nf = static_cast<int>(fr.size());
  MatrixXd Hf(nf, nf), Gf(B, nf);
  for (int a = 0; a < nf; ++a) {
    for (int c = 0; c < nf; ++c) Hf(a, c) = cur.H(fr[a], fr[c]);
    Gf.col(a) = cur.G.col(fr[a]);
  }
  MatrixXd Jc = Gf.transpose() * Gf;
  for (int b = 0; b < B; ++b)
    for (int u : nbr[b]) {
      const MatrixXd X = Gf.row(b).transpose() * Gf.row(u);
      Jc += X + X.transpose();
    }
  const MatrixXd Hi = Hf.ldlt().solve(MatrixXd::Identity(nf, nf));
  const MatrixXd Cf = Hi * Jc * Hi;
  out.cov = MatrixXd::Zero(P, P);
  for (int a = 0; a < nf; ++a) for (int c = 0; c < nf; ++c) out.cov(fr[a], fr[c]) = Cf(a, c);
  return out;
}

}  // namespace gcorreml
#endif
