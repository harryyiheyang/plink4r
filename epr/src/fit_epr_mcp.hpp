// EPR, middle layer, fit: gcorreml's MCP fit of the annotation components (../../gcorreml/src/fit_strat_mcp.hpp, commit
// ba8a9cc; its header describes the objective, the threshold rules, the step and the conditional BH), copied and edited
// for the EPR block law (epr_terms.hpp) [PI: "我觉得你直接改它"]. Differences from the original:
//   - the blocks are EprBlock and every pass calls epr_terms; theta has one more entry, tau2 (last), not penalised,
//     kept >= 0, estimated unless fit_tau is false (then it stays at its start value; 0 is gcorreml's model);
//   - blocks are independent [PI: "我们这个方法是不做2x2，只当块对角的（第一阶段）"]: J, the variance of the score, is the
//     sum of the blocks' score outer products, with no neighbour terms;
//   - the fit stops with an error when a block's V is not positive definite at the start.
// The options and the result (McpOpts, McpFit) and allocate_baseline are gcorreml's.
// fit_epr_base: the baseline-only fit (v_0, e and tau2, every annotation at 0): the start of the MCP fit, so that the
// score tests of the annotations are taken under a null that already holds tau2.
#ifndef FIT_EPR_MCP_HPP
#define FIT_EPR_MCP_HPP

#include <stdexcept>
#include "epr_terms.hpp"
#include "fit_strat_mcp.hpp"

namespace gcorreml {

// blocks: the data (kernels read, inverse eigenvalues set); v0, e0, tau0: the start (baseline, intercept, tau2).
inline McpFit fit_epr_mcp(const std::vector<EprBlock>& blocks, double v0, double e0, double tau0, bool fit_tau, int K,
                          const McpOpts& o) {
  const int B = static_cast<int>(blocks.size()), np = K + 3, ie = K + 1, it = K + 2;
  McpFit out;
  struct Total { double ll = 0; VectorXd sc; MatrixXd I; };
  std::vector<detail::AddTerms> cur(B), trial(B);
  std::vector<char> active(K, 1);
  // blocks largest first, so the dynamic schedule does not end on a large block [PI: "批准...提速"]
  std::vector<int> order(B);
  for (int b = 0; b < B; ++b) order[b] = b;
  std::sort(order.begin(), order.end(), [&](int x, int y) { return blocks[x].k.w.size() > blocks[y].k.w.size(); });
  auto pass = [&](const VectorXd& th, std::vector<detail::AddTerms>& bt, Total& tot, bool all) {
    ++out.passes;
    const double t_in = omp_get_wtime();
    const std::vector<char>* act = all ? nullptr : &active;
#pragma omp parallel for schedule(dynamic) num_threads(o.threads)
    for (int q = 0; q < B; ++q) { const int b = order[q]; bt[b] = detail::epr_terms(blocks[b], th, act); }
    tot.ll = 0; tot.sc = VectorXd::Zero(np); tot.I = MatrixXd::Zero(np, np);
    for (int b = 0; b < B; ++b) {
      tot.ll += bt[b].ll; tot.sc += bt[b].sc; tot.I += bt[b].I;
      out.cpu_fac += bt[b].t_fac; out.cpu_block += bt[b].t_all;
    }
    out.pass_secs += omp_get_wtime() - t_in;
    return std::isfinite(tot.ll);
  };
  std::vector<int> fr;  // free parameters (a fixed tau2 excluded)
  for (int i = 0; i < np; ++i) if (i != it || fit_tau) fr.push_back(i);
  // the variance of the score over the parameters use, from the blocks' scores of the last full pass
  auto score_var = [&](const std::vector<int>& use) {
    const int nf = static_cast<int>(use.size());
    MatrixXd S(nf, B), J = MatrixXd::Zero(nf, nf);
    for (int b = 0; b < B; ++b) for (int a = 0; a < nf; ++a) S(a, b) = cur[b].sc[use[a]];
    J.noalias() = S * S.transpose();
    return J;
  };
  auto sandwich = [&](const MatrixXd& H0, const std::vector<int>& use) {
    const int nf = static_cast<int>(use.size());
    MatrixXd H(nf, nf);
    for (int a = 0; a < nf; ++a) for (int b = 0; b < nf; ++b) H(a, b) = H0(use[a], use[b]);
    const MatrixXd J = score_var(use);
    const MatrixXd Hi = H.ldlt().solve(MatrixXd::Identity(nf, nf));
    const MatrixXd Cf = Hi * J * Hi;
    MatrixXd C = MatrixXd::Zero(np, np);
    for (int a = 0; a < nf; ++a) for (int b = 0; b < nf; ++b) C(use[a], use[b]) = Cf(a, b);
    return std::make_pair(C, J);
  };

  VectorXd theta = VectorXd::Zero(np);
  theta[0] = v0;
  theta[ie] = e0;
  theta[it] = tau0;
  // the free parameters off a boundary: tau2 at 0 is left out of the inference
  auto frn = [&]() {
    std::vector<int> u;
    for (int i : fr) if (i != it || theta[it] > 0) u.push_back(i);
    return u;
  };
  Total tc, tt;
  if (!pass(theta, cur, tc, true)) throw std::runtime_error("fit_epr_mcp: a block's V is not positive definite at the start");
  // sandwich standard errors of the annotation components at the current (full) pass: conditional and marginal
  auto null_se = [&](VectorXd& sc_cond, VectorXd& sc_marg) {
    const std::vector<int> u = frn();
    const auto [C, J] = sandwich(tc.I, u);
    sc_cond.resize(K); sc_marg.resize(K);
    std::vector<int> a_of(np, -1);
    for (std::size_t a = 0; a < u.size(); ++a) a_of[u[a]] = static_cast<int>(a);
    for (int c = 0; c < K; ++c) {
      const int i = 1 + c, a = a_of[i];
      sc_cond[c] = std::sqrt(std::max(J(a, a), 1e-300)) / tc.I(i, i);
      sc_marg[c] = std::sqrt(std::max(C(i, i), 1e-300));
    }
  };
  // the scale (at the start: baseline only, every v_k = 0) and the MCP constants [PI: "定单轮，删二轮"]
  null_se(out.se_cond, out.se_marg);
  {
    const MatrixXd Ia = tc.I.block(1, 1, K, K);
    const VectorXd d = Ia.diagonal().cwiseMax(1e-300).cwiseSqrt().cwiseInverse();
    const MatrixXd Rc = d.asDiagonal() * Ia * d.asDiagonal();
    Eigen::SelfAdjointEigenSolver<MatrixXd> es(Rc, Eigen::EigenvaluesOnly);
    out.c_min = es.eigenvalues().minCoeff();
  }
  const VectorXd cse = out.se_cond;  // the MCP scale: conditional sandwich SE [PI: "mcp-se不需要是tuning"]
  // score-test z and one-sided p of every annotation at the start, and the threshold
  {
    const std::vector<int> u = frn();
    const auto [C, J] = sandwich(tc.I, u);
    (void)C;
    std::vector<int> a_of(np, -1);
    for (std::size_t a = 0; a < u.size(); ++a) a_of[u[a]] = static_cast<int>(a);
    out.z0.resize(K);
    for (int c = 0; c < K; ++c) out.z0[c] = tc.sc[1 + c] / std::sqrt(std::max(J(a_of[1 + c], a_of[1 + c]), 1e-300));
  }
  auto qnorm_upper = [](double p) {  // z with P(Z > z) = p, by Newton on erfc
    double z = 0;
    for (int it = 0; it < 60; ++it) {
      const double f = 0.5 * std::erfc(z / std::sqrt(2.0)) - p;
      const double d = -std::exp(-0.5 * z * z) / std::sqrt(2 * M_PI);
      const double zn = z - f / d;
      if (std::abs(zn - z) < 1e-12) { z = zn; break; }
      z = zn;
    }
    return z;
  };
  double a_bh = o.alpha;  // BH level (BY: alpha / H_K)
  if (o.threshold == "by") { double h = 0; for (int i = 1; i <= K; ++i) h += 1.0 / i; a_bh /= h; }
  if (o.threshold == "universal") {
    out.lambda = std::sqrt(2.0 * std::log(std::max(K, 2)));
  } else if (o.threshold == "bonferroni") {
    out.lambda = qnorm_upper(o.alpha / K);
  } else if (o.threshold == "bh" || o.threshold == "by") {
    const double a = a_bh;
    std::vector<double> p(K);
    for (int c = 0; c < K; ++c) p[c] = 0.5 * std::erfc(out.z0[c] / std::sqrt(2.0));
    std::sort(p.begin(), p.end());
    int r = 0;
    for (int i = 1; i <= K; ++i) if (p[i - 1] <= i * a / K) r = i;
    out.lambda = qnorm_upper(std::max(r, 1) * a / K);
  } else {
    throw std::runtime_error("unknown threshold rule " + o.threshold);
  }
  out.gamma = o.gamma;
  const double lam = out.lambda, gam = out.gamma;
  auto P = [&](double z) { return z <= gam * lam ? lam * z - z * z / (2 * gam) : 0.5 * gam * lam * lam; };
  auto dP = [&](double z) { return std::max(0.0, lam - z / gam); };  // P'(z), z >= 0
  auto Fobj = [&](const VectorXd& th, double ll) {
    double f = ll;
    for (int c = 0; c < K; ++c) f -= P(th[1 + c] / cse[c]);
    return f;
  };
  // the penalty's slope at 0: an annotation at 0 enters when its score exceeds it
  auto slope0 = [&](int c) { return lam / cse[c]; };
  for (int c = 0; c < K; ++c) active[c] = tc.sc[1 + c] > slope0(c);

  // step direction: maximise s'd - d'Hd/2 - w'd over theta + d with v_k >= 0 (active k only); w the MCP's local
  // linear approximation at theta
  auto direction = [&](const VectorXd& th, const VectorXd& sc, const MatrixXd& H0, double& gain) {
    VectorXd x = th;
    VectorXd w = VectorXd::Zero(np);
    for (int c = 0; c < K; ++c) w[1 + c] = dP(th[1 + c] / cse[c]) / cse[c];
    const MatrixXd& H = H0;
    for (int sw = 0; sw < o.cd_sweeps; ++sw) {
      double mx = 0;
      for (int i : fr) {
        if (i >= 1 && i <= K && !active[i - 1]) { x[i] = 0; continue; }
        if (H(i, i) <= 0) continue;
        const double g = sc[i] - w[i] - H.row(i).dot(x - th);
        double xi = x[i] + g / H(i, i);
        if ((i >= 1 && i <= K) || i == it) xi = std::max(0.0, xi);
        if (i == 0) xi = std::max(xi, 0.5 * x[0]);
        mx = std::max(mx, std::abs(xi - x[i]) * std::sqrt(H(i, i)));
        x[i] = xi;
      }
      if (mx < 1e-8) break;
    }
    const VectorXd d = x - th;
    gain = (sc - w).dot(d) - 0.5 * d.dot(H * d);
    return d;
  };

  std::vector<char> barred(K, 0);  // conditional BH: failed, kept at 0
  double step_len = o.step_init;
  double obj = Fobj(theta, tc.ll);
  auto solve = [&]() {
    for (int round = 0; round < 3; ++round) {  // fit, then the KKT check (at most two re-entries)
      for (int it = 0; it < o.maxit; ++it) {
        ++out.iters;
        double gain = 0;
        const VectorXd d = direction(theta, tc.sc, tc.I, gain);
        if (gain < o.newton_tol) break;
        bool ok = false;
        VectorXd tn;
        double objn = obj;
        while (true) {
          tn = theta + step_len * d;
          for (int c = 0; c < K; ++c) if (tn[1 + c] < 0) tn[1 + c] = 0;
          if (tn[it] < 0) tn[it] = 0;
          ok = pass(tn, trial, tt, false);
          if (ok) { objn = Fobj(tn, tt.ll); ok = objn >= obj - 1e-9 * (1.0 + std::abs(obj)); }
          if (ok) { step_len = std::min(2 * step_len, o.step_max); break; }
          if (step_len <= o.step_min) break;
          step_len = std::max(0.5 * step_len, o.step_min);
        }
        if (!ok) break;
        theta = tn; obj = objn;
        cur.swap(trial); std::swap(tc, tt);
        for (int c = 0; c < K; ++c) if (theta[1 + c] <= 0) { theta[1 + c] = 0; active[c] = 0; }
      }
      // KKT check: full pass; an annotation at 0 must have its score below the penalty's slope at 0
      pass(theta, cur, tc, true);
      obj = Fobj(theta, tc.ll);
      bool add = false;
      for (int c = 0; c < K; ++c)
        if (!active[c] && !barred[c] && tc.sc[1 + c] > slope0(c)) { active[c] = 1; add = true; }
      if (!add) break;
    }
  };
  solve();
  out.round_passes.push_back(out.passes);
  // conditional BH (see the header)
  auto cond_z = [&]() {
    VectorXd z(K);
    for (int c = 0; c < K; ++c) {
      std::vector<int> U;
      for (int i : fr)
        if (i == 0 || i == ie || i == 1 + c || (i >= 1 && i <= K && theta[i] > 0) || (i == it && theta[it] > 0)) U.push_back(i);
      const int nu = static_cast<int>(U.size());
      int pos = 0;
      for (int a = 0; a < nu; ++a) if (U[a] == 1 + c) pos = a;
      MatrixXd H(nu, nu);
      VectorXd s(nu);
      for (int a = 0; a < nu; ++a) { s[a] = tc.sc[U[a]]; for (int b = 0; b < nu; ++b) H(a, b) = tc.I(U[a], U[b]); }
      const MatrixXd J = score_var(U);
      const MatrixXd Hi = H.ldlt().solve(MatrixXd::Identity(nu, nu));
      const double est = theta[1 + c] + (Hi * s)[pos];
      const double var = (Hi * J * Hi)(pos, pos);
      z[c] = est / std::sqrt(std::max(var, 1e-300));
    }
    return z;
  };
  if (o.threshold == "bh" || o.threshold == "by") {
    for (int round = 0; round < o.cbh_rounds; ++round) {
      out.zc = cond_z();
      std::vector<double> p(K);
      for (int c = 0; c < K; ++c) p[c] = 0.5 * std::erfc(out.zc[c] / std::sqrt(2.0));
      std::vector<double> ps = p;
      std::sort(ps.begin(), ps.end());
      int r = 0;
      for (int i = 1; i <= K; ++i) if (ps[i - 1] <= i * a_bh / K) r = i;
      const double pcut = r * a_bh / K;
      out.lambda_c = qnorm_upper(pcut > 0 ? pcut : a_bh / K);
      bool change = false;
      for (int c = 0; c < K; ++c) {
        const bool pass_c = r > 0 && p[c] <= pcut;
        if (theta[1 + c] > 0 && !pass_c) { theta[1 + c] = 0; active[c] = 0; barred[c] = 1; change = true; }
        else if (theta[1 + c] <= 0 && pass_c && !barred[c] && !active[c]) { active[c] = 1; change = true; }
      }
      if (!change) break;
      ++out.cbh_rounds;
      pass(theta, cur, tc, true);
      obj = Fobj(theta, tc.ll);
      solve();
      out.round_passes.push_back(out.passes - std::accumulate(out.round_passes.begin(), out.round_passes.end(), 0));
    }
  }
  out.theta = theta;
  out.ll = tc.ll;
  out.obj = obj;
  out.selected.assign(K, 0);
  std::vector<int> use;
  for (int i : fr) {
    if (i >= 1 && i <= K) {
      if (theta[i] <= 0) continue;
      out.selected[i - 1] = 1;
    }
    if (i == it && theta[it] <= 0) continue;
    use.push_back(i);
  }
  out.score = tc.sc;
  out.info = tc.I;
  out.cov = sandwich(tc.I, use).first;
  return out;
}

struct EprBase {
  double v0 = 0, a = 0, tau = 0, ll = 0;
  int passes = 0;
};

// Maximises the log-likelihood over v_0, e and tau2 (tau2 >= 0; held at tau0 when fit_tau is false) with every
// annotation at 0: Newton steps with the average information over the parameters off the boundary, the step halved
// until the log-likelihood does not decrease (down to step_min).
inline EprBase fit_epr_base(const std::vector<EprBlock>& blocks, double v0, double a0, double tau0, bool fit_tau, int K,
                            const McpOpts& o) {
  const int B = static_cast<int>(blocks.size()), np = K + 3;
  const int idx[3] = {0, K + 1, K + 2};
  const std::vector<char> none(K, 0);
  EprBase out;
  auto pass = [&](const Eigen::Vector3d& x, double& ll, Eigen::Vector3d& s, Eigen::Matrix3d& H) {
    ++out.passes;
    VectorXd th = VectorXd::Zero(np);
    for (int i = 0; i < 3; ++i) th[idx[i]] = x[i];
    std::vector<detail::AddTerms> bt(B);
#pragma omp parallel for schedule(dynamic) num_threads(o.threads)
    for (int b = 0; b < B; ++b) bt[b] = detail::epr_terms(blocks[b], th, &none);
    ll = 0; s.setZero(); H.setZero();
    for (int b = 0; b < B; ++b) {
      ll += bt[b].ll;
      for (int i = 0; i < 3; ++i) {
        s[i] += bt[b].sc[idx[i]];
        for (int j = 0; j < 3; ++j) H(i, j) += bt[b].I(idx[i], idx[j]);
      }
    }
    return std::isfinite(ll);
  };
  Eigen::Vector3d x(v0, a0, tau0), s;
  Eigen::Matrix3d H;
  double ll = 0;
  if (!pass(x, ll, s, H)) throw std::runtime_error("fit_epr_base: a block's V is not positive definite at the start");
  for (int iter = 0; iter < o.maxit; ++iter) {
    // tau2 moves when it is estimated and is either positive or pushed upward at 0
    Eigen::Vector3d d = Eigen::Vector3d::Zero();
    const Eigen::Vector2d d2 = H.topLeftCorner<2, 2>().ldlt().solve(s.head<2>());
    bool with_tau = fit_tau;
    if (with_tau) {
      d = H.ldlt().solve(s);
      if (x[2] <= 0 && d[2] <= 0) with_tau = false;
    }
    if (!with_tau) { d.head<2>() = d2; d[2] = 0; }
    if (0.5 * s.dot(d) < o.newton_tol) break;
    double step = o.step_max, lln = 0;
    Eigen::Vector3d xn, sn;
    Eigen::Matrix3d Hn;
    bool ok = false;
    while (true) {
      xn = x + step * d;
      if (xn[2] < 0) xn[2] = 0;
      ok = xn[0] > 0 && pass(xn, lln, sn, Hn) && lln >= ll - 1e-9 * (1.0 + std::abs(ll));
      if (ok || step <= o.step_min) break;
      step = std::max(0.5 * step, o.step_min);
    }
    if (!ok) break;
    x = xn; ll = lln; s = sn; H = Hn;
  }
  out.v0 = x[0]; out.a = x[1]; out.tau = x[2]; out.ll = ll;
  return out;
}

}  // namespace gcorreml
#endif
