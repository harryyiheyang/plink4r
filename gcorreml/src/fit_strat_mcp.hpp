// Middle layer, model: single-trait stratified REML with additive, non-negative variance components (add_terms.hpp)
// and the MCP penalty on the annotation components [PI: "那么我们用MCP惩罚"; "批准对比"], selecting annotations by
// setting their component exactly to 0. Objective
//   F(theta) = log L(theta) - sum_k P(v_k / c_k),   v_k >= 0,
//   P(z) = lambda z - z^2 / (2 gamma)  (z <= gamma lambda),   gamma lambda^2 / 2  (z > gamma lambda),
// c_k the standard error of v_k under the null [PI: "SE ... 三明治"; "条件SE和边际SE都算 ... 必须固定成一个不错的数值"]:
// the sandwich at the start (baseline only, every v_k = 0), conditional sqrt(J_kk) / H_kk or marginal
// sqrt((H^{-1} J H^{-1})_kk) (H the average information, J the sum of the blocks' score outer products), computed once
// and fixed [PI: "定单轮"]. lambda by the threshold rule (default sqrt(2 log K); Bonferroni, BH, BY); gamma 2 [PI],
// c_min the smallest eigenvalue of the annotations' information in correlation form at the start.
// Fit: one pass per step; the step direction maximises the local quadratic model (score, AI) minus the local linear
// approximation of P (LLA weights P'(v_k / c_k) / c_k), solved by coordinate descent with v_k >= 0; the step length by
// the dynamic rule [PI: "起步1即可", bounds 0.1..1]; stop when the predicted gain is below newton_tol. Annotations at 0
// are skipped in the passes (add_terms' active set); a final full pass checks them (KKT: score below the penalty's
// slope at 0) and brings back any violator.
// Conditional BH [PI: "批准条件bh"] (threshold "bh"/"by"): the start z above are marginal (baseline only), so after the
// fit every annotation k is tested in the selected model M plus k: the one-step (Fisher) estimate there
// (theta_k + (I_U^{-1} s_U)_k, U = M + k, baseline, e) over its sandwich standard error, one-sided; BH (floor p_floor)
// on these K p-values gives the annotations kept; a selected annotation that fails is set to 0 and barred from
// re-entry, an unselected one that passes is let in; refit; repeated until the set does not change (cbh_rounds at most).
// Estimate: the penalised solution [PI: "删一步重拟和去偏列"]. Standard errors: sandwich at the solution over the
// selected components (the others NA). J, the variance of the score, sums the blocks' score outer products and, with
// cross-block LD [PI: "用 B"], the cross products of each block with its neighbours (nbr) in both orders.
#ifndef GCORREML_FIT_STRAT_MCP_HPP
#define GCORREML_FIT_STRAT_MCP_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <omp.h>
#include <string>
#include "add_terms.hpp"

namespace gcorreml {

struct McpOpts {
  int maxit = 100;
  double newton_tol = 1e-3;     // stop when the step's predicted gain is below this (nats)
  int threads = 1;
  bool fix_intercept = false;   // true: e fixed at 1
  double lambda = 0;            // MCP threshold in standard-error units; 0: from the rule below
  // threshold rule [PI: "用BH，BY和最强惩罚的阈值，我们分别做一下"], on the one-sided score-test p-values of the
  // annotations at the start (z_k = s_k / sqrt(J_kk)): "universal" sqrt(2 log K); "bonferroni" z_{1 - alpha/K};
  // "bh" z_{1 - r alpha/K}, r the Benjamini-Hochberg count (Bonferroni when r = 0); "by" the same with alpha / H_K
  std::string threshold = "bh";  // [PI: "默认 BH"]
  double alpha = 0.05;
  double p_floor = 0.01;        // BH/BY never below the threshold of this one-sided p [PI: "BH无论怎么放松，都不能低于p=0.01这个线的对应阈值"]
  double gamma = 2;             // MCP concavity [PI: "改gamma=3", then "2"]
  bool marginal_se = false;     // c_k: the marginal instead of the conditional sandwich standard error
  int cd_sweeps = 200;          // coordinate-descent sweeps of the step direction (at most)
  double step_init = 1.0, step_min = 0.1, step_max = 1.0;  // dynamic step length [PI's rule]
  int cbh_rounds = 10;          // conditional BH: refits at most
};

struct McpFit {
  VectorXd theta;                   // [v_0, v_1..v_K, e], the penalised solution
  std::vector<char> selected;       // K: v_k > 0
  double ll = 0, obj = 0;
  int iters = 0, passes = 0;
  MatrixXd cov;                     // sandwich covariance of theta (unselected components and a fixed intercept: 0)
  VectorXd se_cond, se_marg;        // K: the scales (conditional, marginal sandwich standard errors at the start)
  double lambda = 0, gamma = 0, c_min = 0;  // c_min: the smallest eigenvalue of the annotations' information in
                                            // correlation form at the start (convexity needs gamma > 1 / c_min)
  VectorXd score;                   // the unpenalised score at theta (all components) ...
  MatrixXd info;                    // ... and the average information there (for the baseline allocation)
  VectorXd z0;                      // K: score-test z of the annotations at the start
  VectorXd zc;                      // K: conditional z (in the selected model plus k) at the end (BH/BY)
  double lambda_c = 0;              // the conditional BH cutoff on zc (one-sided z)
  int cbh_rounds = 0;               // conditional BH refits done
  double pass_secs = 0;             // wall time in the passes over the data
  double cpu_fac = 0, cpu_block = 0;  // thread seconds in the blocks' Cholesky + inverse, and in the blocks in all
  std::vector<int> round_passes;    // passes of the first fit and of each conditional BH refit
};

// blocks: the data (kernels built); v0, e0: the flat fit (start); nbr[b]: the blocks after b whose scores are
// correlated with b's (cross-block LD; empty lists for independent blocks).
inline McpFit fit_strat_mcp(const std::vector<AddBlock>& blocks, const std::vector<std::vector<int>>& nbr, double v0,
                            double e0, int K, const McpOpts& o) {
  const int B = static_cast<int>(blocks.size()), np = K + 2, ie = K + 1;
  McpFit out;
  struct Total { double ll = 0; VectorXd sc; MatrixXd I; };
  std::vector<detail::AddTerms> cur(B), trial(B);
  std::vector<char> active(K, 1);
  // blocks largest first, so the dynamic schedule does not end on a large block [PI: "批准...提速"]
  std::vector<int> order(B);
  for (int b = 0; b < B; ++b) order[b] = b;
  std::sort(order.begin(), order.end(), [&](int x, int y) { return blocks[x].w.size() > blocks[y].w.size(); });
  auto pass = [&](const VectorXd& th, std::vector<detail::AddTerms>& bt, Total& tot, bool all) {
    ++out.passes;
    const double t_in = omp_get_wtime();
    const std::vector<char>* act = all ? nullptr : &active;
#pragma omp parallel for schedule(dynamic) num_threads(o.threads)
    for (int q = 0; q < B; ++q) { const int b = order[q]; bt[b] = detail::add_terms(blocks[b], th, act); }
    tot.ll = 0; tot.sc = VectorXd::Zero(np); tot.I = MatrixXd::Zero(np, np);
    for (int b = 0; b < B; ++b) {
      tot.ll += bt[b].ll; tot.sc += bt[b].sc; tot.I += bt[b].I;
      out.cpu_fac += bt[b].t_fac; out.cpu_block += bt[b].t_all;
    }
    out.pass_secs += omp_get_wtime() - t_in;
    return std::isfinite(tot.ll);
  };
  std::vector<int> fr;  // free parameters (a fixed intercept excluded)
  for (int i = 0; i < np; ++i) if (!(o.fix_intercept && i == ie)) fr.push_back(i);
  // the variance of the score over the parameters use, from the blocks' scores of the last full pass
  auto score_var = [&](const std::vector<int>& use) {
    const int nf = static_cast<int>(use.size());
    MatrixXd S(nf, B), J = MatrixXd::Zero(nf, nf);
    for (int b = 0; b < B; ++b) for (int a = 0; a < nf; ++a) S(a, b) = cur[b].sc[use[a]];
    J.noalias() = S * S.transpose();
    for (int b = 0; b < B; ++b)
      for (int u : nbr[b]) { const MatrixXd X = S.col(b) * S.col(u).transpose(); J += X + X.transpose(); }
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
  theta[ie] = o.fix_intercept ? 1.0 : e0;
  Total tc, tt;
  pass(theta, cur, tc, true);
  // sandwich standard errors of the annotation components at the current (full) pass: conditional and marginal
  auto null_se = [&](VectorXd& sc_cond, VectorXd& sc_marg) {
    const auto [C, J] = sandwich(tc.I, fr);
    sc_cond.resize(K); sc_marg.resize(K);
    std::vector<int> a_of(np, -1);
    for (std::size_t a = 0; a < fr.size(); ++a) a_of[fr[a]] = static_cast<int>(a);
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
  VectorXd cse = o.marginal_se ? out.se_marg : out.se_cond;
  // score-test z and one-sided p of every annotation at the start, and the threshold
  {
    const auto [C, J] = sandwich(tc.I, fr);
    (void)C;
    std::vector<int> a_of(np, -1);
    for (std::size_t a = 0; a < fr.size(); ++a) a_of[fr[a]] = static_cast<int>(a);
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
  if (o.lambda > 0) {
    out.lambda = o.lambda;
  } else if (o.threshold == "universal") {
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
    out.lambda = std::max(qnorm_upper(std::max(r, 1) * a / K), qnorm_upper(o.p_floor));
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
        if (i >= 1 && i <= K) xi = std::max(0.0, xi);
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
      for (int i : fr) if (i == 0 || i == ie || i == 1 + c || (i >= 1 && i <= K && theta[i] > 0)) U.push_back(i);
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
  if (o.lambda <= 0 && (o.threshold == "bh" || o.threshold == "by")) {
    for (int round = 0; round < o.cbh_rounds; ++round) {
      out.zc = cond_z();
      std::vector<double> p(K);
      for (int c = 0; c < K; ++c) p[c] = 0.5 * std::erfc(out.zc[c] / std::sqrt(2.0));
      std::vector<double> ps = p;
      std::sort(ps.begin(), ps.end());
      int r = 0;
      for (int i = 1; i <= K; ++i) if (ps[i - 1] <= i * a_bh / K) r = i;
      const double pcut = std::min(r * a_bh / K, o.p_floor);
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
    use.push_back(i);
  }
  out.score = tc.sc;
  out.info = tc.I;
  out.cov = sandwich(tc.I, use).first;
  return out;
}

// Baseline allocation [PI: "你通过baseline把它无偏分配给所有注释可以吗？隔壁用这个当初值"; "通过矩匹配分配出多的intercept的
// 信号（独立功能，隐藏在我们的输出中，专门服务隔壁）"]: from the penalised solution, the part of the baseline that
// belongs to the annotations is moved to them by matching moments: one unpenalised Fisher step on the baseline and
// every annotation (the intercept e held), maximising s'd - d'Hd/2 (s the score, H the average information of the
// last pass), with v_k + d_k >= 0 and the total h2 held (d_0 M + sum_k d_k sumA_k = 0, so d_0 = -sum_k d_k sumA_k / M).
// A post-processing for PartitionPRS's starting values; the estimate itself is not changed.
// sums: [M, sumA_1..sumA_K]; returns the allocated [v_0, v_1..v_K, e].
inline VectorXd allocate_baseline(const VectorXd& theta, const VectorXd& sc, const MatrixXd& H, const VectorXd& sums,
                                  int sweeps = 500) {
  const int K = static_cast<int>(sums.size()) - 1;
  // d_k for the annotations; d_0 = -c'd with c_k = sumA_k / M. In d (K): gradient g_k = s_k - c_k s_0, Hessian
  // Q = H_aa - c H_0a - H_a0 c' + H_00 c c'
  const VectorXd c = sums.tail(K) / sums[0];
  const VectorXd Ha0 = H.block(1, 0, K, 1);
  const MatrixXd Q = H.block(1, 1, K, K) - c * Ha0.transpose() - Ha0 * c.transpose() + H(0, 0) * c * c.transpose();
  const VectorXd g = sc.segment(1, K) - c * sc[0];
  VectorXd d = VectorXd::Zero(K);
  for (int sw = 0; sw < sweeps; ++sw) {
    double mx = 0;
    for (int k = 0; k < K; ++k) {
      if (Q(k, k) <= 0) continue;
      const double gk = g[k] - Q.row(k).dot(d);
      const double nk = std::max(-theta[1 + k], d[k] + gk / Q(k, k));
      mx = std::max(mx, std::abs(nk - d[k]) * std::sqrt(Q(k, k)));
      d[k] = nk;
    }
    if (mx < 1e-10) break;
  }
  VectorXd out = theta;
  out.segment(1, K) += d;
  out[0] -= c.dot(d);
  if (out[0] <= 0) {  // the baseline must stay positive: scale the move down
    const double f = 0.99 * theta[0] / c.dot(d);
    out = theta;
    out.segment(1, K) += f * d;
    out[0] -= f * c.dot(d);
  }
  return out;
}

}  // namespace gcorreml
#endif
