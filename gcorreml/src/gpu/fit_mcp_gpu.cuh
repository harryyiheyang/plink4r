// Middle layer, GPU: the Newton + MCP driver of the single-trait additive model, for any parameter table (ParamSpec)
// [PI: "把梯度函数+二阶函数独立出来 ... 稍微改模型，不至于整个重写核心"]. The model is the list of components of
// add_terms_gpu.cuh (the kernels F_0, F_1..F_K, then the diagonal components D_j); the table says, per parameter, its
// role (baseline, annotation, noise), whether it is free or fixed (with its value), whether it is penalised (the
// annotations, MCP) and its lower bound. No index layout is assumed: the gradient and the second-order terms of every
// component come from the device pass, and everything here works on the table's free parameters.
// The fit (unchanged from fit_strat_mcp.hpp, read through the table):
//   F(theta) = log L(theta) - sum_k P(v_k / c_k) over the annotations, v_k >= 0,
//   P(z) = lambda z - z^2 / (2 gamma)  (z <= gamma lambda),   gamma lambda^2 / 2  (z > gamma lambda),
// c_k the conditional sandwich SE of v_k at the start (annotations at 0) [PI: "SE ... 三明治"; "定单轮"]; lambda by the
// threshold rule; one pass per step; the step direction maximises the local quadratic model minus the LLA of P by
// coordinate descent within the bounds (annotations >= 0 and active, the baseline >= half its value, other parameters
// >= their lower bound); the dynamic step length; KKT re-entry; conditional BH [PI: "批准条件bh"]; sandwich standard
// errors over the free, non-zero parameters, with the blocks' neighbour cross products [PI: "用 B"].
// Start: theta0 as given; then, with every annotation at 0 and inactive, Newton on the parameters `pre` (step
// H^-1 s on those of them not held at their lower bound, halved until the baseline stays positive and the
// log-likelihood increases; a noise parameter below its bound is set to the bound), until the predicted gain is below
// newton_tol; only then the MCP constants are computed. pre empty: the MCP fit starts at theta0 itself.
#ifndef GCORREML_FIT_MCP_GPU_CUH
#define GCORREML_FIT_MCP_GPU_CUH

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <omp.h>
#include <string>
#include "add_terms_gpu.cuh"

namespace gcorreml {

struct McpOpts {
  int maxit = 100;
  double newton_tol = 1e-3;     // stop when the step's predicted gain is below this (nats)
  int threads = 1;
  // threshold rule [PI: "用BH，BY和最强惩罚的阈值，我们分别做一下"]: "universal" sqrt(2 log K); "bonferroni"; "bh"; "by"
  std::string threshold = "by";  // [PI: "OK，所以是BY0.1好，这里改"]
  double alpha = 0.1;           // FDR level [PI: "删除地板p"]
  double gamma = 2;             // MCP concavity [PI: "改gamma=3", then "2"]
  int cd_sweeps = 200;          // coordinate-descent sweeps of the step direction (at most)
  double step_init = 1.0, step_min = 0.1, step_max = 1.0;  // dynamic step length [PI's rule]
  int cbh_rounds = 10;          // conditional BH: refits at most
};

// one parameter of the model, in the order of the components (add_terms_gpu.cuh: F_0, F_1..F_K, then D_1..D_J)
struct ParamSpec {
  enum Role { BASELINE, ANNOT, NOISE };
  std::string name;
  Role role = NOISE;
  bool fixed = false;           // held at its start value
  bool penalised = false;       // MCP (annotations)
  double lower = -std::numeric_limits<double>::infinity();  // lower bound of a free noise parameter
};

struct McpFit {
  VectorXd theta;                   // the penalised solution, in the table's order
  std::vector<char> selected;       // per annotation: v_k > 0
  double ll = 0, obj = 0;
  int iters = 0, passes = 0, pre_steps = 0;
  MatrixXd cov;                     // sandwich covariance of theta (fixed and unselected parameters: 0)
  VectorXd se_cond, se_marg;        // per annotation: the scales (conditional, marginal sandwich SE at the start)
  double lambda = 0, gamma = 0, c_min = 0;
  VectorXd score;                   // the unpenalised score at theta (all parameters) ...
  MatrixXd info;                    // ... and the average information there
  VectorXd z0, zc;                  // per annotation: score-test z at the start; conditional z at the end (BH/BY)
  double lambda_c = 0;
  int cbh_rounds = 0;
  double pass_secs = 0;
  std::vector<int> round_passes;
};

// blocks: the data; nbr[b]: the blocks after b whose scores are correlated with b's; spec: the parameter table;
// theta0: the start (fixed parameters at their values); pre: the parameters fitted first with the annotations at 0
// dev: the pass provider (AddTermsGpu on one GPU, RankPass over MPI ranks): pass(theta, active, per-block results)
template <class Pass>
McpFit fit_mcp_gpu(const std::vector<AddBlock>& blocks, const std::vector<std::vector<int>>& nbr,
                   const std::vector<ParamSpec>& spec, const VectorXd& theta0, const std::vector<int>& pre,
                   const McpOpts& o, Pass& dev) {
  const int B = static_cast<int>(blocks.size()), np = static_cast<int>(spec.size());
  std::vector<int> A, fr;              // the annotations (table order); the free parameters
  std::vector<int> aidx(np, -1);       // parameter -> its annotation position
  for (int i = 0; i < np; ++i) {
    if (spec[i].role == ParamSpec::ANNOT) { aidx[i] = static_cast<int>(A.size()); A.push_back(i); }
    if (!spec[i].fixed) fr.push_back(i);
  }
  const int K = static_cast<int>(A.size());
  McpFit out;
  struct Total { double ll = 0; VectorXd sc; MatrixXd I; };
  std::vector<detail::AddTerms> cur(B), trial(B);
  std::vector<char> active(K, 1);
  std::vector<char> act_p(np, 1);
  auto pass = [&](const VectorXd& th, std::vector<detail::AddTerms>& bt, Total& tot, bool all) {
    ++out.passes;
    const double t_in = omp_get_wtime();
    for (int c = 0; c < K; ++c) act_p[A[c]] = all ? 1 : active[c];
    dev.pass(th, all ? nullptr : &act_p, bt);
    tot.ll = 0; tot.sc = VectorXd::Zero(np); tot.I = MatrixXd::Zero(np, np);
    for (int b = 0; b < B; ++b) { tot.ll += bt[b].ll; tot.sc += bt[b].sc; tot.I += bt[b].I; }
    out.pass_secs += omp_get_wtime() - t_in;
    return std::isfinite(tot.ll);
  };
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

  VectorXd theta = theta0;
  Total tc, tt;
  if (!pre.empty()) {  // the start: Newton on `pre` with every annotation at 0 and inactive
    std::fill(active.begin(), active.end(), 0);
    if (!pass(theta, cur, tc, false)) throw std::runtime_error("start: log-likelihood not finite at the start values");
    for (int it = 0; it < o.maxit; ++it) {
      std::vector<int> P;
      for (int i : pre)
        if (!(spec[i].role == ParamSpec::NOISE && theta[i] <= spec[i].lower && tc.sc[i] <= 0)) P.push_back(i);
      if (P.empty()) break;
      const int m = static_cast<int>(P.size());
      VectorXd s(m);
      MatrixXd H(m, m);
      for (int a = 0; a < m; ++a) { s[a] = tc.sc[P[a]]; for (int b = 0; b < m; ++b) H(a, b) = tc.I(P[a], P[b]); }
      const VectorXd d = H.ldlt().solve(s);
      if (!d.allFinite() || 0.5 * s.dot(d) < o.newton_tol) break;
      bool ok = false;
      for (double f = 1.0; f >= 1.0 / 1024; f *= 0.5) {
        VectorXd tn = theta;
        bool bad = false;
        for (int a = 0; a < m; ++a) {
          const int i = P[a];
          tn[i] = theta[i] + f * d[a];
          if (spec[i].role == ParamSpec::BASELINE && tn[i] <= 0) bad = true;
          if (spec[i].role == ParamSpec::NOISE && tn[i] < spec[i].lower) tn[i] = spec[i].lower;
        }
        if (bad) continue;
        if (pass(tn, trial, tt, false) && tt.ll > tc.ll) { theta = tn; cur.swap(trial); std::swap(tc, tt); ok = true; break; }
      }
      if (!ok) break;
      ++out.pre_steps;
    }
    std::fill(active.begin(), active.end(), 1);
  }
  pass(theta, cur, tc, true);
  {  // at the start: the scales (conditional and marginal sandwich SE) and the score-test z, from one sandwich
    const auto [C, J] = sandwich(tc.I, fr);
    std::vector<int> a_of(np, -1);
    for (std::size_t a = 0; a < fr.size(); ++a) a_of[fr[a]] = static_cast<int>(a);
    out.se_cond.resize(K); out.se_marg.resize(K); out.z0.resize(K);
    for (int c = 0; c < K; ++c) {
      const int i = A[c], a = a_of[i];
      const double sj = std::sqrt(std::max(J(a, a), 1e-300));
      out.se_cond[c] = sj / tc.I(i, i);
      out.se_marg[c] = std::sqrt(std::max(C(i, i), 1e-300));
      out.z0[c] = tc.sc[i] / sj;
    }
  }
  {
    MatrixXd Ia(K, K);
    for (int a = 0; a < K; ++a) for (int b = 0; b < K; ++b) Ia(a, b) = tc.I(A[a], A[b]);
    const VectorXd d = Ia.diagonal().cwiseMax(1e-300).cwiseSqrt().cwiseInverse();
    const MatrixXd Rc = d.asDiagonal() * Ia * d.asDiagonal();
    Eigen::SelfAdjointEigenSolver<MatrixXd> es(Rc, Eigen::EigenvaluesOnly);
    out.c_min = es.eigenvalues().minCoeff();
  }
  const VectorXd cse = out.se_cond;
  auto qnorm_upper = [](double p) {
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
  double a_bh = o.alpha;
  if (o.threshold == "by") { double h = 0; for (int i = 1; i <= K; ++i) h += 1.0 / i; a_bh /= h; }
  if (o.threshold == "universal") {
    out.lambda = std::sqrt(2.0 * std::log(std::max(K, 2)));
  } else if (o.threshold == "bonferroni") {
    out.lambda = qnorm_upper(o.alpha / K);
  } else if (o.threshold == "bh" || o.threshold == "by") {
    std::vector<double> p(K);
    for (int c = 0; c < K; ++c) p[c] = 0.5 * std::erfc(out.z0[c] / std::sqrt(2.0));
    std::sort(p.begin(), p.end());
    int r = 0;
    for (int i = 1; i <= K; ++i) if (p[i - 1] <= i * a_bh / K) r = i;
    out.lambda = qnorm_upper(std::max(r, 1) * a_bh / K);
  } else {
    throw std::runtime_error("unknown threshold rule " + o.threshold);
  }
  out.gamma = o.gamma;
  const double lam = out.lambda, gam = out.gamma;
  auto P = [&](double z) { return z <= gam * lam ? lam * z - z * z / (2 * gam) : 0.5 * gam * lam * lam; };
  auto dP = [&](double z) { return std::max(0.0, lam - z / gam); };
  auto Fobj = [&](const VectorXd& th, double ll) {
    double f = ll;
    for (int c = 0; c < K; ++c) f -= P(th[A[c]] / cse[c]);
    return f;
  };
  auto slope0 = [&](int c) { return lam / cse[c]; };
  for (int c = 0; c < K; ++c) active[c] = tc.sc[A[c]] > slope0(c);

  // step direction within the table's bounds
  auto direction = [&](const VectorXd& th, const VectorXd& sc, const MatrixXd& H, double& gain) {
    VectorXd x = th;
    VectorXd w = VectorXd::Zero(np);
    for (int c = 0; c < K; ++c) w[A[c]] = dP(th[A[c]] / cse[c]) / cse[c];
    for (int sw = 0; sw < o.cd_sweeps; ++sw) {
      double mx = 0;
      for (int i : fr) {
        const ParamSpec::Role ro = spec[i].role;
        if (ro == ParamSpec::ANNOT && !active[aidx[i]]) { x[i] = 0; continue; }
        if (H(i, i) <= 0) continue;
        const double g = sc[i] - w[i] - H.row(i).dot(x - th);
        double xi = x[i] + g / H(i, i);
        if (ro == ParamSpec::ANNOT) xi = std::max(0.0, xi);
        if (ro == ParamSpec::BASELINE) xi = std::max(xi, 0.5 * x[i]);
        if (ro == ParamSpec::NOISE) xi = std::max(xi, spec[i].lower);
        mx = std::max(mx, std::abs(xi - x[i]) * std::sqrt(H(i, i)));
        x[i] = xi;
      }
      if (mx < 1e-8) break;
    }
    const VectorXd d = x - th;
    gain = (sc - w).dot(d) - 0.5 * d.dot(H * d);
    return d;
  };

  std::vector<char> barred(K, 0);
  double step_len = o.step_init;
  double obj = Fobj(theta, tc.ll);
  auto solve = [&]() {
    for (int round = 0; round < 3; ++round) {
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
          for (int c = 0; c < K; ++c) if (tn[A[c]] < 0) tn[A[c]] = 0;
          for (int i : fr) if (spec[i].role == ParamSpec::NOISE && tn[i] < spec[i].lower) tn[i] = spec[i].lower;
          ok = pass(tn, trial, tt, false);
          if (ok) { objn = Fobj(tn, tt.ll); ok = objn >= obj - 1e-9 * (1.0 + std::abs(obj)); }
          if (ok) { step_len = std::min(2 * step_len, o.step_max); break; }
          if (step_len <= o.step_min) break;
          step_len = std::max(0.5 * step_len, o.step_min);
        }
        if (!ok) break;
        theta = tn; obj = objn;
        cur.swap(trial); std::swap(tc, tt);
        for (int c = 0; c < K; ++c) if (theta[A[c]] <= 0) { theta[A[c]] = 0; active[c] = 0; }
      }
      pass(theta, cur, tc, true);
      obj = Fobj(theta, tc.ll);
      bool add = false;
      for (int c = 0; c < K; ++c)
        if (!active[c] && !barred[c] && tc.sc[A[c]] > slope0(c)) { active[c] = 1; add = true; }
      if (!add) break;
    }
  };
  solve();
  out.round_passes.push_back(out.passes);
  auto cond_z = [&]() {
    VectorXd z(K);
    for (int c = 0; c < K; ++c) {
      std::vector<int> U;
      for (int i : fr)
        if (spec[i].role != ParamSpec::ANNOT || i == A[c] || theta[i] > 0) U.push_back(i);
      const int nu = static_cast<int>(U.size());
      int pos = 0;
      for (int a = 0; a < nu; ++a) if (U[a] == A[c]) pos = a;
      MatrixXd H(nu, nu);
      VectorXd s(nu);
      for (int a = 0; a < nu; ++a) { s[a] = tc.sc[U[a]]; for (int b = 0; b < nu; ++b) H(a, b) = tc.I(U[a], U[b]); }
      const MatrixXd J = score_var(U);
      const MatrixXd Hi = H.ldlt().solve(MatrixXd::Identity(nu, nu));
      const double est = theta[A[c]] + (Hi * s)[pos];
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
        if (theta[A[c]] > 0 && !pass_c) { theta[A[c]] = 0; active[c] = 0; barred[c] = 1; change = true; }
        else if (theta[A[c]] <= 0 && pass_c && !barred[c] && !active[c]) { active[c] = 1; change = true; }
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
    if (spec[i].role == ParamSpec::ANNOT) {
      if (theta[i] <= 0) continue;
      out.selected[aidx[i]] = 1;
    }
    use.push_back(i);
  }
  out.score = tc.sc;
  out.info = tc.I;
  out.cov = sandwich(tc.I, use).first;
  return out;
}

// Baseline allocation (PartitionPRS's starting values; not the estimate), as fit_strat_mcp.hpp: theta, sc, H over the
// table's parameters; the baseline and the annotations found by their role; sums: [M, sumA over the annotations in
// table order].
inline VectorXd allocate_baseline(const VectorXd& theta, const VectorXd& sc, const MatrixXd& H, const VectorXd& sums,
                                  const std::vector<ParamSpec>& spec, int sweeps = 500) {
  int i0 = -1;
  std::vector<int> A;
  for (int i = 0; i < static_cast<int>(spec.size()); ++i) {
    if (spec[i].role == ParamSpec::BASELINE) i0 = i;
    if (spec[i].role == ParamSpec::ANNOT) A.push_back(i);
  }
  const int K = static_cast<int>(A.size());
  if (i0 < 0 || K + 1 != sums.size()) throw std::runtime_error("allocate_baseline: table and sums do not match");
  const VectorXd c = sums.tail(K) / sums[0];
  VectorXd Ha0(K), g(K);
  MatrixXd Haa(K, K);
  for (int a = 0; a < K; ++a) {
    Ha0[a] = H(A[a], i0);
    g[a] = sc[A[a]] - c[a] * sc[i0];
    for (int b = 0; b < K; ++b) Haa(a, b) = H(A[a], A[b]);
  }
  const MatrixXd Q = Haa - c * Ha0.transpose() - Ha0 * c.transpose() + H(i0, i0) * c * c.transpose();
  VectorXd d = VectorXd::Zero(K);
  for (int sw = 0; sw < sweeps; ++sw) {
    double mx = 0;
    for (int k = 0; k < K; ++k) {
      if (Q(k, k) <= 0) continue;
      const double gk = g[k] - Q.row(k).dot(d);
      const double nk = std::max(-theta[A[k]], d[k] + gk / Q(k, k));
      mx = std::max(mx, std::abs(nk - d[k]) * std::sqrt(Q(k, k)));
      d[k] = nk;
    }
    if (mx < 1e-10) break;
  }
  double f = 1.0;
  if (theta[i0] - c.dot(d) <= 0) f = 0.99 * theta[i0] / c.dot(d);
  VectorXd out = theta;
  for (int a = 0; a < K; ++a) out[A[a]] += f * d[a];
  out[i0] -= f * c.dot(d);
  return out;
}

}  // namespace gcorreml
#endif
