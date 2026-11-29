// Middle layer, model: stratified SREML-Eigen (SNP-space annotations, shared enrichment profile).
// Per block b: Cov(w^(b)) = Gt (x) F_b(tau) + E (x) I, F_b(tau) = Y diag(d) Y', d_j = 1 +
// sum_c tau_c (a_jc - abar_c), Y = Lam^{1/2} U'. One k x k eigendecomposition of F_b(tau) per
// block per Fisher iteration rotates the block into k independent T-vectors.
// tau carries a three-component normal scale-mixture prior (EM: adaptive ridge on the Fisher step).
// Memory layout is genome-scale: Y is stored once per block in float (the eigen.bin payload) and
// F(tau), Z = Y'Q and A_c = Z' diag(a_c) Z are built on the fly, so nothing quadratic in k
// is kept across blocks.
#ifndef GCORREML_FIT_STRAT_HPP
#define GCORREML_FIT_STRAT_HPP

#include "kernel.hpp"

namespace gcorreml {

struct StratOpts {
  int maxit = 60;
  double tol = 1e-8;
  int threads = 1;
  bool shrink = true;
  std::vector<double> mix_v = {1.0, 10.0, 100.0};      // variance grid  [PI's call]
  std::vector<double> mix_share = {45.0, 35.0, 20.0};  // total-variance shares [PI's call]
  double phi0 = 1.0, phi_floor = 1e-3;
  int phi_start = 3;                                   // EB updates of phi begin at this iteration
  VectorXd abar;                                       // global annotation means (the centering of Ac)
  VectorXd vmult;                                      // per-annotation prior-variance multiplier
                                                       // (coverage <= 1% -> 100: barely penalized) [PI's call]
};

struct BlockData {
  VectorXd lam;        // k
  Eigen::MatrixXf Yf;  // k x m: Lam^{1/2} U', float (the eigen.bin precision)
  MatrixXd W;          // k x T whitened scores
  MatrixXd Ac;         // m x C annotations, centered at the global means
};

struct StratFit {
  VectorXd tau;
  MatrixXd G, E;
  int iters = 0;
  double ll = 0, phi = 0;
  MatrixXd resp;                   // C x 3 mixture responsibilities at the optimum
  std::vector<VectorXd> theta_jk;  // LOBO one-step vectors, layout [tau, vechG, vechE]
};

namespace detail {

// Score, information and extras of one block at (tau, G, E).
struct BlockTerms {
  double ll = 0;
  VectorXd sc;   // C + 2p
  MatrixXd I;    // upper triangle filled
};

// F(tau) = Y diag(d) Y' of one block; false when d is not positive.
inline bool block_F(const BlockData& bd, const VectorXd& tau, MatrixXd& F) {
  VectorXd d = VectorXd::Ones(bd.Ac.rows());
  if (tau.size() > 0) d += bd.Ac * tau;
  if ((d.array() <= 1e-8).any()) return false;
  const MatrixXd Yd = bd.Yf.cast<double>();
  F.noalias() = Yd * d.asDiagonal() * Yd.transpose();
  return true;
}

// Likelihood of one block at (tau, G, E): rotate and sum the per-eigenpair pieces.
inline double block_ll(const BlockData& bd, const VectorXd& tau, const MatrixXd& G,
                       const MatrixXd& E) {
  MatrixXd Q;
  if (!block_F(bd, tau, Q)) return -std::numeric_limits<double>::infinity();
  VectorXd mu;
  eigh_inplace(Q, mu);
  mu = mu.cwiseMax(0.0);
  const MatrixXd v = Q.transpose() * bd.W;
  return pair_ll(mu, v, G, E);
}

// Ratio test on d: the largest a with d_j(tau + a dt) >= 1e-6 on every SNP (d is linear in tau),
// so no trial point of the line search is ever infeasible.
inline double step_bound(const std::vector<BlockData>& blocks, const VectorXd& tau,
                         const VectorXd& dt, int threads) {
  if (dt.size() == 0) return std::numeric_limits<double>::infinity();
  const int B = static_cast<int>(blocks.size());
  double amax = std::numeric_limits<double>::infinity();
#pragma omp parallel for reduction(min : amax) schedule(static) num_threads(threads)
  for (int b = 0; b < B; ++b) {
    const VectorXd d0 = VectorXd::Ones(blocks[b].Ac.rows()) + blocks[b].Ac * tau;
    const VectorXd w = blocks[b].Ac * dt;
    for (int j = 0; j < w.size(); ++j)
      if (w[j] < 0) amax = std::min(amax, std::max(0.0, (d0[j] - 1e-6) / (-w[j])));
  }
  return amax;
}

// A_c = Z' diag(a_c) Z for the centered annotation a_c = raw_c - abar_c, written as
// sum over the rows with raw_c != 0 of raw_jc z_j z_j' minus abar_c Z'Z, so a sparse annotation
// costs its share of the rows instead of all of them.
inline MatrixXd annot_gram(const MatrixXd& Z, const MatrixXd& ZtZ, const Eigen::Ref<const VectorXd>& ac,
                           double abar) {
  const int m = static_cast<int>(Z.rows());
  std::vector<int> rows;
  for (int j = 0; j < m; ++j)
    if (ac[j] != -abar) rows.push_back(j);
  MatrixXd Zs(rows.size(), Z.cols());
  VectorXd raw(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) { Zs.row(i) = Z.row(rows[i]); raw[i] = ac[rows[i]] + abar; }
  MatrixXd A;
  A.noalias() = Zs.transpose() * raw.asDiagonal() * Zs;
  A.noalias() -= abar * ZtZ;
  return A;
}

inline BlockTerms block_terms(const BlockData& bd, const VectorXd& tau, const MatrixXd& G,
                              const MatrixXd& E, const Vech& vh, const VectorXd& abar) {
  const int C = static_cast<int>(tau.size()), p = vh.p, np = C + 2 * p;
  BlockTerms r;
  r.sc = VectorXd::Zero(np);
  r.I = MatrixXd::Zero(np, np);
  MatrixXd Q;
  if (!block_F(bd, tau, Q)) { r.ll = -std::numeric_limits<double>::infinity(); return r; }
  VectorXd mu;
  eigh_inplace(Q, mu);
  mu = mu.cwiseMax(0.0);
  const MatrixXd v = Q.transpose() * bd.W;
  PairTerms t = pair_terms(mu, v, G, E, vh, C > 0);
  r.ll = t.ll;
  if (!std::isfinite(t.ll)) return r;
  r.sc.segment(C, 2 * p) = t.sc;
  r.I.block(C, C, 2 * p, 2 * p) = t.I;
  if (C > 0) {
    MatrixXd TrM = t.Xmat * t.XmatP.transpose();   // k x k: tr(X_i X_j)
    MatrixXd Z;                                    // m x k: Y' Q, so A_c = Z' diag(a_c) Z
    Z.noalias() = bd.Yf.cast<double>().transpose() * Q;
    MatrixXd ZtZ;
    ZtZ.noalias() = Z.transpose() * Z;
    std::vector<MatrixXd> A(C);
    for (int c = 0; c < C; ++c) A[c] = annot_gram(Z, ZtZ, bd.Ac.col(c), abar[c]);
    for (int c = 0; c < C; ++c) {
      const VectorXd dA = A[c].diagonal();
      const MatrixXd Bu = A[c] * t.u;              // k x T
      const double quad = (t.uG.array() * Bu.array()).sum();
      r.sc[c] = -0.5 * (dA.dot(t.trPG) - quad);
      for (int c2 = c; c2 < C; ++c2)
        r.I(c, c2) = 0.5 * (A[c].array() * A[c2].array() * TrM.array()).sum();
      r.I.block(c, C, 1, p) = 0.5 * ((dA.array() * mu.array()).matrix().transpose() * t.qG);
      r.I.block(c, C + p, 1, p) = 0.5 * (dA.transpose() * t.qG);
    }
  }
  return r;
}

}  // namespace detail

inline StratFit fit_strat(std::vector<BlockData>& blocks, const MatrixXd& G0, const MatrixXd& E0,
                          const StratOpts& o) {
  const int B = static_cast<int>(blocks.size()), T = static_cast<int>(G0.rows());
  const int C = static_cast<int>(blocks[0].Ac.cols());
  Vech vh(T);
  const int p = vh.p, np = C + 2 * p;
  (void)T;

  // mixture prior weights from the variance grid and the total-variance shares:
  // pi_k proportional to share_k / V_k.
  const int M = static_cast<int>(o.mix_v.size());
  VectorXd pi(M);
  for (int m = 0; m < M; ++m) pi[m] = o.mix_share[m] / o.mix_v[m];
  pi /= pi.sum();

  StratFit out;
  VectorXd tau = VectorXd::Zero(C);
  MatrixXd G = G0, E = E0;
  double phi = o.phi0;
  MatrixXd resp = pi.transpose().replicate(C, 1);
  double ll_old = -std::numeric_limits<double>::infinity(), lln = 0;
  // adaptive step factor, kept across iterations: halve on overshoot, double on success, cap 1.
  // Start at 1 [PI's revision after the single-trait tests: a 0.1 start only costs extra passes];
  // the ratio test below keeps trial points feasible without constraining the solution.
  double stepf = 1.0;
  std::vector<detail::BlockTerms> bt(B);

  auto total_ll = [&](const VectorXd& tx, const MatrixXd& Gx, const MatrixXd& Ex) {
    double s = 0;
#pragma omp parallel for reduction(+ : s) schedule(dynamic) num_threads(o.threads)
    for (int b = 0; b < B; ++b) s += detail::block_ll(blocks[b], tx, Gx, Ex);
    return s;
  };

  for (int it = 0; it < o.maxit; ++it) {
    out.iters = it + 1;
#pragma omp parallel for schedule(dynamic) num_threads(o.threads)
    for (int b = 0; b < B; ++b) bt[b] = detail::block_terms(blocks[b], tau, G, E, vh, o.abar);
    VectorXd sc = VectorXd::Zero(np);
    MatrixXd I = MatrixXd::Zero(np, np);
    double ll = 0;
    for (int b = 0; b < B; ++b) { sc += bt[b].sc; I += bt[b].I; ll += bt[b].ll; }
    I = I.selfadjointView<Eigen::Upper>();

    // EM shrinkage of tau: responsibilities and the adaptive ridge precision
    VectorXd prec = VectorXd::Zero(C);
    if (o.shrink) {
      for (int c = 0; c < C; ++c) {
        const double vm = o.vmult.size() == C ? o.vmult[c] : 1.0;
        double zsum = 0;
        for (int m = 0; m < M; ++m) {
          const double vv = phi * o.mix_v[m] * vm;
          resp(c, m) = pi[m] * std::exp(-0.5 * tau[c] * tau[c] / vv) / std::sqrt(vv);
          zsum += resp(c, m);
        }
        resp.row(c) /= zsum;
        for (int m = 0; m < M; ++m) prec[c] += resp(c, m) / (phi * o.mix_v[m] * vm);
      }
      for (int c = 0; c < C; ++c) { sc[c] -= prec[c] * tau[c]; I(c, c) += prec[c]; }
    }

    VectorXd step = (I + 1e-10 * MatrixXd::Identity(np, np)).ldlt().solve(sc);
    const double pen0 = o.shrink ? 0.5 * (prec.array() * tau.array().square()).sum() : 0.0;
    const double amax = detail::step_bound(blocks, tau, step.head(C), o.threads);
    double a = std::min(stepf, 0.95 * amax);
    VectorXd tn; MatrixXd Gn, En;
    bool ok = false;
    for (int h = 0; h < 40 && !ok; ++h) {
      VectorXd st = a * step;
      tn = tau + st.head(C);
      Gn = G; En = E;
      for (int a = 0; a < p; ++a) {
        Gn(vh.ki[a], vh.li[a]) += st[C + a]; Gn(vh.li[a], vh.ki[a]) = Gn(vh.ki[a], vh.li[a]);
        En(vh.ki[a], vh.li[a]) += st[C + p + a]; En(vh.li[a], vh.ki[a]) = En(vh.ki[a], vh.li[a]);
      }
      const double pen = o.shrink ? 0.5 * (prec.array() * tn.array().square()).sum() : 0.0;
      lln = total_ll(tn, Gn, En);
      ok = std::isfinite(lln) && lln - pen >= ll - pen0 - 1e-9;
      if (!ok) a *= 0.5;
    }
    if (!ok) break;
    stepf = std::min(2.0 * a, 1.0);
    tau = tn; G = Gn; E = En;
    if (o.shrink && it + 1 >= o.phi_start) {
      double s = 0;
      for (int c = 0; c < C; ++c) {
        const double vm = o.vmult.size() == C ? o.vmult[c] : 1.0;
        for (int m = 0; m < M; ++m) s += resp(c, m) * tau[c] * tau[c] / (o.mix_v[m] * vm);
      }
      phi = std::max(s / C, o.phi_floor);
    }
    if (std::abs(lln - ll_old) < o.tol * (1.0 + std::abs(lln))) break;
    ll_old = lln;
  }
  out.tau = tau; out.G = G; out.E = E; out.ll = lln; out.phi = phi; out.resp = resp;

  // LOBO on the unpenalized likelihood, with the terms rebuilt at the final theta.
#pragma omp parallel for schedule(dynamic) num_threads(o.threads)
  for (int b = 0; b < B; ++b) bt[b] = detail::block_terms(blocks[b], tau, G, E, vh, o.abar);
  VectorXd g = VectorXd::Zero(np);
  MatrixXd I = MatrixXd::Zero(np, np);
  for (int b = 0; b < B; ++b) { g += bt[b].sc; I += bt[b].I; }
  I = I.selfadjointView<Eigen::Upper>();
  VectorXd th0(np);
  th0.head(C) = tau;
  vh.pack(G, th0.data() + C); vh.pack(E, th0.data() + C + p);
  out.theta_jk.resize(B);
  for (int b = 0; b < B; ++b) {
    MatrixXd Ib = bt[b].I.selfadjointView<Eigen::Upper>();
    out.theta_jk[b] = th0 + (I - Ib + 1e-10 * MatrixXd::Identity(np, np))
                                .ldlt().solve(g - bt[b].sc);
  }
  return out;
}

}  // namespace gcorreml
#endif
