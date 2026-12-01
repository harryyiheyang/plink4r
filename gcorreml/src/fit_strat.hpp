// Middle layer, model: stratified SREML-Eigen (SNP-space annotations, shared enrichment profile).
// Per block b: Cov(w^(b)) = Gt (x) F_b(tau) + E (x) I, F_b(tau) = Y diag(d) Y', d_j = 1 +
// sum_c tau_c (a_jc - abar_c), Y = Lam^{1/2} U'. One k x k eigendecomposition of F_b(tau) per
// block per pass rotates the block into k independent T-vectors.
// tau carries a three-component normal scale-mixture prior (EM: adaptive ridge on the Fisher step).
// Fisher scoring uses the exact score everywhere, the expected information for the (G, E) block
// and the average information (AI) for every row involving tau: AI needs only the thin pieces
// Bu_c = A_c u (k x T, via Z) and diag(A_c), never a k x k annotation Gram, and its tau block is
// a Gram matrix in the P inner product, so it is PSD. Each line-search trial evaluates the full
// terms pass; the accepted trial is next iteration's pass, and the LOBO jackknife reuses the
// final one, so no point is ever evaluated twice.
// Memory layout is genome-scale: Y is stored once per block in 16 bits (the eigen.bin payload,
// y16.hpp) and F(tau), Z = Y'Q and the thin pieces are built on the fly, so nothing quadratic in k
// is kept across blocks.
#ifndef GCORREML_FIT_STRAT_HPP
#define GCORREML_FIT_STRAT_HPP

#include "kernel.hpp"
#include "y16.hpp"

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
  VectorXd vmult;                                      // per-annotation prior-variance multiplier
                                                       // (coverage <= 1% -> 100: barely penalized) [PI's call]
};

struct BlockData {
  VectorXd lam;        // k
  Y16 Y;               // k x m: Lam^{1/2} U', 16-bit (the eigen.bin payload)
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
  MatrixXd cov_ml;                 // I^{-1}: likelihood-based (model-trusting) covariance
  MatrixXd cov_sw;                 // I^{-1} J I^{-1}, J = sum_b centered score outer products (sandwich)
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
  const MatrixXd Yd = bd.Y.to_double();
  F.noalias() = Yd * d.asDiagonal() * Yd.transpose();
  return true;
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

inline BlockTerms block_terms(const BlockData& bd, const VectorXd& tau, const MatrixXd& G,
                              const MatrixXd& E, const Vech& vh) {
  const int C = static_cast<int>(tau.size()), T = vh.T, p = vh.p, np = C + 2 * p;
  BlockTerms r;
  r.sc = VectorXd::Zero(np);
  r.I = MatrixXd::Zero(np, np);
  // tau = 0 fast path: F(0) = Y Y' = Lam exactly (U has orthonormal columns), so the rotation
  // is the identity and the k x k build + eigendecomposition are skipped (the initial pass,
  // and the whole fit in the fast-init mode).
  const bool tau0 = C == 0 || tau.isZero(0.0);
  MatrixXd Q;
  VectorXd mu;
  if (tau0) {
    mu = bd.lam.cwiseMax(0.0);
  } else {
    if (!block_F(bd, tau, Q)) { r.ll = -std::numeric_limits<double>::infinity(); return r; }
    eigh_inplace(Q, mu);
    mu = mu.cwiseMax(0.0);
  }
  const MatrixXd v = tau0 ? bd.W : MatrixXd(Q.transpose() * bd.W);
  PairTerms t = pair_terms(mu, v, G, E, vh, C > 0);
  r.ll = t.ll;
  if (!std::isfinite(t.ll)) return r;
  r.sc.segment(C, 2 * p) = t.sc;
  r.I.block(C, C, 2 * p, 2 * p) = t.I;
  if (C > 0) {
    const int K = static_cast<int>(mu.size());
    MatrixXd Z;  // m x k: Y' Q, so A_c = Z' diag(a_c) Z (never formed)
    if (tau0) Z = bd.Y.to_double().transpose();
    else Z.noalias() = bd.Y.to_double().transpose() * Q;
    // diag(A_c) for every c at once: dAll(i, c) = sum_j a_jc Z(j, i)^2
    MatrixXd dAll(K, C);
    {
      const MatrixXd Zsq = Z.cwiseAbs2();
      dAll.noalias() = Zsq.transpose() * bd.Ac;
    }
    // Bu_c = A_c u = Z' (a_c o (Z u)): k x T per annotation, the only dense piece AI needs.
    MatrixXd t1;  // m x T
    t1.noalias() = Z * t.u;
    std::vector<MatrixXd> Bu(C);
    for (int c = 0; c < C; ++c)
      Bu[c].noalias() = Z.transpose() * (bd.Ac.col(c).asDiagonal() * t1);
    // exact tau score: -1/2 (tr(P V_c) - u' V_c u)
    for (int c = 0; c < C; ++c) {
      const double quad = (t.uG.array() * Bu[c].array()).sum();
      r.sc[c] = -0.5 * (dAll.col(c).dot(t.trPG) - quad);
    }
    // AI rows of tau: per eigenpair i, GB_c = G Bu_c,i and PGB_c = P_i GB_c give
    // AI(c, c') = 1/2 sum_i GB_c' PGB_c', AI(c, G_kl) = 1/2 sum_i mu_i (PGB_c[k] u_i[l] + [l][k]),
    // AI(c, E_kl) the same without mu_i (k = l: the single term).
    MatrixXd Ct(T, T), GB(T, C), PGB(T, C);
    for (int i = 0; i < K; ++i) {
      Ct = mu[i] * G + E;
      Eigen::LLT<MatrixXd> llt(Ct);
      if (llt.info() != Eigen::Success) { r.ll = -std::numeric_limits<double>::infinity(); return r; }
      for (int c = 0; c < C; ++c) GB.col(c).noalias() = G * Bu[c].row(i).transpose();
      PGB = llt.solve(GB);
      for (int c = 0; c < C; ++c) {
        for (int c2 = c; c2 < C; ++c2) r.I(c, c2) += 0.5 * GB.col(c).dot(PGB.col(c2));
        for (int q = 0; q < p; ++q) {
          const int k = vh.ki[q], l = vh.li[q];
          const double s = k == l ? PGB(k, c) * t.u(i, k)
                                  : PGB(k, c) * t.u(i, l) + PGB(l, c) * t.u(i, k);
          r.I(c, C + q) += 0.5 * mu[i] * s;
          r.I(c, C + p + q) += 0.5 * s;
        }
      }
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
  // adaptive step factor, kept across iterations: halve on overshoot, double on success, cap 1.
  // Start at 1 [PI's revision after the single-trait tests: a 0.1 start only costs extra passes];
  // the ratio test below keeps trial points feasible without constraining the solution.
  double stepf = 1.0;

  std::vector<detail::BlockTerms> bt(B), bt_try(B);
  auto pass = [&](const VectorXd& tx, const MatrixXd& Gx, const MatrixXd& Ex,
                  std::vector<detail::BlockTerms>& o_bt) {
    double s = 0;
#pragma omp parallel for reduction(+ : s) schedule(dynamic) num_threads(o.threads)
    for (int b = 0; b < B; ++b) {
      o_bt[b] = detail::block_terms(blocks[b], tx, Gx, Ex, vh);
      s += o_bt[b].ll;
    }
    return s;
  };

  double ll = pass(tau, G, E, bt);
  double ll_old = -std::numeric_limits<double>::infinity();
  for (int it = 0; it < o.maxit; ++it) {
    out.iters = it + 1;
    VectorXd sc = VectorXd::Zero(np);
    MatrixXd I = MatrixXd::Zero(np, np);
    for (int b = 0; b < B; ++b) { sc += bt[b].sc; I += bt[b].I; }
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
    double lln = 0;
    bool ok = false;
    for (int h = 0; h < 40 && !ok; ++h) {
      VectorXd st = a * step;
      tn = tau + st.head(C);
      Gn = G; En = E;
      for (int q = 0; q < p; ++q) {
        Gn(vh.ki[q], vh.li[q]) += st[C + q]; Gn(vh.li[q], vh.ki[q]) = Gn(vh.ki[q], vh.li[q]);
        En(vh.ki[q], vh.li[q]) += st[C + p + q]; En(vh.li[q], vh.ki[q]) = En(vh.ki[q], vh.li[q]);
      }
      const double pen = o.shrink ? 0.5 * (prec.array() * tn.array().square()).sum() : 0.0;
      lln = pass(tn, Gn, En, bt_try);  // the full pass: an accepted trial is next iteration's terms
      ok = std::isfinite(lln) && lln - pen >= ll - pen0 - 1e-9;
      if (!ok) a *= 0.5;
    }
    if (!ok) break;
    stepf = std::min(2.0 * a, 1.0);
    tau = tn; G = Gn; E = En;
    std::swap(bt, bt_try);
    ll = lln;
    if (o.shrink && it + 1 >= o.phi_start) {
      double s = 0;
      for (int c = 0; c < C; ++c) {
        const double vm = o.vmult.size() == C ? o.vmult[c] : 1.0;
        for (int m = 0; m < M; ++m) s += resp(c, m) * tau[c] * tau[c] / (o.mix_v[m] * vm);
      }
      phi = std::max(s / C, o.phi_floor);
    }
    if (std::abs(ll - ll_old) < o.tol * (1.0 + std::abs(ll))) break;
    ll_old = ll;
  }
  out.tau = tau; out.G = G; out.E = E; out.ll = ll; out.phi = phi; out.resp = resp;

  // LOBO on the unpenalized likelihood; bt already holds the terms at the final theta.
  VectorXd g = VectorXd::Zero(np);
  MatrixXd I = MatrixXd::Zero(np, np);
  for (int b = 0; b < B; ++b) { g += bt[b].sc; I += bt[b].I; }
  I = I.selfadjointView<Eigen::Upper>();
  out.cov_ml = (I + 1e-10 * MatrixXd::Identity(np, np)).ldlt()
                   .solve(MatrixXd::Identity(np, np));
  MatrixXd J = MatrixXd::Zero(np, np);
  for (int b = 0; b < B; ++b) {
    const VectorXd sb = bt[b].sc - g / B;
    J.noalias() += sb * sb.transpose();
  }
  out.cov_sw = out.cov_ml * J * out.cov_ml;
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
