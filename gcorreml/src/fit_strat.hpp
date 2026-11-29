// Middle layer, model: stratified SREML-Eigen (SNP-space annotations, shared enrichment profile).
// Per block b: Cov(w^(b)) = Gt (x) F_b(tau) + E (x) I, F_b(tau) = V_b diag(d) V_b',
// d_j = 1 + sum_c tau_c (a_jc - abar_c), V_b = Lam^{1/2} U'. One k x k eigendecomposition of
// F_b(tau) per block per Fisher iteration rotates the block into k independent T-vectors.
// tau carries a three-component normal scale-mixture prior (EM: adaptive ridge on the Fisher step).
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
};

struct BlockData {
  VectorXd lam;    // k
  MatrixXd V;      // k x m: Lam^{1/2} U'
  MatrixXd W;      // k x T whitened scores
  MatrixXd Ac;     // m x C annotations, centered at the global means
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

// The rotation of one block at a parameter point: F(tau) = Q diag(mu) Q'.
struct BlockRot {
  VectorXd mu;   // k, floored at 0
  MatrixXd Q;    // k x k
  MatrixXd v;    // k x T: Q' W
  double ll = -std::numeric_limits<double>::infinity();
};

struct BlockWork {
  MatrixXd F0;               // k x k, V V'
  std::vector<MatrixXd> Fc;  // C of k x k, V diag(a_c - abar_c) V'
};

// Score, information and extras of one block at (tau, G, E).
struct BlockTerms {
  double ll = 0;
  VectorXd sc;   // C + 2p
  MatrixXd I;    // upper triangle filled
};

// Rotate one block at tau and evaluate the likelihood there.
inline BlockRot block_rot(const BlockData& bd, const BlockWork& bw, const VectorXd& tau,
                          const MatrixXd& G, const MatrixXd& E) {
  BlockRot r;
  VectorXd d = VectorXd::Ones(bd.Ac.rows());
  if (tau.size() > 0) d += bd.Ac * tau;
  if ((d.array() <= 1e-8).any()) return r;
  r.Q = bw.F0;
  for (int c = 0; c < tau.size(); ++c) r.Q += tau[c] * bw.Fc[c];
  eigh_inplace(r.Q, r.mu);
  r.mu = r.mu.cwiseMax(0.0);
  r.v = r.Q.transpose() * bd.W;
  r.ll = pair_ll(r.mu, r.v, G, E);
  return r;
}

inline BlockTerms block_terms(const BlockData& bd, const BlockWork& bw, const BlockRot& rot,
                              const VectorXd& tau, const MatrixXd& G, const MatrixXd& E,
                              const Vech& vh) {
  const int C = static_cast<int>(tau.size()), p = vh.p, np = C + 2 * p;
  BlockTerms r;
  r.sc = VectorXd::Zero(np);
  r.I = MatrixXd::Zero(np, np);
  const VectorXd& mu = rot.mu;
  const MatrixXd& v = rot.v;
  PairTerms t = pair_terms(mu, v, G, E, vh, true);
  r.ll = t.ll;
  if (!std::isfinite(t.ll)) return r;
  r.sc.segment(C, 2 * p) = t.sc;
  r.I.block(C, C, 2 * p, 2 * p) = t.I;
  if (C > 0) {
    MatrixXd TrM = t.Xmat * t.XmatP.transpose();            // k x k: tr(X_i X_j)
    std::vector<MatrixXd> A(C);
    for (int c = 0; c < C; ++c) A[c] = rot.Q.transpose() * (bw.Fc[c] * rot.Q);
    for (int c = 0; c < C; ++c) {
      const VectorXd dA = A[c].diagonal();
      const MatrixXd Bu = A[c] * t.u;                        // k x T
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

  // precompute F0 and Fc per block
  std::vector<detail::BlockWork> work(B);
#pragma omp parallel for schedule(dynamic) num_threads(o.threads)
  for (int b = 0; b < B; ++b) {
    const MatrixXd& V = blocks[b].V;
    work[b].F0 = V * V.transpose();
    work[b].Fc.resize(C);
    for (int c = 0; c < C; ++c)
      work[b].Fc[c] = V * blocks[b].Ac.col(c).asDiagonal() * V.transpose();
  }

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
  std::vector<detail::BlockTerms> bt(B);
  std::vector<detail::BlockRot> rot(B), rot_try(B);

  // rotations at the start point (tau = 0: F = F0)
#pragma omp parallel for schedule(dynamic) num_threads(o.threads)
  for (int b = 0; b < B; ++b) rot[b] = detail::block_rot(blocks[b], work[b], tau, G, E);

  auto rot_ll = [&](const VectorXd& tx, const MatrixXd& Gx, const MatrixXd& Ex) {
    double s = 0;
#pragma omp parallel for reduction(+ : s) schedule(dynamic) num_threads(o.threads)
    for (int b = 0; b < B; ++b) {
      rot_try[b] = detail::block_rot(blocks[b], work[b], tx, Gx, Ex);
      s += rot_try[b].ll;
    }
    return s;
  };

  for (int it = 0; it < o.maxit; ++it) {
    out.iters = it + 1;
#pragma omp parallel for schedule(dynamic) num_threads(o.threads)
    for (int b = 0; b < B; ++b)
      bt[b] = detail::block_terms(blocks[b], work[b], rot[b], tau, G, E, vh);
    VectorXd sc = VectorXd::Zero(np);
    MatrixXd I = MatrixXd::Zero(np, np);
    double ll = 0;
    for (int b = 0; b < B; ++b) { sc += bt[b].sc; I += bt[b].I; ll += bt[b].ll; }
    I = I.selfadjointView<Eigen::Upper>();

    // EM shrinkage of tau: responsibilities and the adaptive ridge precision
    VectorXd prec = VectorXd::Zero(C);
    if (o.shrink) {
      for (int c = 0; c < C; ++c) {
        double zsum = 0;
        for (int m = 0; m < M; ++m) {
          const double vv = phi * o.mix_v[m];
          resp(c, m) = pi[m] * std::exp(-0.5 * tau[c] * tau[c] / vv) / std::sqrt(vv);
          zsum += resp(c, m);
        }
        resp.row(c) /= zsum;
        for (int m = 0; m < M; ++m) prec[c] += resp(c, m) / (phi * o.mix_v[m]);
      }
      for (int c = 0; c < C; ++c) { sc[c] -= prec[c] * tau[c]; I(c, c) += prec[c]; }
    }

    VectorXd step = (I + 1e-10 * MatrixXd::Identity(np, np)).ldlt().solve(sc);
    const double pen0 = o.shrink ? 0.5 * (prec.array() * tau.array().square()).sum() : 0.0;
    VectorXd tn; MatrixXd Gn, En;
    bool ok = false;
    for (int h = 0; h < 40 && !ok; ++h) {
      VectorXd st = step / std::pow(2.0, h);
      tn = tau + st.head(C);
      Gn = G; En = E;
      for (int a = 0; a < p; ++a) {
        Gn(vh.ki[a], vh.li[a]) += st[C + a]; Gn(vh.li[a], vh.ki[a]) = Gn(vh.ki[a], vh.li[a]);
        En(vh.ki[a], vh.li[a]) += st[C + p + a]; En(vh.li[a], vh.ki[a]) = En(vh.ki[a], vh.li[a]);
      }
      const double pen = o.shrink ? 0.5 * (prec.array() * tn.array().square()).sum() : 0.0;
      lln = rot_ll(tn, Gn, En);
      ok = std::isfinite(lln) && lln - pen >= ll - pen0 - 1e-9;
    }
    if (!ok) break;
    tau = tn; G = Gn; E = En;
    rot.swap(rot_try);
    if (o.shrink && it + 1 >= o.phi_start) {
      double s = 0;
      for (int c = 0; c < C; ++c)
        for (int m = 0; m < M; ++m) s += resp(c, m) * tau[c] * tau[c] / o.mix_v[m];
      phi = std::max(s / C, o.phi_floor);
    }
    if (std::abs(lln - ll_old) < o.tol * (1.0 + std::abs(lln))) break;
    ll_old = lln;
  }
  out.tau = tau; out.G = G; out.E = E; out.ll = lln; out.phi = phi; out.resp = resp;

  // LOBO on the unpenalized likelihood; the kept rotations are at the final theta, but the last
  // accepted step changed G and E after the rotation was made, so the Gaussian pieces are redone.
#pragma omp parallel for schedule(dynamic) num_threads(o.threads)
  for (int b = 0; b < B; ++b)
    bt[b] = detail::block_terms(blocks[b], work[b], rot[b], tau, G, E, vh);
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
