// Phase 1 of the FM extension: MINQUE (quadratic estimating equations) for the
// linear-directions model
//   Cov(w^(b)) = G (x) F_0 + sum_c Theta_c (x) F_c + E (x) I,
//   F_0 = Y Y' = Lam,  F_c = Y diag(a_c) Y'  (UNCENTERED annotations: positive-enrichment
//   parametrization, Theta_c is the free symmetric p x p direction matrix of annotation c).
// Estimator: with a FIXED weight W_b = (G (x) F(tau) + E (x) I)^{-1} from the converged
// partition fit [PI: the fixed point only needs the gradient to be right],
//   sum_b tr(W V_alpha W V_beta) theta_beta = sum_b w' W V_alpha W w,
// which is unbiased for any W because the expectation side uses the model V(theta).
// Always sandwich / LOBO covariance [PI: quasi-likelihood in practice].
//
// Geometry that makes it cheap: in the partition eigenbasis (Q, mu) the weight is
// per-eigenpair block diagonal, P_i = (mu_i G + E)^{-1} = X D_i X' with a COMMON congruence
// X = R^{-T} Phi (E = R R', R^{-1} G R^{-T} = Phi Delta Phi') and diagonal
// D_i = (mu_i Delta + I)^{-1}. Then with Ft_m = Z' diag(a_m) Z (Z = Y' Q, a_0 = 1):
//   A[(m,kl),(n,qr)] = sum_{t,t'} St_kl(t,t') St_qr(t,t') K_mn(t,t'),
//   K_mn(t,t') = Dvec_t' (Ft_m o Ft_n) Dvec_t'',  (o = Hadamard; Dvec_t(i) = 1/(mu_i d_t + 1))
//   b[(m,kl)]  = vech2(M_m),  M_m = t1' diag(a_m) t1,  t1 = Z U  (U rows u_i = P_i v_i),
// with St_alpha = X' S_alpha X. The K contraction is chunked over rows of Ft so nothing
// k x k is ever held (two chunk x k panels at a time); the E (identity) kernel rows need
// only diag(Ft_m). Per block only the 15 K matrices (T x T each) and b are stored, so the
// LOBO one-step and the sandwich rebuild per-block A's from a few KB each.
#ifndef GCORREML_FIT_FM_HPP
#define GCORREML_FIT_FM_HPP

#include "fit_strat.hpp"

namespace gcorreml {

struct FmFit {
  MatrixXd G, E;                   // internal scale, as in StratFit
  std::vector<MatrixXd> Theta;     // C direction matrices, internal scale
  VectorXd theta;                  // packed [vechG, vechTheta_1..C, vechE]
  MatrixXd cov_sw;                 // sandwich A^{-1} J A^{-1}
  std::vector<VectorXd> theta_jk;  // LOBO one-step vectors, same layout
  MatrixXd A;                      // the estimating-equation sensitivity (for selection)
  VectorXd b;                      // its data side
};

// A kernel's SNP weight is the product of up to two annotation columns; -1 means the
// constant 1. (-1,-1) is F_0; (c,-1) the linear kernel of annotation c; (c,c') the
// second-order FM interaction kernel a_c o a_c' (for binary a, (c,c) = (c,-1) and is
// skipped by the caller: the quadratic diagonal merges with the main effect).
struct FmKernel {
  int c1 = -1, c2 = -1;
  std::string name;
};

namespace detail {

// Per-block MINQUE pieces: the K matrices (one T x T per kernel pair) and b.
struct FmBlockMinque {
  std::vector<MatrixXd> K;  // M*(M+1)/2 of T x T, pair (m,n) m<=n at index m*M - m*(m-1)/2 + (n-m)
  VectorXd b;               // M*p
  bool ok = false;
};

inline int pair_idx(int m, int n, int M) { return m * M - m * (m - 1) / 2 + (n - m); }  // m <= n

// One block: kernels m = 0..C (weights 1, a_1..a_C uncentered) and the identity kernel E
// at index C+1. X, Delta from the partition (G, E); abar restores the uncentered annotations.
inline FmBlockMinque fm_block_minque(const BlockData& bd, const VectorXd& tau,
                                     const MatrixXd& G, const MatrixXd& E, const MatrixXd& X,
                                     const VectorXd& delta, const VectorXd& abar,
                                     const std::vector<FmKernel>& kers, const Vech& vh) {
  const int C = static_cast<int>(tau.size()), T = vh.T, p = vh.p;
  const int NK = static_cast<int>(kers.size());  // kernels excluding E
  const int M = NK + 1;  // kernel count including E
  const int npair = M * (M + 1) / 2;
  FmBlockMinque r;
  r.K.assign(npair, MatrixXd::Zero(T, T));
  r.b = VectorXd::Zero(M * p);

  // rotation at the partition tau-hat
  const bool tau0 = C == 0 || tau.isZero(0.0);
  MatrixXd Q;
  VectorXd mu;
  if (tau0) {
    mu = bd.lam.cwiseMax(0.0);
  } else {
    MatrixXf Qf;
    if (!block_F(bd, tau, Qf)) return r;
    VectorXf muf;
    eigh_inplace(Qf, muf);
    Q = Qf.cast<double>();  // [my call] the fm modules still compute in double (not yet converted)
    mu = muf.cast<double>();
    mu = mu.cwiseMax(0.0);
  }
  const int K = static_cast<int>(mu.size());
  const int m = static_cast<int>(bd.Ac.rows());
  const MatrixXd Acd = bd.Ac.cast<double>();
  const MatrixXd v = tau0 ? bd.W : MatrixXd(Q.transpose() * bd.W);

  // Dmat(i, t) = 1 / (mu_i delta_t + 1); u_i = X (Dmat_i o (X' v_i))
  MatrixXd Dmat(K, T);
  for (int i = 0; i < K; ++i)
    for (int t = 0; t < T; ++t) Dmat(i, t) = 1.0 / (mu[i] * delta[t] + 1.0);
  MatrixXd U = (v * X).cwiseProduct(Dmat) * X.transpose();  // K x T, rows u_i

  MatrixXd Z;  // m x k
  if (tau0) Z = bd.Y.to_double().transpose();
  else Z.noalias() = bd.Y.to_double().transpose() * Q;

  // kernel SNP weights from the uncentered annotations
  MatrixXd Aw(m, NK);
  for (int kk = 0; kk < NK; ++kk) {
    VectorXd w = VectorXd::Ones(m);
    if (kers[kk].c1 >= 0) w = w.cwiseProduct(Acd.col(kers[kk].c1).array().matrix() + VectorXd::Constant(m, abar[kers[kk].c1]));
    if (kers[kk].c2 >= 0) w = w.cwiseProduct(Acd.col(kers[kk].c2).array().matrix() + VectorXd::Constant(m, abar[kers[kk].c2]));
    Aw.col(kk) = w;
  }

  // b: M_m = t1' diag(a_m) t1 with t1 = Z U; E kernel: M_E = U' U
  MatrixXd t1;
  t1.noalias() = Z * U;  // m x T
  for (int mk = 0; mk < NK; ++mk) {
    const MatrixXd Mm = t1.transpose() * (Aw.col(mk).asDiagonal() * t1);
    for (int q = 0; q < p; ++q) {
      const int k = vh.ki[q], l = vh.li[q];
      r.b[mk * p + q] = (k == l ? 1.0 : 2.0) * Mm(k, l);
    }
  }
  {
    const MatrixXd Me = U.transpose() * U;
    for (int q = 0; q < p; ++q) {
      const int k = vh.ki[q], l = vh.li[q];
      r.b[NK * p + q] = (k == l ? 1.0 : 2.0) * Me(k, l);
    }
  }

  // diag(Ft_m) for the E-kernel rows: dAll(i, mk) = sum_j a_m(j) Z(j, i)^2
  MatrixXd dAll(K, NK);
  dAll.noalias() = Z.cwiseAbs2().transpose() * Aw;
  for (int mk = 0; mk < NK; ++mk)
    r.K[pair_idx(mk, NK, M)].noalias() = Dmat.transpose() * dAll.col(mk).asDiagonal() * Dmat;
  r.K[pair_idx(NK, NK, M)].noalias() = Dmat.transpose() * Dmat;

  // chunked Hadamard contraction for the kernel-kernel pairs:
  // chunk rows I of Ft: B_m = Z_I' diag(a_m) Z (chunk x k), then for m <= n
  //   K_mn += Dmat(I)' ((B_m o B_n) Dmat)
  const int chunk = 256;
  std::vector<MatrixXd> Bm(NK);
  MatrixXd Pn, Hc;
  for (int i0 = 0; i0 < K; i0 += chunk) {
    const int nc = std::min(chunk, K - i0);
    const MatrixXd ZI = Z.middleCols(i0, nc);  // m x nc
    for (int mk = 0; mk < NK; ++mk)
      Bm[mk].noalias() = ZI.transpose() * (Aw.col(mk).asDiagonal() * Z);  // nc x k
    const MatrixXd DI = Dmat.middleRows(i0, nc);                          // nc x T
    for (int mk = 0; mk < NK; ++mk)
      for (int nk = mk; nk < NK; ++nk) {
        Hc = Bm[mk].cwiseProduct(Bm[nk]);          // nc x k
        Pn.noalias() = Hc * Dmat;                  // nc x T
        r.K[pair_idx(mk, nk, M)].noalias() += DI.transpose() * Pn;
      }
  }
  r.ok = true;
  return r;
}

}  // namespace detail

// Default kernel list of the linear-directions model: F_0 and one linear kernel per annotation.
inline std::vector<FmKernel> fm_linear_kernels(const std::vector<std::string>& names) {
  std::vector<FmKernel> k{{-1, -1, "baseline"}};
  for (int c = 0; c < static_cast<int>(names.size()); ++c) k.push_back({c, -1, names[c]});
  return k;
}

// MINQUE solve at the partition weight for a given kernel list (linear or second-order FM).
inline FmFit fit_fm(const std::vector<BlockData>& blocks, const VectorXd& tau, const MatrixXd& G,
                    const MatrixXd& E, const VectorXd& abar, const Vech& vh,
                    const std::vector<FmKernel>& kers, int threads) {
  const int B = static_cast<int>(blocks.size()), C = static_cast<int>(tau.size());
  const int T = vh.T, p = vh.p, M = static_cast<int>(kers.size()) + 1, np = M * p;

  // common congruence of the weight: E = R R', R^{-1} G R^{-T} = Phi Delta Phi', X = R^{-T} Phi
  Eigen::LLT<MatrixXd> llt(E);
  if (llt.info() != Eigen::Success) throw std::runtime_error("fit_fm: E not positive definite");
  const MatrixXd R = llt.matrixL();
  MatrixXd Gt = R.triangularView<Eigen::Lower>().solve(G);
  Gt = R.triangularView<Eigen::Lower>().solve(Gt.transpose()).transpose();
  Gt = 0.5 * (Gt + Gt.transpose());
  VectorXd delta;
  eigh_inplace(Gt, delta);  // Gt now holds Phi
  MatrixXd X = R.transpose().triangularView<Eigen::Upper>().solve(Gt);

  // Smat(alpha, :) = vec(X' S_alpha X), S_alpha = E_kl + E_lk (k != l) or E_kk
  MatrixXd Smat(p, T * T);
  for (int q = 0; q < p; ++q) {
    const int k = vh.ki[q], l = vh.li[q];
    MatrixXd St = X.row(k).transpose() * X.row(l);
    St += St.transpose().eval();
    if (k == l) St *= 0.5;
    Smat.row(q) = Eigen::Map<const VectorXd>(St.data(), T * T).transpose();
  }

  // per-block K and b
  std::vector<detail::FmBlockMinque> bk(B);
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b)
    bk[b] = detail::fm_block_minque(blocks[b], tau, G, E, X, delta, abar, kers, vh);
  for (int b = 0; b < B; ++b)
    if (!bk[b].ok) throw std::runtime_error("fit_fm: block " + std::to_string(b) + " failed");

  // block A from its K matrices: A(m-block, n-block) = Smat diag(vec K_mn) Smat'
  auto block_A = [&](const detail::FmBlockMinque& kb) {
    MatrixXd A = MatrixXd::Zero(np, np);
    for (int mk = 0; mk < M; ++mk)
      for (int nk = mk; nk < M; ++nk) {
        const auto& Km = kb.K[detail::pair_idx(mk, nk, M)];
        const Eigen::Map<const VectorXd> kv(Km.data(), T * T);
        const MatrixXd Ab = Smat * kv.asDiagonal() * Smat.transpose();
        A.block(mk * p, nk * p, p, p) = Ab;
        if (nk != mk) A.block(nk * p, mk * p, p, p) = Ab.transpose();
      }
    return A;
  };

  MatrixXd A = MatrixXd::Zero(np, np);
  VectorXd bsum = VectorXd::Zero(np);
  for (int b = 0; b < B; ++b) { A += block_A(bk[b]); bsum += bk[b].b; }

  FmFit out;
  const MatrixXd Areg = A + 1e-10 * A.trace() / np * MatrixXd::Identity(np, np);
  Eigen::LDLT<MatrixXd> Aldlt(Areg);
  out.theta = Aldlt.solve(bsum);

  // sandwich: s_b = b_b - A_b theta-hat (estimating-equation residuals), centered
  MatrixXd J = MatrixXd::Zero(np, np);
  std::vector<VectorXd> sb(B);
  VectorXd smean = VectorXd::Zero(np);
  std::vector<MatrixXd> Ab_store(B);
  for (int b = 0; b < B; ++b) {
    Ab_store[b] = block_A(bk[b]);
    sb[b] = bk[b].b - Ab_store[b] * out.theta;
    smean += sb[b];
  }
  smean /= B;
  for (int b = 0; b < B; ++b) {
    const VectorXd d = sb[b] - smean;
    J.noalias() += d * d.transpose();
  }
  const MatrixXd Ainv = Aldlt.solve(MatrixXd::Identity(np, np));
  out.cov_sw = Ainv * J * Ainv;

  // LOBO one-step
  out.theta_jk.resize(B);
  for (int b = 0; b < B; ++b) {
    const MatrixXd Ab = A - Ab_store[b];
    out.theta_jk[b] = (Ab + 1e-10 * Ab.trace() / np * MatrixXd::Identity(np, np))
                          .ldlt().solve(bsum - bk[b].b);
  }

  out.G = vh.unpack(out.theta.data());
  const int NK = static_cast<int>(kers.size());
  out.Theta.resize(NK - 1);
  for (int c = 1; c < NK; ++c) out.Theta[c - 1] = vh.unpack(out.theta.data() + c * p);
  out.E = vh.unpack(out.theta.data() + NK * p);
  out.A = A;
  out.b = bsum;
  return out;
}

// Phase 2: MASH-type group mixture on each annotation's vech(Theta_c) block [PI's design:
// spike + multivariate Gaussian patterns on the whole group, so a deselected annotation
// zeroes all its directions at once]. Pseudo-observation: theta-hat_c with covariance
// C_c = (A^{-1})_cc from the estimating-equation quadratic surface. Patterns: symmetric-
// matrix (GOE-type) covariances Cov(Th_kl, Th_qr) = U_kq U_lr + U_kr U_lq with
// U in { G-hat (shared shape), I_p (free), e_s e_s' (trait-specific) }, each normalized to
// unit max diagonal; scale grid v_m with EB-updated global phi and EB-updated mixture
// weights (spike included). The group-adaptive ridge sum_resp (phi v_m Sigma_u)^{-1} is
// added to A's annotation blocks and the equations re-solved once: theta_sel.
struct FmSel {
  VectorXd pip;                 // C: 1 - resp(spike)
  MatrixXd resp;                // C x (1 + #v * #patterns)
  VectorXd theta_sel;           // ridge-shrunk solve, layout as FmFit::theta
  double phi = 0;
  std::vector<std::string> comp_names;
};

inline FmSel fm_select(const FmFit& fit, const MatrixXd& Ghat, const Vech& vh, int C,
                       const std::vector<double>& mix_v, const VectorXd& vmult) {
  const int T = vh.T, p = vh.p, np = static_cast<int>(fit.theta.size());
  const int NV = static_cast<int>(mix_v.size());
  FmSel out;

  // patterns: vech covariances from U, normalized to unit max diagonal
  std::vector<MatrixXd> pats;
  out.comp_names.push_back("spike");
  auto add_pattern = [&](const MatrixXd& U, const std::string& nm) {
    MatrixXd S(p, p);
    for (int a = 0; a < p; ++a)
      for (int b2 = 0; b2 < p; ++b2) {
        const int k = vh.ki[a], l = vh.li[a], q = vh.ki[b2], r = vh.li[b2];
        S(a, b2) = U(k, q) * U(l, r) + U(k, r) * U(l, q);
      }
    S /= S.diagonal().maxCoeff();
    pats.push_back(S);
    for (int m = 0; m < NV; ++m)
      out.comp_names.push_back(nm + "_v" + std::to_string(static_cast<int>(mix_v[m])));
  };
  add_pattern(Ghat / std::max(Ghat.diagonal().maxCoeff(), 1e-300), "shared");
  add_pattern(MatrixXd::Identity(T, T), "free");
  {
    MatrixXd S = MatrixXd::Zero(p, p);  // trait-specific: average of the e_s e_s' patterns
    for (int s = 0; s < T; ++s) {
      MatrixXd U = MatrixXd::Zero(T, T);
      U(s, s) = 1.0;
      for (int a = 0; a < p; ++a)
        for (int b2 = 0; b2 < p; ++b2) {
          const int k = vh.ki[a], l = vh.li[a], q = vh.ki[b2], r = vh.li[b2];
          S(a, b2) += U(k, q) * U(l, r) + U(k, r) * U(l, q);
        }
    }
    S /= S.diagonal().maxCoeff();
    pats.push_back(S);
    for (int m = 0; m < NV; ++m)
      out.comp_names.push_back("traitspec_v" + std::to_string(static_cast<int>(mix_v[m])));
  }
  const int NP = static_cast<int>(pats.size());
  const int NC = 1 + NP * NV;

  // pseudo-observations: theta-hat_c and (A^{-1})_cc
  const MatrixXd Ainv = (fit.A + 1e-10 * fit.A.trace() / np * MatrixXd::Identity(np, np))
                            .ldlt().solve(MatrixXd::Identity(np, np));
  std::vector<VectorXd> vhat(C);
  std::vector<MatrixXd> Chat(C);
  for (int c = 0; c < C; ++c) {
    vhat[c] = fit.theta.segment((c + 1) * p, p);
    Chat[c] = Ainv.block((c + 1) * p, (c + 1) * p, p, p);
  }
  auto loggauss = [&](const VectorXd& x, const MatrixXd& S) {
    Eigen::LLT<MatrixXd> llt(S);
    if (llt.info() != Eigen::Success) return -std::numeric_limits<double>::infinity();
    double ld = 0;
    for (int t = 0; t < p; ++t) ld += 2.0 * std::log(llt.matrixL()(t, t));
    return -0.5 * (ld + x.dot(llt.solve(x)));
  };

  // EB loop on the fixed pseudo-observations: responsibilities, pi, phi
  VectorXd pi = VectorXd::Constant(NC, 1.0);
  pi[0] = NC - 1.0;  // spike starts at weight 1/2
  pi /= pi.sum();
  double phi = 1.0;
  out.resp = MatrixXd::Zero(C, NC);
  for (int it = 0; it < 50; ++it) {
    for (int c = 0; c < C; ++c) {
      const double vm0 = vmult.size() == C ? vmult[c] : 1.0;
      VectorXd lg(NC);
      lg[0] = std::log(pi[0]) + loggauss(vhat[c], Chat[c]);
      for (int u = 0; u < NP; ++u)
        for (int m = 0; m < NV; ++m) {
          const int j = 1 + u * NV + m;
          lg[j] = std::log(pi[j]) +
                  loggauss(vhat[c], Chat[c] + phi * mix_v[m] * vm0 * pats[u]);
        }
      const double mx = lg.maxCoeff();
      VectorXd w = (lg.array() - mx).exp();
      out.resp.row(c) = (w / w.sum()).transpose();
    }
    const VectorXd pin = (out.resp.colwise().sum().transpose().array() + 1e-8) / C;
    double phin = 0, wsum = 0;
    for (int c = 0; c < C; ++c) {
      const double vm0 = vmult.size() == C ? vmult[c] : 1.0;
      for (int u = 0; u < NP; ++u)
        for (int m = 0; m < NV; ++m) {
          const int j = 1 + u * NV + m;
          const double r = out.resp(c, j);
          if (r < 1e-12) continue;
          // E[step for phi]: posterior second moment of the group under component j
          const MatrixXd Pr = phi * mix_v[m] * vm0 * pats[u];
          Eigen::LLT<MatrixXd> llt(Chat[c] + Pr);
          const VectorXd mu_post = Pr * llt.solve(vhat[c]);
          const MatrixXd Sig_post = Pr - Pr * llt.solve(Pr);
          const MatrixXd Pri = (mix_v[m] * vm0 * pats[u] +
                                1e-12 * MatrixXd::Identity(p, p)).ldlt()
                                   .solve(MatrixXd::Identity(p, p));
          phin += r * (mu_post.dot(Pri * mu_post) + (Pri * Sig_post).trace());
          wsum += r * p;
        }
    }
    const double phi_new = wsum > 0 ? std::max(phin / wsum, 1e-6) : phi;
    pi = pin / pin.sum();
    if (std::abs(phi_new - phi) < 1e-8 * (1 + phi) && it > 5) { phi = phi_new; break; }
    phi = phi_new;
  }
  out.phi = phi;
  out.pip = VectorXd::Ones(C) - out.resp.col(0);

  // group-adaptive ridge and one re-solve
  MatrixXd R = MatrixXd::Zero(np, np);
  for (int c = 0; c < C; ++c) {
    const double vm0 = vmult.size() == C ? vmult[c] : 1.0;
    MatrixXd Rc = MatrixXd::Zero(p, p);
    // spike as a very tight ridge
    Rc += out.resp(c, 0) / 1e-6 * MatrixXd::Identity(p, p);
    for (int u = 0; u < NP; ++u)
      for (int m = 0; m < NV; ++m) {
        const int j = 1 + u * NV + m;
        if (out.resp(c, j) < 1e-12) continue;
        Rc += out.resp(c, j) * (phi * mix_v[m] * vm0 * pats[u] +
                                1e-12 * MatrixXd::Identity(p, p)).ldlt()
                                   .solve(MatrixXd::Identity(p, p));
      }
    R.block((c + 1) * p, (c + 1) * p, p, p) = Rc;
  }
  out.theta_sel = (fit.A + R + 1e-10 * fit.A.trace() / np * MatrixXd::Identity(np, np))
                      .ldlt().solve(fit.b);
  return out;
}

// Phase 3 refinement: A-metric rank-K fit with ARD. Minimize
//   (theta-hat - theta(V))' A (theta-hat - theta(V)) + sum_k |v_k|^2 / phi_k
// over V (pC x K), where theta(V) maps Tau = V V' into the fitted kernel coefficients:
// a diagonal kernel of annotation c carries Tau[c,c]; the pair kernel (c, c') carries
// M + M' = 2 sym(Tau[c,c']). The A metric is the proper weighted projection: the plain
// eigen projection of the stacked blocks ignores that pair blocks are much noisier than
// diagonal blocks and wanders at this noise level. ARD [PI's rank plan: fix K at an upper
// bound and let ARD empty the excess]: per-factor scale phi_k, EB-updated to |v_k|^2 / pC
// after each inner Gauss-Newton solve; a factor the data does not support collapses to 0.
// Gauss-Newton with step halving, initialized from the eigen projection; phi_out (size K)
// returns the final factor scales. kers must be the pure-FM list (baseline first).
inline MatrixXd fm_rank_refine(const FmFit& fit, const std::vector<FmKernel>& kers,
                               const Vech& vh, int C, int rank, double* obj_out = nullptr,
                               VectorXd* phi_out = nullptr, bool ard = true) {
  const int T = vh.T, p = vh.p, pC = T * C;
  const int NK = static_cast<int>(kers.size());
  const int np = static_cast<int>(fit.theta.size());

  // start from the eigen projection of the stacked blocks (internal scale)
  MatrixXd Tst = MatrixXd::Zero(pC, pC);
  for (int kk = 1; kk < NK; ++kk) {
    const MatrixXd& Th = fit.Theta[kk - 1];
    const int c1 = kers[kk].c1, c2 = kers[kk].c2 < 0 ? kers[kk].c1 : kers[kk].c2;
    if (c1 == c2) Tst.block(c1 * T, c1 * T, T, T) = Th;
    else {
      Tst.block(c1 * T, c2 * T, T, T) = 0.5 * Th;
      Tst.block(c2 * T, c1 * T, T, T) = 0.5 * Th;
    }
  }
  Eigen::SelfAdjointEigenSolver<MatrixXd> es(Tst);
  MatrixXd V(pC, rank);
  for (int f = 0; f < rank; ++f)
    V.col(f) = es.eigenvectors().col(pC - 1 - f) *
               std::sqrt(std::max(es.eigenvalues()(pC - 1 - f), 0.0));

  // theta(V) and the Jacobian d theta / d vec(V); only kernel blocks 1..NK-1 depend on V
  auto theta_of = [&](const MatrixXd& Vx) {
    VectorXd th = fit.theta;  // baseline G and E kept at the MINQUE solution
    const MatrixXd Tau = Vx * Vx.transpose();
    for (int kk = 1; kk < NK; ++kk) {
      const int c1 = kers[kk].c1, c2 = kers[kk].c2 < 0 ? kers[kk].c1 : kers[kk].c2;
      for (int q = 0; q < p; ++q) {
        const int k = vh.ki[q], l = vh.li[q];
        const double b11 = Tau(c1 * T + k, c2 * T + l), b22 = Tau(c1 * T + l, c2 * T + k);
        th[kk * p + q] = c1 == c2 ? b11 : b11 + b22;  // pair kernel carries 2 sym
      }
    }
    return th;
  };
  const int nv = pC * rank;
  auto jac = [&](const MatrixXd& Vx) {
    MatrixXd J = MatrixXd::Zero(np, nv);  // d theta / d V(r, f), column index r + f * pC
    for (int kk = 1; kk < NK; ++kk) {
      const int c1 = kers[kk].c1, c2 = kers[kk].c2 < 0 ? kers[kk].c1 : kers[kk].c2;
      for (int q = 0; q < p; ++q) {
        const int k = vh.ki[q], l = vh.li[q];
        const int row = kk * p + q;
        for (int f = 0; f < rank; ++f) {
          const int r1k = c1 * T + k, r1l = c1 * T + l, r2k = c2 * T + k, r2l = c2 * T + l;
          // d(Tau(a,b))/dV = e_a V(b,f) + e_b V(a,f)
          J(row, r1k + f * pC) += Vx(r2l, f);
          J(row, r2l + f * pC) += Vx(r1k, f);
          if (c1 != c2) {
            J(row, r1l + f * pC) += Vx(r2k, f);
            J(row, r2k + f * pC) += Vx(r1l, f);
          }
        }
      }
    }
    return J;
  };

  const MatrixXd& A = fit.A;
  // phi floor: a collapsed factor's scale; its ridge 1/phi dwarfs the information scale
  const double phi_floor = 1e-10;
  VectorXd phi = VectorXd::Constant(rank, std::max(V.colwise().squaredNorm().maxCoeff() / pC,
                                                   phi_floor));
  if (!ard) phi.setConstant(std::numeric_limits<double>::infinity());
  auto obj = [&](const MatrixXd& Vx) {
    const VectorXd r = fit.theta - theta_of(Vx);
    double pen = 0;
    if (ard)
      for (int f = 0; f < rank; ++f) pen += Vx.col(f).squaredNorm() / phi[f];
    return r.dot(A * r) + pen;
  };
  double f0 = obj(V);
  for (int outer = 0; outer < (ard ? 25 : 1); ++outer) {
    for (int it = 0; it < 100; ++it) {
      const VectorXd r = fit.theta - theta_of(V);
      const MatrixXd J = jac(V);
      MatrixXd H = J.transpose() * A * J;
      VectorXd g = J.transpose() * (A * r);
      if (ard)
        for (int f = 0; f < rank; ++f) {
          for (int j = 0; j < pC; ++j) H(f * pC + j, f * pC + j) += 1.0 / phi[f];
          g.segment(f * pC, pC) -= V.col(f) / phi[f];
        }
      const VectorXd step = (H + 1e-8 * (H.trace() / nv + 1e-300) *
                                 MatrixXd::Identity(nv, nv)).ldlt().solve(g);
      double a = 1.0;
      bool ok = false;
      for (int h = 0; h < 30 && !ok; ++h) {
        MatrixXd Vn = V;
        for (int f = 0; f < rank; ++f) Vn.col(f) += a * step.segment(f * pC, pC);
        const double fn = obj(Vn);
        if (fn < f0 - 1e-12 * (1 + std::abs(f0))) { V = Vn; f0 = fn; ok = true; }
        else a *= 0.5;
      }
      if (!ok || g.norm() < 1e-10 * (1 + std::abs(f0))) break;
    }
    if (!ard) break;
    // EB update of the factor scales; recompute the penalized objective under the new phi
    VectorXd phin(rank);
    for (int f = 0; f < rank; ++f)
      phin[f] = std::max(V.col(f).squaredNorm() / pC, phi_floor);
    const double dphi = (phin - phi).cwiseAbs().maxCoeff();
    phi = phin;
    f0 = obj(V);
    if (dphi < 1e-10) break;
  }
  if (obj_out) *obj_out = f0;
  if (phi_out) *phi_out = phi;
  return V;
}

}  // namespace gcorreml
#endif
