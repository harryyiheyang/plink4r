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
                                     const Vech& vh) {
  const int C = static_cast<int>(tau.size()), T = vh.T, p = vh.p;
  const int M = C + 2;  // kernel count including E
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
    if (!block_F(bd, tau, Q)) return r;
    eigh_inplace(Q, mu);
    mu = mu.cwiseMax(0.0);
  }
  const int K = static_cast<int>(mu.size());
  const int m = static_cast<int>(bd.Ac.rows());
  const MatrixXd v = tau0 ? bd.W : MatrixXd(Q.transpose() * bd.W);

  // Dmat(i, t) = 1 / (mu_i delta_t + 1); u_i = X (Dmat_i o (X' v_i))
  MatrixXd Dmat(K, T);
  for (int i = 0; i < K; ++i)
    for (int t = 0; t < T; ++t) Dmat(i, t) = 1.0 / (mu[i] * delta[t] + 1.0);
  MatrixXd U = (v * X).cwiseProduct(Dmat) * X.transpose();  // K x T, rows u_i

  MatrixXd Z;  // m x k
  if (tau0) Z = bd.Yf.cast<double>().transpose();
  else Z.noalias() = bd.Yf.cast<double>().transpose() * Q;

  // uncentered annotation weights, a_0 = 1
  MatrixXd Aw(m, C + 1);
  Aw.col(0).setOnes();
  for (int c = 0; c < C; ++c) Aw.col(c + 1) = bd.Ac.col(c).array() + abar[c];

  // b: M_m = t1' diag(a_m) t1 with t1 = Z U; E kernel: M_E = U' U
  MatrixXd t1;
  t1.noalias() = Z * U;  // m x T
  for (int mk = 0; mk <= C; ++mk) {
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
      r.b[(C + 1) * p + q] = (k == l ? 1.0 : 2.0) * Me(k, l);
    }
  }

  // diag(Ft_m) for the E-kernel rows: dAll(i, mk) = sum_j a_m(j) Z(j, i)^2
  MatrixXd dAll(K, C + 1);
  dAll.noalias() = Z.cwiseAbs2().transpose() * Aw;
  for (int mk = 0; mk <= C; ++mk)
    r.K[pair_idx(mk, C + 1, M)].noalias() = Dmat.transpose() * dAll.col(mk).asDiagonal() * Dmat;
  r.K[pair_idx(C + 1, C + 1, M)].noalias() = Dmat.transpose() * Dmat;

  // chunked Hadamard contraction for the kernel-kernel pairs:
  // chunk rows I of Ft: B_m = Z_I' diag(a_m) Z (chunk x k), then for m <= n
  //   K_mn += Dmat(I)' ((B_m o B_n) Dmat)
  const int chunk = 256;
  std::vector<MatrixXd> Bm(C + 1);
  MatrixXd Pn, Hc;
  for (int i0 = 0; i0 < K; i0 += chunk) {
    const int nc = std::min(chunk, K - i0);
    const MatrixXd ZI = Z.middleCols(i0, nc);  // m x nc
    for (int mk = 0; mk <= C; ++mk)
      Bm[mk].noalias() = ZI.transpose() * (Aw.col(mk).asDiagonal() * Z);  // nc x k
    const MatrixXd DI = Dmat.middleRows(i0, nc);                          // nc x T
    for (int mk = 0; mk <= C; ++mk)
      for (int nk = mk; nk <= C; ++nk) {
        Hc = Bm[mk].cwiseProduct(Bm[nk]);          // nc x k
        Pn.noalias() = Hc * Dmat;                  // nc x T
        r.K[pair_idx(mk, nk, M)].noalias() += DI.transpose() * Pn;
      }
  }
  r.ok = true;
  return r;
}

}  // namespace detail

// MINQUE solve for the linear-directions model at the partition weight.
inline FmFit fit_fm(const std::vector<BlockData>& blocks, const VectorXd& tau, const MatrixXd& G,
                    const MatrixXd& E, const VectorXd& abar, const Vech& vh, int threads) {
  const int B = static_cast<int>(blocks.size()), C = static_cast<int>(tau.size());
  const int T = vh.T, p = vh.p, M = C + 2, np = M * p;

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
    bk[b] = detail::fm_block_minque(blocks[b], tau, G, E, X, delta, abar, vh);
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
  out.Theta.resize(C);
  for (int c = 0; c < C; ++c) out.Theta[c] = vh.unpack(out.theta.data() + (c + 1) * p);
  out.E = vh.unpack(out.theta.data() + (C + 1) * p);
  return out;
}

}  // namespace gcorreml
#endif
