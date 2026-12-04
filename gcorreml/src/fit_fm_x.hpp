// Middle layer, model: the matrix FM (linear directions) with the cross-block LD of the stored 2x2 band.
// Per LD block t, the marginal law of its whitened scores w_t (k x T) is
//   Cov(vec w_t) = G (x) F_0 + sum_c Theta_c (x) F_c + E (x) I,
//   F_x = sum_{|v - t| <= band} H_tv F_x^(v) H_tv',   F_x^(v) = Y_v diag(a_x) Y_v'   (a_0 = 1, annotations uncentred),
// the cross-block kernels of gcorreml_xkernel (xkern.hpp), trait-free and read from disk; the error term is E (x) I
// exactly because H_tt = I, so no precision matrix is needed [PI: "直接按单outcome的时候，用2x2block"]. Blocks enter
// as a composite likelihood (each block its marginal law); the correlation of neighbouring blocks' estimating
// functions enters the sandwich through the neighbour lists of the kernel files.
// Estimator: quadratic estimating equations (MINQUE) at a weight W_t = (Gw (x) Fw_t + Ew (x) I)^{-1},
// Fw_t = sum_x s_x F_x (s_x >= 0), unbiased for any weight; the weight is re-set from the estimate and the equations
// re-solved until the estimate stops moving (iterated MINQUE, the REML fixed point for this weight family) [my call].
// Per block: one k x k eigendecomposition Fw = Q diag(mu) Q' rotates the weight to per-eigenpair T x T blocks
// P_i = (mu_i Gw + Ew)^{-1} = X D_i X' (X: the common congruence of Gw, Ew); with Ft_x = Q' F_x Q,
//   A[(m,kl),(n,qr)] = sum_{t,t'} St_kl(t,t') St_qr(t,t') K_mn(t,t'),  K_mn = D' (Ft_m o Ft_n) D,  K_mE = D' diag(Ft_m) D,
//   K_EE = D' D,  b[(m,kl)] = vech2(U' Ft_m U),  b[(E,kl)] = vech2(U' U),  U rows u_i = P_i (Q' w)_i,
// as in fit_fm.hpp (block-diagonal LD) with the kernels as stored instead of Y diag(a) Y'.
// Standard errors: sandwich A^{-1} J A^{-1} only [PI: "没有LOBO，就是三明治公式"], J = sum_b s_b s_b' + sum over
// neighbour pairs (s_b s_u' + s_u s_b'), s_b = b_b - A_b theta.
// Precision [PI's call: "全部用你说的FP16计算，FP32累加"]: kernels stored in 16 bits, the k x k work (eigendecomposition,
// rotations, Hadamard contractions) in FP32, the T x T pieces and every sum over blocks in double.
#ifndef GCORREML_FIT_FM_X_HPP
#define GCORREML_FIT_FM_X_HPP

#include <chrono>
#include <omp.h>
#include <vector>
#include "add_terms.hpp"
#include "linalg.hpp"
#include "omp_err.hpp"

extern "C" {
int sgemm_(const char* ta, const char* tb, const int* m, const int* n, const int* k, const float* alpha, const float* a,
           const int* lda, const float* b, const int* ldb, const float* beta, float* c, const int* ldc);
}

namespace gcorreml {

// One block of the fit: its kernels (F_0 and the used annotations, add_terms.hpp layout) and whitened scores.
struct FmxBlock {
  AddBlock K;      // F0, Fd[c] / Gc[c]: the cross-block kernels (C used annotations)
  MatrixXd W;      // k x T whitened scores
  std::vector<int> nbr;  // indices of the blocks after this one whose scores are correlated with its own
};

struct FmxOpts {
  int maxit = 5;            // weight re-sets at most
  double tol = 0.01;        // stop when every |theta change| is below tol sandwich standard errors
  double ridge = 1e-10;     // ridge on A, relative to its mean diagonal [PI: "1E-10我通过"]
  double s0_min = 1e-3;     // floor of the baseline kernel weight s_0 in the weight
  double psd_floor = 1e-6;  // floor of the eigenvalues of Gw, Ew (relative to the largest)
  int threads = 1;
};

struct FmxFit {
  MatrixXd G, E;                // baseline per-SNP genetic covariance and ecov, internal (w) scale
  std::vector<MatrixXd> Theta;  // per annotation, internal scale
  VectorXd theta;               // [vechG, vechTheta_1..C, vechE]
  MatrixXd A, J, cov;           // sensitivity, score variance (neighbour terms included), sandwich A^{-1} J A^{-1}
  int iters = 0;
  std::vector<double> step_se;  // per pass: max |theta change| / se
  std::vector<double> pass_secs;
  std::vector<VectorXd> weights;  // per pass: s_0..s_C of the weight
};

namespace detail {

inline int fmx_pair(int m, int n, int M) { return m * M - m * (m - 1) / 2 + (n - m); }  // m <= n

struct FmxPiece {
  std::vector<MatrixXd> K;  // M (M + 1) / 2 of T x T
  VectorXd b;               // M p
};

// k x k float from a stored kernel: dense (Sym16) or factor G G'
inline void kernel_full(const Sym16& D, const MatrixXf* G, int k, MatrixXf& F) {
  if (!D.empty()) {
    F.resize(k, k);
    std::size_t t = 0;
    for (int j = 0; j < k; ++j)
      for (int i = j; i < k; ++i) { F(i, j) = F(j, i) = D.inv_scale * static_cast<float>(D.h[t++]); }
  } else if (G && G->cols() > 0) {
    F.noalias() = *G * G->transpose();
  } else {
    F.setZero(k, k);
  }
}

// C <- A' B (A, B k x n float), FP32 BLAS
inline void gemm_tn(const MatrixXf& A, const MatrixXf& B, MatrixXf& C) {
  const int m = static_cast<int>(A.cols()), n = static_cast<int>(B.cols()), k = static_cast<int>(A.rows());
  C.resize(m, n);
  const float one = 1.f, zero = 0.f;
  sgemm_("T", "N", &m, &n, &k, &one, A.data(), &k, B.data(), &k, &zero, C.data(), &m);
}

// The MINQUE pieces of one block at the weight (s, X, delta).
inline FmxPiece fmx_block(const FmxBlock& bk, const VectorXd& s, const MatrixXd& X, const VectorXd& delta,
                          const Vech& vh) {
  const int T = vh.T, p = vh.p;
  const int C = static_cast<int>(bk.K.Fd.size()), NK = C + 1, M = NK + 1;
  const int k = static_cast<int>(bk.W.rows());
  FmxPiece r;
  r.K.assign(M * (M + 1) / 2, MatrixXd::Zero(T, T));
  r.b = VectorXd::Zero(M * p);
  // the stored kernels as full FP32 matrices
  std::vector<MatrixXf> F(NK);
  kernel_full(bk.K.F0, nullptr, k, F[0]);
  for (int c = 0; c < C; ++c) kernel_full(bk.K.Fd[c], &bk.K.Gc[c], k, F[1 + c]);
  // weight kernel and its eigenbasis
  MatrixXf Q = static_cast<float>(s[0]) * F[0];
  for (int c = 0; c < C; ++c)
    if (s[1 + c] != 0) Q += static_cast<float>(s[1 + c]) * F[1 + c];
  VectorXf muf;
  eigh_inplace(Q, muf);
  const VectorXd mu = muf.cast<double>().cwiseMax(0.0);
  // rotated kernels Ft_x = Q' F_x Q, in place of F
  MatrixXf tmp;
  for (int x = 0; x < NK; ++x) {
    tmp.noalias() = F[x] * Q;
    gemm_tn(Q, tmp, F[x]);
  }
  tmp.resize(0, 0);
  // D(i, t) = 1 / (mu_i delta_t + 1); u_i = X (D_i o (X' v_i)), v = Q' w
  MatrixXd D(k, T);
  for (int i = 0; i < k; ++i)
    for (int t = 0; t < T; ++t) D(i, t) = 1.0 / (mu[i] * delta[t] + 1.0);
  const MatrixXf Wf = bk.W.cast<float>();
  MatrixXf vf;
  gemm_tn(Q, Wf, vf);
  const MatrixXd U = (vf.cast<double>() * X).cwiseProduct(D) * X.transpose();  // k x T
  const MatrixXf Uf = U.cast<float>(), Df = D.cast<float>();
  auto put_b = [&](int x, const MatrixXd& Mm) {
    for (int q = 0; q < p; ++q) {
      const int kk = vh.ki[q], l = vh.li[q];
      r.b[x * p + q] = (kk == l ? 1.0 : 2.0) * Mm(kk, l);
    }
  };
  MatrixXf FU;
  for (int x = 0; x < NK; ++x) {
    FU.noalias() = F[x] * Uf;  // k x T
    put_b(x, U.transpose() * FU.cast<double>());
  }
  put_b(NK, U.transpose() * U);
  // E-kernel pairs
  for (int x = 0; x < NK; ++x) {
    const VectorXd dg = F[x].diagonal().cast<double>();
    r.K[fmx_pair(x, NK, M)].noalias() = D.transpose() * dg.asDiagonal() * D;
  }
  r.K[fmx_pair(NK, NK, M)].noalias() = D.transpose() * D;
  // kernel pairs: K_mn = D' ((Ft_m o Ft_n) D)
  MatrixXf Hc, Pn;
  for (int m = 0; m < NK; ++m)
    for (int n = m; n < NK; ++n) {
      Hc = F[m].cwiseProduct(F[n]);
      Pn.noalias() = Hc * Df;  // k x T, FP32
      r.K[fmx_pair(m, n, M)].noalias() = D.transpose() * Pn.cast<double>();
    }
  return r;
}

// A (np x np) from summed K matrices; Smat rows vec(X' S_alpha X)
inline MatrixXd fmx_A(const std::vector<MatrixXd>& K, const MatrixXd& Smat, int M, int p) {
  const int T2 = static_cast<int>(Smat.cols());
  MatrixXd A = MatrixXd::Zero(M * p, M * p);
  for (int m = 0; m < M; ++m)
    for (int n = m; n < M; ++n) {
      const Eigen::Map<const VectorXd> kv(K[fmx_pair(m, n, M)].data(), T2);
      const MatrixXd Ab = Smat * kv.asDiagonal() * Smat.transpose();
      A.block(m * p, n * p, p, p) = Ab;
      if (n != m) A.block(n * p, m * p, p, p) = Ab.transpose();
    }
  return A;
}

// common congruence: Ew = R R', R^{-1} Gw R^{-T} = Phi diag(delta) Phi', X = R^{-T} Phi; Smat from X
inline void fmx_congruence(const MatrixXd& Gw, const MatrixXd& Ew, const Vech& vh, MatrixXd& X, VectorXd& delta,
                           MatrixXd& Smat) {
  const int T = vh.T, p = vh.p;
  Eigen::LLT<MatrixXd> llt(Ew);
  if (llt.info() != Eigen::Success) throw std::runtime_error("fit_fm_x: weight E not positive definite");
  const MatrixXd R = llt.matrixL();
  MatrixXd Gt = R.triangularView<Eigen::Lower>().solve(Gw);
  Gt = R.triangularView<Eigen::Lower>().solve(Gt.transpose()).transpose();
  Gt = 0.5 * (Gt + Gt.transpose());
  eigh_inplace(Gt, delta);
  delta = delta.cwiseMax(0.0);
  X = R.transpose().triangularView<Eigen::Upper>().solve(Gt);
  Smat.resize(p, T * T);
  for (int q = 0; q < p; ++q) {
    MatrixXd St = X.row(vh.ki[q]).transpose() * X.row(vh.li[q]);
    St += St.transpose().eval();
    if (vh.ki[q] == vh.li[q]) St *= 0.5;
    Smat.row(q) = Eigen::Map<const VectorXd>(St.data(), T * T).transpose();
  }
}

// symmetric matrix with its eigenvalues floored at floor_rel * the largest (positive) one
inline MatrixXd psd_floor(const MatrixXd& S, double floor_rel) {
  Eigen::SelfAdjointEigenSolver<MatrixXd> es(0.5 * (S + S.transpose()));
  const double top = std::max(es.eigenvalues().maxCoeff(), 1e-300);
  const VectorXd ev = es.eigenvalues().cwiseMax(floor_rel * top);
  return es.eigenvectors() * ev.asDiagonal() * es.eigenvectors().transpose();
}

}  // namespace detail

// blocks: data; abar: mean of each used annotation over the SNPs (uncentred); G0, E0: the start (flat fit,
// internal scale).
inline FmxFit fit_fm_x(const std::vector<FmxBlock>& blocks, const VectorXd& abar, const MatrixXd& G0,
                       const MatrixXd& E0, const FmxOpts& o) {
  using clk = std::chrono::steady_clock;
  const int B = static_cast<int>(blocks.size());
  const int T = static_cast<int>(G0.rows()), C = static_cast<int>(abar.size()), NK = C + 1, M = NK + 1;
  const Vech vh(T);
  const int p = vh.p, np = M * p, npair = M * (M + 1) / 2;
  FmxFit out;
  // weight: Gw (x) sum_x s_x F_x + Ew (x) I; start: the flat fit with the baseline kernel alone
  MatrixXd Gw = detail::psd_floor(G0, o.psd_floor), Ew = detail::psd_floor(E0, o.psd_floor);
  VectorXd s = VectorXd::Zero(NK);
  s[0] = 1.0;
  VectorXd theta_old;
  std::vector<detail::FmxPiece> pc(B);
  for (int it = 0; it < o.maxit; ++it) {
    const auto t0 = clk::now();
    MatrixXd X, Smat;
    VectorXd delta;
    detail::fmx_congruence(Gw, Ew, vh, X, delta, Smat);
    OmpErr oe;
#pragma omp parallel for schedule(dynamic) num_threads(o.threads)
    for (int b = 0; b < B; ++b) oe.run([&] { pc[b] = detail::fmx_block(blocks[b], s, X, delta, vh); });
    oe.rethrow();
    // A from the summed K (A is linear in K), b summed
    std::vector<MatrixXd> Ks(npair, MatrixXd::Zero(T, T));
    VectorXd bs = VectorXd::Zero(np);
    for (int b = 0; b < B; ++b) {
      for (int j = 0; j < npair; ++j) Ks[j] += pc[b].K[j];
      bs += pc[b].b;
    }
    const MatrixXd A = detail::fmx_A(Ks, Smat, M, p);
    const MatrixXd Ar = A + o.ridge * A.trace() / np * MatrixXd::Identity(np, np);
    Eigen::LDLT<MatrixXd> ldlt(Ar);
    const VectorXd theta = ldlt.solve(bs);
    // sandwich: s_b = b_b - A_b theta, with neighbour cross terms
    MatrixXd Sb(np, B);
#pragma omp parallel for schedule(dynamic) num_threads(o.threads)
    for (int b = 0; b < B; ++b) Sb.col(b) = pc[b].b - detail::fmx_A(pc[b].K, Smat, M, p) * theta;
    MatrixXd J = Sb * Sb.transpose();
    for (int b = 0; b < B; ++b)
      for (int u : blocks[b].nbr) {
        const MatrixXd Xn = Sb.col(b) * Sb.col(u).transpose();
        J += Xn + Xn.transpose();
      }
    const MatrixXd Ai = ldlt.solve(MatrixXd::Identity(np, np));
    out.A = A;
    out.J = J;
    out.cov = Ai * J * Ai;
    out.theta = theta;
    out.iters = it + 1;
    out.weights.push_back(s);
    out.pass_secs.push_back(std::chrono::duration<double>(clk::now() - t0).count());
    double step = std::numeric_limits<double>::infinity();
    if (theta_old.size() == np) {
      step = 0;
      for (int i = 0; i < np; ++i)
        step = std::max(step, std::abs(theta[i] - theta_old[i]) / std::sqrt(std::max(out.cov(i, i), 1e-300)));
    }
    out.step_se.push_back(step);
    theta_old = theta;
    if (step < o.tol) break;
    // next weight: Gbar = the mean per-SNP genetic covariance; s_x = <Theta_x, Gbar> / <Gbar, Gbar>
    const MatrixXd Gb = vh.unpack(theta.data());
    MatrixXd Gbar = Gb;
    std::vector<MatrixXd> Th(C);
    for (int c = 0; c < C; ++c) {
      Th[c] = vh.unpack(theta.data() + (1 + c) * p);
      Gbar += abar[c] * Th[c];
    }
    Gbar = detail::psd_floor(Gbar, o.psd_floor);
    const double gg = Gbar.squaredNorm();
    s[0] = std::max((Gb.array() * Gbar.array()).sum() / gg, o.s0_min);
    for (int c = 0; c < C; ++c) s[1 + c] = std::max((Th[c].array() * Gbar.array()).sum() / gg, 0.0);
    Gw = Gbar;
    Ew = detail::psd_floor(vh.unpack(theta.data() + NK * p), o.psd_floor);
  }
  out.G = vh.unpack(out.theta.data());
  out.Theta.resize(C);
  for (int c = 0; c < C; ++c) out.Theta[c] = vh.unpack(out.theta.data() + (1 + c) * p);
  out.E = vh.unpack(out.theta.data() + NK * p);
  return out;
}

}  // namespace gcorreml
#endif
