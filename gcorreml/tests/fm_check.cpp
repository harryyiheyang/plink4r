// Brute-force check of the FM MINQUE pieces: on a tiny block, A and b from
// fm_block_minque + the Smat assembly must match the dense Kronecker enumeration
//   A(alpha, beta) = tr(W V_alpha W V_beta),  b(alpha) = w' W V_alpha W w,
//   W = (kron(F(tau), G) + kron(I, E))^{-1},  V = kron(F_m, S_q) / kron(I, S_q).
#include <iostream>
#include <random>

#include "../src/fit_fm.hpp"

using namespace gcorreml;

int main() {
  const int k = 6, m = 9, T = 3, C = 2;
  Vech vh(T);
  const int p = vh.p, M = 6, np = M * p;  // 5 kernels + E
  std::mt19937_64 rng(42);
  std::normal_distribution<double> N01(0, 1);
  auto randn = [&](int r, int c) {
    MatrixXd A(r, c);
    for (int i = 0; i < r; ++i) for (int j = 0; j < c; ++j) A(i, j) = N01(rng);
    return A;
  };

  // PSD G, E; orthonormal U columns; positive lam; float-truncated Y (as in the pipeline)
  MatrixXd G = randn(T, T); G = 0.1 * G * G.transpose() + 0.05 * MatrixXd::Identity(T, T);
  MatrixXd E = randn(T, T); E = 0.2 * E * E.transpose() + MatrixXd::Identity(T, T);
  MatrixXd U0 = randn(m, k);
  Eigen::HouseholderQR<MatrixXd> qr(U0);
  MatrixXd Uo = qr.householderQ() * MatrixXd::Identity(m, k);
  VectorXd lam(k);
  for (int i = 0; i < k; ++i) lam[i] = 0.3 + std::abs(N01(rng));
  BlockData bd;
  bd.Y = Y16::from(lam.cwiseSqrt().asDiagonal() * Uo.transpose());
  const MatrixXd Y = bd.Y.to_double();  // the double view of the 16-bit payload
  bd.lam = (Y * Y.transpose()).diagonal();  // consistent with the float Y
  bd.W = randn(k, T);
  MatrixXd Araw(m, C);
  for (int i = 0; i < m; ++i) { Araw(i, 0) = (i % 3 == 0) ? 1.0 : 0.0; Araw(i, 1) = 0.1 * i; }
  VectorXd abar = Araw.colwise().mean();
  bd.Ac = (Araw.rowwise() - abar.transpose()).cast<float>();
  VectorXd tau(C); tau << 0.4, -0.2;
  // kernels: baseline, linear a0 (binary), linear a1, pair a0*a1, square a1*a1
  std::vector<FmKernel> kers{{-1, -1, "base"}, {0, -1, "a0"}, {1, -1, "a1"},
                             {0, 1, "a0a1"}, {1, 1, "a1a1"}};

  // dense reference
  VectorXd d = VectorXd::Ones(m) + bd.Ac.cast<double>() * tau;
  MatrixXd Ftau = Y * d.asDiagonal() * Y.transpose();
  auto kron = [](const MatrixXd& A, const MatrixXd& B) {
    MatrixXd K(A.rows() * B.rows(), A.cols() * B.cols());
    for (int i = 0; i < A.rows(); ++i)
      for (int j = 0; j < A.cols(); ++j) K.block(i * B.rows(), j * B.cols(), B.rows(), B.cols()) = A(i, j) * B;
    return K;
  };
  const MatrixXd Ik = MatrixXd::Identity(k, k);
  MatrixXd Wd = (kron(Ftau, G) + kron(Ik, E)).inverse();
  VectorXd wv(k * T);
  for (int i = 0; i < k; ++i) for (int t = 0; t < T; ++t) wv[i * T + t] = bd.W(i, t);
  std::vector<MatrixXd> Vd(np);
  for (int mk = 0; mk < M; ++mk) {
    MatrixXd Fm;
    if (mk < M - 1) {
      VectorXd wgt = VectorXd::Ones(m);
      if (kers[mk].c1 >= 0) wgt = wgt.cwiseProduct(Araw.col(kers[mk].c1));
      if (kers[mk].c2 >= 0) wgt = wgt.cwiseProduct(Araw.col(kers[mk].c2));
      Fm = Y * wgt.asDiagonal() * Y.transpose();
    } else Fm = Ik;
    for (int q = 0; q < p; ++q) {
      MatrixXd S = MatrixXd::Zero(T, T);
      S(vh.ki[q], vh.li[q]) = 1.0; S(vh.li[q], vh.ki[q]) = 1.0;
      Vd[mk * p + q] = kron(Fm, S);
    }
  }
  MatrixXd Ad(np, np);
  VectorXd bdv(np);
  for (int a = 0; a < np; ++a) {
    const MatrixXd WVa = Wd * Vd[a];
    bdv[a] = wv.dot(WVa * Wd * wv);
    for (int b2 = 0; b2 < np; ++b2) Ad(a, b2) = (WVa * Wd * Vd[b2]).trace();
  }

  // the fit_fm path: X, delta, Smat, fm_block_minque, Smat assembly
  Eigen::LLT<MatrixXd> llt(E);
  const MatrixXd R = llt.matrixL();
  MatrixXd Gt = R.triangularView<Eigen::Lower>().solve(G);
  Gt = R.triangularView<Eigen::Lower>().solve(Gt.transpose()).transpose();
  Gt = 0.5 * (Gt + Gt.transpose());
  VectorXd delta;
  eigh_inplace(Gt, delta);
  MatrixXd X = R.transpose().triangularView<Eigen::Upper>().solve(Gt);
  MatrixXd Smat(p, T * T);
  for (int q = 0; q < p; ++q) {
    MatrixXd St = X.row(vh.ki[q]).transpose() * X.row(vh.li[q]);
    St += St.transpose().eval();
    if (vh.ki[q] == vh.li[q]) St *= 0.5;
    Smat.row(q) = Eigen::Map<const VectorXd>(St.data(), T * T).transpose();
  }
  detail::FmBlockMinque bm = detail::fm_block_minque(bd, tau, G, E, X, delta, abar, kers, vh);
  if (!bm.ok) { std::cerr << "block failed\n"; return 1; }
  MatrixXd Am = MatrixXd::Zero(np, np);
  for (int mk = 0; mk < M; ++mk)
    for (int nk = mk; nk < M; ++nk) {
      const auto& Km = bm.K[detail::pair_idx(mk, nk, M)];
      const Eigen::Map<const VectorXd> kv(Km.data(), T * T);
      const MatrixXd Ab = Smat * kv.asDiagonal() * Smat.transpose();
      Am.block(mk * p, nk * p, p, p) = Ab;
      if (nk != mk) Am.block(nk * p, mk * p, p, p) = Ab.transpose();
    }

  const double devA = (Am - Ad).cwiseAbs().maxCoeff() / Ad.cwiseAbs().maxCoeff();
  const double devb = (bm.b - bdv).cwiseAbs().maxCoeff() / bdv.cwiseAbs().maxCoeff();
  std::cout << "np=" << np << " A rel dev " << devA << ", b rel dev " << devb << "\n";
  // diagonal vech entries: dense S has a 2 on the diagonal (E_kk + E_kk); the code's
  // convention uses E_kk, so diagonal rows/cols differ by the fixed factor handled in Smat.
  const bool pass = devA < 1e-5 && devb < 1e-5;  // the annotations are stored in FP32
  std::cout << (pass ? "PASS" : "FAIL") << "\n";
  return pass ? 0 : 1;
}
