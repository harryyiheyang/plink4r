// Checks of fit_fm_x.hpp.
// (1) One block: A and b from fmx_block + fmx_A against the dense Kronecker enumeration
//       A(alpha, beta) = tr(W V_alpha W V_beta),  b(alpha) = w' W V_alpha W w,
//       W = (kron(Fw, Gw) + kron(I, Ew))^{-1},  Fw = sum_x s_x F_x,  V = kron(F_x, S_q) / kron(I, S_q),
//     with one dense (16-bit) kernel, one factor kernel and the dense baseline, as read from an xk file.
// (2) Monte Carlo: blocks drawn from the model itself (random PSD kernels, independent blocks), the fit's bias and the
//     sandwich SE against the replicate SD.
#include <iostream>
#include <random>

#include "../src/fit_fm_x.hpp"

using namespace gcorreml;

namespace {

std::mt19937_64 rng(7);
std::normal_distribution<double> N01(0, 1);
MatrixXd randn(int r, int c) {
  MatrixXd A(r, c);
  for (int i = 0; i < r; ++i) for (int j = 0; j < c; ++j) A(i, j) = N01(rng);
  return A;
}
MatrixXd kron(const MatrixXd& A, const MatrixXd& B) {
  MatrixXd K(A.rows() * B.rows(), A.cols() * B.cols());
  for (int i = 0; i < A.rows(); ++i)
    for (int j = 0; j < A.cols(); ++j) K.block(i * B.rows(), j * B.cols(), B.rows(), B.cols()) = A(i, j) * B;
  return K;
}
// kernels of one block: F0 dense, annotation 0 dense, annotation 1 factor; returns the full matrices as stored
std::vector<MatrixXd> make_kernels(int k, int m, FmxBlock& bk) {
  const MatrixXd Y = randn(k, m) / std::sqrt(m);
  VectorXd a0(m), a1(m);
  for (int j = 0; j < m; ++j) { a0[j] = j % 3 == 0; a1[j] = j % 5 == 0 ? 0.7 : 0.0; }
  // neighbour-mixed: F = sum_v H Y diag(a) Y' H' with one random H
  const MatrixXd H = 0.3 * randn(k, k) / std::sqrt(k), Yn = randn(k, m) / std::sqrt(m);
  auto kern = [&](const VectorXd& a) {
    return MatrixXd(Y * a.asDiagonal() * Y.transpose() + H * Yn * a.asDiagonal() * Yn.transpose() * H.transpose());
  };
  bk.K.F0 = Sym16::from(kern(VectorXd::Ones(m)).cast<float>());
  bk.K.Fd.assign(2, Sym16());
  bk.K.Gc.assign(2, MatrixXf());
  bk.K.Fd[0] = Sym16::from(kern(a0).cast<float>());
  MatrixXd Gf(k, 2 * m);  // factor of kern(a1): [Y sqrt(a1), H Yn sqrt(a1)]
  Gf << Y * a1.cwiseSqrt().asDiagonal(), H * Yn * a1.cwiseSqrt().asDiagonal();
  bk.K.Gc[1] = Gf.cast<float>();
  std::vector<MatrixXd> F(3);
  MatrixXf tmp;
  detail::kernel_full(bk.K.F0, nullptr, k, tmp); F[0] = tmp.cast<double>();
  detail::kernel_full(bk.K.Fd[0], nullptr, k, tmp); F[1] = tmp.cast<double>();
  detail::kernel_full(bk.K.Fd[1], &bk.K.Gc[1], k, tmp); F[2] = tmp.cast<double>();
  return F;
}

}  // namespace

int main() {
  bool pass = true;
  {  // (1) one block against the dense enumeration
    const int k = 7, m = 15, T = 3;
    Vech vh(T);
    const int p = vh.p, M = 4, np = M * p;
    FmxBlock bk;
    const std::vector<MatrixXd> F = make_kernels(k, m, bk);
    bk.W = randn(k, T);
    MatrixXd Gw = randn(T, T); Gw = 0.3 * Gw * Gw.transpose() + 0.1 * MatrixXd::Identity(T, T);
    MatrixXd Ew = randn(T, T); Ew = 0.2 * Ew * Ew.transpose() + MatrixXd::Identity(T, T);
    VectorXd s(3); s << 0.8, 0.5, 1.3;
    const MatrixXd Fw = s[0] * F[0] + s[1] * F[1] + s[2] * F[2];
    const MatrixXd Wd = (kron(Fw, Gw) + kron(MatrixXd::Identity(k, k), Ew)).inverse();
    VectorXd wv(k * T);
    for (int i = 0; i < k; ++i) for (int t = 0; t < T; ++t) wv[i * T + t] = bk.W(i, t);
    std::vector<MatrixXd> V(np);
    for (int x = 0; x < M; ++x)
      for (int q = 0; q < p; ++q) {
        MatrixXd S = MatrixXd::Zero(T, T);
        S(vh.ki[q], vh.li[q]) = 1.0; S(vh.li[q], vh.ki[q]) = 1.0;
        V[x * p + q] = kron(x < 3 ? F[x] : MatrixXd::Identity(k, k), S);
      }
    MatrixXd Ad(np, np);
    VectorXd bd(np);
    for (int a = 0; a < np; ++a) {
      const MatrixXd WV = Wd * V[a];
      bd[a] = wv.dot(WV * Wd * wv);
      for (int c = 0; c < np; ++c) Ad(a, c) = (WV * Wd * V[c]).trace();
    }
    MatrixXd X, Smat;
    VectorXd delta;
    detail::fmx_congruence(Gw, Ew, vh, X, delta, Smat);
    const detail::FmxPiece pc = detail::fmx_block(bk, s, X, delta, vh);
    const MatrixXd Am = detail::fmx_A(pc.K, Smat, M, p);
    const double dA = (Am - Ad).cwiseAbs().maxCoeff() / Ad.cwiseAbs().maxCoeff();
    const double db = (pc.b - bd).cwiseAbs().maxCoeff() / bd.cwiseAbs().maxCoeff();
    const bool ok = dA < 1e-4 && db < 1e-4;  // FP32 work on the k x k side
    std::cout << "(1) one block, np=" << np << ": A rel dev " << dA << ", b rel dev " << db << (ok ? " PASS" : " FAIL") << "\n";
    pass = pass && ok;
  }
  {  // (2) Monte Carlo from the model
    const int B = 300, k = 25, m = 40, T = 2, R = 40;
    Vech vh(T);
    const int p = vh.p, np = 4 * p;
    MatrixXd G(T, T), E(T, T), Th0(T, T), Th1(T, T);
    G << 0.20, 0.06, 0.06, 0.15;
    E << 1.05, 0.25, 0.25, 1.10;
    VectorXd t0(T), t1(T);
    t0 << 0.5, 0.2;
    t1 << 0.0, 0.6;
    Th0 = t0 * t0.transpose();
    Th1 = t1 * t1.transpose();
    VectorXd truth(np);
    vh.pack(G, truth.data()); vh.pack(Th0, truth.data() + p); vh.pack(Th1, truth.data() + 2 * p); vh.pack(E, truth.data() + 3 * p);
    std::vector<FmxBlock> blocks(B);
    std::vector<MatrixXd> Lc(B);
    for (int b = 0; b < B; ++b) {
      const std::vector<MatrixXd> F = make_kernels(k, m, blocks[b]);
      const MatrixXd Cv = kron(F[0], G) + kron(F[1], Th0) + kron(F[2], Th1) + kron(MatrixXd::Identity(k, k), E);
      Lc[b] = Cv.llt().matrixL();
    }
    VectorXd abar(2);
    abar << 1.0 / 3, 0.7 / 5;  // not used by the estimate, only by the weight
    MatrixXd est(R, np), se(R, np);
    FmxOpts o;
    o.threads = 4;
    for (int r = 0; r < R; ++r) {
      for (int b = 0; b < B; ++b) {
        const VectorXd x = Lc[b] * randn(k * T, 1);
        blocks[b].W.resize(k, T);
        for (int i = 0; i < k; ++i) for (int t = 0; t < T; ++t) blocks[b].W(i, t) = x[i * T + t];
      }
      const FmxFit f = fit_fm_x(blocks, abar, G + 0.2 * Th0, E, o);
      est.row(r) = f.theta.transpose();
      se.row(r) = f.cov.diagonal().cwiseSqrt().transpose();
    }
    const VectorXd mean = est.colwise().mean().transpose();
    const VectorXd sd = ((est.rowwise() - mean.transpose()).cwiseAbs2().colwise().sum() / (R - 1)).cwiseSqrt().transpose();
    const VectorXd mse = se.colwise().mean().transpose();
    double maxz = 0;
    std::cout << "(2) Monte Carlo, " << R << " reps, " << B << " blocks: param truth mean sd se_mean bias_z sd/se\n";
    for (int i = 0; i < np; ++i) {
      const double z = (mean[i] - truth[i]) / (sd[i] / std::sqrt(R));
      maxz = std::max(maxz, std::abs(z));
      std::cout << "  " << i << "\t" << truth[i] << "\t" << mean[i] << "\t" << sd[i] << "\t" << mse[i] << "\t" << z << "\t"
                << sd[i] / mse[i] << "\n";
    }
    const bool ok = maxz < 4.0;
    std::cout << "    max |bias z| " << maxz << (ok ? " PASS" : " FAIL") << "\n";
    pass = pass && ok;
  }
  std::cout << (pass ? "PASS" : "FAIL") << "\n";
  return pass ? 0 : 1;
}
