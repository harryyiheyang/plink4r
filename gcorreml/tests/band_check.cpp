// Dense check of the block-banded layer: markov_factor (Omega = Phi' Phi of the Markov completion),
// band_symv, band_chol / band_logdet / band_solve and band_selinv, each against plain dense algebra
// on a small random chain whose whitened LD has identity diagonal blocks. The band layer is FP32; the
// dense references are double, so the tolerances are FP32 ones.
// usage: band_check [seed]
#include <iostream>
#include <random>
#include "../src/band_chol.hpp"
#include "../src/band_omega.hpp"

using namespace gcorreml;

int main(int argc, char** argv) {
  const unsigned seed = argc > 1 ? std::stoul(argv[1]) : 1u;
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N01(0, 1);
  const std::vector<int> k = {3, 5, 4, 6, 2, 5, 4};
  const int nb = static_cast<int>(k.size());
  std::vector<int> off(nb + 1, 0);
  for (int i = 0; i < nb; ++i) off[i + 1] = off[i] + k[i];
  const int K = off[nb];
  // random positive definite C with decaying coupling, then whitened per block: Rt(i,i) = I
  MatrixXd X(K, 2 * K);
  for (int r = 0; r < K; ++r)
    for (int c = 0; c < 2 * K; ++c) X(r, c) = N01(rng);
  for (int r = 1; r < K; ++r) X.row(r) = 0.8 * X.row(r - 1) + 0.6 * X.row(r);
  MatrixXd C = X * X.transpose() / (2.0 * K);
  MatrixXd Wb = MatrixXd::Zero(K, K);
  for (int i = 0; i < nb; ++i) {
    Eigen::SelfAdjointEigenSolver<MatrixXd> es(C.block(off[i], off[i], k[i], k[i]));
    Wb.block(off[i], off[i], k[i], k[i]) = es.operatorInverseSqrt();
  }
  const MatrixXd Rt = Wb * C * Wb;
  auto hblk = [&](int i, int j) -> MatrixXf { return Rt.block(off[i], off[j], k[i], k[j]).cast<float>(); };

  bool pass = true;
  auto check = [&](const char* what, double err, double tol) {
    std::cout << what << ": " << err << (err < tol ? "" : "  <-- FAIL") << "\n";
    if (!(err < tol)) pass = false;
  };

  // 1. Markov precision: banded, positive definite, inverse reproduces the stored band
  const BandFactor Fm = markov_factor(k, hblk, 0.0);
  BandMat Om = Fm.omega();
  const MatrixXd Omd = band_dense(Om).cast<double>();
  const MatrixXd Sd = Omd.inverse();
  double err = 0, fill = 0;
  for (int i = 0; i < nb; ++i)
    for (int j = 0; j < nb; ++j) {
      const double d = (Sd.block(off[i], off[j], k[i], k[j]) - Rt.block(off[i], off[j], k[i], k[j])).cwiseAbs().maxCoeff();
      if (std::abs(i - j) <= 2) err = std::max(err, d);
      else fill = std::max(fill, Sd.block(off[i], off[j], k[i], k[j]).cwiseAbs().maxCoeff());
    }
  check("Omega^{-1} vs stored band, max abs", err, 1e-4);
  check("Omega min eigenvalue > 0 (reported as -min)", -Eigen::SelfAdjointEigenSolver<MatrixXd>(Omd).eigenvalues().minCoeff(), 0.0);
  std::cout << "completion fill beyond the band, max abs: " << fill << "\n";
  // window identity: logdet(completion) = sum logdet(3-windows) - sum logdet(2-overlaps)
  auto ld = [&](int first, int w) {
    return 2.0 * Eigen::LLT<MatrixXd>(Rt.block(off[first], off[first], off[first + w] - off[first],
                                                off[first + w] - off[first])).matrixLLT().diagonal().array().log().sum();
  };
  double wsum = 0;
  for (int t = 0; t + 2 < nb; ++t) wsum += ld(t, 3);
  for (int t = 1; t + 2 < nb; ++t) wsum -= ld(t, 2);
  const double ld_comp = -2.0 * Eigen::LLT<MatrixXd>(Omd).matrixLLT().diagonal().array().log().sum();
  check("logdet(completion) - window sum", std::abs(ld_comp - wsum), 1e-3);

  // 2. S = Omega + gamma Lambda: symv, Cholesky logdet, solve, selected inverse
  VectorXd lam(K);
  for (int r = 0; r < K; ++r) lam[r] = std::exp(N01(rng));
  const double gamma = 0.7;
  BandMat S = Om;
  for (int i = 0; i < nb; ++i) S.D[i].diagonal() += (gamma * lam.segment(off[i], k[i])).cast<float>();
  const MatrixXd Sdn = band_dense(S).cast<double>();
  MatrixXd B(K, 3);
  for (int r = 0; r < K; ++r)
    for (int c = 0; c < 3; ++c) B(r, c) = N01(rng);
  check("band_symv vs dense", (band_symv(S, MatrixXf(B.cast<float>())).cast<double>() - Sdn * B).cwiseAbs().maxCoeff(), 1e-4);
  BandMat L = S;
  if (!band_chol(L)) { std::cout << "band_chol failed  <-- FAIL\n"; return 1; }
  const double ldd = 2.0 * Eigen::LLT<MatrixXd>(Sdn).matrixLLT().diagonal().array().log().sum();
  check("band_logdet vs dense", std::abs(band_logdet(L) - ldd), 1e-3);
  MatrixXf Xs = B.cast<float>();
  band_solve(L, Xs);
  check("band_solve vs dense", (Xs.cast<double>() - Sdn.ldlt().solve(B)).cwiseAbs().maxCoeff(), 1e-4);
  const BandMat Z = band_selinv(L);
  const MatrixXd Si = Sdn.inverse();
  double zerr = 0;
  for (int i = 0; i < nb; ++i) {
    zerr = std::max(zerr, (Z.D[i].cast<double>() - Si.block(off[i], off[i], k[i], k[i])).cwiseAbs().maxCoeff());
    if (i + 1 < nb) zerr = std::max(zerr, (Z.L1[i].cast<double>() - Si.block(off[i + 1], off[i], k[i + 1], k[i])).cwiseAbs().maxCoeff());
    if (i + 2 < nb) zerr = std::max(zerr, (Z.L2[i].cast<double>() - Si.block(off[i + 2], off[i], k[i + 2], k[i])).cwiseAbs().maxCoeff());
  }
  check("band_selinv vs dense inverse (band)", zerr, 1e-4);
  // a zero-filled band need not be positive definite; report it for this chain
  BandMat Zf;
  Zf.resize(k);
  for (int i = 0; i < nb; ++i) {
    Zf.D[i] = MatrixXf::Identity(k[i], k[i]);
    if (i + 1 < nb) Zf.L1[i] = hblk(i + 1, i);
    if (i + 2 < nb) Zf.L2[i] = hblk(i + 2, i);
  }
  std::cout << "zero-filled band min eigenvalue (information): "
            << Eigen::SelfAdjointEigenSolver<MatrixXd>(band_dense(Zf).cast<double>()).eigenvalues().minCoeff() << "\n";
  std::cout << (pass ? "PASS" : "FAIL") << "\n";
  return pass ? 0 : 1;
}
