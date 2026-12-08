// Storage check of the Markov precision Omega = Phi' Phi: factor in FP32 (as computed) vs FP16 (as stored), on the
// first LD chain of a panel: S = Omega + gamma Lam, log det, x' S^{-1} x and trace(S^{-1} Lam) from the
// FP32 band layer, with the relative differences and the time.
// usage: band16_check DIR snp_table.tsv [gamma,...]
#include <chrono>
#include <omp.h>
#include <iostream>
#include <random>
#include <sstream>
#include "../src/band_panel.hpp"
#include "../src/eigen_bin.hpp"
#include "../src/io.hpp"

using namespace gcorreml;

int main(int argc, char** argv) try {
  if (argc < 3) throw std::runtime_error("usage: band16_check DIR snp_table.tsv [gamma,...]");
  std::vector<double> gammas = {0.01, 1.0, 100.0};
  if (argc >= 4) {
    gammas.clear();
    std::stringstream ss(argv[3]);
    for (std::string f; std::getline(ss, f, ',');) gammas.push_back(std::stod(f));
  }
  set_blas_threads(omp_get_max_threads());  // one chain, one gamma at a time: the threads go to BLAS
  Panel panel = read_panel(argv[2], {});
  std::vector<int> kk;
  VectorXd lam;
  for (int b : panel.blocks) {
    const EigenBlock16 eb = read_eigen_block16(std::string(argv[1]) + "/block" + std::to_string(b) + ".eigen.bin", 0.0);
    kk.push_back(eb.k);
    lam.conservativeResize(lam.size() + eb.k);
    lam.tail(eb.k) = eb.lam;
  }
  const std::vector<LdChain> lay = ld_chain_layout(argv[1], panel.blocks, kk);
  const LdChain& ch = lay[0];
  const int nb = static_cast<int>(ch.idx.size());
  auto num = [&](int i) { return panel.blocks[ch.idx[i]]; };
  std::vector<H16> R1(std::max(nb - 1, 0)), R2(std::max(nb - 2, 0));
  for (int i = 0; i + 1 < nb; ++i) R1[i] = read_h16(h_path(argv[1], num(i), num(i + 1)), num(i), num(i + 1), ch.k[i], ch.k[i + 1]);
  for (int i = 0; i + 2 < nb; ++i) R2[i] = read_h16(h_path(argv[1], num(i), num(i + 2)), num(i), num(i + 2), ch.k[i], ch.k[i + 2]);
  const BandFactor F32 = markov_factor(ch.k, [&](int i, int j) { return (j == i + 1 ? R1[i] : R2[i]).to_float(); }, 0.0);
  const BandMat O32 = F32.omega();
  const BandMat O16 = Factor16::from(F32).omega();
  const int K = O32.dim();
  lam.conservativeResize(K);
  double emax = 0;
  for (int i = 0; i < O32.n(); ++i) emax = std::max(emax, static_cast<double>((O32.D[i] - O16.D[i]).cwiseAbs().maxCoeff()));
  std::cout << "chain: " << nb << " blocks, K = " << K << "; max |Omega32 - Omega16| on the diagonal blocks " << emax << "\n";
  std::mt19937_64 rng(7);
  std::normal_distribution<float> N01(0, 1);
  MatrixXf x(K, 1);
  for (int i = 0; i < K; ++i) x(i, 0) = N01(rng);
  const VectorXf lamf = lam.cast<float>();
  auto terms = [&](const BandMat& O, double g, double& ld, double& q, double& tr) {
    BandMat L = O;
    for (int i = 0; i < L.n(); ++i) L.D[i].diagonal() += static_cast<float>(g) * lamf.segment(L.off[i], L.k[i]);
    if (!band_chol(L)) throw std::runtime_error("not positive definite");
    ld = band_logdet(L);
    MatrixXf u = x;
    band_solve(L, u);
    q = x.col(0).cast<double>().dot(u.col(0).cast<double>());
    const BandMat Z = band_selinv(L);
    tr = 0;
    for (int i = 0; i < Z.n(); ++i) tr += Z.D[i].diagonal().cast<double>().dot(lam.segment(Z.off[i], Z.k[i]));
  };
  bool pass = true;
  for (double g : gammas) {
    const auto t0 = std::chrono::steady_clock::now();
    double l32, q32, t32, l16, q16, t16;
    terms(O32, g, l32, q32, t32);
    terms(O16, g, l16, q16, t16);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double el = std::abs(l16 - l32), eq = std::abs(q16 - q32) / std::abs(q32), et = std::abs(t16 - t32) / std::abs(t32);
    std::cout << "gamma " << g << ": logdet FP32 " << l32 << " FP16 " << l16 << " |d| " << el << " (rel " << el / std::abs(l32)
              << "); x'S^{-1}x rel " << eq << "; trace rel " << et << " (" << secs << " s)\n";
    if (!(el / std::abs(l32) < 1e-3 && eq < 1e-2 && et < 1e-2)) pass = false;
  }
  std::cout << (pass ? "PASS" : "FAIL") << " (FP16 storage vs FP32: logdet rel 1e-3, quadratic form and trace rel 1e-2)\n";
  return pass ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << "band16_check error: " << e.what() << "\n";
  return 2;
}
