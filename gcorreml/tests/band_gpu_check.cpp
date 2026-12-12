// Unit check of the GPU block-banded layer (band_gpu) against the FP32 CPU layer (band_chol), both from
// the same FP16-stored band (band16):
// S = Omega + gamma Lam of an LD chain; log det, A^{-1} x and sum diag(A^{-1}) . lam, with timings.
// usage: band_gpu_check                       (random chain, block sizes 300..600)
//        band_gpu_check DIR snp_table.tsv [gamma,...]   (the panel's first LD chain in the table)
#include <chrono>
#include <iostream>
#include <random>
#include "../src/band_panel.hpp"
#include "../src/eigen_bin.hpp"
#include "../src/io.hpp"
#include "../src/gpu/band_gpu.cuh"

using namespace gcorreml;
using clk = std::chrono::steady_clock;
static double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }

static BandFactor random_chain(std::vector<int> k, VectorXd& lam, unsigned seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N01(0, 1);
  const int nb = static_cast<int>(k.size());
  std::vector<int> off(nb + 1, 0);
  for (int i = 0; i < nb; ++i) off[i + 1] = off[i] + k[i];
  const int K = off[nb];
  MatrixXd X(K, 2 * K);
  for (int r = 0; r < K; ++r)
    for (int c = 0; c < 2 * K; ++c) X(r, c) = N01(rng);
  for (int r = 1; r < K; ++r) X.row(r) = 0.8 * X.row(r - 1) + 0.6 * X.row(r);
  const MatrixXd C = X * X.transpose() / (2.0 * K);
  MatrixXd Wb = MatrixXd::Zero(K, K);
  for (int i = 0; i < nb; ++i) {
    Eigen::SelfAdjointEigenSolver<MatrixXd> es(C.block(off[i], off[i], k[i], k[i]));
    Wb.block(off[i], off[i], k[i], k[i]) = es.operatorInverseSqrt();
  }
  const MatrixXd Rt = Wb * C * Wb;
  lam.resize(K);
  for (int i = 0; i < K; ++i) lam[i] = std::exp(2.0 * N01(rng));
  return markov_factor(k, [&](int i, int j) -> MatrixXf { return Rt.block(off[i], off[j], k[i], k[j]).cast<float>(); }, 0.0);
}

int main(int argc, char** argv) try {
  Factor16 Om16;
  VectorXd lam;
  std::vector<double> gammas = {0.01, 1.0, 100.0};
  if (argc >= 3) {
    Panel panel = read_panel(argv[2], {});
    std::vector<int> kk;
    for (int b : panel.blocks) {
      EigenBlock16 eb = read_eigen_block16(std::string(argv[1]) + "/block" + std::to_string(b) + ".eigen.bin", 0.0);
      kk.push_back(eb.k);
      lam.conservativeResize(lam.size() + eb.k);
      lam.tail(eb.k) = eb.lam;
    }
    const std::vector<LdChain> ch = ld_chain_layout(argv[1], panel.blocks, kk);
    Om16 = build_ld_chain(argv[1], panel.blocks, ch[0], 0.0, 8);
    lam.conservativeResize(Om16.dim());
    if (argc >= 4) {
      gammas.clear();
      std::stringstream ss(argv[3]);
      for (std::string f; std::getline(ss, f, ',');) gammas.push_back(std::stod(f));
    }
    std::cout << "panel chain: " << Om16.n() << " blocks, K = " << Om16.dim() << "\n";
  } else {
    Om16 = Factor16::from(random_chain({300, 500, 400, 600, 350, 450}, lam, 1));
    std::cout << "random chain: " << Om16.n() << " blocks, K = " << Om16.dim() << "\n";
  }
  const BandMat Om = Om16.omega();
  const int K = Om.dim();
  std::mt19937_64 rng(7);
  std::normal_distribution<double> N01(0, 1);
  MatrixXd x(K, 3);
  for (int i = 0; i < x.size(); ++i) x.data()[i] = N01(rng);

  gpu::Ctx ctx;
  gpu::BandGpu Og, Lg;
  Og.upload(ctx, Om16);
  gpu::Buf<float> lamg(K), xg((std::size_t)K * 3);
  std::vector<float> lf(lam.data(), lam.data() + K), xf(x.data(), x.data() + x.size());
  gpu::check_cuda(cudaMemcpy(lamg.p, lf.data(), sizeof(float) * K, cudaMemcpyHostToDevice), "up");
  bool pass = true;
  for (double g : gammas) {
    // CPU double
    auto t0 = clk::now();
    BandMat L = Om;
    for (int i = 0; i < L.n(); ++i) L.D[i].diagonal() += (g * lam.segment(L.off[i], L.k[i])).cast<float>();
    if (!band_chol(L)) throw std::runtime_error("CPU: not positive definite");
    const double ld = band_logdet(L);
    MatrixXf uf = x.cast<float>();
    band_solve(L, uf);
    const MatrixXd u = uf.cast<double>();
    const BandMat Z = band_selinv(L);
    double tr = 0;
    for (int i = 0; i < Z.n(); ++i) tr += Z.D[i].diagonal().cast<double>().dot(lam.segment(Z.off[i], Z.k[i]));
    const double tc = secs(t0);
    // GPU mixed precision
    auto t1 = clk::now();
    Lg.copy_from(ctx, Og);
    for (int i = 0; i < Lg.n(); ++i) gpu::add_diag(ctx, Lg.k[i], Lg.D[i].p, Lg.k[i], lamg.p + Lg.off[i], (float)g);
    if (!gpu::band_chol(ctx, Lg)) throw std::runtime_error("GPU: not positive definite");
    const double ldg = gpu::band_logdet(ctx, Lg);
    gpu::check_cuda(cudaMemcpy(xg.p, xf.data(), sizeof(float) * xf.size(), cudaMemcpyHostToDevice), "up");
    gpu::band_solve(ctx, Lg, xg.p, 3);
    std::vector<float> ug(xf.size());
    gpu::check_cuda(cudaMemcpy(ug.data(), xg.p, sizeof(float) * ug.size(), cudaMemcpyDeviceToHost), "down");
    const double trg = gpu::band_selinv_trace(ctx, Lg, lamg.p);
    ctx.sync();
    const double tg = secs(t1);
    double num = 0, den = 0, qerr = 0;
    for (int c = 0; c < 3; ++c) {
      double q = 0, qg = 0;
      for (int i = 0; i < K; ++i) {
        const double d = ug[i + (std::size_t)c * K] - u(i, c);
        num += d * d; den += u(i, c) * u(i, c);
        q += x(i, c) * u(i, c); qg += x(i, c) * ug[i + (std::size_t)c * K];
      }
      qerr = std::max(qerr, std::abs(qg - q) / std::abs(q));
    }
    const double e_ld = std::abs(ldg - ld), e_u = std::sqrt(num / den), e_tr = std::abs(trg - tr) / std::abs(tr);
    std::cout << "gamma " << g << ": logdet " << ld << " |d| " << e_ld << " (rel " << e_ld / std::abs(ld)
              << "), solve rel " << e_u << ", x'A^{-1}x rel " << qerr << ", trace(A^{-1} lam) " << tr << " rel " << e_tr
              << " | CPU " << tc << " s, GPU " << tg << " s\n";
    if (!(e_ld / std::abs(ld) < 1e-3 && qerr < 1e-2 && e_tr < 1e-2)) pass = false;
  }
  std::cout << (pass ? "PASS" : "FAIL") << " (mixed-precision tolerances: logdet rel 1e-3, quadratic form and trace rel 1e-2)\n";
  return pass ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << "band_gpu_check error: " << e.what() << "\n";
  return 2;
}
