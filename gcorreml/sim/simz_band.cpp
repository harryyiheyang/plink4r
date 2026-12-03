// Simulator with cross-block LD for gcorreml: simz with the LD of a chain taken as the Markov
// completion of the panel's stored band (identity diagonal blocks, H_{i,i+1}, H_{i,i+2}).
// Per SNP j: beta_j ~ N(0, d_j(tau) Omega / m_tot), d_j = 1 + sum_c tau_c (a_jc - abar_c); the effect
// rescaling and the noise standardization are those of simz [PI's call].
// Whitened projections of a chain (Y_b = Lam_b^{1/2} U_b', Om = Markov precision = L L'):
//   w_t = Om^{-1} (sqrt(n_t) Y beta_t) + L^{-T} g_t,  g rows iid N(0, E),
// so Cov(w) = E (x) Om^{-1} + G (x) Om^{-1} Y D Y' Om^{-1}; z_b = U_b Lam_b^{1/2} w_b, which gcorreml
// projects back to w_b exactly. --reps R writes replicates seed .. seed+R-1 from one LD setup.
// Truth (Omega, E, tau, n) is fixed inside and written next to the .ma files.
// --noise-rescale 1 (default): each trait's noise variance scaled to E_tt exactly, correlations as drawn
// [PI's call: "只需要缩放到diagonal满足要求"]; 0: the noise as drawn.
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "../src/band_panel.hpp"
#include "../src/eigen_bin.hpp"
#include "../src/io.hpp"
#include "../src/linalg.hpp"

using namespace gcorreml;

int main(int argc, char** argv) try {
  std::string omega_dir;  // Omega files (gcorreml_omega); default: the eigen directory
  std::string eigen_dir, snps, out = "sim";
  int seed = 1, threads = 4;
  int reps = 1;
  double ridge = 0;  // added to every LD window before inversion
  int noise_rescale = 1;  // 1: noise variances scaled to diag(E) exactly; 0: g as drawn
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto need = [&]() -> std::string {
      if (++i >= argc) throw std::runtime_error("missing value after " + k);
      return argv[i];
    };
    if (k == "--eigen") eigen_dir = need();
    else if (k == "--snps") snps = need();
    else if (k == "--out") out = need();
    else if (k == "--seed") seed = std::stoi(need());
    else if (k == "--threads") threads = std::stoi(need());
    else if (k == "--reps") reps = std::stoi(need());
    else if (k == "--ridge") ridge = std::stod(need());
    else if (k == "--omega-dir") omega_dir = need();
    else if (k == "--noise-rescale") noise_rescale = std::stoi(need());
    else throw std::runtime_error("unknown option " + k);
  }
  if (eigen_dir.empty() || snps.empty())
    throw std::runtime_error("usage: simz_band --eigen DIR --snps snp_table.tsv --out prefix [--seed s] [--reps r] [--threads n] [--omega-dir DIR] [--ridge 0] [--noise-rescale 1]");

  // the truth  [my call]
  const int T = 10, C = 3;
  VectorXd n(T), h2(T), ediag(T), tau(C);
  n << 5e4, 8e4, 1.2e5, 1.5e5, 2e5, 2.5e5, 3e5, 3.5e5, 4e5, 5e5;
  h2 << 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.12, 0.10;
  ediag << 1.05, 1.10, 1.15, 1.00, 1.08, 1.12, 1.00, 1.05, 1.10, 1.02;
  tau << 1.5, 0.8, 0.0;
  MatrixXd Rg = MatrixXd::Constant(T, T, 0.1);
  for (int s = 0; s < 5; ++s) for (int t = 0; t < 5; ++t) Rg(s, t) = 0.5;
  for (int s = 5; s < T; ++s) for (int t = 5; t < T; ++t) Rg(s, t) = 0.3;
  for (int t = 0; t < T; ++t) Rg(t, t) = 1.0;
  MatrixXd Om(T, T), E = MatrixXd::Zero(T, T);
  for (int s = 0; s < T; ++s)
    for (int t = 0; t < T; ++t) Om(s, t) = Rg(s, t) * std::sqrt(h2[s] * h2[t]);
  for (int t = 0; t < T; ++t) E(t, t) = ediag[t];
  for (int s = 0; s < 4; ++s) for (int t = 0; t < 4; ++t) if (s != t) E(s, t) = 0.3;
  for (int s = 5; s < 8; ++s) for (int t = 5; t < 8; ++t) if (s != t) E(s, t) = 0.2;

  Panel panel = read_panel(snps, {"coding", "score", "nullbin"});
  const int B = static_cast<int>(panel.blocks.size());
  double m_tot = 0;
  for (int b = 0; b < B; ++b) m_tot += panel.snp[b].size();
  VectorXd abar = VectorXd::Zero(C);
  for (int b = 0; b < B; ++b)
    for (const auto& row : panel.annot[b])
      for (int c = 0; c < C; ++c) abar[c] += row[c];
  abar /= m_tot;

  Eigen::LLT<MatrixXd> lo(Om), le(E);
  if (lo.info() != Eigen::Success || le.info() != Eigen::Success)
    throw std::runtime_error("truth Omega or E not positive definite");
  const MatrixXd Lo = lo.matrixL(), Le = le.matrixL();

  // LD setup, shared by all replicates: eigen sizes, chains, Markov precision and its factor
  std::vector<int> kk(B);
  for (int b = 0; b < B; ++b) {
    std::ifstream in(eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", std::ios::binary);
    std::int32_t hd[2];
    in.read(reinterpret_cast<char*>(hd), sizeof(hd));
    if (!in) throw std::runtime_error("cannot read block " + std::to_string(panel.blocks[b]));
    kk[b] = hd[1];
  }
  std::vector<LdChain> chains = read_ld_chains(eigen_dir, omega_dir.empty() ? eigen_dir : omega_dir, panel.blocks, kk, 0.0, ridge, threads);
  std::vector<BandMat> Lc(chains.size());
  for (std::size_t c = 0; c < chains.size(); ++c) {
    Lc[c] = chains[c].Om.omega();
    band_chol(Lc[c]);
  }
  std::cerr << "simz_band: " << chains.size() << " LD chain(s)\n";
  const MatrixXd Loi = Lo.inverse();

  for (int rep = 0; rep < reps; ++rep) {
  const int sd = seed + rep;
  // pass 1: draw shapes per block (per-block RNG keyed by (seed, block))
  std::vector<MatrixXd> Bb(B), Gb(B);  // beta (m x T), noise (k x T)
  std::vector<VectorXd> Db(B);         // d_j per block
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) {
    const int m = static_cast<int>(panel.snp[b].size()), k = kk[b];
    std::mt19937_64 rng(0x9e3779b97f4a7c15ull * (sd + 1) + panel.blocks[b]);
    std::normal_distribution<double> N01(0.0, 1.0);
    MatrixXd beta(m, T);
    VectorXd db(m);
    for (int i = 0; i < m; ++i) {
      double d = 1.0;
      for (int c = 0; c < C; ++c) d += tau[c] * (panel.annot[b][i][c] - abar[c]);
      if (d < 1e-8) d = 1e-8;
      db[i] = d;
      const double s = std::sqrt(d / m_tot);
      VectorXd eta(T);
      for (int t = 0; t < T; ++t) eta[t] = N01(rng);
      beta.row(i) = (s * (Lo * eta)).transpose();
    }
    MatrixXd g(k, T);
    for (int i = 0; i < k; ++i) {
      VectorXd eta(T);
      for (int t = 0; t < T; ++t) eta[t] = N01(rng);
      g.row(i) = (Le * eta).transpose();
    }
    Bb[b] = beta; Gb[b] = g; Db[b] = db;
  }

  // exact rescaling [PI's call]: first per annotation, then the total, then the noise (on g).
  for (int c = 0; c < C; ++c) {
    double theory = 0, realized = 0;
#pragma omp parallel for reduction(+ : theory, realized) schedule(dynamic) num_threads(threads)
    for (int b = 0; b < B; ++b)
      for (int i = 0; i < Bb[b].rows(); ++i) {
        if (panel.annot[b][i][c] == 0.0) continue;
        theory += Db[b][i] * T / m_tot;
        realized += (Loi * Bb[b].row(i).transpose()).squaredNorm();
      }
    const double gam = std::sqrt(theory / realized);
#pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int b = 0; b < B; ++b)
      for (int i = 0; i < Bb[b].rows(); ++i)
        if (panel.annot[b][i][c] != 0.0) Bb[b].row(i) *= gam;
  }
  MatrixXd S = MatrixXd::Zero(T, T), Sg = MatrixXd::Zero(T, T);
  double k_tot = 0;
  for (int b = 0; b < B; ++b) {
    S.noalias() += Bb[b].transpose() * Bb[b];
    Sg.noalias() += Gb[b].transpose() * Gb[b];
    k_tot += Gb[b].rows();
  }
  const MatrixXd Mb = Lo * MatrixXd(Eigen::LLT<MatrixXd>(S).matrixL()).inverse();
  MatrixXd Mg = MatrixXd::Identity(T, T);  // 0: g as drawn, rows N(0, E)
  if (noise_rescale)  // each trait's noise variance to E_tt exactly; correlations as drawn
    for (int t = 0; t < T; ++t) Mg(t, t) = std::sqrt(E(t, t) / (Sg(t, t) / k_tot));
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) {
    Bb[b] = Bb[b] * Mb.transpose();  // sum beta beta' = Omega exactly
    Gb[b] = Gb[b] * Mg;  // diag(sum g g') = k_tot diag(E) exactly (rescale 1)
  }
  std::cerr << "rep " << sd << ": rescale check |sum bb' - Omega|_max = "
            << (Mb * S * Mb.transpose() - Om).cwiseAbs().maxCoeff()
            << ", max |diag(sum gg'/k - E)| = "
            << (Mg * (Sg / k_tot) * Mg - E).diagonal().cwiseAbs().maxCoeff()
            << ", max |offdiag(sum gg'/k - E)| = " << ((Mg * (Sg / k_tot) * Mg - E).cwiseAbs().maxCoeff()) << "\n";

  // pass 2: whitened projections per chain through the Markov LD, then back to z
  std::vector<MatrixXd> Wb(B);
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) {
    const EigenBlock16 eb = read_eigen_block16(
        eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", 0.0);
    if (eb.m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": row mismatch");
    Wb[b] = mul16(eb, Bb[b]) * n.cwiseSqrt().asDiagonal();  // Y beta sqrt(n), k x T
  }
  for (std::size_t c = 0; c < chains.size(); ++c) {
    const LdChain& ch = chains[c];
    const int K = Lc[c].dim();
    MatrixXf V(K, T), G(K, T);
    for (std::size_t i = 0; i < ch.idx.size(); ++i) {
      V.middleRows(Lc[c].off[i], ch.k[i]) = Wb[ch.idx[i]].cast<float>();
      G.middleRows(Lc[c].off[i], ch.k[i]) = Gb[ch.idx[i]].cast<float>();
    }
    band_solve(Lc[c], V);      // Om^{-1} Y beta
    band_solve_lt(Lc[c], G);   // L^{-T} g
    V += G;
    for (std::size_t i = 0; i < ch.idx.size(); ++i) Wb[ch.idx[i]] = V.middleRows(Lc[c].off[i], ch.k[i]).cast<double>();
  }
  std::vector<MatrixXd> Zb(B);
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) {
    const EigenBlock16 eb = read_eigen_block16(
        eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", 0.0);
    Zb[b] = mul16t(eb, Wb[b]);  // U Lam^{1/2} w = Y' w, m x T
    Bb[b].resize(0, 0); Gb[b].resize(0, 0); Wb[b].resize(0, 0);
  }

  const std::string pre = out + "_r" + std::to_string(sd);
  for (int t = 0; t < T; ++t) {
    std::ofstream o(pre + "_t" + std::to_string(t + 1) + ".ma");
    o << "SNP\tA1\tA2\tN\tZ\n";
    const long long nt = static_cast<long long>(n[t]);
    for (int b = 0; b < B; ++b)
      for (std::size_t i = 0; i < panel.snp[b].size(); ++i)
        o << panel.snp[b][i] << "\t" << panel.a1[b][i] << "\t" << panel.a2[b][i] << "\t" << nt
          << "\t" << Zb[b](i, t) << "\n";
  }
  }  // replicates

  auto write_matrix = [&](const std::string& path, const MatrixXd& M) {
    std::ofstream o(path);
    for (int s = 0; s < M.rows(); ++s) {
      for (int t = 0; t < M.cols(); ++t) o << (t ? "\t" : "") << M(s, t);
      o << "\n";
    }
  };
  write_matrix(out + "_truth_gcov.tsv", Om);
  write_matrix(out + "_truth_ecov.tsv", E);
  std::ofstream to(out + "_truth_tau.tsv");
  to << "coding\t" << tau[0] << "\nscore\t" << tau[1] << "\nnullbin\t" << tau[2] << "\n";
  std::cerr << "simz_band: " << B << " blocks, " << m_tot << " SNPs, T=" << T << ", seeds " << seed
            << ".." << seed + reps - 1 << " -> " << out << "_r<seed>_t*.ma\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "simz_band error: " << e.what() << "\n";
  return 1;
}
