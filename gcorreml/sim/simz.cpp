// Genome-wide simulator for gcorreml: draws per-SNP effects in SNP space under the stratified
// model and emits per-trait .ma summary statistics through the blockwise eigen LD.
// Per SNP j: beta_j ~ N(0, d_j(tau) Omega / m_tot), d_j = 1 + sum_c tau_c (a_jc - abar_c).
// The sampler only draws shapes; every replicate is rescaled to the exact theory [PI's call]:
//   1. per annotation c (sequentially): the SNPs with a_jc != 0 are scaled so their realized
//      sum of beta_j' Omega^{-1} beta_j equals its expectation sum d_j T / m_tot;
//   2. total: beta_j <- Lo chol(sum beta beta')^{-1} beta_j, so sum beta beta' = Omega exactly;
//   3. noise: each trait's noise is scaled so that its realized variance is exactly E_tt; the
//      correlations between traits are left as drawn [PI's call: "只需要缩放到diagonal满足要求"].
// Per block (R = U Lam U', the stored truncated basis):
//   z_t = sqrt(n_t) R beta_t + U Lam^{1/2} g_t,  g rows iid N(0, E).
// Truth (Omega, E, tau, n) is fixed inside and written next to the .ma files.
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "../src/eigen_bin.hpp"
#include "../src/io.hpp"
#include "../src/linalg.hpp"

using namespace gcorreml;

int main(int argc, char** argv) try {
  std::string eigen_dir, snps, out = "sim";
  int seed = 1, threads = 4;
  bool fm_dir = false;   // directional (linear-directions) truth instead of the partition truth
  bool fm_rank1 = false;  // rank-1 FM truth: Sigma(a_j) = Omega + (W'a_j)(W'a_j)'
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
    else if (k == "--fm-dir") fm_dir = true;
    else if (k == "--fm-rank1") fm_rank1 = true;
    else throw std::runtime_error("unknown option " + k);
  }
  if (eigen_dir.empty() || snps.empty())
    throw std::runtime_error("usage: simz --eigen DIR --snps snp_table.tsv --out prefix [--seed s] [--threads n]");

  // the truth  [my call]
  const int T = 10, C = 3;
  VectorXd n(T), h2(T), ediag(T), tau(C);
  n << 5e4, 8e4, 1.2e5, 1.5e5, 2e5, 2.5e5, 3e5, 3.5e5, 4e5, 5e5;
  h2 << 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.12, 0.10;
  ediag << 1.05, 1.10, 1.15, 1.00, 1.08, 1.12, 1.00, 1.05, 1.10, 1.02;
  tau << 1.5, 0.8, 0.0;
  // directional truth (--fm-dir): per-SNP covariance Omega + sum_c a_jc t_c t_c' (uncentered a,
  // positive enrichment). beta_j = beta0_j + sum_c xi_cj t_c, xi_cj ~ N(0, a_jc / m_tot); each
  // component is rescaled exactly (xi_c to its theoretical sum of squares, beta0 to Omega), the
  // base-vs-direction cross products stay O(1/sqrt(m)) and are reported, not removed.
  MatrixXd Tdir = MatrixXd::Zero(T, C);
  if (fm_dir) {
    tau.setZero();
    Tdir(0, 0) = 0.7; Tdir(1, 0) = 0.6; Tdir(2, 0) = 0.5;        // coding: traits 1-3
    for (int t = 5; t < T; ++t) Tdir(t, 1) = 0.4;                // score: traits 6-10
  }                                                              // nullbin: stays null
  // rank-1 FM truth: one factor whose coding row pushes traits 1-3 and score row traits 6-10;
  // the pure FM cross term 2 a_cod a_sco sym(w_c w_s') appears automatically.
  MatrixXd Wfm = MatrixXd::Zero(T, C);  // column c = annotation c's row of W (as a trait vector)
  if (fm_rank1) {
    tau.setZero();
    Wfm(0, 0) = 0.6; Wfm(1, 0) = 0.5; Wfm(2, 0) = 0.4;
    for (int t = 5; t < T; ++t) Wfm(t, 1) = 0.3;
  }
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

  // pass 1: draw shapes per block (blocks independent; per-block RNG keyed by (seed, block))
  std::vector<MatrixXd> Bb(B), Gb(B);  // beta (m x T), noise (k x T)
  std::vector<VectorXd> Db(B);         // d_j per block
  std::vector<MatrixXd> Xib(fm_dir ? B : 0);  // xi (m x C) directional scores
  std::vector<VectorXd> Xr1(fm_rank1 ? B : 0);  // xi (m) rank-1 factor scores
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) {
    const EigenHead eh = [&] {
      const std::string path = eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin";
      std::ifstream in(path, std::ios::binary | std::ios::ate);
      if (!in) throw std::runtime_error("cannot open " + path);
      return read_eigen_head(in, path, 0.0);
    }();
    const int m = eh.m, k = eh.k;
    if (m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": row mismatch");
    std::mt19937_64 rng(0x9e3779b97f4a7c15ull * (seed + 1) + panel.blocks[b]);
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
    if (fm_dir) {
      MatrixXd xi(m, C);
      for (int i = 0; i < m; ++i)
        for (int c = 0; c < C; ++c)
          xi(i, c) = std::sqrt(panel.annot[b][i][c] / m_tot) * N01(rng);
      Xib[b] = xi;
    }
    if (fm_rank1) {
      VectorXd xi(m);
      for (int i = 0; i < m; ++i) xi[i] = N01(rng) / std::sqrt(m_tot);
      Xr1[b] = xi;
    }
    Bb[b] = beta; Gb[b] = g; Db[b] = db;
  }

  // exact rescaling [PI's call]: first per annotation, then the total, then the noise.
  const MatrixXd Loi = Lo.inverse();
  for (int c = 0; c < C && !fm_dir && !fm_rank1; ++c) {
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
  // noise [PI's call: "只需要缩放到diagonal满足要求"]: each trait's noise variance is scaled to E_tt exactly;
  // the correlations between traits are left as drawn.
  MatrixXd Mg = MatrixXd::Zero(T, T);
  for (int t = 0; t < T; ++t) Mg(t, t) = std::sqrt(E(t, t) / (Sg(t, t) / k_tot));
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) {
    Bb[b] = Bb[b] * Mb.transpose();  // sum beta beta' = Omega exactly
    Gb[b] = Gb[b] * Mg;  // diag(sum g g') = k_tot diag(E) exactly
  }
  std::cerr << "rescale check: |sum bb' - Omega|_max = "
            << (Mb * S * Mb.transpose() - Om).cwiseAbs().maxCoeff()
            << ", max |diag(sum gg'/k - E)| = "
            << (Mg * (Sg / k_tot) * Mg - E).diagonal().cwiseAbs().maxCoeff()
            << ", max |offdiag(sum gg'/k - E)| = " << ((Mg * (Sg / k_tot) * Mg - E).cwiseAbs().maxCoeff()) << "\n";

  VectorXd asum = VectorXd::Zero(C);  // sum_j a_jc / m_tot (uncentered)
  if (fm_dir) {
    // exact per-component rescale of xi_c, then beta += xi Tdir'
    for (int c = 0; c < C; ++c) {
      double theory = 0, realized = 0;
      for (int b = 0; b < B; ++b)
        for (int i = 0; i < Xib[b].rows(); ++i) {
          theory += panel.annot[b][i][c] / m_tot;
          realized += Xib[b](i, c) * Xib[b](i, c);
        }
      asum[c] = theory;
      const double gam = realized > 0 ? std::sqrt(theory / realized) : 0.0;
      for (int b = 0; b < B; ++b) Xib[b].col(c) *= gam;
    }
    MatrixXd S2 = MatrixXd::Zero(T, T);
    for (int b = 0; b < B; ++b) {
      Bb[b].noalias() += Xib[b] * Tdir.transpose();
      S2.noalias() += Bb[b].transpose() * Bb[b];
      Xib[b].resize(0, 0);
    }
    MatrixXd Omtot = Om;
    for (int c = 0; c < C; ++c) Omtot.noalias() += asum[c] * Tdir.col(c) * Tdir.col(c).transpose();
    std::cerr << "fm-dir: components exact; base-vs-direction cross terms leave "
              << "|sum bb' - Omega_tot|_max = " << (S2 - Omtot).cwiseAbs().maxCoeff() << "\n";
  }

  if (fm_rank1) {
    // trace-exact rescale of the factor component, then beta_j += xi_j (W' a_j)
    double tr_th = 0, tr_re = 0;
    for (int b = 0; b < B; ++b)
      for (int i = 0; i < Xr1[b].size(); ++i) {
        VectorXd load = VectorXd::Zero(T);
        for (int c = 0; c < C; ++c) load += panel.annot[b][i][c] * Wfm.col(c);
        const double n2 = load.squaredNorm();
        tr_th += n2 / m_tot;
        tr_re += Xr1[b][i] * Xr1[b][i] * n2;
      }
    const double gam = tr_re > 0 ? std::sqrt(tr_th / tr_re) : 0.0;
    for (int b = 0; b < B; ++b) {
      Xr1[b] *= gam;
      for (int i = 0; i < Xr1[b].size(); ++i) {
        VectorXd load = VectorXd::Zero(T);
        for (int c = 0; c < C; ++c) load += panel.annot[b][i][c] * Wfm.col(c);
        Bb[b].row(i) += Xr1[b][i] * load.transpose();
      }
      Xr1[b].resize(0);
    }
    std::cerr << "fm-rank1: factor trace-exact (gamma = " << gam << ")\n";
  }

  // pass 2: through the LD to z
  std::vector<MatrixXd> Zb(B);
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) {
    const EigenBlock16 eb = read_eigen_block16(
        eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", 0.0);
    // z = U (Lam U' beta sqrt(n) + Lam^{1/2} g) = Y' (Y beta sqrt(n) + g), Y = Lam^{1/2} U' in 16 bits
    Zb[b] = mul16t(eb, mul16(eb, Bb[b]) * n.cwiseSqrt().asDiagonal() + Gb[b]);  // m x T
    Bb[b].resize(0, 0); Gb[b].resize(0, 0);
  }

  for (int t = 0; t < T; ++t) {
    std::ofstream o(out + "_t" + std::to_string(t + 1) + ".ma");
    o << "SNP\tA1\tA2\tN\tZ\n";
    const long long nt = static_cast<long long>(n[t]);
    for (int b = 0; b < B; ++b)
      for (std::size_t i = 0; i < panel.snp[b].size(); ++i)
        o << panel.snp[b][i] << "\t" << panel.a1[b][i] << "\t" << panel.a2[b][i] << "\t" << nt
          << "\t" << Zb[b](i, t) << "\n";
  }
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
  if (fm_rank1) {
    std::ofstream fo(out + "_truth_fmrank.tsv");
    fo << "annot";
    for (int t = 0; t < T; ++t) fo << "\tt" << t + 1;
    fo << "\n";
    const char* nm[3] = {"coding", "score", "nullbin"};
    for (int c = 0; c < C; ++c) {
      fo << nm[c];
      for (int t = 0; t < T; ++t) fo << "\t" << Wfm(t, c);
      fo << "\n";
    }
  }
  if (fm_dir) {
    std::ofstream fo(out + "_truth_fmdir.tsv");
    fo << "annot\tasum";
    for (int t = 0; t < T; ++t) fo << "\tt" << t + 1;
    fo << "\n";
    const char* nm[3] = {"coding", "score", "nullbin"};
    for (int c = 0; c < C; ++c) {
      fo << nm[c] << "\t" << asum[c];
      for (int t = 0; t < T; ++t) fo << "\t" << Tdir(t, c);
      fo << "\n";
    }
  }
  std::cerr << "simz: " << B << " blocks, " << m_tot << " SNPs, T=" << T << ", seed " << seed
            << " -> " << out << "_t*.ma\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "simz error: " << e.what() << "\n";
  return 1;
}
