// Simulator for gcorreml_fm_x: matrix-FM truth with the cross-block LD of the stored 2x2 band only.
// Per SNP j: beta_j ~ N(0, Sigma(a_j) / m), Sigma(a_j) = Sigma_0 + sum_c a_jc t_c t_c' (annotations uncentred, >= 0),
// with t_c = u_c / sqrt(abar_c): annotation c adds u_c u_c' to the total gcov Om = mean_j Sigma(a_j) = Sigma_0 + sum u_c u_c'.
// Whitened scores of block t (eigenpairs kept at --thresh, as the fit):
//   w_t = sqrt(n) o sum_{|v - t| <= 1} H_tv Y_v beta_v + e_t,
// e of one chromosome a first-order Markov chain over its blocks: e_1 = g_1, e_{t+1} = H_{t,t+1}' e_t + L_{t+1} g_{t+1},
// L L' = I - H' H, g rows iid N(0, E): marginal Cov(e_t) = E (x) I and Cov(e_t, e_{t+1}) = E (x) H_{t,t+1}, from the
// 2x2 band alone. So each block's marginal law is exactly the model of fit_fm_x.hpp. z_t = Y_t' w_t (m x T), which the
// fit projects back to w_t exactly. No rescaling of the draws [my call]: the truth is the population value.
// Outputs: <out>_r<seed>_t<trait>.ma; <out>_truth_fmx.tsv (term, trait1, trait2, value: baseline = Sigma_0, each
// annotation = t_c t_c', ecov = E, as in gcorreml_fm_x's _fmx.tsv) and <out>_truth_summary.tsv (total gcov, rg, ecov).
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../src/eigen_bin.hpp"
#include "../src/io.hpp"
#include "../src/linalg.hpp"
#include "../src/xkern.hpp"

using namespace gcorreml;

namespace {
std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string f; std::getline(ss, f, sep);) out.push_back(f);
  return out;
}
VectorXd numvec(const std::string& s) {
  const auto f = split(s, ',');
  VectorXd v(f.size());
  for (std::size_t i = 0; i < f.size(); ++i) v[i] = std::stod(f[i]);
  return v;
}
}  // namespace

int main(int argc, char** argv) try {
  std::string eigen_dir, snps, out = "simfmx";
  int seed = 1, reps = 1, threads = 4;
  double thresh = 0.995, rg = 0.4, ecor = 0.2, jitter = 1e-6;
  VectorXd n = numvec("50000,100000,200000"), h2 = numvec("0.3,0.2,0.4"), ediag = numvec("1.05,1.0,1.1");
  std::string dirs = "Enhancer:0.25,0.15,0;Promoter:0,0.2,0.3";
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
    else if (k == "--reps") reps = std::stoi(need());
    else if (k == "--threads") threads = std::stoi(need());
    else if (k == "--thresh") thresh = std::stod(need());
    else if (k == "--n") n = numvec(need());
    else if (k == "--h2") h2 = numvec(need());
    else if (k == "--rg") rg = std::stod(need());
    else if (k == "--ediag") ediag = numvec(need());
    else if (k == "--ecor") ecor = std::stod(need());
    else if (k == "--dirs") dirs = need();
    else if (k == "--jitter") jitter = std::stod(need());
    else throw std::runtime_error("unknown option " + k);
  }
  if (eigen_dir.empty() || snps.empty())
    throw std::runtime_error(
        "usage: simz_fmx --eigen DIR --snps snp_table.tsv --out prefix [--seed 1] [--reps 1] [--threads 4] [--thresh 0.995]\n"
        "        [--n 5e4,1e5,2e5] [--h2 0.3,0.2,0.4] [--rg 0.4] [--ediag 1.05,1,1.1] [--ecor 0.2]\n"
        "        [--dirs 'Enhancer:0.25,0.15,0;Promoter:0,0.2,0.3' (u_c: annotation c adds u_c u_c' to the total gcov)]\n"
        "        [--jitter 1e-6 (Cholesky of I - H'H)]");
  const int T = static_cast<int>(n.size());
  if (h2.size() != T || ediag.size() != T) throw std::runtime_error("--n, --h2, --ediag differ in length");
  std::vector<std::string> cols;
  std::vector<VectorXd> u;
  for (const auto& d : split(dirs, ';')) {
    const auto kv = split(d, ':');
    if (kv.size() != 2) throw std::runtime_error("bad --dirs entry " + d);
    cols.push_back(kv[0]);
    u.push_back(numvec(kv[1]));
    if (u.back().size() != T) throw std::runtime_error("--dirs " + kv[0] + ": needs " + std::to_string(T) + " values");
  }
  const int C = static_cast<int>(cols.size());

  Panel panel = read_panel(snps, cols);
  const int B = static_cast<int>(panel.blocks.size());
  double m_tot = 0;
  VectorXd abar = VectorXd::Zero(C);
  for (int b = 0; b < B; ++b)
    for (const auto& row : panel.annot[b]) {
      m_tot += 1;
      for (int c = 0; c < C; ++c) {
        if (row[c] < 0) throw std::runtime_error("annotation " + cols[c] + " has a negative value");
        abar[c] += row[c];
      }
    }
  abar /= m_tot;

  // truth
  MatrixXd Om(T, T), E(T, T);
  for (int s = 0; s < T; ++s)
    for (int t = 0; t < T; ++t) {
      Om(s, t) = (s == t ? 1.0 : rg) * std::sqrt(h2[s] * h2[t]);
      E(s, t) = (s == t ? 1.0 : ecor) * std::sqrt(ediag[s] * ediag[t]);
    }
  MatrixXd S0 = Om;
  std::vector<MatrixXd> Th(C);
  std::vector<VectorXd> tc(C);
  for (int c = 0; c < C; ++c) {
    tc[c] = u[c] / std::sqrt(abar[c]);
    Th[c] = tc[c] * tc[c].transpose();
    S0 -= u[c] * u[c].transpose();
  }
  Eigen::SelfAdjointEigenSolver<MatrixXd> e0(S0);
  if (e0.eigenvalues().minCoeff() < 0) throw std::runtime_error("Sigma_0 = Om - sum u u' is not PSD: lower --dirs");
  const MatrixXd L0 = e0.eigenvectors() * e0.eigenvalues().cwiseSqrt().asDiagonal();
  const MatrixXd Le = Eigen::LLT<MatrixXd>(E).matrixL();

  // LD setup shared by the replicates: eigen sizes at the cutoff, the 2x2 band within chromosomes, I - H'H factors
  std::vector<int> kk(B);
  for (int b = 0; b < B; ++b)
    kk[b] = read_eigen_block16(eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", thresh).k;
  std::vector<char> has_next(B, 0);
  for (int b = 0; b + 1 < B; ++b)
    has_next[b] = panel.blocks[b + 1] == panel.blocks[b] + 1 &&
                  file_exists(band_path(eigen_dir, panel.blocks[b], panel.blocks[b + 1]));
  std::vector<MatrixXf> H(B), Lf(B);  // H[b] = H_{b,b+1}; Lf[b+1]: chol(I - H[b]' H[b])
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) {
    if (!has_next[b]) continue;
    H[b] = read_band(eigen_dir, panel.blocks[b], panel.blocks[b + 1], kk[b], kk[b + 1], 1.f);
    MatrixXf S = -H[b].transpose() * H[b];
    S.diagonal().array() += 1.f;
    potrf_lower(S, jitter);
    Lf[b + 1] = std::move(S);
  }
  int links = 0;
  for (char c : has_next) links += c;
  std::cerr << "simz_fmx: " << B << " blocks, " << m_tot << " SNPs, " << links << " neighbour links, T=" << T << ", C=" << C
            << "\n";

  for (int rep = 0; rep < reps; ++rep) {
    const int sd = seed + rep;
    std::vector<MatrixXd> Gb(B), Nb(B);  // Y beta (k x T); noise draws g (k x T)
#pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int b = 0; b < B; ++b) {
      const EigenBlock16 eb = read_eigen_block16(eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", thresh);
      const int m = eb.m, k = eb.k;
      std::mt19937_64 rng(0x9e3779b97f4a7c15ull * (sd + 1) + panel.blocks[b]);
      std::normal_distribution<double> N01(0.0, 1.0);
      MatrixXd beta(m, T);
      VectorXd eta(T);
      for (int i = 0; i < m; ++i) {
        for (int t = 0; t < T; ++t) eta[t] = N01(rng);
        VectorXd bj = L0 * eta;
        for (int c = 0; c < C; ++c) {
          const double a = panel.annot[b][i][c];
          if (a > 0) bj += std::sqrt(a) * N01(rng) * tc[c];
        }
        beta.row(i) = bj.transpose() / std::sqrt(m_tot);
      }
      Gb[b] = mul16(eb, beta) * n.cwiseSqrt().asDiagonal();  // sqrt(n) Y beta
      MatrixXd g(k, T);
      for (int i = 0; i < k; ++i) {
        for (int t = 0; t < T; ++t) eta[t] = N01(rng);
        g.row(i) = (Le * eta).transpose();
      }
      Nb[b] = g;
    }
    // noise chains (sequential within a chromosome)
    for (int b = 0; b < B; ++b)
      if (b > 0 && has_next[b - 1])
        Nb[b] = (H[b - 1].transpose().cast<double>() * Nb[b - 1] + Lf[b].cast<double>() * Nb[b]).eval();
    std::vector<MatrixXd> Zb(B);
#pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int b = 0; b < B; ++b) {
      MatrixXd w = Gb[b] + Nb[b];
      if (has_next[b]) w += H[b].cast<double>() * Gb[b + 1];
      if (b > 0 && has_next[b - 1]) w += H[b - 1].transpose().cast<double>() * Gb[b - 1];
      const EigenBlock16 eb = read_eigen_block16(eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", thresh);
      Zb[b] = mul16t(eb, w);  // Y' w, m x T
    }
    const std::string pre = out + "_r" + std::to_string(sd);
    for (int t = 0; t < T; ++t) {
      std::ofstream o(pre + "_t" + std::to_string(t + 1) + ".ma");
      if (!o) throw std::runtime_error("cannot write " + pre + "_t" + std::to_string(t + 1) + ".ma");
      o << "SNP\tA1\tA2\tN\tZ\n";
      const long long nt = static_cast<long long>(n[t]);
      for (int b = 0; b < B; ++b)
        for (std::size_t i = 0; i < panel.snp[b].size(); ++i)
          o << panel.snp[b][i] << "\t" << panel.a1[b][i] << "\t" << panel.a2[b][i] << "\t" << nt << "\t" << Zb[b](i, t) << "\n";
    }
    std::cerr << "rep " << sd << " written\n";
  }

  std::ofstream tf(out + "_truth_fmx.tsv");
  if (!tf) throw std::runtime_error("cannot write " + out + "_truth_fmx.tsv");
  tf << "term\ttrait1\ttrait2\tvalue\n";
  auto emit = [&](const std::string& term, const MatrixXd& M) {
    for (int s = 0; s < T; ++s)
      for (int t = s; t < T; ++t) tf << term << "\t" << s + 1 << "\t" << t + 1 << "\t" << M(s, t) << "\n";
  };
  emit("baseline", S0);
  for (int c = 0; c < C; ++c) emit(cols[c], Th[c]);
  emit("ecov", E);
  std::ofstream ts(out + "_truth_summary.tsv");
  ts << "trait1\ttrait2\tgcov\trg\tecov\n";
  for (int s = 0; s < T; ++s)
    for (int t = s; t < T; ++t)
      ts << s + 1 << "\t" << t + 1 << "\t" << Om(s, t) << "\t" << Om(s, t) / std::sqrt(Om(s, s) * Om(t, t)) << "\t" << E(s, t)
         << "\n";
  std::cerr << "simz_fmx: seeds " << seed << ".." << seed + reps - 1 << " -> " << out << "_r<seed>_t*.ma\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "simz_fmx error: " << e.what() << "\n";
  return 1;
}
