// Study tool: the flat gcorREML fit of simulated replicates under two LD treatments of the same
// whitened projections w (per block, as in gcorreml), both through fit_flat on "pseudo-blocks":
//   diag  : blocks independent, Cov(w_b) = E (x) I + G (x) Lam_b                       (gcorreml now)
//   exact : one pseudo-block per chain, the Markov-completion likelihood
//           Cov(Om w) = E (x) Om + G (x) Lam; with N = Lam^{-1/2} Om Lam^{-1/2} = Q Theta Q',
//           y = Theta^{-1/2} Q' Lam^{-1/2} Om w has Cov = E (x) I + G (x) Theta^{-1}
// The exact treatment forms N densely, so it is meant for chains of up to a few tens of thousands
// of eigenpairs (one chromosome).
// usage: band_compare --eigen DIR --snps snp_table.tsv --ma-prefix P --seeds a,b --out file
//        [--threads n] [--ridge 0] [--maxit 60] [--tol 1e-8]
//   reads P_r<seed>_t<t>.ma for every seed in a..b and every trait t present for seed a.
#include <chrono>
#include <iostream>
#include "../src/band_panel.hpp"
#include "../src/eigen_bin.hpp"
#include "../src/fit_flat.hpp"
#include "../src/io.hpp"
#include "../src/linalg.hpp"

extern "C" void openblas_set_num_threads(int) __attribute__((weak));
using namespace gcorreml;
using clk = std::chrono::steady_clock;

namespace {
double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }

}  // namespace

int main(int argc, char** argv) try {
  std::string eigen_dir, snps, pre, out = "band_compare.tsv";
  int s0 = 1, s1 = 1, threads = 4, maxit = 60;
  double ridge = 0, tol = 1e-8;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto need = [&]() -> std::string {
      if (++i >= argc) throw std::runtime_error("missing value after " + k);
      return argv[i];
    };
    if (k == "--eigen") eigen_dir = need();
    else if (k == "--snps") snps = need();
    else if (k == "--ma-prefix") pre = need();
    else if (k == "--seeds") { const std::string v = need(); const auto p = v.find(','); s0 = std::stoi(v.substr(0, p)); s1 = std::stoi(v.substr(p + 1)); }
    else if (k == "--out") out = need();
    else if (k == "--threads") threads = std::stoi(need());
    else if (k == "--ridge") ridge = std::stod(need());
    else if (k == "--maxit") maxit = std::stoi(need());
    else if (k == "--tol") tol = std::stod(need());
    else throw std::runtime_error("unknown option " + k);
  }
  if (eigen_dir.empty() || snps.empty() || pre.empty())
    throw std::runtime_error("usage: band_compare --eigen DIR --snps snp_table.tsv --ma-prefix P --seeds a,b --out file [--threads n] [--ridge 0] [--maxit 60] [--tol 1e-8]");
  int T = 0;
  while (file_exists(pre + "_r" + std::to_string(s0) + "_t" + std::to_string(T + 1) + ".ma")) ++T;
  if (T == 0) throw std::runtime_error("no " + pre + "_r" + std::to_string(s0) + "_t1.ma");
  auto t0 = clk::now();

  Panel panel = read_panel(snps, {});
  const int B = static_cast<int>(panel.blocks.size());
  std::vector<EigenBlock> eb(B);
  std::vector<int> kk(B);
  double m_tot = 0;
  for (int b = 0; b < B; ++b) {
    eb[b] = read_eigen_block(eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", 0.0);
    kk[b] = eb[b].k;
    m_tot += eb[b].m;
  }
  std::vector<LdChain> chains = read_ld_chains(eigen_dir, panel.blocks, kk, ridge, threads);
  const int NC = static_cast<int>(chains.size());
  std::cerr << "panel: " << B << " blocks, " << NC << " chain(s), T=" << T << "; read " << secs(t0) << " s\n";
  if (openblas_set_num_threads) openblas_set_num_threads(threads);

  // exact: dense N = Lam^{-1/2} Om Lam^{-1/2} per chain, eigendecomposed once
  auto tx = clk::now();
  std::vector<MatrixXd> Qc(NC);
  std::vector<VectorXd> theta(NC), isl(NC);  // eigenvalues of N; Lam^{-1/2} stacked
  for (int c = 0; c < NC; ++c) {
    const LdChain& ch = chains[c];
    isl[c].resize(ch.Om.dim());
    for (std::size_t i = 0; i < ch.idx.size(); ++i)
      isl[c].segment(ch.Om.off[i], ch.k[i]) = eb[ch.idx[i]].lam.cwiseSqrt().cwiseInverse();
    Qc[c] = band_dense(ch.Om);
    Qc[c] = isl[c].asDiagonal() * Qc[c] * isl[c].asDiagonal();
    eigh_inplace(Qc[c], theta[c]);
    if (theta[c].minCoeff() <= 0) throw std::runtime_error("N not positive definite");
  }
  std::cerr << "exact: eigendecomposition " << secs(tx) << " s\n";

  if (openblas_set_num_threads) openblas_set_num_threads(1);

  std::ofstream os(out);
  os << "seed\tmethod\ttrait1\ttrait2\tgcov\tgcov_se_ml\tecov\tecov_se_ml\titers\tsecs\n";
  Vech vh(T);
  for (int sd = s0; sd <= s1; ++sd) {
    std::vector<Sumstats> ss;
    VectorXd n(T);
    for (int t = 0; t < T; ++t) {
      ss.push_back(read_sumstats(pre + "_r" + std::to_string(sd) + "_t" + std::to_string(t + 1) + ".ma", panel));
      n[t] = ss[t].n_median;
    }
    std::vector<MatrixXd> W(B);
#pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int b = 0; b < B; ++b) {
      MatrixXd Z(eb[b].m, T);
      for (int t = 0; t < T; ++t)
        for (int i = 0; i < eb[b].m; ++i) Z(i, t) = ss[t].z[b][i];
      W[b] = eb[b].U.transpose() * Z;
      for (int i = 0; i < eb[b].k; ++i) W[b].row(i) /= std::sqrt(eb[b].lam[i]);
    }
    auto stacked = [&](int c) {
      const LdChain& ch = chains[c];
      MatrixXd X(ch.Om.dim(), T);
      for (std::size_t i = 0; i < ch.idx.size(); ++i) X.middleRows(ch.Om.off[i], ch.k[i]) = W[ch.idx[i]];
      return X;
    };
    auto report = [&](const char* name, const std::vector<VectorXd>& lam, const std::vector<MatrixXd>& Wp) {
      auto tf = clk::now();
      FlatFit f = fit_flat(lam, Wp, T, maxit, tol, threads);
      const double sec = secs(tf);
      auto vidx = [&](int s, int t) { return s * T - s * (s - 1) / 2 + (t - s); };
      for (int s = 0; s < T; ++s)
        for (int t = s; t < T; ++t) {
          const double sca = m_tot / std::sqrt(n[s] * n[t]);
          const int ag = vidx(s, t), ae = vh.p + vidx(s, t);
          os << sd << "\t" << name << "\t" << s + 1 << "\t" << t + 1 << "\t" << sca * f.G(s, t) << "\t"
             << sca * std::sqrt(std::max(f.cov_ml(ag, ag), 0.0)) << "\t" << f.E(s, t) << "\t"
             << std::sqrt(std::max(f.cov_ml(ae, ae), 0.0)) << "\t" << f.iters << "\t" << sec << "\n";
        }
    };
    {  // diag
      std::vector<VectorXd> lam(B);
      for (int b = 0; b < B; ++b) lam[b] = eb[b].lam;
      report("diag", lam, W);
    }
    {  // exact
      std::vector<VectorXd> lam(NC);
      std::vector<MatrixXd> Wp(NC);
      for (int c = 0; c < NC; ++c) {
        MatrixXd Y = isl[c].asDiagonal() * band_symv(chains[c].Om, stacked(c));
        Y = Qc[c].transpose() * Y;
        Y = theta[c].cwiseSqrt().cwiseInverse().asDiagonal() * Y;
        Wp[c] = Y;
        lam[c] = theta[c].cwiseInverse();
      }
      report("exact", lam, Wp);
    }
    os.flush();
    std::cerr << "seed " << sd << " done, " << secs(t0) << " s total\n";
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "band_compare error: " << e.what() << "\n";
  return 1;
}
