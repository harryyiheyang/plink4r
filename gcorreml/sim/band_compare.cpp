// Study tool: the flat gcorREML fit of simulated replicates under the two LD paths of gcorreml,
// on the same whitened projections w:
//   diag : gcorreml_block, blocks independent, Cov(w_b) = E (x) I + G (x) Lam_b
//   full : gcorreml_full, the Markov-completed cross-block LD, Cov(Om w) = E (x) Om + G (x) Lam
//          (started at the diag fit, as gcorreml_full does)
// usage: band_compare --eigen DIR --snps snp_table.tsv --ma-prefix P --seeds a,b --out file
//        [--threads n] [--omega-dir DIR] [--ridge 0] [--maxit 60] [--tol 1e-8]
//   reads P_r<seed>_t<t>.ma for every seed in a..b and every trait t present for seed a.
#include <chrono>
#include <iostream>
#include "../src/band_panel.hpp"
#include "../src/eigen_bin.hpp"
#include "../src/fit_flat.hpp"
#include "../src/fit_flat_full.hpp"
#include "../src/io.hpp"
#include "../src/linalg.hpp"

using namespace gcorreml;
using clk = std::chrono::steady_clock;

namespace {
double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }

}  // namespace

int main(int argc, char** argv) try {
  std::string omega_dir;  // Omega files (gcorreml_omega); default: the eigen directory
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
    else if (k == "--omega-dir") omega_dir = need();
    else if (k == "--maxit") maxit = std::stoi(need());
    else if (k == "--tol") tol = std::stod(need());
    else throw std::runtime_error("unknown option " + k);
  }
  if (eigen_dir.empty() || snps.empty() || pre.empty())
    throw std::runtime_error("usage: band_compare --eigen DIR --snps snp_table.tsv --ma-prefix P --seeds a,b --out file [--threads n] [--omega-dir DIR] [--ridge 0] [--maxit 60] [--tol 1e-8]");
  int T = 0;
  while (file_exists(pre + "_r" + std::to_string(s0) + "_t" + std::to_string(T + 1) + ".ma")) ++T;
  if (T == 0) throw std::runtime_error("no " + pre + "_r" + std::to_string(s0) + "_t1.ma");
  auto t0 = clk::now();

  Panel panel = read_panel(snps, {});
  const int B = static_cast<int>(panel.blocks.size());
  std::vector<EigenBlock16> eb(B);
  std::vector<int> kk(B);
  double m_tot = 0;
  for (int b = 0; b < B; ++b) {
    eb[b] = read_eigen_block16(eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", 0.0);
    kk[b] = eb[b].k;
    m_tot += eb[b].m;
  }
  std::vector<LdChain> chains = read_ld_chains(eigen_dir, omega_dir.empty() ? eigen_dir : omega_dir, panel.blocks, kk, 0.0, ridge, threads);
  const int NC = static_cast<int>(chains.size());
  std::cerr << "panel: " << B << " blocks, " << NC << " chain(s), T=" << T << "; read " << secs(t0) << " s\n";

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
      W[b] = project16(eb[b], Z);
    }
    auto stacked = [&](int c) {
      const LdChain& ch = chains[c];
      MatrixXd X(ch.Om.dim(), T);
      for (std::size_t i = 0; i < ch.idx.size(); ++i) X.middleRows(ch.Om.off[i], ch.k[i]) = W[ch.idx[i]];
      return X;
    };
    auto report = [&](const char* name, const MatrixXd& G, const MatrixXd& E, const MatrixXd& cov_ml, int iters,
                      double sec) {
      auto vidx = [&](int s, int t) { return s * T - s * (s - 1) / 2 + (t - s); };
      for (int s = 0; s < T; ++s)
        for (int t = s; t < T; ++t) {
          const double sca = m_tot / std::sqrt(n[s] * n[t]);
          const int ag = vidx(s, t), ae = vh.p + vidx(s, t);
          os << sd << "\t" << name << "\t" << s + 1 << "\t" << t + 1 << "\t" << sca * G(s, t) << "\t"
             << sca * std::sqrt(std::max(cov_ml(ag, ag), 0.0)) << "\t" << E(s, t) << "\t"
             << std::sqrt(std::max(cov_ml(ae, ae), 0.0)) << "\t" << iters << "\t" << sec << "\n";
        }
    };
    std::vector<VectorXd> lam(B);
    for (int b = 0; b < B; ++b) lam[b] = eb[b].lam;
    auto td = clk::now();
    const FlatFit fd = fit_flat(lam, W, T, maxit, tol, threads);
    report("diag", fd.G, fd.E, fd.cov_ml, fd.iters, secs(td));
    std::vector<FullChain> fc(NC);
    for (int c = 0; c < NC; ++c) {
      fc[c].Om = chains[c].Om;
      fc[c].lam.resize(chains[c].Om.dim());
      for (std::size_t i = 0; i < chains[c].idx.size(); ++i)
        fc[c].lam.segment(chains[c].Om.off[i], chains[c].k[i]) = eb[chains[c].idx[i]].lam.cast<float>();
      fc[c].X = band_symv(chains[c].Om, MatrixXf(stacked(c).cast<float>()));
    }
    auto tu = clk::now();
    const FlatFullFit fu = fit_flat_full(fc, fd.G, fd.E, maxit, tol, threads);
    report("full", fu.G, fu.E, fu.cov_ml, fu.iters, secs(tu));
    os.flush();
    std::cerr << "seed " << sd << " done, " << secs(t0) << " s total\n";
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "band_compare error: " << e.what() << "\n";
  return 1;
}
