// Entry layer: gcorreml_full_gpu, run_full.hpp with the fit on one GPU (fit_flat_full_gpu.cuh).
// The rest (reading, projection, chains, start values, outputs) is that of gcorreml_full.
// Original description: the flat joint REML of gcov and ecov with the full cross-block LD of a
// panel that stores the off-diagonal blocks H_<i>_<j>.bin: per chromosome the Markov completion of the
// stored band (fit_flat_full). Starting values: the block-diagonal flat fit (fit_flat).
// The stratified fit (--annot-cols) with cross-block LD is not implemented yet.
#ifndef GCORREML_RUN_FULL_GPU_CUH
#define GCORREML_RUN_FULL_GPU_CUH

#include <chrono>
#include <iostream>
#include <sstream>
#include <thread>
#include "../omp_err.hpp"
#include "../band_panel.hpp"
#include "../eigen_bin.hpp"
#include "../fit_flat.hpp"
#include "../io.hpp"
#include "fit_flat_full_gpu.cuh"

namespace gcorreml_full_gpu {

using namespace gcorreml;

namespace entry_detail {

struct Args {
  std::string eigen_dir, snps, out = "gcorreml";
  std::vector<std::string> sumstats, annot_cols;
  std::string omega_dir;           // Omega files (gcorreml_omega); default: the eigen directory
  double thresh = 0, ridge = 0;
  int maxit = 60, threads = 0, device = 0;
  double tol = 1e-6;  // FP32 noise of the likelihood [my call]
};

std::vector<std::string> split(const std::string& s, char sep = ',') {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string f; std::getline(ss, f, sep);) out.push_back(f);
  return out;
}

Args parse(int argc, char** argv) {
  Args a;
  auto need = [&](int& i) -> std::string {
    if (++i >= argc) throw std::runtime_error("missing value after " + std::string(argv[i - 1]));
    return argv[i];
  };
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--eigen") a.eigen_dir = need(i);
    else if (k == "--snps") a.snps = need(i);
    else if (k == "--sumstats") a.sumstats = split(need(i));
    else if (k == "--annot-cols") a.annot_cols = split(need(i));
    else if (k == "--out") a.out = need(i);
    else if (k == "--thresh") a.thresh = std::stod(need(i));
    else if (k == "--ridge") a.ridge = std::stod(need(i));
    else if (k == "--omega-dir") a.omega_dir = need(i);
    else if (k == "--maxit") a.maxit = std::stoi(need(i));
    else if (k == "--tol") a.tol = std::stod(need(i));
    else if (k == "--threads") a.threads = std::stoi(need(i));
    else if (k == "--device") a.device = std::stoi(need(i));
    else throw std::runtime_error("unknown option " + k);
  }
  if (a.eigen_dir.empty() || a.snps.empty() || a.sumstats.empty())
    throw std::runtime_error(
        "usage: gcorreml_full_gpu --eigen DIR --snps snp_table.tsv --sumstats t1.ma,t2.ma[,...]\n"
        "        [--out prefix] [--thresh x] [--omega-dir DIR] [--threads n] [--device 0] [--ridge 0] [--maxit 60] [--tol 1e-6]");
  if (!a.annot_cols.empty())
    throw std::runtime_error("the stratified fit (--annot-cols) with cross-block LD is not implemented yet");
  return a;
}

}  // namespace entry_detail
using namespace entry_detail;

inline int run(int argc, char** argv) try {
  using clk = std::chrono::steady_clock;
  const auto t_start = clk::now();
  auto secs = [](clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); };
  Args a = parse(argc, argv);
  const int T = static_cast<int>(a.sumstats.size());
  if (a.threads <= 0) a.threads = std::max(1u, std::thread::hardware_concurrency());

  Panel panel = read_panel(a.snps, {});
  const int B = static_cast<int>(panel.blocks.size());
  std::vector<Sumstats> ss;
  VectorXd n(T);
  for (int t = 0; t < T; ++t) {
    ss.push_back(read_sumstats(a.sumstats[t], panel));
    n[t] = ss[t].n_median;
    std::cerr << a.sumstats[t] << ": matched " << ss[t].matched << ", missing " << ss[t].missing
              << " (z=0), median N " << n[t] << "\n";
  }
  // whitened projections per block
  double m_tot = 0;
  std::vector<VectorXd> lam(B);
  std::vector<MatrixXd> W(B);
  std::vector<int> kk(B);
  OmpErr oe;
#pragma omp parallel for schedule(dynamic) num_threads(a.threads) reduction(+ : m_tot)
  for (int b = 0; b < B; ++b) oe.run([&] {
    EigenBlock16 eb = read_eigen_block16(a.eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", a.thresh);
    if (eb.m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": eigen.bin rows " +
                               std::to_string(eb.m) + " != snp table rows " + std::to_string(panel.snp[b].size()));
    m_tot += eb.m;
    MatrixXd Z(eb.m, T);
    for (int t = 0; t < T; ++t)
      for (int i = 0; i < eb.m; ++i) Z(i, t) = ss[t].z[b][i];
    const MatrixXd w = project16(eb, Z);
    lam[b] = eb.lam; W[b] = w; kk[b] = eb.k;
  });
  oe.rethrow();
  std::cerr << "read+project: " << secs(t_start) << " s\n";
  // chains, Markov precision, x = Om w
  const auto t_ld = clk::now();
  std::vector<LdChain> chains = read_ld_chains(a.eigen_dir, a.omega_dir.empty() ? a.eigen_dir : a.omega_dir, panel.blocks, kk, a.thresh, a.ridge, a.threads);
  std::cerr << "LD chains (Omega files read): " << secs(t_ld) << " s\n";
  std::vector<FullChain> fc(chains.size());
  long K = 0;
  for (std::size_t c = 0; c < chains.size(); ++c) {
    LdChain& ch = chains[c];
    fc[c].lam.resize(ch.Om.dim());
    MatrixXf w(ch.Om.dim(), T);
    for (std::size_t i = 0; i < ch.idx.size(); ++i) {
      fc[c].lam.segment(ch.Om.off[i], ch.k[i]) = lam[ch.idx[i]].cast<float>();
      w.middleRows(ch.Om.off[i], ch.k[i]) = W[ch.idx[i]].cast<float>();
    }
    fc[c].X = band_symv(ch.Om, w);
    K += ch.Om.dim();
    fc[c].Om = std::move(ch.Om);
  }
  std::cerr << "read+project+LD: " << secs(t_start) << " s; " << B << " blocks in " << chains.size()
            << " LD chain(s), " << K << " eigenpairs\n";

  const auto t0 = clk::now();
  FlatFit start = fit_flat(lam, W, T, a.maxit, a.tol, a.threads);
  std::cerr << "start (block-diagonal flat fit): " << secs(t0) << " s, " << start.iters << " iterations\n";
  const auto t1 = clk::now();
  gpu::Ctx ctx(a.device);
  FlatFullFit f = gpu::fit_flat_full(ctx, fc, start.G, start.E, a.maxit, a.tol);
  std::cerr << "full fit: " << secs(t1) << " s (" << f.iters << " iterations), log-likelihood " << f.ll << "\n";

  // outputs: gcov (= G m_tot / sqrt(n_s n_t)), rg, ecov, SEs from AI^{-1} (delta method)
  Vech vh(T);
  auto vidx = [&](int s, int t) { return s * T - s * (s - 1) / 2 + (t - s); };  // s <= t
  MatrixXd Om = f.G * m_tot;
  for (int s = 0; s < T; ++s)
    for (int t = 0; t < T; ++t) Om(s, t) /= std::sqrt(n[s] * n[t]);
  std::ofstream sum(a.out + "_summary.tsv");
  sum << "trait1\ttrait2\tgcov\tgcov_se\trg\trg_se\tecov\tecov_se\n";
  for (int s = 0; s < T; ++s)
    for (int t = s; t < T; ++t) {
      const int ag = vidx(s, t), ae = vh.p + vidx(s, t);
      const double sca = m_tot / std::sqrt(n[s] * n[t]);
      const double rg = Om(s, t) / std::sqrt(Om(s, s) * Om(t, t));
      double rgse = 0;
      if (s != t) {
        const int ix[3] = {vidx(s, t), vidx(s, s), vidx(t, t)};
        const double sc3[3] = {sca, m_tot / n[s], m_tot / n[t]};
        const double gr[3] = {1.0 / std::sqrt(Om(s, s) * Om(t, t)), -0.5 * rg / Om(s, s), -0.5 * rg / Om(t, t)};
        double v = 0;
        for (int u = 0; u < 3; ++u)
          for (int w2 = 0; w2 < 3; ++w2) v += gr[u] * sc3[u] * gr[w2] * sc3[w2] * f.cov_ml(ix[u], ix[w2]);
        rgse = std::sqrt(std::max(v, 0.0));
      }
      sum << s + 1 << "\t" << t + 1 << "\t" << Om(s, t) << "\t" << sca * std::sqrt(std::max(f.cov_ml(ag, ag), 0.0))
          << "\t" << rg << "\t" << rgse << "\t" << f.E(s, t) << "\t" << std::sqrt(std::max(f.cov_ml(ae, ae), 0.0)) << "\n";
    }
  auto write_matrix = [&](const std::string& path, const MatrixXd& M) {
    std::ofstream o(path);
    for (int s = 0; s < M.rows(); ++s) {
      for (int t = 0; t < M.cols(); ++t) o << (t ? "\t" : "") << M(s, t);
      o << "\n";
    }
  };
  write_matrix(a.out + "_gcov.tsv", Om);
  write_matrix(a.out + "_ecov.tsv", f.E);
  std::cerr << "total: " << secs(t_start) << " s; outputs " << a.out << "_summary.tsv, _gcov.tsv, _ecov.tsv\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "gcorreml_full_gpu error: " << e.what() << "\n";
  return 1;
}

}  // namespace gcorreml_full_gpu
#endif
