// Entry layer: gcorreml_full_mpi, the full cross-block LD fit over MPI ranks, one GPU per rank
// (fit_flat_full_mpi.cuh). A copy of run_full_gpu.cuh: the LD chains (chromosomes) are dealt to the ranks
// by cost (sum of k^3, largest first, to the least loaded rank); each rank reads, projects and builds only
// its chains and keeps them in its own memory; the block-diagonal start needs every block's whitened
// scores, which the ranks add up with one MPI_Allreduce. One code path for one node or many: only the
// sbatch/srun parameters differ. Rank 0 writes the outputs and the log.
// Original description: the flat joint REML of gcov and ecov with the full cross-block LD of a
// panel that stores the off-diagonal blocks H_<i>_<j>.bin: per chromosome the Markov completion of the
// stored band (fit_flat_full). Starting values: the block-diagonal flat fit (fit_flat).
// The stratified fit (--annot-cols) with cross-block LD is not implemented yet.
#ifndef GCORREML_RUN_FULL_MPI_CUH
#define GCORREML_RUN_FULL_MPI_CUH

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdint>
#include <numeric>
#include <iostream>
#include <sstream>
#include <thread>
#include "../omp_err.hpp"
#include "../band_panel.hpp"
#include "../eigen_bin.hpp"
#include "../fit_flat.hpp"
#include "../io.hpp"
#include "fit_flat_full_mpi.cuh"

namespace gcorreml_full_mpi {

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
        "usage: srun gcorreml_full_mpi --eigen DIR --snps snp_table.tsv --sumstats t1.ma,t2.ma[,...]\n"
        "        [--out prefix] [--thresh x] [--omega-dir DIR] [--threads n] [--ridge 0] [--maxit 60] [--tol 1e-6]\n"
        "        (one rank per GPU; a rank uses GPU (node-local rank mod GPUs on the node))");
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
  MPI_Comm comm = MPI_COMM_WORLD;
  int rank = 0, size = 1, lrank = 0;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  {
    MPI_Comm local;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    MPI_Comm_rank(local, &lrank);
    MPI_Comm_free(&local);
  }
  std::ostream& log = std::cerr;
  const bool root = rank == 0;
  Args a = parse(argc, argv);
  const int T = static_cast<int>(a.sumstats.size());
  if (a.threads <= 0) a.threads = std::max(1u, std::thread::hardware_concurrency());
  int ngpu = 0;
  gpu::check_cuda(cudaGetDeviceCount(&ngpu), "cudaGetDeviceCount");
  if (ngpu == 0) throw std::runtime_error("rank " + std::to_string(rank) + ": no GPU visible");
  a.device = lrank % ngpu;

  Panel panel = read_panel(a.snps, {});
  const int B = static_cast<int>(panel.blocks.size());
  std::vector<Sumstats> ss;
  VectorXd n(T);
  for (int t = 0; t < T; ++t) {
    ss.push_back(read_sumstats(a.sumstats[t], panel));
    n[t] = ss[t].n_median;
    if (root) log << a.sumstats[t] << ": matched " << ss[t].matched << ", missing " << ss[t].missing
                  << " (z=0), median N " << n[t] << "\n";
  }
  // eigen sizes of every block (headers only), the chains, and the deal of the chains to the ranks
  std::vector<int> kk(B);
  double m_tot = 0;
  for (int b = 0; b < B; ++b) {
    const std::string path = a.eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin";
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    kk[b] = read_eigen_head(in, path, a.thresh).k;
    m_tot += static_cast<double>(panel.snp[b].size());
  }
  const std::vector<LdChain> layout = ld_chain_layout(a.eigen_dir, panel.blocks, kk);
  const int NC = static_cast<int>(layout.size());
  std::vector<double> cost(NC, 0.0);
  for (int c = 0; c < NC; ++c)
    for (int kb : layout[c].k) cost[c] += std::pow(static_cast<double>(kb), 3);
  std::vector<int> order(NC);
  for (int c = 0; c < NC; ++c) order[c] = c;
  std::sort(order.begin(), order.end(), [&](int x, int y) { return cost[x] > cost[y]; });
  std::vector<int> owner(NC);
  std::vector<double> load(size, 0.0);
  for (int c : order) {
    const int r = static_cast<int>(std::min_element(load.begin(), load.end()) - load.begin());
    owner[c] = r;
    load[r] += cost[c];
  }
  std::vector<char> mine(NC, 0), mine_block(B, 0);
  for (int c = 0; c < NC; ++c)
    if (owner[c] == rank) {
      mine[c] = 1;
      for (int bi : layout[c].idx) mine_block[bi] = 1;
    }
  // whitened projections of this rank's blocks; every block's (lam, W) added up over the ranks
  std::vector<long> boff(B + 1, 0);
  for (int b = 0; b < B; ++b) boff[b + 1] = boff[b] + static_cast<long>(kk[b]) * (T + 1);
  std::vector<double> buf(boff[B], 0.0);
  OmpErr oe;
#pragma omp parallel for schedule(dynamic) num_threads(a.threads)
  for (int b = 0; b < B; ++b) oe.run([&] {
    if (!mine_block[b]) return;
    EigenBlock16 eb = read_eigen_block16(a.eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", a.thresh);
    if (eb.m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": eigen.bin rows " +
                               std::to_string(eb.m) + " != snp table rows " + std::to_string(panel.snp[b].size()));
    MatrixXd Z(eb.m, T);
    for (int t = 0; t < T; ++t)
      for (int i = 0; i < eb.m; ++i) Z(i, t) = ss[t].z[b][i];
    const MatrixXd w = project16(eb, Z);
    double* p = buf.data() + boff[b];
    for (int i = 0; i < eb.k; ++i) p[i] = eb.lam[i];
    for (int t = 0; t < T; ++t)
      for (int i = 0; i < eb.k; ++i) p[eb.k * (1 + t) + i] = w(i, t);
  });
  oe.rethrow();
  MPI_Allreduce(MPI_IN_PLACE, buf.data(), static_cast<int>(std::min<long>(buf.size(), INT32_MAX)), MPI_DOUBLE,
                MPI_SUM, comm);
  if (buf.size() > static_cast<std::size_t>(INT32_MAX)) throw std::runtime_error("whitened scores exceed one MPI message");
  std::vector<VectorXd> lam(B);
  std::vector<MatrixXd> W(B);
  for (int b = 0; b < B; ++b) {
    const double* p = buf.data() + boff[b];
    lam[b] = Eigen::Map<const VectorXd>(p, kk[b]);
    W[b] = Eigen::Map<const MatrixXd>(p + kk[b], kk[b], T);
  }
  std::vector<double>().swap(buf);
  if (root) log << "read+project: " << secs(t_start) << " s; " << size << " rank(s), " << NC << " LD chain(s)\n";
  // this rank's chains: Markov precision (FP16 storage), x = Om w
  const auto t_ld = clk::now();
  std::vector<LdChain> chains = read_ld_chains(a.eigen_dir, a.omega_dir.empty() ? a.eigen_dir : a.omega_dir, panel.blocks, kk, a.thresh, a.ridge, a.threads, mine);
  std::vector<FullChain> fc;
  long K = 0;
  for (int c = 0; c < NC; ++c) {
    if (!mine[c]) continue;
    LdChain& ch = chains[c];
    FullChain f;
    f.lam.resize(ch.Om.dim());
    MatrixXf w(ch.Om.dim(), T);
    for (std::size_t i = 0; i < ch.idx.size(); ++i) {
      f.lam.segment(ch.Om.off[i], ch.k[i]) = lam[ch.idx[i]].cast<float>();
      w.middleRows(ch.Om.off[i], ch.k[i]) = W[ch.idx[i]].cast<float>();
    }
    f.X = band_symv(ch.Om, w);
    K += ch.Om.dim();
    f.Om = std::move(ch.Om);
    fc.push_back(std::move(f));
  }
  const double t_ld_s = secs(t_ld);
  for (int r = 0; r < size; ++r) {
    if (r == rank)
      std::cerr << "rank " << rank << " (GPU " << a.device << "): " << fc.size() << " chain(s), " << K
                << " eigenpairs, cost share " << load[rank] / std::accumulate(load.begin(), load.end(), 0.0)
                << ", LD chains " << t_ld_s << " s\n";
    MPI_Barrier(comm);
  }

  const auto t0 = clk::now();
  FlatFit start = fit_flat(lam, W, T, a.maxit, a.tol, a.threads);
  if (root) log << "start (block-diagonal flat fit): " << secs(t0) << " s, " << start.iters << " iterations\n";
  const auto t1 = clk::now();
  gpu::Ctx ctx(a.device);
  FlatFullFit f = gpu::fit_flat_full_mpi(ctx, fc, start.G, start.E, a.maxit, a.tol, comm);
  if (root) log << "full fit: " << secs(t1) << " s (" << f.iters << " iterations), log-likelihood " << f.ll << "\n";
  if (!root) return 0;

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
  std::cerr << "gcorreml_full_mpi error: " << e.what() << "\n";
  return 1;
}

}  // namespace gcorreml_full_mpi
#endif
