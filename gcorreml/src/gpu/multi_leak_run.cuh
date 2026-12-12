// Top layer, GPU over MPI ranks: the multi-trait leakage model of one cohort (fit_multi_leak_gpu.cuh). Reading, ranks and the
// pass as single_mcp_run.cuh (a copy of its reading part, edited): blocks dealt by cost, each rank reads only its blocks'
// kernels, the per-block pass results summed over the ranks (rank_pass.cuh); every trait of --sumstats is fitted jointly
// (one cohort, one panel); the kernels are uploaded once and only w changes from trait to trait.
// Components of the pass: F_0 (baseline), F_1..F_K (--annot-cols, fixed, no selection), the identity (E_s) and 1/lambda (T_s).
// Start: per trait the flat fit (v_s0, e_s) with v_s0 floored at --start-h2 as single_mcp_run; annotations 0;
// a = median_s(e_s) - 1; kappa, nu0, nu1 = 0 (or the --fix-* values); broadcast from rank 0.
// Outputs (rank 0): <out>_cohort.tsv (a, kappa, nu0, nu1 with sandwich SE, log-likelihood, iterations, mean LD score),
// <out>_traits.tsv (per trait h2, E_s, T_s with SE, and h2 (1 + kappa / mean LD score) as a separate column),
// <out>_annot.tsv (per trait and component: v, h2_k with SE, enrichment).
#ifndef GCORREML_MULTI_LEAK_RUN_CUH
#define GCORREML_MULTI_LEAK_RUN_CUH

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <mpi.h>
#include <numeric>
#include <sstream>
#include <thread>
#include "../omp_err.hpp"
#include "../eigen_bin.hpp"
#include "../fit_flat.hpp"
#include "fit_multi_leak_gpu.cuh"
#include "rank_pass.cuh"
#include "../io.hpp"
#include "../xkern.hpp"

namespace gcorreml {
namespace multi_leak_detail {

inline std::vector<std::string> split(const std::string& s, char sep = ',') {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string f; std::getline(ss, f, sep);) out.push_back(f);
  return out;
}
inline std::string stem(const std::string& p) {
  std::string f = p.substr(p.find_last_of('/') + 1);
  const std::size_t d = f.find('.');
  return d == std::string::npos ? f : f.substr(0, d);
}

}  // namespace multi_leak_detail

inline int run_multi_leak_ranks(int argc, char** argv, const std::string& program, MPI_Comm comm) try {
  using namespace multi_leak_detail;
  using clk = std::chrono::steady_clock;
  const auto t_start = clk::now();
  auto secs = [](clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); };
  std::string eigen_dir, snps, kernels, out = program;
  std::vector<std::string> sumstats, annot_cols;
  double thresh = 0.995;     // eigenpairs kept per block (as single_mcp_run)
  int threads = 0;
  double start_h2 = 0.15;    // flat start: h2 used when the flat fit gives v_0 <= 0 [PI: "起点当然是给0.15"]
  double kappa0 = 0, nu0_0 = 0, nu1_0 = 0;
  MultiLeakOpts mo;
  GpuPassOpts go;
  auto need = [&](int& i) -> std::string {
    if (++i >= argc) throw std::runtime_error("missing value after " + std::string(argv[i - 1]));
    return argv[i];
  };
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--eigen") eigen_dir = need(i);
    else if (k == "--snps") snps = need(i);
    else if (k == "--sumstats") sumstats = split(need(i));
    else if (k == "--kernels") kernels = need(i);
    else if (k == "--annot-cols") annot_cols = split(need(i));
    else if (k == "--out") out = need(i);
    else if (k == "--thresh") thresh = std::stod(need(i));
    else if (k == "--threads") threads = std::stoi(need(i));
    else if (k == "--maxit") mo.maxit = std::stoi(need(i));
    else if (k == "--newton-tol") mo.newton_tol = std::stod(need(i));
    else if (k == "--cd-sweeps") mo.cd_sweeps = std::stoi(need(i));
    else if (k == "--max-halvings") mo.max_halvings = std::stoi(need(i));
    else if (k == "--start-h2") start_h2 = std::stod(need(i));
    else if (k == "--fix-kappa") { kappa0 = std::stod(need(i)); mo.fix_kappa = true; }
    else if (k == "--fix-nu0") { nu0_0 = std::stod(need(i)); mo.fix_nu0 = true; }
    else if (k == "--fix-nu1") { nu1_0 = std::stod(need(i)); mo.fix_nu1 = true; }
    else if (k == "--gpu-mem-gb") go.gpu_mem_gb = std::stod(need(i));
    else if (k == "--streams") go.n_streams = std::stoi(need(i));
    else if (k == "--profile-pass") go.profile = true;
    else if (k == "--f16-exp") go.f16_exp = std::stoi(need(i));
    else throw std::runtime_error("unknown option " + k);
  }
  if (eigen_dir.empty() || snps.empty() || sumstats.empty() || kernels.empty() || annot_cols.empty())
    throw std::runtime_error("usage: " + program +
        " --eigen DIR --snps snp_table.tsv --sumstats t1,t2,... (one cohort) --kernels XK_DIR --annot-cols c1,c2,...\n"
        "        [--out prefix] [--thresh 0.995] [--threads n] [--maxit 100] [--newton-tol 1e-3] [--cd-sweeps 200]\n"
        "        [--max-halvings 10] [--start-h2 0.15] [--fix-kappa x] [--fix-nu0 x] [--fix-nu1 x]\n"
        "        [--gpu-mem-gb 24] [--streams 3] [--f16-exp 14] [--profile-pass]  (MPI: srun -n R, one GPU per rank)");
  if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency());
  int rank = 0, size = 1, lrank = 0;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  {
    MPI_Comm local;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    MPI_Comm_rank(local, &lrank);
    MPI_Comm_free(&local);
  }
  const bool root = rank == 0;
  std::ostringstream quiet;
  std::ostream& log = root ? static_cast<std::ostream&>(std::cerr) : static_cast<std::ostream&>(quiet);
  int ngpu = 0;
  if (cudaGetDeviceCount(&ngpu) != cudaSuccess || ngpu == 0) throw std::runtime_error("rank " + std::to_string(rank) + ": no GPU visible");
  go.device = lrank % ngpu;

  Panel panel = read_panel(snps, annot_cols);
  const int B = static_cast<int>(panel.blocks.size()), K = static_cast<int>(annot_cols.size());
  const int T = static_cast<int>(sumstats.size());
  std::vector<Sumstats> ss;
  for (int tr = 0; tr < T; ++tr) {
    ss.push_back(read_sumstats(sumstats[tr], panel));
    log << sumstats[tr] << ": matched " << ss[tr].matched << ", missing " << ss[tr].missing << " (z=0), median N "
        << ss[tr].n_median << "\n";
  }
  double m_tot = 0;
  Eigen::VectorXd Sk = Eigen::VectorXd::Zero(K + 1);
  for (int b = 0; b < B; ++b)
    for (std::size_t i = 0; i < panel.snp[b].size(); ++i) {
      m_tot += 1;
      for (int c = 0; c < K; ++c) Sk[1 + c] += panel.annot[b][i][c];
    }
  Sk[0] = m_tot;
  // blocks dealt to the ranks by cost (as single_mcp_run)
  std::vector<int> kk(B);
  for (int b = 0; b < B; ++b) {
    const std::string path = eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin";
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    kk[b] = read_eigen_head(in, path, thresh).k;
  }
  std::vector<int> owner(B), bord(B);
  std::iota(bord.begin(), bord.end(), 0);
  std::sort(bord.begin(), bord.end(), [&](int x, int y) { return kk[x] > kk[y]; });
  std::vector<double> load(size, 0.0);
  for (int b : bord) {
    const int r = static_cast<int>(std::min_element(load.begin(), load.end()) - load.begin());
    owner[b] = r;
    load[r] += std::pow(static_cast<double>(kk[b]), 3);
  }
  std::vector<int> lb;
  for (int b = 0; b < B; ++b) if (owner[b] == rank) lb.push_back(b);
  std::vector<AddBlock> blocks(B);
  std::vector<long> boff(B + 1, 0);
  for (int b = 0; b < B; ++b) boff[b + 1] = boff[b] + static_cast<long>(kk[b]) * (T + 1);
  std::vector<double> buf(boff[B], 0.0);
  if (buf.size() > static_cast<std::size_t>(INT_MAX)) throw std::runtime_error("(lambda, w) exceed one MPI message");
  std::vector<std::vector<int>> nbr_no(B);
  OmpErr oe;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int i = 0; i < static_cast<int>(lb.size()); ++i) oe.run([&] {
    const int b = lb[i];
    EigenBlock16 eb = read_eigen_block16(eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", thresh);
    if (eb.m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": eigen.bin rows " + std::to_string(eb.m) +
                               " != snp table rows " + std::to_string(panel.snp[b].size()));
    Eigen::MatrixXd z(eb.m, T);
    for (int tr = 0; tr < T; ++tr) for (int l = 0; l < eb.m; ++l) z(l, tr) = ss[tr].z[b][l];
    const Eigen::MatrixXd w = project16(eb, z);
    double* p = buf.data() + boff[b];
    for (int l = 0; l < eb.k; ++l) p[l] = eb.lam[l];
    for (int tr = 0; tr < T; ++tr) for (int l = 0; l < eb.k; ++l) p[eb.k * (1 + tr) + l] = w(l, tr);
    nbr_no[b] = read_xkern(kernels + "/block" + std::to_string(panel.blocks[b]) + ".xk.bin", panel.blocks[b], eb.k, K,
                           thresh, blocks[b]);
    make_packr(blocks[b]);
  });
  oe.rethrow();
  MPI_Allreduce(MPI_IN_PLACE, buf.data(), static_cast<int>(buf.size()), MPI_DOUBLE, MPI_SUM, comm);
  std::vector<Eigen::VectorXd> lam(B);
  std::vector<std::vector<Eigen::MatrixXd>> Wt(T, std::vector<Eigen::MatrixXd>(B));
  double sum_lam2 = 0;  // sum over blocks of tr(R^2) from the kept eigenvalues: the panel's total LD score
  for (int b = 0; b < B; ++b) {
    const double* p = buf.data() + boff[b];
    lam[b] = Eigen::Map<const Eigen::VectorXd>(p, kk[b]);
    sum_lam2 += lam[b].squaredNorm();
    for (int tr = 0; tr < T; ++tr) Wt[tr][b] = Eigen::Map<const Eigen::VectorXd>(p + static_cast<long>(kk[b]) * (1 + tr), kk[b]);
  }
  const double ell_bar = sum_lam2 / m_tot;
  std::vector<double>().swap(buf);
  {  // neighbour lists of every block (as single_mcp_run)
    std::vector<int> nl;
    for (int b : lb) {
      nl.push_back(b);
      nl.push_back(static_cast<int>(nbr_no[b].size()));
      nl.insert(nl.end(), nbr_no[b].begin(), nbr_no[b].end());
    }
    const int nn = static_cast<int>(nl.size());
    std::vector<int> cnt(size), dsp(size, 0);
    MPI_Allgather(&nn, 1, MPI_INT, cnt.data(), 1, MPI_INT, comm);
    for (int r = 1; r < size; ++r) dsp[r] = dsp[r - 1] + cnt[r - 1];
    std::vector<int> all(dsp[size - 1] + cnt[size - 1]);
    MPI_Allgatherv(nl.data(), nn, MPI_INT, all.data(), cnt.data(), dsp.data(), MPI_INT, comm);
    for (std::size_t q = 0; q < all.size();) {
      const int b = all[q], m = all[q + 1];
      nbr_no[b].assign(all.begin() + q + 2, all.begin() + q + 2 + m);
      q += 2 + m;
    }
  }
  std::vector<std::vector<int>> nbr(B);
  {
    std::map<int, int> at;
    for (int b = 0; b < B; ++b) at[panel.blocks[b]] = b;
    for (int b = 0; b < B; ++b)
      for (int v : nbr_no[b]) {
        const auto it = at.find(v);
        if (it == at.end()) throw std::runtime_error("block " + std::to_string(v) + " of the kernels is not in the snp table");
        nbr[b].push_back(it->second);
      }
  }
  log << "read+project+kernels: " << secs(t_start) << " s; " << size << " rank(s); mean LD score (kept eigenvalues) " << ell_bar
      << "\n";
  // this rank's blocks to its GPU, with the identity and 1/lambda as the diagonal components
  const int nb = static_cast<int>(lb.size());
  std::vector<AddBlock> myb(nb);
  for (int i = 0; i < nb; ++i) {
    myb[i] = std::move(blocks[lb[i]]);
    myb[i].w = Wt[0][lb[i]].col(0);
  }
  DiagComponents diag(2, std::vector<std::vector<float>>(nb));
  for (int i = 0; i < nb; ++i) {
    const Eigen::VectorXd& lm = lam[lb[i]];
    diag[0][i].assign(lm.size(), 1.0f);
    diag[1][i].resize(lm.size());
    for (int l = 0; l < lm.size(); ++l) diag[1][i][l] = static_cast<float>(1.0 / lm[l]);
  }
  RankPass dev(myb, lb, B, K, diag, go, comm);
  int cur_trait = -1;
  auto set_trait = [&](int s) {
    if (s == cur_trait) return;
    for (int i = 0; i < nb; ++i) myb[i].w = Wt[s][lb[i]].col(0);
    dev.set_w(myb);
    cur_trait = s;
  };
  // start: per trait the flat fit; a = median(e_s) - 1; kappa, nu0, nu1 as given (0 by default)
  const int nv = K + 1, P = T * nv + 4;
  Eigen::VectorXd psi0 = Eigen::VectorXd::Zero(P);
  std::vector<double> e0(T), nmed(T);
  for (int s = 0; s < T; ++s) {
    nmed[s] = ss[s].n_median;
    FlatFit flat = fit_flat(lam, Wt[s], 1, mo.maxit, 1e-8, threads);
    psi0[s * nv] = flat.G(0, 0) > 0 ? flat.G(0, 0) : start_h2 * nmed[s] / m_tot;
    e0[s] = flat.E(0, 0);
    log << "start " << stem(sumstats[s]) << ": flat h2 " << flat.G(0, 0) * m_tot / nmed[s] << ", intercept " << e0[s] << "\n";
  }
  std::vector<double> es = e0;
  std::nth_element(es.begin(), es.begin() + T / 2, es.end());
  psi0[T * nv] = es[T / 2] - 1.0;
  psi0[T * nv + 1] = kappa0;
  psi0[T * nv + 2] = nu0_0;
  psi0[T * nv + 3] = nu1_0;
  MPI_Bcast(psi0.data(), P, MPI_DOUBLE, 0, comm);
  const auto t1 = clk::now();
  MultiLeakFit fit = fit_multi_leak_gpu(dev, set_trait, T, K, B, Sk, m_tot, nbr, psi0, mo);
  log << "joint fit: " << secs(t1) << " s, " << fit.iters << " iterations, " << fit.passes << " trait passes; log-likelihood "
      << fit.ll << "\n";
  if (root) {
    const int ia = T * nv;
    auto se_of = [&](const Eigen::VectorXd& g) { return std::sqrt(std::max(g.dot(fit.cov * g), 0.0)); };
    auto unit = [&](int i) { Eigen::VectorXd g = Eigen::VectorXd::Zero(P); g[i] = 1; return g; };
    std::ofstream fc(out + "_cohort.tsv");
    fc << "n_traits\ta\ta_se\tkappa\tkappa_se\tnu0\tnu0_se\tnu1\tnu1_se\tloglik\titers\tpasses\tmean_ld_score\tfixed\n";
    fc << T << "\t" << fit.psi[ia] << "\t" << se_of(unit(ia)) << "\t" << fit.psi[ia + 1] << "\t" << se_of(unit(ia + 1)) << "\t"
       << fit.psi[ia + 2] << "\t" << se_of(unit(ia + 2)) << "\t" << fit.psi[ia + 3] << "\t" << se_of(unit(ia + 3)) << "\t"
       << fit.ll << "\t" << fit.iters << "\t" << fit.passes << "\t" << ell_bar << "\t"
       << (mo.fix_kappa ? "kappa " : "") << (mo.fix_nu0 ? "nu0 " : "") << (mo.fix_nu1 ? "nu1" : "") << "\n";
    std::ofstream ft(out + "_traits.tsv");
    ft << "trait\tN\th2\th2_se\tintercept\tintercept_se\tT\tT_se\tloglik\th2_deatt\th2_deatt_se\n";
    std::ofstream fa(out + "_annot.tsv");
    fa << "trait\tcomponent\tv\th2\th2_se\tenrichment\n";
    for (int s = 0; s < T; ++s) {
      const double n = nmed[s];
      Eigen::VectorXd gh = Eigen::VectorXd::Zero(P), gs = Eigen::VectorXd::Zero(P);
      double h2 = 0, sg = 0;
      for (int k = 0; k < nv; ++k) {
        gh[s * nv + k] = Sk[k] / n;
        gs[s * nv + k] = Sk[k] / m_tot;
        h2 += fit.psi[s * nv + k] * Sk[k] / n;
        sg += fit.psi[s * nv + k] * Sk[k] / m_tot;
      }
      const double kap = fit.psi[ia + 1], nu1 = fit.psi[ia + 3];
      Eigen::VectorXd ge = fit.psi[ia + 1] * gs; ge[ia] = 1; ge[ia + 1] = sg;
      Eigen::VectorXd gt = nu1 * gs; gt[ia + 2] = 1; gt[ia + 3] = sg;
      Eigen::VectorXd gd = (1 + kap / ell_bar) * gh; gd[ia + 1] = h2 / ell_bar;
      ft << stem(sumstats[s]) << "\t" << n << "\t" << h2 << "\t" << se_of(gh) << "\t" << 1 + fit.psi[ia] + kap * sg << "\t" << se_of(ge)
         << "\t" << fit.psi[ia + 2] + nu1 * sg << "\t" << se_of(gt) << "\t" << fit.ll_trait[s] << "\t" << h2 * (1 + kap / ell_bar)
         << "\t" << se_of(gd) << "\n";
      for (int k = 0; k < nv; ++k) {
        const double hk = fit.psi[s * nv + k] * Sk[k] / n;
        fa << stem(sumstats[s]) << "\t" << (k == 0 ? std::string("baseline") : annot_cols[k - 1]) << "\t" << fit.psi[s * nv + k]
           << "\t" << hk << "\t" << se_of(unit(s * nv + k) * (Sk[k] / n)) << "\t"
           << (k == 0 ? std::numeric_limits<double>::quiet_NaN() : (hk / h2) / (Sk[k] / m_tot)) << "\n";
      }
    }
  }
  log << "total: " << secs(t_start) << " s\n";
  return 0;
} catch (const std::exception& e) {
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  std::cerr << program << " error (rank " << rank << "): " << e.what() << "\n";
  return 1;
}

inline int run_multi_leak(int argc, char** argv, const std::string& program) {
  MPI_Init(&argc, &argv);
  const int rc = run_multi_leak_ranks(argc, argv, program, MPI_COMM_WORLD);
  if (rc != 0) MPI_Abort(MPI_COMM_WORLD, rc);
  MPI_Finalize();
  return 0;
}

}  // namespace gcorreml
#endif
