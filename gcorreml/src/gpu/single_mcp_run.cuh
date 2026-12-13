// Top layer, GPU over MPI ranks, shared by the single-trait MCP entries (main_single_mcp*_gpu.cu): reading (panel, every
// trait's z, eigen files once for all traits, the cross-block kernels), the pass, the fit (fit_mcp_gpu.cuh), the outputs.
// Ranks (as run_full_mpi.cuh): the blocks are dealt by cost (sum of k^3, largest first, to the least loaded rank); a rank
// reads, projects and holds only its blocks' kernels, on its GPU (node-local rank mod GPUs on the node); the per-block
// pass results are summed over the ranks (rank_pass.cuh); (lambda, w) of every block and tr F_0 are summed once after
// reading; theta0 is broadcast from rank 0; every rank runs the same driver; rank 0 writes the log and the outputs.
// One code path for one rank or many (srun -n R).
// A model is stated by its entry file only (SingleMcpModel): its diagonal components (each a function of the block's
// kept eigenvalue lambda_l giving D_l: lambda -> 1 is the identity, its parameter the intercept e; lambda -> 1 / lambda
// gives tau2 / lambda), their rows of the parameter table, the start, and its options. The kernels F_0 (baseline) and F_1..F_K (annotations, MCP) are
// common to every model. --sumstats takes a comma list: kernels read and uploaded once, traits fitted one after
// another, each writing <out>_<file stem>_summary.tsv / _components.tsv (one file: <out>_summary.tsv).
// Summary columns: h2 h2_se intercept intercept_se loglik objective iters passes n_selected lambda gamma c_min
// threshold lambda_cond cbh_rounds, then <name> <name>_se for every diagonal parameter other than the intercept
// (a fixed parameter: its value, SE NA). Annotations are used as given [PI: no checks].
#ifndef GCORREML_SINGLE_MCP_RUN_CUH
#define GCORREML_SINGLE_MCP_RUN_CUH

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <fstream>
#include <cuda_runtime.h>
#include <mpi.h>
#include <numeric>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <thread>
#include "../omp_err.hpp"
#include "../eigen_bin.hpp"
#include "../fit_flat.hpp"
#include "fit_mcp_gpu.cuh"
#include "rank_pass.cuh"
#include "block_e_profile.cuh"
#include "../io.hpp"
#include "../xkern.hpp"

namespace gcorreml {

// what a model's start sees
struct StartInput {
  const std::vector<AddBlock>& blocks;
  const std::vector<VectorXd>& lam;
  const std::vector<MatrixXd>& W;
  double m_tot = 0, n = 0;
  int K = 0, threads = 1, maxit = 100;
  const std::map<std::string, double>& opt;  // the model's options (name -> value; absent: not given)
  double trF0 = 0;                              // tr F_0 over all blocks (sum of r_l^2)
  double start_h2 = 0.15;                       // flat start: h2 used when the flat fit gives v_0 <= 0 [PI: "起点当然是给0.15"]
};

// the start of a model: theta0 (all K + 1 + J parameters), the rows of its diagonal parameters, `pre` (see fit_mcp_gpu)
struct ModelStart {
  VectorXd theta0;
  std::vector<ParamSpec> diag_spec;
  std::vector<int> pre;
  std::string note;  // printed with the start
};

// a diagonal component of a model: D_l = d(lambda_l); intercept: its parameter is written as the summary's intercept
// D of a block from its kept eigenvalues lam, its size p (SNPs, the trace of its LD) and the model's options
using BlockDiag = std::function<std::vector<float>(const VectorXd& lam, int p, const std::map<std::string, double>& opt)>;
struct DiagComponent {
  BlockDiag d;
  bool intercept = false;
};
// a component D_l = f(lambda_l), the same function in every block
inline DiagComponent elementwise(std::function<double(double)> f, bool intercept = false) {
  return {[f](const VectorXd& lam, int, const std::map<std::string, double>&) {
            std::vector<float> d(lam.size());
            for (int l = 0; l < lam.size(); ++l) d[l] = static_cast<float>(f(lam[l]));
            return d;
          },
          intercept};
}
// derived quantities of a model: name, value, sandwich SE (from theta and its covariance; K annotations)
struct Derived { std::string name; double value, se; };

struct SingleMcpModel {
  std::string program;
  std::vector<DiagComponent> diag;                  // in parameter order
  std::vector<std::pair<std::string, std::string>> options;  // its own options: name, usage text
  std::function<ModelStart(const StartInput&)> start;
  // optional: extra summary columns, and one audit line per block (<out>_blocks.tsv, header block_header)
  std::function<std::vector<Derived>(const VectorXd& theta, const MatrixXd& cov, int K)> derived;
  std::string block_header;
  std::function<std::string(const VectorXd& lam, int p, const std::map<std::string, double>& opt)> block_info;
  // optional: the block's eigenvalues used by the model in place of the stored ones (lam: stored, kept; p: SNPs)
  std::function<VectorXd(const VectorXd& lam, int p, const std::map<std::string, double>& opt)> lam_adjust;
};

namespace single_mcp_detail {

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
inline std::string mem_now() {
  std::ifstream f("/proc/self/status");
  double rss = 0, hwm = 0;
  for (std::string l; std::getline(f, l);) {
    if (l.rfind("VmRSS:", 0) == 0) rss = std::stod(l.substr(6)) / 1048576.0;
    if (l.rfind("VmHWM:", 0) == 0) hwm = std::stod(l.substr(6)) / 1048576.0;
  }
  std::ostringstream o;
  o << "memory: resident " << rss << " GB, peak " << hwm << " GB";
  return o.str();
}

}  // namespace single_mcp_detail

// the per-block intercept profile: one line per block and a summary on the log.
// noise_fit: the model's diagonal share of E w'w at the fit (sum_j theta_j sum_l D_j,l); signal_mom = w'w - noise_fit;
// maxchi2: the block's largest z^2; dll2 = 2 (ll_b(e_b) - ll_b(e)). Summary: mean and variance of e_b over the blocks,
// the mean squared SE (the variance expected from sampling alone), their difference (the excess, between-block
// variance), sum dll2 (B extra parameters), the correlation of e_b with signal_mom / k.
inline void write_block_e(const std::string& path, const BlockEProfile& pr, const Panel& panel, const Sumstats& ss,
                          const std::vector<VectorXd>& lam, const std::vector<MatrixXd>& W, const SingleMcpModel& model,
                          const std::map<std::string, double>& opt, const VectorXd& theta, int K, std::ostream& log) {
  const int B = static_cast<int>(lam.size()), J = static_cast<int>(model.diag.size());
  std::ofstream f(path);
  f << "block\tp\tk\twtw\tnoise_fit\tsignal_mom\tmaxchi2\te_b\te_b_se\tll_e\tll_eb\tdll2\thalvings\n";
  f << std::setprecision(10);
  double se2 = 0, sdll = 0, n = 0;
  std::vector<double> x, y;
  for (int b = 0; b < B; ++b) {
    const int p = static_cast<int>(panel.snp[b].size()), k = static_cast<int>(lam[b].size());
    double noise = 0;
    for (int j = 0; j < J; ++j) {
      const std::vector<float> d = model.diag[j].d(lam[b], p, opt);
      double sd = 0;
      for (float v : d) sd += v;
      noise += theta[K + 1 + j] * sd;
    }
    const double wtw = W[b].col(0).squaredNorm();
    double mx = 0;
    for (double z : ss.z[b]) mx = std::max(mx, z * z);
    const double dll2 = 2.0 * (pr.ll[b] - pr.ll0[b]);
    f << panel.blocks[b] << "\t" << p << "\t" << k << "\t" << wtw << "\t" << noise << "\t" << wtw - noise << "\t" << mx
      << "\t" << pr.e[b] << "\t" << pr.se[b] << "\t" << pr.ll0[b] << "\t" << pr.ll[b] << "\t" << dll2 << "\t"
      << pr.halvings[b] << "\n";
    if (std::isfinite(pr.se[b])) {
      se2 += pr.se[b] * pr.se[b]; sdll += dll2; n += 1;
      x.push_back(pr.e[b]); y.push_back((wtw - noise) / k);
    }
  }
  const double mx_ = std::accumulate(x.begin(), x.end(), 0.0) / n, my = std::accumulate(y.begin(), y.end(), 0.0) / n;
  double vx = 0, vy = 0, cxy = 0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    vx += (x[i] - mx_) * (x[i] - mx_); vy += (y[i] - my) * (y[i] - my); cxy += (x[i] - mx_) * (y[i] - my);
  }
  vx /= n - 1;
  log << "per-block intercept: " << n << " blocks; mean e_b " << mx_ << ", var e_b " << vx << ", mean SE^2 " << se2 / n
      << ", excess (between-block) variance " << vx - se2 / n << "; sum 2 dll " << sdll << " on " << n
      << " parameters; cor(e_b, signal_mom / k) " << cxy / std::sqrt(vx * (n - 1) * vy) << "\n";
}

inline int run_single_mcp_ranks(int argc, char** argv, const SingleMcpModel& model, MPI_Comm comm) try {
  using namespace single_mcp_detail;
  using clk = std::chrono::steady_clock;
  const auto t_start = clk::now();
  auto secs = [](clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); };
  // options
  std::string eigen_dir, snps, kernels, out = model.program;
  std::vector<std::string> sumstats, annot_cols;
  double thresh = 0.995;  // eigenpairs kept per block [PI: "那我们默认0.995"]; 0 keeps every stored eigenpair
  int threads = 0;
  double start_h2 = 0.15;  // flat start: h2 used when the flat fit gives v_0 <= 0
  McpOpts ao;
  GpuPassOpts go;
  BlockEOpts beo;
  int block_e_passes = 0;  // per-block intercept profile after the fit (block_e_profile.cuh); 0: not run
  std::map<std::string, double> opt;
  auto need = [&](int& i) -> std::string {
    if (++i >= argc) throw std::runtime_error("missing value after " + std::string(argv[i - 1]));
    return argv[i];
  };
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    bool own = false;
    for (const auto& mo : model.options) if (k == mo.first) { opt[k] = std::stod(need(i)); own = true; }
    if (own) continue;
    if (k == "--eigen") eigen_dir = need(i);
    else if (k == "--snps") snps = need(i);
    else if (k == "--sumstats") sumstats = split(need(i));
    else if (k == "--kernels") kernels = need(i);
    else if (k == "--annot-cols") annot_cols = split(need(i));
    else if (k == "--out") out = need(i);
    else if (k == "--thresh") thresh = std::stod(need(i));
    else if (k == "--threads") threads = std::stoi(need(i));
    else if (k == "--maxit") ao.maxit = std::stoi(need(i));
    else if (k == "--newton-tol") ao.newton_tol = std::stod(need(i));
    else if (k == "--start-h2") start_h2 = std::stod(need(i));
    else if (k == "--mcp-gamma") ao.gamma = std::stod(need(i));
    else if (k == "--threshold") ao.threshold = need(i);
    else if (k == "--alpha") ao.alpha = std::stod(need(i));
    else if (k == "--cbh-rounds") ao.cbh_rounds = std::stoi(need(i));
    else if (k == "--cd-sweeps") ao.cd_sweeps = std::stoi(need(i));
    else if (k == "--step-init") ao.step_init = std::stod(need(i));
    else if (k == "--step-min") ao.step_min = std::stod(need(i));
    else if (k == "--step-max") ao.step_max = std::stod(need(i));
    else if (k == "--gpu-mem-gb") go.gpu_mem_gb = std::stod(need(i));
    else if (k == "--streams") go.n_streams = std::stoi(need(i));
    else if (k == "--profile-pass") go.profile = true;
    else if (k == "--f16-exp") go.f16_exp = std::stoi(need(i));
    else if (k == "--block-e-passes") block_e_passes = std::stoi(need(i));
    else if (k == "--block-e-floor") beo.floor = std::stod(need(i));
    else if (k == "--block-e-tol") beo.tol = std::stod(need(i));
    else throw std::runtime_error("unknown option " + k);
  }
  if (eigen_dir.empty() || snps.empty() || sumstats.empty() || kernels.empty() || annot_cols.empty()) {
    std::string u = "usage: " + model.program +
        " --eigen DIR --snps snp_table.tsv --sumstats t1.ma[,t2.ma,...] --kernels XK_DIR --annot-cols c1,c2,...\n"
        "        [--out prefix] [--thresh 0.995 (0: all stored)] [--threads n] [--maxit 100] [--newton-tol 1e-3]\n"
        "        [--start-h2 0.15 (start h2 when the flat fit gives v_0 <= 0)]\n"
        "        [--threshold by|bh|bonferroni|universal] [--alpha 0.1] [--mcp-gamma 2] [--cbh-rounds 10]\n"
        "        [--cd-sweeps 200] [--step-init 1] [--step-min 0.1] [--step-max 1]\n"
        "        [--gpu-mem-gb 24] [--streams 3] [--f16-exp 14] [--profile-pass]\n"
        "        [--block-e-passes 0 (per-block intercept profile after the fit; 8 is enough)] [--block-e-floor 1e-3]\n"
        "        [--block-e-tol 1e-4]\n"
        "        (MPI: srun -n R, one GPU per rank: node-local rank mod GPUs on the node)";
    for (const auto& mo : model.options) u += "\n        " + mo.second;
    throw std::runtime_error(u);
  }
  if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency());
  ao.threads = threads;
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
  const int T = static_cast<int>(sumstats.size()), J = static_cast<int>(model.diag.size());
  log << "read_panel: " << mem_now() << "\n";
  std::vector<Sumstats> ss;
  for (int tr = 0; tr < T; ++tr) {
    ss.push_back(read_sumstats(sumstats[tr], panel));
    log << sumstats[tr] << ": matched " << ss[tr].matched << ", missing " << ss[tr].missing << " (z=0), median N "
              << ss[tr].n_median << "\n";
  }
  double m_tot = 0;
  VectorXd sumA = VectorXd::Zero(K);
  for (int b = 0; b < B; ++b)
    for (std::size_t i = 0; i < panel.snp[b].size(); ++i) {
      m_tot += 1;
      for (int c = 0; c < K; ++c) sumA[c] += panel.annot[b][i][c];
    }
  // the blocks dealt to the ranks by cost (sum of k^3, largest first, to the least loaded rank)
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
  std::vector<int> lb;  // this rank's blocks
  for (int b = 0; b < B; ++b) if (owner[b] == rank) lb.push_back(b);
  // this rank's blocks: eigen files, projections, kernels; (lambda, w of every trait) of every block and tr F_0 summed
  // over the ranks
  std::vector<AddBlock> blocks(B);
  std::vector<long> boff(B + 1, 0);
  for (int b = 0; b < B; ++b) boff[b + 1] = boff[b] + static_cast<long>(kk[b]) * (T + 1);
  std::vector<double> buf(boff[B] + 2, 0.0);  // the last two entries: tr F_0, the log-Jacobian of lam_adjust
  if (buf.size() > static_cast<std::size_t>(INT_MAX)) throw std::runtime_error("(lambda, w) exceed one MPI message");
  std::vector<std::vector<int>> nbr_no(B);
  std::vector<double> trf(B, 0.0), ljac(B, 0.0);
  OmpErr oe;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int i = 0; i < static_cast<int>(lb.size()); ++i) oe.run([&] {
    const int b = lb[i];
    EigenBlock16 eb = read_eigen_block16(eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", thresh);
    if (eb.m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": eigen.bin rows " + std::to_string(eb.m) +
                               " != snp table rows " + std::to_string(panel.snp[b].size()));
    MatrixXd z(eb.m, T);
    for (int tr = 0; tr < T; ++tr) for (int l = 0; l < eb.m; ++l) z(l, tr) = ss[tr].z[b][l];
    const MatrixXd w = project16(eb, z);
    nbr_no[b] = read_xkern(kernels + "/block" + std::to_string(panel.blocks[b]) + ".xk.bin", panel.blocks[b], eb.k, K,
                           thresh, blocks[b]);
    make_packr(blocks[b]);
    // the model's eigenvalues (default: as stored); lambda -> lambda' rescales w by sqrt(lambda / lambda') and the
    // kernels by s = sqrt(lambda' / lambda) on both sides
    VectorXd lam_b = eb.lam;
    if (model.lam_adjust) {
      const VectorXd la = model.lam_adjust(lam_b, eb.m, opt);
      const VectorXd sc = (la.array() / lam_b.array()).sqrt();
      scale_kernels(blocks[b], sc);
      lam_b = la;
      ljac[b] = 0.5 * (eb.lam.array() / la.array()).log().sum();  // w' = w sqrt(lambda / lambda'): log |dw'/dw|
    }
    double* p = buf.data() + boff[b];
    for (int l = 0; l < eb.k; ++l) p[l] = lam_b[l];
    for (int tr = 0; tr < T; ++tr)
      for (int l = 0; l < eb.k; ++l) p[eb.k * (1 + tr) + l] = w(l, tr) * std::sqrt(eb.lam[l] / lam_b[l]);
    for (float rl : blocks[b].r) trf[b] += static_cast<double>(rl) * rl;
  });
  oe.rethrow();
  for (int b : lb) { buf[boff[B]] += trf[b]; buf[boff[B] + 1] += ljac[b]; }
  MPI_Allreduce(MPI_IN_PLACE, buf.data(), static_cast<int>(buf.size()), MPI_DOUBLE, MPI_SUM, comm);
  const double trF0 = buf[boff[B]];
  const double log_jac = buf[boff[B] + 1];  // loglik of the stored-eigenvalue w = loglik + log_jac (0 without lam_adjust)
  std::vector<VectorXd> lam(B);
  std::vector<std::vector<MatrixXd>> Wt(T, std::vector<MatrixXd>(B));
  for (int b = 0; b < B; ++b) {
    const double* p = buf.data() + boff[b];
    lam[b] = Eigen::Map<const VectorXd>(p, kk[b]);
    for (int tr = 0; tr < T; ++tr) Wt[tr][b] = Eigen::Map<const VectorXd>(p + static_cast<long>(kk[b]) * (1 + tr), kk[b]);
  }
  std::vector<double>().swap(buf);
  {  // the neighbour lists of every block, from the kernel files of its rank: [b, n, n neighbours] per block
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
  log << "read+project+kernels: " << secs(t_start) << " s; " << size << " rank(s)\n";
  // this rank's blocks to its GPU, with the model's diagonal components
  const int nb = static_cast<int>(lb.size());
  std::vector<AddBlock> myb(nb);
  for (int i = 0; i < nb; ++i) {
    myb[i] = std::move(blocks[lb[i]]);
    myb[i].w = Wt[0][lb[i]].col(0);  // the block's size k for the device (w is set again per trait)
  }
  DiagComponents diag(J, std::vector<std::vector<float>>(nb));
  for (int j = 0; j < J; ++j)
    for (int i = 0; i < nb; ++i) {
      const int b = lb[i];
      diag[j][i] = model.diag[j].d(lam[b], static_cast<int>(panel.snp[b].size()), opt);
    }
  if (root && model.block_info) {  // the per-block audit of the model's diagonal components
    std::ofstream fb(out + "_blocks.tsv");
    fb << "block\tp\tk\t" << model.block_header << "\n";
    for (int b = 0; b < B; ++b)
      fb << panel.blocks[b] << "\t" << panel.snp[b].size() << "\t" << lam[b].size() << "\t"
         << model.block_info(lam[b], static_cast<int>(panel.snp[b].size()), opt) << "\n";
  }
  const auto tg = clk::now();
  RankPass dev(myb, lb, B, K, diag, go, comm);
  const double ltot = std::accumulate(load.begin(), load.end(), 0.0);
  for (int r = 0; r < size; ++r) {
    if (r == rank)
      std::cerr << "rank " << rank << " (GPU " << go.device << "): " << nb << " of " << B << " blocks, cost share "
                << load[rank] / ltot << "; device: " << dev.n_resident() << " resident, kernels " << dev.kernel_gb()
                << " GB, workspace " << dev.workspace_gb() << " GB, " << go.n_streams << " streams; upload " << secs(tg)
                << " s; " << mem_now() << "\n";
    MPI_Barrier(comm);
  }
  const int np = K + 1 + J;
  for (int tr = 0; tr < T; ++tr) {
    const std::string outp = T == 1 ? out : out + "_" + stem(sumstats[tr]);
    const double n = ss[tr].n_median;
    const std::vector<MatrixXd>& W = Wt[tr];
    for (int b = 0; b < B; ++b) blocks[b].w = W[b].col(0);
    for (int i = 0; i < nb; ++i) myb[i].w = W[lb[i]].col(0);
    dev.set_w(myb);
    log << "== trait " << sumstats[tr] << "\n";
    const auto t0 = clk::now();
    StartInput si{blocks, lam, W, m_tot, n, K, threads, ao.maxit, opt, trF0, start_h2};
    ModelStart st = model.start(si);
    MPI_Bcast(st.theta0.data(), static_cast<int>(st.theta0.size()), MPI_DOUBLE, 0, comm);  // the same start everywhere
    log << st.note << " (" << secs(t0) << " s)\n";
    // the parameter table: baseline, the K annotations (MCP), then the model's diagonal parameters
    std::vector<ParamSpec> spec(np);
    spec[0].name = "baseline"; spec[0].role = ParamSpec::BASELINE;
    for (int c = 0; c < K; ++c) { spec[1 + c].name = annot_cols[c]; spec[1 + c].role = ParamSpec::ANNOT; spec[1 + c].penalised = true; }
    for (int j = 0; j < J; ++j) spec[K + 1 + j] = st.diag_spec[j];
    int ie = -1;  // the intercept
    for (int j = 0; j < J; ++j) if (model.diag[j].intercept) ie = K + 1 + j;
    const auto t1 = clk::now();
    McpFit fit;
    try {
      fit = fit_mcp_gpu(blocks, nbr, spec, st.theta0, st.pre, ao, dev);
    } catch (const std::exception& ex) {
      throw std::runtime_error(sumstats[tr] + ": " + ex.what());
    }
    int nsel = 0;
    for (char c : fit.selected) nsel += c;
    log << "after fit: " << mem_now() << "\n";
    log << "MCP fit: " << secs(t1) << " s (" << fit.pre_steps << " start steps, " << fit.iters << " steps, " << fit.passes
              << " passes over the data), " << nsel << " of " << K << " annotations selected; lambda " << fit.lambda << ", gamma "
              << fit.gamma << ", c_min " << fit.c_min << ", threshold " << ao.threshold << ", standard error conditional"
              << "; conditional BH cutoff " << fit.lambda_c << " after " << fit.cbh_rounds << " refits (passes per fit:";
    for (int r : fit.round_passes) log << " " << r;
    log << "; " << fit.pass_secs << " s in the passes); log-likelihood " << fit.ll;
    for (int j = 0; j < J; ++j) log << "; " << spec[K + 1 + j].name << " " << fit.theta[K + 1 + j];
    log << "\n";
    // derived: h2, intercept, h2_baseline, h2_1..h2_K, then every diagonal parameter (linear in theta)
    auto derive = [&](const VectorXd& th) {
      VectorXd d(K + 3 + J);
      d[2] = th[0] * m_tot / n;
      double h2 = d[2];
      for (int c = 0; c < K; ++c) { d[3 + c] = th[1 + c] * sumA[c] / n; h2 += d[3 + c]; }
      d[0] = h2;
      d[1] = ie >= 0 ? th[ie] : 1.0;
      for (int j = 0; j < J; ++j) d[K + 3 + j] = th[K + 1 + j];
      return d;
    };
    const VectorXd hat = derive(fit.theta);
    VectorXd sums(K + 1);
    sums[0] = m_tot;
    sums.tail(K) = sumA;
    const VectorXd th_alloc = allocate_baseline(fit.theta, fit.score, fit.info, sums, spec);
    const VectorXd hat_alloc = derive(th_alloc);
    log << "baseline allocation: baseline h2 " << hat[2] << " -> " << hat_alloc[2] << " ("
              << 100.0 * (1 - hat_alloc[2] / hat[2]) << "% moved to the annotations; total h2 held)\n";
    MatrixXd D(K + 3 + J, np);
    for (int i = 0; i < np; ++i) D.col(i) = derive(VectorXd::Unit(np, i));
    const VectorXd se = (D * fit.cov * D.transpose()).diagonal().cwiseMax(0.0).cwiseSqrt();
    auto se_or_na = [&](int param, int drow) {
      std::ostringstream o;
      if (param < 0 || spec[param].fixed) o << "NA"; else o << se[drow];
      return o.str();
    };
    if (root) {
    std::ofstream sum(outp + "_summary.tsv");
    sum << "h2\th2_se\tintercept\tintercept_se\tloglik\tobjective\titers\tpasses\tn_selected\tlambda\tgamma\tc_min\tthreshold\tlambda_cond\tcbh_rounds";
    for (int j = 0; j < J; ++j) if (K + 1 + j != ie) sum << "\t" << spec[K + 1 + j].name << "\t" << spec[K + 1 + j].name << "_se";
    std::vector<Derived> dv;
    if (model.derived) dv = model.derived(fit.theta, fit.cov, K);
    for (const Derived& x : dv) sum << "\t" << x.name << "\t" << x.name << "_se";
    sum << "\tloglik_w";
    sum << std::setprecision(12);
    sum << "\n" << hat[0] << "\t" << se[0] << "\t" << hat[1] << "\t" << se_or_na(ie, 1) << "\t" << fit.ll << "\t" << fit.obj
        << "\t" << fit.iters << "\t" << fit.passes << "\t" << nsel << "\t" << fit.lambda << "\t" << fit.gamma << "\t"
        << fit.c_min << "\t" << ao.threshold << "\t" << fit.lambda_c << "\t" << fit.cbh_rounds;
    for (int j = 0; j < J; ++j)
      if (K + 1 + j != ie) sum << "\t" << hat[K + 3 + j] << "\t" << se_or_na(K + 1 + j, K + 3 + j);
    for (const Derived& x : dv) sum << "\t" << x.value << "\t" << x.se;
    sum << "\t" << fit.ll + log_jac << "\n";
    std::ofstream co(outp + "_components.tsv");
    co << "component\tsigma2\tv\th2\th2_se\tselected\tscale_conditional\tscale_marginal\tsigma2_alloc\th2_alloc\tz0\tzc\n";
    co << "baseline\t" << fit.theta[0] / n << "\t" << fit.theta[0] << "\t" << hat[2] << "\t" << se[2] << "\tNA"
       << "\tNA\tNA\t" << th_alloc[0] / n << "\t" << hat_alloc[2] << "\tNA\tNA\n";
    for (int c = 0; c < K; ++c) {
      co << annot_cols[c] << "\t" << fit.theta[1 + c] / n << "\t" << fit.theta[1 + c] << "\t" << hat[3 + c] << "\t";
      if (fit.selected[c]) co << se[3 + c]; else co << "NA";
      co << "\t" << int(fit.selected[c]) << "\t" << fit.se_cond[c] << "\t" << fit.se_marg[c] << "\t"
         << th_alloc[1 + c] / n << "\t" << hat_alloc[3 + c] << "\t" << fit.z0[c] << "\t";
      if (fit.zc.size() == K) co << fit.zc[c]; else co << "NA";
      co << "\n";
    }
    }
    if (block_e_passes > 0) {  // per-block intercept at the fitted signal (diagnostic of locus-specific inflation)
      if (ie < 0) throw std::runtime_error("--block-e-passes: the model has no intercept");
      const auto tb = clk::now();
      beo.passes = block_e_passes;
      const BlockEProfile pr = block_e_profile(dev, fit.theta, ie, ie - (K + 1), diag[ie - (K + 1)], lb, B, beo);
      if (root) write_block_e(outp + "_block_e.tsv", pr, panel, ss[tr], lam, W, model, opt, fit.theta, K, log);
      log << "per-block intercept profile: " << pr.passes << " passes, " << secs(tb) << " s; output " << outp
          << "_block_e.tsv\n";
    }
    log << "trait done: " << secs(t0) << " s; outputs " << outp << "_summary.tsv, _components.tsv\n";
  }
  log << "total: " << secs(t_start) << " s\n";
  return 0;
} catch (const std::exception& e) {
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  std::cerr << model.program << " error (rank " << rank << "): " << e.what() << "\n";
  return 1;
}

// the entry: MPI around the ranks' run (one rank: srun -n 1 or the program alone)
inline int run_single_mcp(int argc, char** argv, const SingleMcpModel& model) {
  MPI_Init(&argc, &argv);
  const int rc = run_single_mcp_ranks(argc, argv, model, MPI_COMM_WORLD);
  if (rc != 0) MPI_Abort(MPI_COMM_WORLD, rc);
  MPI_Finalize();
  return 0;
}

// starts shared by the entries
// v_0 by moments at a fixed intercept e and tau2 = 0: E w'w = v_0 tr F_0 + k e (tr F_0 = sum r_l^2, over all ranks)
inline double v0_moments(const StartInput& in, double e) {
  double num = 0;
  for (const AddBlock& bd : in.blocks) num += bd.w.squaredNorm() - static_cast<double>(bd.w.size()) * e;
  const double v0 = num / in.trF0;
  if (!(v0 > 0))
    throw std::runtime_error("start: the moment estimate of v_0 at the fixed intercept " + std::to_string(e) + " is " +
                             std::to_string(v0) + " (not positive)");
  return v0;
}
// the flat fit (gcorreml's, fit_flat.hpp): v_0 and e; v_0 <= 0 replaced by start_h2 in h2 units (h2 = v_0 M / N)
inline void flat_start(const StartInput& in, double& g, double& e) {
  FlatFit flat = fit_flat(in.lam, in.W, 1, in.maxit, 1e-8, in.threads);
  g = flat.G(0, 0) > 0 ? flat.G(0, 0) : in.start_h2 * in.n / in.m_tot;
  e = flat.E(0, 0);
}

}  // namespace gcorreml
#endif
