// gcorreml_single_mcp: single-trait stratified REML with additive, non-negative variance components and the MCP
// penalty selecting annotations (fit_strat_mcp.hpp) [PI: "那么我们用MCP惩罚"; "批准对比"]. Annotations are used as given (not centred);
// annotations should be non-negative and not very broad [PI: negative / very broad annotations are coupled with the
// baseline: model them separately, or exclude them]; this is documented, not checked [PI: no checks].
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <thread>
#include "omp_err.hpp"
#include "eigen_bin.hpp"
#include "fit_flat.hpp"
#include "fit_strat_mcp.hpp"
#include "io.hpp"
#include "xkern.hpp"

using namespace gcorreml;

namespace {

struct Args {
  std::string eigen_dir, snps, sumstats, kernels, out = "gcorreml_single_mcp";
  std::vector<std::string> annot_cols;
  // eigenpairs kept per block: the fewest reaching this share of the trace [PI: "那我们默认0.995"]; 0 keeps every
  // stored eigenpair (the panel stores 0.999)
  double thresh = 0.995;
  int threads = 0;
  McpOpts ao;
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
    else if (k == "--sumstats") a.sumstats = need(i);
    else if (k == "--kernels") a.kernels = need(i);
    else if (k == "--annot-cols") a.annot_cols = split(need(i));
    else if (k == "--out") a.out = need(i);
    else if (k == "--thresh") a.thresh = std::stod(need(i));
    else if (k == "--threads") a.threads = std::stoi(need(i));
    else if (k == "--maxit") a.ao.maxit = std::stoi(need(i));
    else if (k == "--newton-tol") a.ao.newton_tol = std::stod(need(i));
    else if (k == "--mcp-lambda") a.ao.lambda = std::stod(need(i));
    else if (k == "--mcp-gamma") a.ao.gamma = std::stod(need(i));
    else if (k == "--mcp-se") { const std::string v = need(i); a.ao.marginal_se = v == "marginal"; if (v != "marginal" && v != "conditional") throw std::runtime_error("--mcp-se: conditional or marginal"); }
    else if (k == "--threshold") a.ao.threshold = need(i);
    else if (k == "--alpha") a.ao.alpha = std::stod(need(i));
    else if (k == "--p-floor") a.ao.p_floor = std::stod(need(i));
    else if (k == "--cbh-rounds") a.ao.cbh_rounds = std::stoi(need(i));
    else if (k == "--cd-sweeps") a.ao.cd_sweeps = std::stoi(need(i));
    else if (k == "--step-init") a.ao.step_init = std::stod(need(i));
    else if (k == "--step-min") a.ao.step_min = std::stod(need(i));
    else if (k == "--step-max") a.ao.step_max = std::stod(need(i));
    else if (k == "--fix-intercept") a.ao.fix_intercept = std::stoi(need(i)) != 0;
    else throw std::runtime_error("unknown option " + k);
  }
  if (a.eigen_dir.empty() || a.snps.empty() || a.sumstats.empty() || a.kernels.empty() || a.annot_cols.empty())
    throw std::runtime_error(
        "usage: gcorreml_single_mcp --eigen DIR --snps snp_table.tsv --sumstats trait.ma --kernels XK_DIR --annot-cols c1,c2,...\n"
        "        [--out prefix] [--thresh 0.995 (0: all stored)] [--threads n] [--maxit 100] [--newton-tol 1e-3]\n"
        "        [--mcp-lambda 0 (by --threshold)] [--threshold bh|by|bonferroni|universal] [--alpha 0.05] [--p-floor 0.01]\n"
        "        [--mcp-gamma 2] [--mcp-se conditional|marginal] [--cbh-rounds 10]\n"
        "        [--cd-sweeps 200] [--fix-intercept 0] [--step-init 1] [--step-min 0.1] [--step-max 1]");
  return a;
}


// resident memory now and its peak so far (GB), from /proc/self/status [PI: "自检是不是安排有问题"]
std::string mem_now() {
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

}  // namespace

int main(int argc, char** argv) try {
  using clk = std::chrono::steady_clock;
  const auto t_start = clk::now();
  auto secs = [](clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); };
  Args a = parse(argc, argv);
  if (a.threads <= 0) a.threads = std::max(1u, std::thread::hardware_concurrency());
  a.ao.threads = a.threads;

  Panel panel = read_panel(a.snps, a.annot_cols);
  const int B = static_cast<int>(panel.blocks.size()), K = static_cast<int>(a.annot_cols.size());
  std::cerr << "read_panel: " << mem_now() << "\n";
  Sumstats ss = read_sumstats(a.sumstats, panel);
  const double n = ss.n_median;
  std::cerr << a.sumstats << ": matched " << ss.matched << ", missing " << ss.missing << " (z=0), median N " << n << "\n";
  // annotation column statistics (all SNPs)
  double m_tot = 0;
  VectorXd sumA = VectorXd::Zero(K), sumA2 = VectorXd::Zero(K), nnz = VectorXd::Zero(K);
  for (int b = 0; b < B; ++b)
    for (std::size_t i = 0; i < panel.snp[b].size(); ++i) {
      m_tot += 1;
      for (int c = 0; c < K; ++c) {
        const double x = panel.annot[b][i][c];
        sumA[c] += x; sumA2[c] += x * x; nnz[c] += x > 0;
      }
    }
  // blocks: 16-bit Y, whitened scores, sparse annotation columns
  std::vector<AddBlock> blocks(B);
  std::vector<VectorXd> lam(B);
  std::vector<MatrixXd> W(B);
  std::vector<std::vector<int>> nbr_no(B);
  OmpErr oe;
#pragma omp parallel for schedule(dynamic) num_threads(a.threads)
  for (int b = 0; b < B; ++b) oe.run([&] {
    EigenBlock16 eb = read_eigen_block16(a.eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", a.thresh);
    if (eb.m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": eigen.bin rows " + std::to_string(eb.m) +
                               " != snp table rows " + std::to_string(panel.snp[b].size()));
    MatrixXd z(eb.m, 1);
    for (int i = 0; i < eb.m; ++i) z(i, 0) = ss.z[b][i];
    blocks[b].w = project16(eb, z).col(0);
    lam[b] = eb.lam;
    W[b] = blocks[b].w;
    // the cross-block kernels (gcorreml_xkernel) [PI: "用 B"]
    nbr_no[b] = read_xkern(a.kernels + "/block" + std::to_string(panel.blocks[b]) + ".xk.bin", panel.blocks[b], eb.k, K,
                           a.thresh, blocks[b]);
  });
  oe.rethrow();
  std::vector<std::vector<int>> nbr(B);  // the correlated blocks after b (indices)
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
  std::cerr << "read+project+kernels: " << secs(t_start) << " s; " << mem_now() << "\n";
  {  // what the blocks hold (GB): F_0, dense F_c, factor G_c, annotation index
    double f0 = 0, fd = 0, gc = 0, ix = 0, kk = 0;
    for (const AddBlock& bd : blocks) {
      f0 += 2.0 * bd.F0.h.size();
      kk += static_cast<double>(bd.w.size()) * bd.w.size();
      for (const Sym16& F : bd.Fd) fd += 2.0 * F.h.size();
      for (const MatrixXf& G : bd.Gc) gc += 4.0 * G.size();
      for (const auto& v : bd.idx) ix += 8.0 * v.size();
    }
    const double G = 1073741824.0;
    std::cerr << "kernels: F0 " << f0 / G << " GB, dense F_c " << fd / G << " GB (" << fd / std::max(f0, 1.0)
              << " x F0), factor G_c " << gc / G << " GB, annotation index " << ix / G << " GB; sum k^2 " << kk << "\n";
  }
  const auto t0 = clk::now();
  FlatFit flat = fit_flat(lam, W, 1, a.ao.maxit, 1e-8, a.threads);
  const double g = flat.G(0, 0), e = flat.E(0, 0);
  std::cerr << "flat fit: h2 " << g * m_tot / n << ", intercept " << e << " (" << secs(t0) << " s)\n";
  const auto t1 = clk::now();
  McpFit fit = fit_strat_mcp(blocks, nbr, g, e, K, a.ao);
  int nsel = 0;
  for (char c : fit.selected) nsel += c;
  std::cerr << "after fit: " << mem_now() << "\n";
  std::cerr << "MCP fit: " << secs(t1) << " s (" << fit.iters << " steps, " << fit.passes << " passes over the data), "
            << nsel << " of " << K << " annotations selected; lambda " << fit.lambda << ", gamma " << fit.gamma
            << ", c_min " << fit.c_min << ", threshold " << a.ao.threshold  << ", standard error " << (a.ao.marginal_se ? "marginal" : "conditional")
            << "; conditional BH cutoff " << fit.lambda_c << " after " << fit.cbh_rounds << " refits (passes per fit:";
  for (int r : fit.round_passes) std::cerr << " " << r;
  std::cerr << "; " << fit.pass_secs << " s in the passes; thread seconds: blocks " << fit.cpu_block << ", of which Cholesky+inverse "
            << fit.cpu_fac << ")"
            << "; log-likelihood " << fit.ll << "\n";

  // outputs: per component v, per-SNP sigma2 = v / n, h2_k = sigma2_k * sum_j A_jk; total h2; intercept
  auto derive = [&](const VectorXd& th) {
    VectorXd d(K + 3);  // h2, intercept, h2_baseline, h2_1..h2_K
    d[2] = th[0] * m_tot / n;
    double h2 = d[2];
    for (int c = 0; c < K; ++c) { d[3 + c] = th[1 + c] * sumA[c] / n; h2 += d[3 + c]; }
    d[0] = h2;
    d[1] = th[K + 1];
    return d;
  };
  const VectorXd hat = derive(fit.theta);
  // the baseline allocated to the annotations (PartitionPRS's starting values; not our estimate)
  VectorXd sums(K + 1);
  sums[0] = m_tot;
  sums.tail(K) = sumA;
  const VectorXd th_alloc = allocate_baseline(fit.theta, fit.score, fit.info, sums);
  const VectorXd hat_alloc = derive(th_alloc);
  std::cerr << "baseline allocation: baseline h2 " << derive(fit.theta)[2] << " -> " << hat_alloc[2] << " (" << 100.0 * (1 - hat_alloc[2] / derive(fit.theta)[2])
            << "% moved to the annotations; total h2 held)\n";
  // standard errors of the derived quantities from the sandwich covariance (derive is linear in theta)
  const int np = K + 2;
  MatrixXd D(K + 3, np);
  for (int i = 0; i < np; ++i) D.col(i) = derive(VectorXd::Unit(np, i));
  const VectorXd se = (D * fit.cov * D.transpose()).diagonal().cwiseMax(0.0).cwiseSqrt();
  std::ofstream sum(a.out + "_summary.tsv");
  sum << "h2\th2_se\tintercept\tintercept_se\tloglik\tobjective\titers\tpasses\tn_selected\tlambda\tgamma\tc_min\tse_scale\tthreshold\tfix_intercept\tlambda_cond\tcbh_rounds\n"
      << hat[0] << "\t" << se[0] << "\t" << hat[1] << "\t" << se[1] << "\t" << fit.ll << "\t" << fit.obj
      << "\t" << fit.iters << "\t" << fit.passes << "\t" << nsel << "\t" << fit.lambda << "\t" << fit.gamma << "\t"
      << fit.c_min << "\t" << (a.ao.marginal_se ? "marginal" : "conditional") << "\t" << a.ao.threshold << "\t" << a.ao.fix_intercept << "\t"
      << fit.lambda_c << "\t" << fit.cbh_rounds << "\n";
  std::ofstream co(a.out + "_components.tsv");
  // sigma2: the per-SNP variance increment (h2 scale, v / n); v: the same on the w scale
  // h2_se NA for an annotation set to 0; se_null_*: the null sandwich standard errors of v (the MCP scale)
  // sigma2, v, h2: the MCP (penalised) estimate
  // sigma2_alloc, h2_alloc: the baseline allocated to the annotations by matching moments (allocate_baseline;
  // PartitionPRS's starting values)
  // z0: the score-test z of the annotation at the start (score / sqrt(J), the first round's BH);
  // zc: its conditional z at the end (in the selected model plus it; conditional BH), NA without BH/BY
  co << "component\tsigma2\tv\th2\th2_se\tselected\tscale_conditional\tscale_marginal\tsigma2_alloc\th2_alloc\tz0\tzc\n";
  co << "baseline\t" << fit.theta[0] / n << "\t" << fit.theta[0] << "\t" << hat[2] << "\t" << se[2] << "\tNA"
     << "\tNA\tNA\t" << th_alloc[0] / n << "\t" << hat_alloc[2] << "\tNA\tNA\n";
  for (int c = 0; c < K; ++c) {
    co << a.annot_cols[c] << "\t" << fit.theta[1 + c] / n << "\t" << fit.theta[1 + c] << "\t" << hat[3 + c] << "\t";
    if (fit.selected[c]) co << se[3 + c]; else co << "NA";
    co << "\t" << int(fit.selected[c]) << "\t" << fit.se_cond[c] << "\t" << fit.se_marg[c] << "\t"
       << th_alloc[1 + c] / n << "\t" << hat_alloc[3 + c] << "\t" << fit.z0[c] << "\t";
    if (fit.zc.size() == K) co << fit.zc[c]; else co << "NA";
    co << "\n";
  }
  std::cerr << "total: " << secs(t_start) << " s; outputs " << a.out << "_summary.tsv, _components.tsv\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "gcorreml_single_mcp error: " << e.what() << "\n";
  return 1;
}
