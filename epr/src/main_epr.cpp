// epr: Eigenspace Projection Regression, single trait. gcorreml_single_mcp's entry
// (../../gcorreml/src/main_single_mcp.cpp, commit ba8a9cc) copied and edited [PI: "我觉得你直接改它"]: the block law with
// the additive noise term tau2 / lambda_l (epr_terms.hpp), non-negative variance components and the MCP selection of
// annotations (fit_epr_mcp.hpp), blocks independent [PI: "只当块对角的（第一阶段）"]. The kernels are gcorreml's, built by
// gcorreml_xkernel --band 0 for the same panel, cutoff and annotation columns.
// tau2 is one number for the whole genome, estimated with the other parameters (>= 0), or held at --tau2 x (0 is
// gcorreml's model). Order: gcorreml's flat fit; the baseline-only fit at tau2 = 0 and with tau2 (v_0, e, tau2: the
// start, and the likelihood ratio of tau2); the MCP fit.
// Summary statistics: SNP, A1, A2, N, Z (or b and se) and optionally INFO (epr_data.hpp).
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#include "omp_err.hpp"
#include "eigen_bin.hpp"
#include "fit_flat.hpp"
#include "io.hpp"
#include "xkern.hpp"
#include "epr_data.hpp"
#include "fit_epr_mcp.hpp"

using namespace gcorreml;

namespace {

struct Args {
  std::string eigen_dir, snps, sumstats, kernels, out = "epr";
  std::vector<std::string> annot_cols;
  double thresh = 0.995;      // eigenpairs kept per block: the fewest reaching this share of the trace [PI: 0.995]
  double tau2 = -1;           // fixed tau2 (0: gcorreml's model); negative: estimated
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
    else if (k == "--tau2") a.tau2 = std::stod(need(i));
    else if (k == "--threads") a.threads = std::stoi(need(i));
    else if (k == "--maxit") a.ao.maxit = std::stoi(need(i));
    else if (k == "--newton-tol") a.ao.newton_tol = std::stod(need(i));
    else if (k == "--mcp-gamma") a.ao.gamma = std::stod(need(i));
    else if (k == "--threshold") a.ao.threshold = need(i);
    else if (k == "--alpha") a.ao.alpha = std::stod(need(i));
    else if (k == "--cbh-rounds") a.ao.cbh_rounds = std::stoi(need(i));
    else if (k == "--cd-sweeps") a.ao.cd_sweeps = std::stoi(need(i));
    else if (k == "--step-init") a.ao.step_init = std::stod(need(i));
    else if (k == "--step-min") a.ao.step_min = std::stod(need(i));
    else if (k == "--step-max") a.ao.step_max = std::stod(need(i));
    else throw std::runtime_error("unknown option " + k);
  }
  if (a.eigen_dir.empty() || a.snps.empty() || a.sumstats.empty() || a.kernels.empty() || a.annot_cols.empty())
    throw std::runtime_error(
        "usage: epr --eigen DIR --snps snp_table.tsv --sumstats trait.tsv --kernels XK_DIR --annot-cols c1,c2,...\n"
        "        [--out prefix] [--thresh 0.995 (0: all stored)] [--tau2 x (fixed; 0: gcorreml's model)]\n"
        "        [--threads n] [--maxit 100] [--newton-tol 1e-3]\n"
        "        [--threshold by|bh|bonferroni|universal] [--alpha 0.1] [--mcp-gamma 2] [--cbh-rounds 10]\n"
        "        [--cd-sweeps 200] [--step-init 1] [--step-min 0.1] [--step-max 1]");
  return a;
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
  SumstatsInfo ss = read_sumstats_info(a.sumstats, panel);
  const double n = ss.n_median;
  std::cerr << a.sumstats << ": matched " << ss.matched << ", missing " << ss.missing << " (z = 0, INFO 0), median N " << n
            << (ss.has_info ? ", INFO read" : ", no INFO column (1 for every matched SNP)") << "\n";
  // annotation column sums (all SNPs)
  double m_tot = 0;
  VectorXd sumA = VectorXd::Zero(K);
  for (int b = 0; b < B; ++b)
    for (std::size_t i = 0; i < panel.snp[b].size(); ++i) {
      m_tot += 1;
      for (int c = 0; c < K; ++c) sumA[c] += panel.annot[b][i][c];
    }
  // blocks: whitened scores (INFO corrected), eigenvalues, kernels
  std::vector<EprBlock> blocks(B);
  std::vector<VectorXd> lam(B);
  std::vector<MatrixXd> W(B);
  OmpErr oe;
#pragma omp parallel for schedule(dynamic) num_threads(a.threads)
  for (int b = 0; b < B; ++b) oe.run([&] {
    EigenBlock16 eb = read_eigen_block16(a.eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", a.thresh);
    if (eb.m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": eigen.bin rows " + std::to_string(eb.m) +
                               " != snp table rows " + std::to_string(panel.snp[b].size()));
    EprBlock& bd = blocks[b];
    bd.k.w = project_info(eb, ss.z[b], ss.info[b]);
    epr_set_lambda(bd, eb.lam);
    lam[b] = eb.lam;
    W[b] = bd.k.w;
    const std::vector<int> nbr = read_xkern(a.kernels + "/block" + std::to_string(panel.blocks[b]) + ".xk.bin",
                                            panel.blocks[b], eb.k, K, a.thresh, bd.k);
    if (!nbr.empty())
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) +
                               ": the kernels hold cross-block terms; EPR needs gcorreml_xkernel --band 0");
    make_packr(bd.k);
  });
  oe.rethrow();
  std::cerr << "read+project+kernels: " << secs(t_start) << " s\n";

  // start: gcorreml's flat fit, then the baseline-only fits
  const auto t0 = clk::now();
  FlatFit flat = fit_flat(lam, W, 1, a.ao.maxit, 1e-8, a.threads);
  std::cerr << "flat fit: h2 " << flat.G(0, 0) * m_tot / n << ", intercept " << flat.E(0, 0) << " (" << secs(t0) << " s)\n";
  const auto t1 = clk::now();
  const bool fit_tau = a.tau2 < 0;
  const EprBase b0 = fit_epr_base(blocks, flat.G(0, 0), flat.E(0, 0), 0.0, false, K, a.ao);
  std::cerr << "baseline only, tau2 = 0: log-likelihood " << b0.ll << ", h2 " << b0.v0 * m_tot / n << ", intercept " << b0.a
            << " (" << b0.passes << " passes)\n";
  const EprBase b1 = fit_tau ? fit_epr_base(blocks, b0.v0, b0.a, 0.0, true, K, a.ao)
                             : (a.tau2 == 0 ? b0 : fit_epr_base(blocks, b0.v0, b0.a, a.tau2, false, K, a.ao));
  std::cerr << "baseline only, tau2 " << (fit_tau ? "estimated" : "fixed") << ": log-likelihood " << b1.ll << ", h2 "
            << b1.v0 * m_tot / n << ", intercept " << b1.a << ", tau2 " << b1.tau << " (" << b1.passes << " passes, "
            << secs(t1) << " s)\n";

  const auto t2 = clk::now();
  McpFit fit = fit_epr_mcp(blocks, b1.v0, b1.a, b1.tau, fit_tau, K, a.ao);
  int nsel = 0;
  for (char c : fit.selected) nsel += c;
  std::cerr << "MCP fit: " << secs(t2) << " s (" << fit.iters << " steps, " << fit.passes << " passes over the data), "
            << nsel << " of " << K << " annotations selected; lambda " << fit.lambda << ", MCP gamma " << fit.gamma
            << ", threshold " << a.ao.threshold << "; conditional BH cutoff " << fit.lambda_c << " after "
            << fit.cbh_rounds << " refits; log-likelihood " << fit.ll << "\n";

  // outputs: per component v, per-SNP sigma2 = v / n, h2_k = sigma2_k * sum_j A_jk; total h2; intercept; tau2
  auto derive = [&](const VectorXd& th) {
    VectorXd d(K + 4);  // h2, intercept, tau2, h2_baseline, h2_1..h2_K
    d[3] = th[0] * m_tot / n;
    double h2 = d[3];
    for (int c = 0; c < K; ++c) { d[4 + c] = th[1 + c] * sumA[c] / n; h2 += d[4 + c]; }
    d[0] = h2;
    d[1] = th[K + 1];
    d[2] = th[K + 2];
    return d;
  };
  const VectorXd hat = derive(fit.theta);
  const int np = K + 3;
  MatrixXd D(K + 4, np);
  for (int i = 0; i < np; ++i) D.col(i) = derive(VectorXd::Unit(np, i));
  const VectorXd se = (D * fit.cov * D.transpose()).diagonal().cwiseMax(0.0).cwiseSqrt();
  std::ofstream sum(a.out + "_summary.tsv");
  sum << "h2\th2_se\tintercept\tintercept_se\ttau2\ttau2_se\tloglik\tloglik_base\tloglik_base_tau0"
         "\tintercept_base_tau0\th2_base_tau0\tobjective\titers\tpasses\tn_selected\tlambda\tmcp_gamma\tthreshold"
         "\tlambda_cond\tcbh_rounds\n"
      << hat[0] << "\t" << se[0] << "\t" << hat[1] << "\t" << se[1] << "\t" << hat[2] << "\t";
  if (fit_tau && hat[2] > 0) sum << se[2]; else sum << "NA";
  sum << "\t" << fit.ll << "\t" << b1.ll << "\t" << b0.ll << "\t" << b0.a << "\t" << b0.v0 * m_tot / n << "\t" << fit.obj
      << "\t" << fit.iters << "\t" << fit.passes << "\t" << nsel << "\t" << fit.lambda << "\t" << fit.gamma << "\t"
      << a.ao.threshold << "\t" << fit.lambda_c << "\t" << fit.cbh_rounds << "\n";
  // sigma2: the per-SNP variance increment (h2 scale, v / n); v: the same on the w scale; h2_se NA for an annotation
  // set to 0; z0: the score-test z at the start; zc: the conditional z at the end (NA without BH/BY)
  std::ofstream co(a.out + "_components.tsv");
  co << "component\tsigma2\tv\th2\th2_se\tselected\tscale_conditional\tscale_marginal\tz0\tzc\n";
  co << "baseline\t" << fit.theta[0] / n << "\t" << fit.theta[0] << "\t" << hat[3] << "\t" << se[3] << "\tNA\tNA\tNA\tNA\tNA\n";
  for (int c = 0; c < K; ++c) {
    co << a.annot_cols[c] << "\t" << fit.theta[1 + c] / n << "\t" << fit.theta[1 + c] << "\t" << hat[4 + c] << "\t";
    if (fit.selected[c]) co << se[4 + c]; else co << "NA";
    co << "\t" << int(fit.selected[c]) << "\t" << fit.se_cond[c] << "\t" << fit.se_marg[c] << "\t" << fit.z0[c] << "\t";
    if (fit.zc.size() == K) co << fit.zc[c]; else co << "NA";
    co << "\n";
  }
  std::cerr << "total: " << secs(t_start) << " s; outputs " << a.out << "_summary.tsv, _components.tsv\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "epr error: " << e.what() << "\n";
  return 1;
}
