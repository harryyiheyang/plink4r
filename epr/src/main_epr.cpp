// epr: Eigenspace Projection Regression, single trait. gcorreml_single_mcp's entry
// (../../gcorreml/src/main_single_mcp.cpp, commit ba8a9cc) copied and edited [PI: "我觉得你直接改它"]: the block law with
// the LD-mismatch exponent gamma on the tail eigenvalues (epr_terms.hpp), non-negative variance components and the MCP
// selection of annotations (fit_epr_mcp.hpp), blocks independent [PI: "只当块对角的（第一阶段）"]. The kernels are
// gcorreml's, built by gcorreml_xkernel --band 0 for the same panel, cutoff and annotation columns.
// gamma: one number for the whole genome [PI: "用universal的gamma而不是n_eff"], fixed by --gamma, otherwise chosen by an
// outer one-dimensional profile: for each gamma the baseline-only fit (fit_epr_base: v_0 and e, every annotation at 0)
// gives the profile log-likelihood, maximised over [gamma_lo, gamma_hi] by golden-section search; gamma = 1 (gcorreml's
// model) is always evaluated too. The MCP fit then runs once at the chosen gamma; its standard errors are conditional
// on that gamma.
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
  double tail_start = 0.95;   // the tail of a block starts where the cumulative share of the trace reaches this [PI]
  double gamma = -1;          // fixed gamma (1: gcorreml's model); negative: profile
  double gamma_lo = 0.5, gamma_hi = 1.0;  // the profile's range of gamma
  double gamma_tol = 0.002;   // the profile stops when its bracket in gamma is shorter than this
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
    else if (k == "--tail-start") a.tail_start = std::stod(need(i));
    else if (k == "--gamma") a.gamma = std::stod(need(i));
    else if (k == "--gamma-lo") a.gamma_lo = std::stod(need(i));
    else if (k == "--gamma-hi") a.gamma_hi = std::stod(need(i));
    else if (k == "--gamma-tol") a.gamma_tol = std::stod(need(i));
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
        "        [--out prefix] [--thresh 0.995 (0: all stored)] [--tail-start 0.95]\n"
        "        [--gamma x (fixed; 1: no LD mismatch)] [--gamma-lo 0.5] [--gamma-hi 1] [--gamma-tol 0.002]\n"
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
    bd.lam = eb.lam;
    bd.sum_lambda = eb.sum_lambda;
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
  auto set_gamma = [&](double g) {
#pragma omp parallel for schedule(dynamic) num_threads(a.threads)
    for (int b = 0; b < B; ++b) epr_set_gamma(blocks[b], g, a.tail_start);
  };

  // start: gcorreml's flat fit
  const auto t0 = clk::now();
  FlatFit flat = fit_flat(lam, W, 1, a.ao.maxit, 1e-8, a.threads);
  std::cerr << "flat fit: h2 " << flat.G(0, 0) * m_tot / n << ", intercept " << flat.E(0, 0) << " (" << secs(t0) << " s)\n";

  // gamma: fixed, or the profile
  struct Point { double gamma, ll, v0, e; int passes; };
  std::vector<Point> prof;
  double v_best = flat.G(0, 0), e_best = flat.E(0, 0), ll_best = -std::numeric_limits<double>::infinity();
  auto base_at = [&](double g) {
    set_gamma(g);
    const EprBase fb = fit_epr_base(blocks, v_best, e_best, K, a.ao);
    prof.push_back({g, fb.ll, fb.v0, fb.a, fb.passes});
    std::cerr << "  gamma " << g << ": baseline-only log-likelihood " << fb.ll << ", h2 " << fb.v0 * m_tot / n
              << ", intercept " << fb.a << " (" << fb.passes << " passes)\n";
    if (fb.ll > ll_best) { ll_best = fb.ll; v_best = fb.v0; e_best = fb.a; }
    return fb.ll;
  };
  const auto t1 = clk::now();
  double gamma_hat = a.gamma;
  if (a.gamma >= 0) {
    base_at(a.gamma);
  } else {
    base_at(1.0);
    const double gr = (std::sqrt(5.0) - 1.0) / 2.0;
    double lo = a.gamma_lo, hi = a.gamma_hi;
    double c = hi - gr * (hi - lo), d = lo + gr * (hi - lo);
    double fc = base_at(c), fd = base_at(d);
    while (hi - lo > a.gamma_tol) {
      if (fc > fd) { hi = d; d = c; fd = fc; c = hi - gr * (hi - lo); fc = base_at(c); }
      else { lo = c; c = d; fc = fd; d = lo + gr * (hi - lo); fd = base_at(d); }
    }
    for (const Point& p : prof) if (p.ll == ll_best) gamma_hat = p.gamma;
  }
  double ll_g1 = std::numeric_limits<double>::quiet_NaN(), ll_base = ll_best;
  for (const Point& p : prof) if (p.gamma == 1.0) ll_g1 = p.ll;
  set_gamma(gamma_hat);
  std::cerr << "gamma " << gamma_hat << " (" << secs(t1) << " s)\n";

  const auto t2 = clk::now();
  McpFit fit = fit_epr_mcp(blocks, v_best, e_best, K, a.ao);
  int nsel = 0;
  for (char c : fit.selected) nsel += c;
  std::cerr << "MCP fit: " << secs(t2) << " s (" << fit.iters << " steps, " << fit.passes << " passes over the data), "
            << nsel << " of " << K << " annotations selected; lambda " << fit.lambda << ", MCP gamma " << fit.gamma
            << ", threshold " << a.ao.threshold << "; conditional BH cutoff " << fit.lambda_c << " after "
            << fit.cbh_rounds << " refits; log-likelihood " << fit.ll << "\n";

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
  const int np = K + 2;
  MatrixXd D(K + 3, np);
  for (int i = 0; i < np; ++i) D.col(i) = derive(VectorXd::Unit(np, i));
  const VectorXd se = (D * fit.cov * D.transpose()).diagonal().cwiseMax(0.0).cwiseSqrt();
  std::ofstream sum(a.out + "_summary.tsv");
  sum << "h2\th2_se\tintercept\tintercept_se\tgamma\ttail_start\tloglik\tloglik_base\tloglik_base_gamma1"
         "\tobjective\titers\tpasses\tn_selected\tlambda\tmcp_gamma\tthreshold\tlambda_cond\tcbh_rounds\n"
      << hat[0] << "\t" << se[0] << "\t" << hat[1] << "\t" << se[1] << "\t" << gamma_hat << "\t" << a.tail_start << "\t"
      << fit.ll << "\t" << ll_base << "\t" << ll_g1 << "\t" << fit.obj << "\t" << fit.iters << "\t" << fit.passes << "\t"
      << nsel << "\t" << fit.lambda << "\t" << fit.gamma << "\t" << a.ao.threshold << "\t" << fit.lambda_c << "\t"
      << fit.cbh_rounds << "\n";
  // sigma2: the per-SNP variance increment (h2 scale, v / n); v: the same on the w scale; h2_se NA for an annotation
  // set to 0; z0: the score-test z at the start; zc: the conditional z at the end (NA without BH/BY)
  std::ofstream co(a.out + "_components.tsv");
  co << "component\tsigma2\tv\th2\th2_se\tselected\tscale_conditional\tscale_marginal\tz0\tzc\n";
  co << "baseline\t" << fit.theta[0] / n << "\t" << fit.theta[0] << "\t" << hat[2] << "\t" << se[2] << "\tNA\tNA\tNA\tNA\tNA\n";
  for (int c = 0; c < K; ++c) {
    co << a.annot_cols[c] << "\t" << fit.theta[1 + c] / n << "\t" << fit.theta[1 + c] << "\t" << hat[3 + c] << "\t";
    if (fit.selected[c]) co << se[3 + c]; else co << "NA";
    co << "\t" << int(fit.selected[c]) << "\t" << fit.se_cond[c] << "\t" << fit.se_marg[c] << "\t" << fit.z0[c] << "\t";
    if (fit.zc.size() == K) co << fit.zc[c]; else co << "NA";
    co << "\n";
  }
  std::ofstream pr(a.out + "_gamma_profile.tsv");
  pr.precision(10);
  pr << "gamma\tloglik_base\th2_base\tintercept_base\tpasses\n";
  for (const Point& p : prof)
    pr << p.gamma << "\t" << p.ll << "\t" << p.v0 * m_tot / n << "\t" << p.e << "\t" << p.passes << "\n";
  std::cerr << "total: " << secs(t_start) << " s; outputs " << a.out << "_summary.tsv, _components.tsv, _gamma_profile.tsv\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "epr error: " << e.what() << "\n";
  return 1;
}
