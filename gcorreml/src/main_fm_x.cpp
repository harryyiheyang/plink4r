// gcorreml_fm_x: the matrix FM (linear directions) of gcov with the cross-block LD of the stored 2x2 band
// (fit_fm_x.hpp): per SNP j the genetic covariance is Sigma(a_j) = Sigma_0 + sum_c a_jc Theta_c (annotations uncentred,
// as in the kernels), fitted jointly with ecov from GWAS summary statistics of T traits, the blockwise eigen LD and the
// cross-block kernels of gcorreml_xkernel (--kernels, built at the same eigen cutoff). Standard errors: sandwich.
// Outputs:
//   <out>_fmx.tsv     term (baseline, each annotation, ecov), trait1, trait2, est, se. baseline and annotation terms on
//                     the gcov scale (m / sqrt(n_s n_t) x the internal value: Sigma_0 and Theta_c of Sigma(a_j) above)
//   <out>_summary.tsv per trait pair: total gcov = mean_j Sigma(a_j), rg, ecov, with sandwich SEs
//   <out>_iter.tsv    per weight pass: seconds, max |theta change| / se, the kernel weights s_x
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <thread>
#include "omp_err.hpp"
#include "eigen_bin.hpp"
#include "fit_flat.hpp"
#include "fit_fm_x.hpp"
#include "io.hpp"
#include "xkern.hpp"

using namespace gcorreml;

namespace {

struct Args {
  std::string eigen_dir, snps, kernels, out = "gcorreml_fm_x";
  std::vector<std::string> sumstats, annot_cols;
  double thresh = 0.995;  // must equal the kernels' cutoff
  int threads = 0, flat_maxit = 60;
  double flat_tol = 1e-8;
  FmxOpts fo;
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
    else if (k == "--kernels") a.kernels = need(i);
    else if (k == "--annot-cols") a.annot_cols = split(need(i));
    else if (k == "--out") a.out = need(i);
    else if (k == "--thresh") a.thresh = std::stod(need(i));
    else if (k == "--threads") a.threads = std::stoi(need(i));
    else if (k == "--maxit") a.fo.maxit = std::stoi(need(i));
    else if (k == "--tol") a.fo.tol = std::stod(need(i));
    else if (k == "--ridge") a.fo.ridge = std::stod(need(i));
    else if (k == "--s0-min") a.fo.s0_min = std::stod(need(i));
    else if (k == "--psd-floor") a.fo.psd_floor = std::stod(need(i));
    else if (k == "--flat-maxit") a.flat_maxit = std::stoi(need(i));
    else if (k == "--flat-tol") a.flat_tol = std::stod(need(i));
    else throw std::runtime_error("unknown option " + k);
  }
  if (a.eigen_dir.empty() || a.snps.empty() || a.sumstats.empty() || a.kernels.empty() || a.annot_cols.empty())
    throw std::runtime_error(
        "usage: gcorreml_fm_x --eigen DIR --snps snp_table.tsv --sumstats t1.ma,t2.ma[,...] --kernels XK_DIR\n"
        "        --annot-cols c1,c2,... (a subset of the kernels' annotations)\n"
        "        [--out prefix] [--thresh 0.995] [--threads n] [--maxit 5] [--tol 0.01] [--ridge 1e-10]\n"
        "        [--s0-min 1e-3] [--psd-floor 1e-6] [--flat-maxit 60] [--flat-tol 1e-8]");
  return a;
}

// annotation columns of a kernel directory, in kernel order (xkernels.tsv, line annot_cols)
std::vector<std::string> kernel_cols(const std::string& dir, double thresh) {
  std::ifstream f(dir + "/xkernels.tsv");
  if (!f) throw std::runtime_error("cannot open " + dir + "/xkernels.tsv");
  std::vector<std::string> cols;
  for (std::string l; std::getline(f, l);) {
    const auto tab = l.find('\t');
    if (tab == std::string::npos) continue;
    const std::string key = l.substr(0, tab), val = l.substr(tab + 1);
    if (key == "annot_cols") cols = split(val);
    if (key == "thresh" && std::abs(std::stod(val) - thresh) > 1e-12)
      throw std::runtime_error(dir + ": kernels built at cutoff " + val + ", --thresh is " + std::to_string(thresh));
  }
  if (cols.empty()) throw std::runtime_error(dir + "/xkernels.tsv: no annot_cols");
  return cols;
}

}  // namespace

int main(int argc, char** argv) try {
  using clk = std::chrono::steady_clock;
  const auto t_start = clk::now();
  auto secs = [](clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); };
  Args a = parse(argc, argv);
  if (a.threads <= 0) a.threads = std::max(1u, std::thread::hardware_concurrency());
  a.fo.threads = a.threads;
  const int T = static_cast<int>(a.sumstats.size()), C = static_cast<int>(a.annot_cols.size());

  const std::vector<std::string> kcols = kernel_cols(a.kernels, a.thresh);
  const int KF = static_cast<int>(kcols.size());
  std::vector<int> kidx(C);  // used annotation c -> its kernel in the files
  for (int c = 0; c < C; ++c) {
    const auto it = std::find(kcols.begin(), kcols.end(), a.annot_cols[c]);
    if (it == kcols.end()) throw std::runtime_error("annotation " + a.annot_cols[c] + " has no kernel in " + a.kernels);
    kidx[c] = static_cast<int>(it - kcols.begin());
  }

  Panel panel = read_panel(a.snps, a.annot_cols);
  const int B = static_cast<int>(panel.blocks.size());
  std::vector<Sumstats> ss;
  VectorXd n(T);
  for (int t = 0; t < T; ++t) {
    ss.push_back(read_sumstats(a.sumstats[t], panel));
    n[t] = ss[t].n_median;
    std::cerr << a.sumstats[t] << ": matched " << ss[t].matched << ", missing " << ss[t].missing << " (z=0), median N "
              << n[t] << "\n";
  }
  // annotation sums over the SNPs (uncentred): S_c = sum_j a_jc
  double m_tot = 0;
  VectorXd S = VectorXd::Zero(C);
  for (int b = 0; b < B; ++b)
    for (std::size_t i = 0; i < panel.snp[b].size(); ++i) {
      m_tot += 1;
      for (int c = 0; c < C; ++c) S[c] += panel.annot[b][i][c];
    }
  const VectorXd abar = S / m_tot;

  std::vector<FmxBlock> blocks(B);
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
    MatrixXd Z(eb.m, T);
    for (int t = 0; t < T; ++t)
      for (int i = 0; i < eb.m; ++i) Z(i, t) = ss[t].z[b][i];
    blocks[b].W = project16(eb, Z);
    lam[b] = eb.lam;
    W[b] = blocks[b].W;
    AddBlock all;
    nbr_no[b] = read_xkern(a.kernels + "/block" + std::to_string(panel.blocks[b]) + ".xk.bin", panel.blocks[b], eb.k, KF,
                           a.thresh, all);
    blocks[b].K.F0 = std::move(all.F0);
    blocks[b].K.Fd.resize(C);
    blocks[b].K.Gc.resize(C);
    for (int c = 0; c < C; ++c) {
      blocks[b].K.Fd[c] = std::move(all.Fd[kidx[c]]);
      blocks[b].K.Gc[c] = std::move(all.Gc[kidx[c]]);
    }
  });
  oe.rethrow();
  {
    std::map<int, int> at;
    for (int b = 0; b < B; ++b) at[panel.blocks[b]] = b;
    int links = 0;
    for (int b = 0; b < B; ++b)
      for (int v : nbr_no[b]) {
        const auto it = at.find(v);
        if (it == at.end()) continue;  // neighbour outside the SNP table: no cross term
        blocks[b].nbr.push_back(it->second);
        ++links;
      }
    std::cerr << "read+project+kernels: " << B << " blocks, " << m_tot << " SNPs, " << links << " neighbour links; "
              << secs(t_start) << " s\n";
  }

  const auto t0 = clk::now();
  FlatFit flat = fit_flat(lam, W, T, a.flat_maxit, a.flat_tol, a.threads);
  std::cerr << "flat start (blocks independent): " << secs(t0) << " s\n";
  const auto t1 = clk::now();
  FmxFit fit = fit_fm_x(blocks, abar, flat.G, flat.E, a.fo);
  std::cerr << "fm_x fit: " << secs(t1) << " s, " << fit.iters << " weight passes\n";

  // outputs
  const Vech vh(T);
  const int p = vh.p, np = (C + 2) * p;
  auto vidx = [&](int s, int t) { return s * T - s * (s - 1) / 2 + (t - s); };  // s <= t
  {
    std::ofstream fo(a.out + "_fmx.tsv");
    if (!fo) throw std::runtime_error("cannot write " + a.out + "_fmx.tsv");
    fo << "term\ttrait1\ttrait2\test\tse\n";
    auto emit = [&](const std::string& term, int blk, bool scaled) {
      for (int s = 0; s < T; ++s)
        for (int t = s; t < T; ++t) {
          const int ix = blk * p + vidx(s, t);
          const double sca = scaled ? m_tot / std::sqrt(n[s] * n[t]) : 1.0;
          fo << term << "\t" << s + 1 << "\t" << t + 1 << "\t" << sca * fit.theta[ix] << "\t"
             << sca * std::sqrt(std::max(fit.cov(ix, ix), 0.0)) << "\n";
        }
    };
    emit("baseline", 0, true);
    for (int c = 0; c < C; ++c) emit(a.annot_cols[c], 1 + c, true);
    emit("ecov", C + 1, false);
  }
  {
    // total gcov Om(s,t) = (m G + sum_c S_c Theta_c)(s,t) / sqrt(n_s n_t): linear in theta
    MatrixXd D = MatrixXd::Zero(p, np);
    for (int s = 0; s < T; ++s)
      for (int t = s; t < T; ++t) {
        const int q = vidx(s, t);
        const double sc = 1.0 / std::sqrt(n[s] * n[t]);
        D(q, q) = m_tot * sc;
        for (int c = 0; c < C; ++c) D(q, (1 + c) * p + q) = S[c] * sc;
      }
    const VectorXd om = D * fit.theta;
    const MatrixXd Vom = D * fit.cov * D.transpose();
    std::ofstream so(a.out + "_summary.tsv");
    so << "trait1\ttrait2\tgcov\tgcov_se\trg\trg_se\tecov\tecov_se\n";
    for (int s = 0; s < T; ++s)
      for (int t = s; t < T; ++t) {
        const int q = vidx(s, t), qs = vidx(s, s), qt = vidx(t, t), qe = (C + 1) * p + q;
        const double rg = om[q] / std::sqrt(om[qs] * om[qt]);
        double rg_se = 0;
        if (s != t) {
          const int ix[3] = {q, qs, qt};
          const double gr[3] = {1.0 / std::sqrt(om[qs] * om[qt]), -0.5 * rg / om[qs], -0.5 * rg / om[qt]};
          double v = 0;
          for (int u = 0; u < 3; ++u)
            for (int w = 0; w < 3; ++w) v += gr[u] * gr[w] * Vom(ix[u], ix[w]);
          rg_se = std::sqrt(std::max(v, 0.0));
        }
        so << s + 1 << "\t" << t + 1 << "\t" << om[q] << "\t" << std::sqrt(std::max(Vom(q, q), 0.0)) << "\t" << rg << "\t"
           << rg_se << "\t" << fit.theta[qe] << "\t" << std::sqrt(std::max(fit.cov(qe, qe), 0.0)) << "\n";
      }
  }
  {
    std::ofstream io(a.out + "_iter.tsv");
    io << "pass\tsecs\tmax_step_se";
    io << "\ts_baseline";
    for (int c = 0; c < C; ++c) io << "\ts_" << a.annot_cols[c];
    io << "\n";
    for (int i = 0; i < fit.iters; ++i) {
      io << i + 1 << "\t" << fit.pass_secs[i] << "\t" << fit.step_se[i];
      for (int x = 0; x <= C; ++x) io << "\t" << fit.weights[i][x];
      io << "\n";
    }
  }
  std::cerr << "total: " << secs(t_start) << " s; outputs " << a.out << "_fmx.tsv, _summary.tsv, _iter.tsv\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "gcorreml_fm_x error: " << e.what() << "\n";
  return 1;
}
