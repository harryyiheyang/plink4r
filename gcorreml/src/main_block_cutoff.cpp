// gcorreml_block_cutoff: a per-block eigen cutoff from the data [PI: "你现在加cutoff指标，同样的是你说的：BH下的MCP，
// gamma=2"], for PartitionPRS's per-block cutoff (instead of one global cutoff).
// Per LD block, the eigenpairs are read up to the trace share hi (the panel stores 0.999); the leading ones up to the
// share lo are always kept. Each tail component i (share between lo and hi) gives the whitened score
// w_i = lambda_i^{-1/2} u_i' z, whose variance is g lambda_i + e under the flat model and e when it carries no signal;
// z_i = w_i / sqrt(e) (e: the intercept of the flat fit) is N(0, 1) under that null. The tail components are
// thresholded by the MCP (gamma = 2) at the Benjamini-Hochberg threshold of the block's tail (two-sided p-values,
// level alpha; Bonferroni when BH rejects none): |z_i| <= lambda gives exactly 0. The block's cutoff is the last tail
// component that survives (the lo cutoff when none does).
// Output: <out>_cutoff.tsv, one row per block: block, m, k at lo, k at hi, tail size, lambda, survivors, k chosen,
// the trace share it reaches.
#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>
#include <thread>
#include "omp_err.hpp"
#include "eigen_bin.hpp"
#include "fit_flat.hpp"
#include "io.hpp"

using namespace gcorreml;

namespace {

double qnorm_upper(double p) {  // z with P(Z > z) = p, Newton on erfc
  double z = 0;
  for (int it = 0; it < 60; ++it) {
    const double f = 0.5 * std::erfc(z / std::sqrt(2.0)) - p;
    const double d = -std::exp(-0.5 * z * z) / std::sqrt(2 * M_PI);
    const double zn = z - f / d;
    if (std::abs(zn - z) < 1e-12) return zn;
    z = zn;
  }
  return z;
}

}  // namespace

int main(int argc, char** argv) try {
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  std::string eigen_dir, snps, sumstats, out = "gcorreml_block_cutoff";
  double lo = 0.99, hi = 0.999, alpha = 0.05, gamma = 2.0, p_floor = 0.01;  // p_floor: BH never below it (two-sided)
  int threads = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto need = [&]() -> std::string {
      if (++i >= argc) throw std::runtime_error("missing value after " + k);
      return argv[i];
    };
    if (k == "--eigen") eigen_dir = need();
    else if (k == "--snps") snps = need();
    else if (k == "--sumstats") sumstats = need();
    else if (k == "--out") out = need();
    else if (k == "--lo") lo = std::stod(need());
    else if (k == "--hi") hi = std::stod(need());
    else if (k == "--alpha") alpha = std::stod(need());
    else if (k == "--gamma") gamma = std::stod(need());
    else if (k == "--p-floor") p_floor = std::stod(need());
    else if (k == "--threads") threads = std::stoi(need());
    else throw std::runtime_error("unknown option " + k);
  }
  if (eigen_dir.empty() || snps.empty() || sumstats.empty())
    throw std::runtime_error(
        "usage: gcorreml_block_cutoff --eigen DIR --snps snp_table.tsv --sumstats trait.ma [--out prefix]\n"
        "        [--lo 0.99] [--hi 0.999] [--alpha 0.05] [--gamma 2] [--p-floor 0.01] [--threads n]");
  if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency());

  Panel panel = read_panel(snps, {});
  const int B = static_cast<int>(panel.blocks.size());
  Sumstats ss = read_sumstats(sumstats, panel);
  std::vector<VectorXd> lam(B);
  std::vector<MatrixXd> W(B);
  std::vector<double> trace(B);
  std::vector<int> mm(B);
  OmpErr oe;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) oe.run([&] {
    EigenBlock16 eb = read_eigen_block16(eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", hi);
    if (eb.m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": eigen.bin rows " + std::to_string(eb.m) +
                               " != snp table rows " + std::to_string(panel.snp[b].size()));
    MatrixXd z(eb.m, 1);
    for (int i = 0; i < eb.m; ++i) z(i, 0) = ss.z[b][i];
    W[b] = project16(eb, z);
    lam[b] = eb.lam;
    trace[b] = eb.sum_lambda;
    mm[b] = eb.m;
  });
  oe.rethrow();
  // the null scale: the intercept of the flat fit on every block
  const FlatFit flat = fit_flat(lam, W, 1, 100, 1e-8, threads);
  const double e = flat.E(0, 0);
  std::ofstream os(out + "_cutoff.tsv");
  os << "block\tm\tk_lo\tk_hi\tn_tail\tlambda\tn_survive\tk_cut\tshare_cut\n";
  long sum_lo = 0, sum_hi = 0, sum_cut = 0;
  for (int b = 0; b < B; ++b) {
    const int k = static_cast<int>(lam[b].size());
    int k_lo = k;
    double cum = 0;
    for (int j = 0; j < k; ++j) {
      cum += lam[b][j];
      if (cum >= lo * trace[b]) { k_lo = j + 1; break; }
    }
    const int nt = k - k_lo;
    std::vector<double> zt(nt), p(nt);
    for (int i = 0; i < nt; ++i) {
      zt[i] = W[b](k_lo + i, 0) / std::sqrt(e);
      p[i] = std::erfc(std::abs(zt[i]) / std::sqrt(2.0));  // two-sided
    }
    // BH over the block's tail, two-sided level alpha
    std::vector<double> ps = p;
    std::sort(ps.begin(), ps.end());
    int r = 0;
    for (int i = 1; i <= nt; ++i) if (ps[i - 1] <= i * alpha / std::max(nt, 1)) r = i;
    const double lambda = nt > 0 ? std::max(qnorm_upper(0.5 * std::max(r, 1) * alpha / nt), qnorm_upper(0.5 * p_floor)) : 0.0;
    // MCP (gamma) thresholding: exactly 0 at |z| <= lambda; the last survivor sets the cutoff
    int ns = 0, last = -1;
    for (int i = 0; i < nt; ++i) {
      const double a = std::abs(zt[i]);
      const double est = a <= lambda ? 0.0 : (a <= gamma * lambda ? (a - lambda) / (1 - 1 / gamma) : a);
      if (est > 0) { ++ns; last = i; }
    }
    const int k_cut = k_lo + last + 1;
    double share = 0;
    for (int j = 0; j < k_cut; ++j) share += lam[b][j];
    share /= trace[b];
    os << panel.blocks[b] << "\t" << mm[b] << "\t" << k_lo << "\t" << k << "\t" << nt << "\t" << lambda << "\t" << ns << "\t"
       << k_cut << "\t" << share << "\n";
    sum_lo += k_lo; sum_hi += k; sum_cut += k_cut;
  }
  std::cerr << B << " blocks; intercept " << e << "; eigenpairs at lo " << sum_lo << ", at hi " << sum_hi << ", chosen "
            << sum_cut << "; " << std::chrono::duration<double>(clk::now() - t0).count() << " s; output " << out
            << "_cutoff.tsv\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "gcorreml_block_cutoff error: " << e.what() << "\n";
  return 1;
}
