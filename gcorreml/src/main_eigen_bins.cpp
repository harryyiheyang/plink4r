// gcorreml_eigen_bins: the genome-wide check of the eigen spectrum against a trait [PI: "同意"; the cutoff decided by a
// test of its own, before REML]. Every eigen component i of every block gives its whitened score
// w_i = lambda_i^{-1/2} u_i' z; under the flat model E w_i^2 = g lambda_i + e. Components are pooled over the genome into
// log-spaced bins of lambda; per bin the mean of w^2 (with its standard error) is set against the flat-model line, so a
// departure at small lambda (reference-panel mismatch) shows where the eigenpairs stop being usable.
// Output: <out>_bins.tsv (lambda_lo, lambda_hi, n, mean_lambda, mean_w2, se_w2, flat_pred, ratio) and the flat fit on
// stderr.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <thread>
#include "omp_err.hpp"
#include "eigen_bin.hpp"
#include "fit_flat.hpp"
#include "io.hpp"

using namespace gcorreml;

int main(int argc, char** argv) try {
  std::string eigen_dir, snps, sumstats, out = "gcorreml_eigen_bins";
  double thresh = 0;  // 0: every stored eigenpair
  int nbins = 40, threads = 0;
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
    else if (k == "--thresh") thresh = std::stod(need());
    else if (k == "--bins") nbins = std::stoi(need());
    else if (k == "--threads") threads = std::stoi(need());
    else throw std::runtime_error("unknown option " + k);
  }
  if (eigen_dir.empty() || snps.empty() || sumstats.empty())
    throw std::runtime_error("usage: gcorreml_eigen_bins --eigen DIR --snps snp_table.tsv --sumstats trait.ma [--out prefix]\n"
                             "        [--thresh 0 (all stored)] [--bins 40] [--threads n]");
  if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency());
  const auto t0 = std::chrono::steady_clock::now();
  Panel panel = read_panel(snps, {});
  const int B = static_cast<int>(panel.blocks.size());
  Sumstats ss = read_sumstats(sumstats, panel);
  std::cerr << sumstats << ": matched " << ss.matched << ", missing " << ss.missing << ", median N " << ss.n_median << "\n";
  std::vector<VectorXd> lam(B);
  std::vector<MatrixXd> W(B);
  OmpErr oe;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) oe.run([&] {
    EigenBlock16 eb = read_eigen_block16(eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", thresh);
    if (eb.m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": eigen.bin rows " + std::to_string(eb.m) +
                               " != snp table rows " + std::to_string(panel.snp[b].size()));
    MatrixXd z(eb.m, 1);
    for (int i = 0; i < eb.m; ++i) z(i, 0) = ss.z[b][i];
    W[b] = project16(eb, z);
    lam[b] = eb.lam;
  });
  oe.rethrow();
  const FlatFit flat = fit_flat(lam, W, 1, 100, 1e-8, threads);
  const double g = flat.G(0, 0), e = flat.E(0, 0);
  // pool and bin
  double lmin = 1e300, lmax = 0;
  long N = 0;
  for (int b = 0; b < B; ++b)
    for (int i = 0; i < lam[b].size(); ++i) {
      if (lam[b][i] <= 0) continue;
      lmin = std::min(lmin, lam[b][i]); lmax = std::max(lmax, lam[b][i]); ++N;
    }
  const double a = std::log(lmin), s = (std::log(lmax) - a) / nbins * (1 + 1e-12);
  std::vector<double> n(nbins, 0), sl(nbins, 0), sw(nbins, 0), sw2(nbins, 0);
  for (int b = 0; b < B; ++b)
    for (int i = 0; i < lam[b].size(); ++i) {
      const double l = lam[b][i];
      if (l <= 0) continue;
      const int j = std::min(nbins - 1, static_cast<int>((std::log(l) - a) / s));
      const double w2 = W[b](i, 0) * W[b](i, 0);
      n[j] += 1; sl[j] += l; sw[j] += w2; sw2[j] += w2 * w2;
    }
  std::ofstream os(out + "_bins.tsv");
  os << "lambda_lo\tlambda_hi\tn\tmean_lambda\tmean_w2\tse_w2\tflat_pred\tratio\n";
  for (int j = 0; j < nbins; ++j) {
    if (n[j] == 0) continue;
    const double ml = sl[j] / n[j], mw = sw[j] / n[j];
    const double var = std::max(0.0, sw2[j] / n[j] - mw * mw);
    const double pred = g * ml + e;
    os << std::exp(a + j * s) << "\t" << std::exp(a + (j + 1) * s) << "\t" << n[j] << "\t" << ml << "\t" << mw << "\t"
       << std::sqrt(var / n[j]) << "\t" << pred << "\t" << mw / pred << "\n";
  }
  std::cerr << B << " blocks, " << N << " eigen components; flat fit: g " << g << ", intercept " << e << "; "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s; output " << out
            << "_bins.tsv\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "gcorreml_eigen_bins error: " << e.what() << "\n";
  return 1;
}
