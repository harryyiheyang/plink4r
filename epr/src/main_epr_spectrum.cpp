// epr_spectrum: the spectral analysis of an LD panel ahead of any GWAS. For every block<N>.eigen.bin it reads the
// eigenvalues only (no eigenvectors), keeps those reaching --thresh of the trace (the block is taken as low rank,
// the dropped eigenvalues as zeros) and computes delta_l, the population variance along each sample eigenvector
// (spectrum.hpp), with c = r / n_ref. rho_l = delta_l / lambda_l is 1 when the panel has no sampling error.
// Output: PREFIX_blocks.tsv (one row per block) and PREFIX_profile.tsv (rho by cumulative share of the trace, all
// blocks pooled). No per-direction file is written: delta is a function of the stored eigenvalues and n_ref alone.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>
#include "eigen_bin.hpp"
#include "spectrum.hpp"

using namespace gcorreml;
using Eigen::VectorXd;

struct Args {
  std::string eigen_dir, out = "epr_spectrum";
  double n_ref = 0;           // sample size of the LD panel
  double thresh = 0.995;      // eigenvalues kept per block: the fewest reaching this share of the trace [PI: 0.995]
  double bw = 1.0 / 3.0;      // bandwidth exponent: h_j = lambda_j n^(-bw) (Ledoit & Wolf 2020)
  std::vector<double> shares = {0.5, 0.8, 0.9, 0.95, 0.98, 0.99};  // cumulative shares of the trace reported
  int threads = 1;
};

static std::vector<double> split_d(const std::string& s) {
  std::vector<double> v;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ',')) v.push_back(std::stod(t));
  return v;
}

static Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto need = [&](int j) -> std::string {
      if (j + 1 >= argc) throw std::runtime_error("missing value for " + k);
      return argv[j + 1];
    };
    if (k == "--eigen") a.eigen_dir = need(i);
    else if (k == "--n-ref") a.n_ref = std::stod(need(i));
    else if (k == "--out") a.out = need(i);
    else if (k == "--thresh") a.thresh = std::stod(need(i));
    else if (k == "--bw") a.bw = std::stod(need(i));
    else if (k == "--shares") a.shares = split_d(need(i));
    else if (k == "--threads") a.threads = std::stoi(need(i));
    else throw std::runtime_error("unknown argument " + k);
    ++i;
  }
  if (a.eigen_dir.empty() || !(a.n_ref > 0))
    throw std::runtime_error(
        "usage: epr_spectrum --eigen DIR --n-ref N [--out prefix] [--thresh 0.995 (0: all stored)]\n"
        "        [--bw 0.3333] [--shares 0.5,0.8,0.9,0.95,0.98,0.99] [--threads 1]");
  std::sort(a.shares.begin(), a.shares.end());
  return a;
}

static double quantile(std::vector<double>& v, double q) {
  if (v.empty()) return std::nan("");
  const std::size_t i = std::min(v.size() - 1, static_cast<std::size_t>(q * (v.size() - 1) + 0.5));
  std::nth_element(v.begin(), v.begin() + i, v.end());
  return v[i];
}

struct BlockOut {
  int block = 0, m = 0, k_stored = 0, r = 0;
  double sum_lambda = 0, share = 0, c = 0, lam_max = 0, lam_min = 0, rho_min = 0, rho_max = 0, delta_sum = 0, lam_sum = 0;
  std::vector<double> rho_at;   // rho at the first direction reaching each share (nan when not reached)
  VectorXd rho, lam, cum;       // per kept direction; cum: cumulative share of the trace
};

int main(int argc, char** argv) {
  try {
    const Args a = parse(argc, argv);
    omp_set_num_threads(a.threads);
    std::vector<std::pair<int, std::string>> files;
    for (const auto& e : std::filesystem::directory_iterator(a.eigen_dir)) {
      const std::string f = e.path().filename().string();
      const std::string pre = "block", suf = ".eigen.bin";
      if (f.size() <= pre.size() + suf.size() || f.compare(0, pre.size(), pre) != 0 ||
          f.compare(f.size() - suf.size(), suf.size(), suf) != 0)
        continue;
      const std::string num = f.substr(pre.size(), f.size() - pre.size() - suf.size());
      if (num.find_first_not_of("0123456789") != std::string::npos) continue;
      files.emplace_back(std::stoi(num), e.path().string());
    }
    if (files.empty()) throw std::runtime_error("no block<N>.eigen.bin in " + a.eigen_dir);
    std::sort(files.begin(), files.end());
    const int B = static_cast<int>(files.size()), S = static_cast<int>(a.shares.size());
    std::vector<BlockOut> out(B);
    std::string err;
#pragma omp parallel for schedule(dynamic)
    for (int b = 0; b < B; ++b) {
      try {
        std::ifstream in(files[b].second, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("cannot open " + files[b].second);
        const EigenHead h = read_eigen_head(in, files[b].second, a.thresh);
        BlockOut& o = out[b];
        o.block = files[b].first;
        o.m = h.m;
        o.k_stored = h.kf;
        o.r = h.k;
        o.sum_lambda = h.sum_lambda;
        o.lam = Eigen::Map<const VectorXd>(h.lam.data(), h.k);
        const epr::LwSpectrum s = epr::lw_spectrum(o.lam, a.n_ref, a.bw);
        o.c = s.c;
        o.rho = s.delta.array() / o.lam.array();
        o.cum.resize(o.r);
        double cs = 0;
        for (int l = 0; l < o.r; ++l) {
          cs += o.lam[l];
          o.cum[l] = cs / o.sum_lambda;
        }
        o.share = o.cum[o.r - 1];
        o.lam_sum = cs;
        o.delta_sum = s.delta.sum();
        o.lam_max = o.lam.maxCoeff();
        o.lam_min = o.lam.minCoeff();
        o.rho_min = o.rho.minCoeff();
        o.rho_max = o.rho.maxCoeff();
        o.rho_at.assign(S, std::nan(""));
        for (int q = 0; q < S; ++q)
          for (int l = 0; l < o.r; ++l)
            if (o.cum[l] >= a.shares[q]) {
              o.rho_at[q] = o.rho[l];
              break;
            }
      } catch (const std::exception& e) {
#pragma omp critical
        if (err.empty()) err = e.what();
      }
    }
    if (!err.empty()) throw std::runtime_error(err);

    std::ofstream fb(a.out + "_blocks.tsv");
    fb << "block\tm\tk_stored\tr\tshare_kept\tc\tlam_max\tlam_min\tsum_delta_over_sum_lambda\trho_first\trho_last"
          "\trho_min\trho_max";
    for (double s : a.shares) fb << "\trho_at_" << s;
    fb << "\n" << std::setprecision(6);
    for (const BlockOut& o : out) {
      fb << o.block << "\t" << o.m << "\t" << o.k_stored << "\t" << o.r << "\t" << o.share << "\t" << o.c << "\t"
         << o.lam_max << "\t" << o.lam_min << "\t" << o.delta_sum / o.lam_sum << "\t" << o.rho[0] << "\t"
         << o.rho[o.r - 1] << "\t" << o.rho_min << "\t" << o.rho_max;
      for (double v : o.rho_at) fb << "\t" << v;
      fb << "\n";
    }

    // pooled profile: bins of the cumulative share of the trace, (0, s1], (s1, s2], ..., (sS, 1]
    std::vector<std::vector<double>> rho(S + 1), lam(S + 1);
    for (const BlockOut& o : out)
      for (int l = 0; l < o.r; ++l) {
        const int q = static_cast<int>(std::lower_bound(a.shares.begin(), a.shares.end(), o.cum[l]) - a.shares.begin());
        rho[q].push_back(o.rho[l]);
        lam[q].push_back(o.lam[l]);
      }
    std::ofstream fp(a.out + "_profile.tsv");
    fp << "share_from\tshare_to\tn_directions\tlambda_median\trho_mean\trho_q05\trho_median\trho_q95\trho_min\trho_max\n"
       << std::setprecision(6);
    for (int q = 0; q <= S; ++q) {
      const double lo = q == 0 ? 0.0 : a.shares[q - 1], hi = q == S ? 1.0 : a.shares[q];
      fp << lo << "\t" << hi << "\t" << rho[q].size();
      if (rho[q].empty()) {
        fp << "\tNA\tNA\tNA\tNA\tNA\tNA\tNA\n";
        continue;
      }
      double mean = 0;
      for (double v : rho[q]) mean += v;
      mean /= rho[q].size();
      const double mn = *std::min_element(rho[q].begin(), rho[q].end()), mx = *std::max_element(rho[q].begin(), rho[q].end());
      fp << "\t" << quantile(lam[q], 0.5) << "\t" << mean << "\t" << quantile(rho[q], 0.05) << "\t"
         << quantile(rho[q], 0.5) << "\t" << quantile(rho[q], 0.95) << "\t" << mn << "\t" << mx << "\n";
    }

    long long nd = 0;
    double cmin = 1e300, cmax = 0, rmin = 1e300, rmax = 0;
    for (const BlockOut& o : out) {
      nd += o.r;
      cmin = std::min(cmin, o.c);
      cmax = std::max(cmax, o.c);
      rmin = std::min(rmin, o.rho_min);
      rmax = std::max(rmax, o.rho_max);
    }
    std::cout << B << " blocks, " << nd << " kept directions, n_ref " << a.n_ref << ", thresh " << a.thresh << "; c = r/n from "
              << cmin << " to " << cmax << "; rho from " << rmin << " to " << rmax << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "epr_spectrum: " << e.what() << "\n";
    return 1;
  }
}
