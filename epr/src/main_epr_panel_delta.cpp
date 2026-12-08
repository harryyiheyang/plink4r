// epr_panel_delta: a copy of an LD panel with the sample eigenvalues replaced by the spectral ones (spectrum.hpp),
// so that any tool reading the panel (gcorreml's programs) runs on the corrected LD with no change of its model.
//   block<N>.eigen.bin : the r eigenpairs kept at --thresh; lambda_l -> delta_l; eigenvectors copied as stored.
//   H_<i>_<j>.bin      : H_ij = Lam_i^{-1/2} U_i' R_ij U_j Lam_j^{-1/2} becomes Delta_i^{-1/2} U_i' R_ij U_j Delta_j^{-1/2},
//                        i.e. row r times rho_i[r]^{-1/2}, column c times rho_j[c]^{-1/2} (rho = delta / lambda); the
//                        leading r_i x r_j corner, requantised to int16 with one scale per column.
// The cross-block LD R_ij itself is taken as is. The output is read with --thresh 0 (every stored eigenpair).
// plink4r layout only (int16 eigenvectors).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <omp.h>
#include "eigen_bin.hpp"
#include "hblock_bin.hpp"
#include "spectrum.hpp"

using namespace gcorreml;
using Eigen::VectorXd;

struct Args {
  std::string eigen_dir, out_dir;
  double n_ref = 0;           // sample size of the LD panel
  double thresh = 0.995;      // eigenpairs kept per block: the fewest reaching this share of the trace [PI: 0.995]
  double bw = 1.0 / 3.0;      // bandwidth exponent (Ledoit & Wolf 2020)
  int threads = 1;
};

static Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto need = [&](int j) -> std::string {
      if (j + 1 >= argc) throw std::runtime_error("missing value for " + k);
      return argv[j + 1];
    };
    if (k == "--eigen") a.eigen_dir = need(i);
    else if (k == "--out-dir") a.out_dir = need(i);
    else if (k == "--n-ref") a.n_ref = std::stod(need(i));
    else if (k == "--thresh") a.thresh = std::stod(need(i));
    else if (k == "--bw") a.bw = std::stod(need(i));
    else if (k == "--threads") a.threads = std::stoi(need(i));
    else throw std::runtime_error("unknown argument " + k);
    ++i;
  }
  if (a.eigen_dir.empty() || a.out_dir.empty() || !(a.n_ref > 0))
    throw std::runtime_error(
        "usage: epr_panel_delta --eigen DIR --out-dir DIR --n-ref N [--thresh 0.995 (0: all stored)] [--bw 0.3333] [--threads 1]");
  return a;
}

template <typename T>
static void write_n(std::ofstream& out, const T* src, std::size_t n, const std::string& path) {
  out.write(reinterpret_cast<const char*>(src), static_cast<std::streamsize>(sizeof(T) * n));
  if (!out) throw std::runtime_error("write failed: " + path);
}

struct Blk {
  int id = 0, r = 0;
  std::string path;
  VectorXd isr;   // rho^{-1/2} per kept direction
};

int main(int argc, char** argv) {
  try {
    const Args a = parse(argc, argv);
    omp_set_num_threads(a.threads);
    std::filesystem::create_directories(a.out_dir);
    if (std::filesystem::equivalent(std::filesystem::path(a.eigen_dir), std::filesystem::path(a.out_dir)))
      throw std::runtime_error("--out-dir must differ from --eigen");
    std::vector<Blk> blk;
    std::vector<std::pair<std::pair<int, int>, std::string>> hfiles;
    for (const auto& e : std::filesystem::directory_iterator(a.eigen_dir)) {
      const std::string f = e.path().filename().string();
      int i = 0, j = 0, used = 0;
      if (std::sscanf(f.c_str(), "block%d.eigen.bin%n", &i, &used) == 1 && used == static_cast<int>(f.size())) {
        Blk b;
        b.id = i;
        b.path = e.path().string();
        blk.push_back(b);
      } else if (std::sscanf(f.c_str(), "H_%d_%d.bin%n", &i, &j, &used) == 2 && used == static_cast<int>(f.size())) {
        hfiles.push_back({{i, j}, e.path().string()});
      }
    }
    if (blk.empty()) throw std::runtime_error("no block<N>.eigen.bin in " + a.eigen_dir);
    std::sort(blk.begin(), blk.end(), [](const Blk& x, const Blk& y) { return x.id < y.id; });
    std::sort(hfiles.begin(), hfiles.end());
    const int B = static_cast<int>(blk.size()), NH = static_cast<int>(hfiles.size());
    std::string err;
    double rho_lo = 1e300, rho_hi = 0;
    long long nd = 0, n_swaps = 0;

    // eigen files: lambda -> delta, the leading r eigenvectors copied
#pragma omp parallel for schedule(dynamic)
    for (int b = 0; b < B; ++b) {
      try {
        std::ifstream in(blk[b].path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("cannot open " + blk[b].path);
        const EigenHead h = read_eigen_head(in, blk[b].path, a.thresh);
        if (!h.p4r) throw std::runtime_error("not the plink4r layout: " + blk[b].path);
        const int r = h.k;
        const VectorXd lam = Eigen::Map<const VectorXd>(h.lam.data(), r);
        const epr::LwSpectrum s = epr::lw_spectrum(lam, a.n_ref, a.bw);
        blk[b].r = r;
        blk[b].isr = (lam.array() / s.delta.array()).sqrt();
        int swaps = 0;   // corrected eigenvalues out of descending order (harmless when read with --thresh 0)
        for (int l = 1; l < r; ++l) swaps += s.delta[l] > s.delta[l - 1];
        const std::string op = a.out_dir + "/block" + std::to_string(blk[b].id) + ".eigen.bin";
        std::ofstream out(op, std::ios::binary);
        if (!out) throw std::runtime_error("cannot write " + op);
        const std::int32_t m32 = h.m, k32 = r;
        const float ft = static_cast<float>(a.thresh);
        write_n(out, &m32, 1, op);
        write_n(out, &k32, 1, op);
        write_n(out, &h.sum_lambda, 1, op);
        write_n(out, &ft, 1, op);
        write_n(out, s.delta.data(), r, op);
        write_n(out, h.scale.data(), r, op);
        std::vector<std::int16_t> col(h.m);   // the stream is at the eigenvectors (column-major)
        for (int c = 0; c < r; ++c) {
          read_n(in, col.data(), col.size(), blk[b].path);
          write_n(out, col.data(), col.size(), op);
        }
#pragma omp critical
        {
          nd += r;
          n_swaps += swaps;
          rho_lo = std::min(rho_lo, (s.delta.array() / lam.array()).minCoeff());
          rho_hi = std::max(rho_hi, (s.delta.array() / lam.array()).maxCoeff());
        }
      } catch (const std::exception& e) {
#pragma omp critical
        if (err.empty()) err = e.what();
      }
    }
    if (!err.empty()) throw std::runtime_error(err);

    // cross-block files: rows by rho_i^{-1/2}, columns by rho_j^{-1/2}
    std::map<int, int> at;
    for (int b = 0; b < B; ++b) at[blk[b].id] = b;
    double qerr = 0;
#pragma omp parallel for schedule(dynamic)
    for (int f = 0; f < NH; ++f) {
      try {
        const int i = hfiles[f].first.first, j = hfiles[f].first.second;
        if (!at.count(i) || !at.count(j)) throw std::runtime_error("no eigen file for a block of " + hfiles[f].second);
        const Blk &bi = blk[at[i]], &bj = blk[at[j]];
        const H16 h = read_h16(hfiles[f].second, i, j, bi.r, bj.r);
        const double amax = bi.isr.maxCoeff();
        std::vector<std::int16_t> q(h.q.size());
        std::vector<float> scale(bj.r);
        double worst = 0;
        for (int c = 0; c < bj.r; ++c) {
          scale[c] = static_cast<float>(h.scale[c] * bj.isr[c] * amax);
          for (int r = 0; r < bi.r; ++r) {
            const std::size_t at_q = static_cast<std::size_t>(c) * bi.r + r;
            const double v = h.q[at_q] * bi.isr[r] / amax;
            q[at_q] = static_cast<std::int16_t>(std::lround(v));
            worst = std::max(worst, std::abs(q[at_q] - v) * scale[c]);
          }
        }
        const std::string op = a.out_dir + "/H_" + std::to_string(i) + "_" + std::to_string(j) + ".bin";
        std::ofstream out(op, std::ios::binary);
        if (!out) throw std::runtime_error("cannot write " + op);
        const std::int32_t hd[4] = {i, j, bi.r, bj.r};
        write_n(out, hd, 4, op);
        write_n(out, scale.data(), scale.size(), op);
        write_n(out, q.data(), q.size(), op);
#pragma omp critical
        qerr = std::max(qerr, worst);
      } catch (const std::exception& e) {
#pragma omp critical
        if (err.empty()) err = e.what();
      }
    }
    if (!err.empty()) throw std::runtime_error(err);
    std::cout << B << " eigen files and " << NH << " cross-block files written to " << a.out_dir << "; " << nd
              << " eigenpairs kept at thresh " << a.thresh << ", n_ref " << a.n_ref << "; rho from " << rho_lo << " to " << rho_hi
              << "; " << n_swaps << " corrected eigenvalues out of descending order"
              << "; largest requantisation error of a cross-block entry " << qerr << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "epr_panel_delta: " << e.what() << "\n";
    return 1;
  }
}
