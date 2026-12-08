// epr_panel_h2: for a panel that stores the cross-block LD of adjacent blocks only (H_<i>_<i+1>.bin), write
// H_<i>_<i+2>.bin = H_{i,i+1} H_{i+1,i+2}, the value implied by a first-order Markov chain of blocks (block i and
// block i+2 independent given block i+1). gcorreml's cross-block fit (gcorreml_omega, gcorreml_full, gcorreml_full_gpu)
// needs both files; with these its completion is exactly the one-neighbour one. The product is taken on the
// eigenpairs kept at --thresh, so the fit must read the output with the same --thresh.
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

using namespace gcorreml;

struct Args {
  std::string eigen_dir, out_dir;
  double thresh = 0.995;   // eigenpairs used per block: the fewest reaching this share of the trace (0: all stored)
  int qmax = 32767;        // int16 range of the stored entries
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
    else if (k == "--thresh") a.thresh = std::stod(need(i));
    else if (k == "--qmax") a.qmax = std::stoi(need(i));
    else if (k == "--threads") a.threads = std::stoi(need(i));
    else throw std::runtime_error("unknown argument " + k);
    ++i;
  }
  if (a.eigen_dir.empty() || a.out_dir.empty())
    throw std::runtime_error("usage: epr_panel_h2 --eigen DIR --out-dir DIR [--thresh 0.995 (0: all stored)] [--threads 1]");
  return a;
}

int main(int argc, char** argv) {
  try {
    const Args a = parse(argc, argv);
    omp_set_num_threads(a.threads);
    std::filesystem::create_directories(a.out_dir);
    std::map<int, std::string> eig;
    std::map<std::pair<int, int>, std::string> h;
    for (const auto& e : std::filesystem::directory_iterator(a.eigen_dir)) {
      const std::string f = e.path().filename().string();
      int i = 0, j = 0, used = 0;
      if (std::sscanf(f.c_str(), "block%d.eigen.bin%n", &i, &used) == 1 && used == static_cast<int>(f.size()))
        eig[i] = e.path().string();
      else if (std::sscanf(f.c_str(), "H_%d_%d.bin%n", &i, &j, &used) == 2 && used == static_cast<int>(f.size()))
        h[{i, j}] = e.path().string();
    }
    std::vector<int> todo;   // i with H_{i,i+1} and H_{i+1,i+2} stored and H_{i,i+2} not
    for (const auto& kv : h) {
      const int i = kv.first.first;
      if (kv.first.second == i + 1 && h.count({i + 1, i + 2}) && !h.count({i, i + 2})) todo.push_back(i);
    }
    const int n = static_cast<int>(todo.size());
    std::string err;
    double qerr = 0, hmax = 0;
#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < n; ++t) {
      try {
        const int i = todo[t];
        int r[3];
        for (int s = 0; s < 3; ++s) {
          if (!eig.count(i + s)) throw std::runtime_error("no eigen file for block " + std::to_string(i + s));
          std::ifstream in(eig[i + s], std::ios::binary | std::ios::ate);
          if (!in) throw std::runtime_error("cannot open " + eig[i + s]);
          r[s] = read_eigen_head(in, eig[i + s], a.thresh).k;
        }
        const Eigen::MatrixXf A = read_h16(h[{i, i + 1}], i, i + 1, r[0], r[1]).to_float();
        const Eigen::MatrixXf Bm = read_h16(h[{i + 1, i + 2}], i + 1, i + 2, r[1], r[2]).to_float();
        const Eigen::MatrixXf C = A * Bm;
        std::vector<float> scale(r[2]);
        std::vector<std::int16_t> q(static_cast<std::size_t>(r[0]) * r[2]);
        double worst = 0, big = 0;
        for (int c = 0; c < r[2]; ++c) {
          const float mx = C.col(c).cwiseAbs().maxCoeff();
          scale[c] = mx > 0 ? mx / a.qmax : 1.0f;
          big = std::max(big, static_cast<double>(mx));
          for (int rr = 0; rr < r[0]; ++rr) {
            const std::int16_t v = static_cast<std::int16_t>(std::lround(C(rr, c) / scale[c]));
            q[static_cast<std::size_t>(c) * r[0] + rr] = v;
            worst = std::max(worst, static_cast<double>(std::abs(v * scale[c] - C(rr, c))));
          }
        }
        const std::string op = a.out_dir + "/H_" + std::to_string(i) + "_" + std::to_string(i + 2) + ".bin";
        std::ofstream out(op, std::ios::binary);
        if (!out) throw std::runtime_error("cannot write " + op);
        const std::int32_t hd[4] = {i, i + 2, r[0], r[2]};
        out.write(reinterpret_cast<const char*>(hd), sizeof(hd));
        out.write(reinterpret_cast<const char*>(scale.data()), static_cast<std::streamsize>(4 * scale.size()));
        out.write(reinterpret_cast<const char*>(q.data()), static_cast<std::streamsize>(2 * q.size()));
        if (!out) throw std::runtime_error("write failed: " + op);
#pragma omp critical
        {
          qerr = std::max(qerr, worst);
          hmax = std::max(hmax, big);
        }
      } catch (const std::exception& e) {
#pragma omp critical
        if (err.empty()) err = e.what();
      }
    }
    if (!err.empty()) throw std::runtime_error(err);
    std::cout << n << " files H_<i>_<i+2>.bin written to " << a.out_dir << " (thresh " << a.thresh << "); largest entry " << hmax
              << ", largest quantisation error " << qerr << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "epr_panel_h2: " << e.what() << "\n";
    return 1;
  }
}
