// The walk over the LD blocks of a panel: each block's eigen.bin is read once, by the OpenMP thread that then runs the
// step on it; blocks run costliest first. Its users: the summary-statistics steps (sumstat_blocks.h) and
// weight_condition.cpp.
#ifndef PLINK4R_EIGEN_WALK_H
#define PLINK4R_EIGEN_WALK_H

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>
#include "host.h"
#include "eigen_bin.h"

namespace plink4r {

// Runs step(i, ld) on every block i, ld its eigen block read with `thresh`, in decreasing cost(i, m, stored k) from the
// file headers. A step works on block i alone (its own entries of the caller's vectors). label: the number of each block
// in messages; the first error stops with its block. Returns the seconds of each block, its reading included.
template <class Cost, class Step>
std::vector<double> eigen_walk(const std::vector<std::string>& files, const std::vector<int>& label, double thresh,
                               int threads, Cost cost, Step step) {
  const int nb = static_cast<int>(files.size());
  std::vector<double> c(nb), seconds(nb, 0.0);
  std::vector<int> order(nb);
  for (int i = 0; i < nb; ++i) {
    int m, k;
    eigen_block_size(files[i], m, k);
    c[i] = cost(i, m, k);
    order[i] = i;
  }
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return c[a] > c[b]; });
  std::vector<std::string> err(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
  for (int o = 0; o < nb; ++o) {
    const int i = order[o];
    const auto t0 = std::chrono::steady_clock::now();
    try {
      step(i, read_eigen_block(files[i], thresh));
    } catch (const std::exception& e) {
      err[i] = e.what();
    }
    seconds[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  for (int i = 0; i < nb; ++i)
    if (!err[i].empty()) plink4r::stop("block %d: %s", label[i], err[i].c_str());
  return seconds;
}

}  // namespace plink4r
#endif
