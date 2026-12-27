// The walk over the LD blocks of a panel shared by the summary-statistics steps (imputation, flip check, both):
// each block's eigen.bin is read once, by the OpenMP thread that then runs the step on it; blocks run costliest
// first. Above it: sumstat_impute.cpp (imputation), sumstat_flip.cpp (flip check), sumstat_flip_impute.cpp (flip
// check, then imputation, on one reading of the block).
#ifndef PLINK4R_SUMSTAT_BLOCKS_H
#define PLINK4R_SUMSTAT_BLOCKS_H

#include <RcppEigen.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "eigen_bin.h"
#include "resources.h"

namespace plink4r {

// The typed SNPs of every block, as R gives them: files (the eigen.bin of each block), blocks (their numbers, for
// messages and the log), typed (0-based strictly increasing eigen rows per block) and z (their z-scores).
struct SumstatBlocks {
  std::vector<std::string> files;
  std::vector<int> blocks;
  std::vector<std::vector<int>> typed;
  std::vector<std::vector<float>> z;
  std::vector<int> m, k;        // of each block as read (filled by the walk)
  std::vector<double> seconds;  // of each block's step, its reading included (filled by the walk)
  int size() const { return static_cast<int>(blocks.size()); }
};

inline SumstatBlocks sumstat_blocks(Rcpp::CharacterVector files, Rcpp::IntegerVector blocks, Rcpp::List typed_index,
                                    Rcpp::List z) {
  const int nb = blocks.size();
  if (files.size() != nb || typed_index.size() != nb || z.size() != nb)
    Rcpp::stop("files, blocks, typed_index and z differ in length");
  SumstatBlocks B;
  B.files = Rcpp::as<std::vector<std::string>>(files);
  B.blocks.resize(nb); B.typed.resize(nb); B.z.resize(nb);
  B.m.assign(nb, 0); B.k.assign(nb, 0); B.seconds.assign(nb, 0.0);
  for (int i = 0; i < nb; ++i) {
    B.blocks[i] = blocks[i];
    B.typed[i] = Rcpp::as<std::vector<int>>(typed_index[i]);
    B.z[i] = Rcpp::as<std::vector<float>>(z[i]);
    if (B.z[i].size() != B.typed[i].size()) Rcpp::stop("typed_index and z differ in length in block %d", B.blocks[i]);
  }
  return B;
}

// m and the stored k from the first 8 bytes of block<N>.eigen.bin (0, 0 if unreadable).
inline void eigen_block_header(const std::string& path, int& m, int& k) {
  m = 0; k = 0;
  std::ifstream in(path.c_str(), std::ios::binary);
  int32_t h[2] = {0, 0};
  if (in.read(reinterpret_cast<char*>(h), sizeof(h))) { m = h[0]; k = h[1]; }
}

// The rows of a block of m rows outside the increasing list `typed`.
inline std::vector<int> missing_indices(int m, const std::vector<int>& typed) {
  std::vector<int> miss;
  miss.reserve(m - typed.size());
  std::size_t j = 0;
  for (int i = 0; i < m; ++i) {
    if (j < typed.size() && typed[j] == i) ++j;
    else miss.push_back(i);
  }
  return miss;
}

// Runs step(i, ld) on every block i, ld its eigen block read with `thresh`: OpenMP over blocks, in decreasing
// cost(m, stored k, typed SNPs) from the file headers. The typed rows of a block are checked before its step.
// A step works on block i alone (its own entries of the caller's vectors). The first error stops with its block.
template <class Cost, class Step>
void sumstat_walk(SumstatBlocks& B, double thresh, int threads, Cost cost, Step step) {
  const int nb = B.size();
  std::vector<double> c(nb);
  for (int i = 0; i < nb; ++i) {
    int m, k;
    eigen_block_header(B.files[i], m, k);
    c[i] = cost(m, k, static_cast<int>(B.typed[i].size()));
  }
  std::vector<int> order(nb);
  for (int i = 0; i < nb; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return c[a] > c[b]; });
  std::vector<std::string> err(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
  for (int o = 0; o < nb; ++o) {
    const int i = order[o];
    const auto t0 = std::chrono::steady_clock::now();
    try {
      const EigenBlock ld = read_eigen_block(B.files[i], thresh);
      B.m[i] = ld.m; B.k[i] = ld.k;
      const std::vector<int>& tv = B.typed[i];
      for (std::size_t j = 0; j < tv.size(); ++j)
        if (tv[j] < 0 || tv[j] >= ld.m || (j && tv[j] <= tv[j - 1])) throw std::runtime_error("bad typed_index");
      step(i, ld);
    } catch (const std::exception& e) {
      err[i] = e.what();
    }
    B.seconds[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  for (int i = 0; i < nb; ++i)
    if (!err[i].empty()) Rcpp::stop("block %d: %s", B.blocks[i], err[i].c_str());
}

}  // namespace plink4r
#endif
