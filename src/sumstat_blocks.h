// The LD blocks of the summary-statistics steps: their typed SNPs and the walk over them (eigen_walk.h). Above it:
// sumstat_impute.cpp (imputation), sumstat_flip.cpp (flip check), sumstat_flip_impute.cpp (flip check, then imputation,
// on one reading of the block).
#ifndef PLINK4R_SUMSTAT_BLOCKS_H
#define PLINK4R_SUMSTAT_BLOCKS_H

#include <RcppEigen.h>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "host.h"
#include "eigen_walk.h"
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
    plink4r::stop("files, blocks, typed_index and z differ in length");
  SumstatBlocks B;
  B.files = Rcpp::as<std::vector<std::string>>(files);
  B.blocks.resize(nb); B.typed.resize(nb); B.z.resize(nb);
  B.m.assign(nb, 0); B.k.assign(nb, 0); B.seconds.assign(nb, 0.0);
  for (int i = 0; i < nb; ++i) {
    B.blocks[i] = blocks[i];
    B.typed[i] = Rcpp::as<std::vector<int>>(typed_index[i]);
    B.z[i] = Rcpp::as<std::vector<float>>(z[i]);
    if (B.z[i].size() != B.typed[i].size()) plink4r::stop("typed_index and z differ in length in block %d", B.blocks[i]);
  }
  return B;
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

// eigen_walk() over the blocks B with cost(m, stored k, typed SNPs); the typed rows of a block are checked before its step.
template <class Cost, class Step>
void sumstat_walk(SumstatBlocks& B, double thresh, int threads, Cost cost, Step step) {
  B.seconds = eigen_walk(
      B.files, B.blocks, thresh, threads,
      [&](int i, int m, int k) { return cost(m, k, static_cast<int>(B.typed[i].size())); },
      [&](int i, const EigenBlock& ld) {
        B.m[i] = ld.m; B.k[i] = ld.k;
        const std::vector<int>& tv = B.typed[i];
        for (std::size_t j = 0; j < tv.size(); ++j)
          if (tv[j] < 0 || tv[j] >= ld.m || (j && tv[j] <= tv[j - 1])) throw std::runtime_error("bad typed_index");
        step(i, ld);
      });
}

}  // namespace plink4r
#endif
