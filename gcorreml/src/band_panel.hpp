// Middle layer: the panel's LD chains. Consecutive panel blocks b, b+1 (by block number) whose
// H_<b>_<b+1>.bin exists belong to one chain (one chromosome); a chain of three or more blocks also
// needs H_<b>_<b+2>.bin. Per chain: the panel block indices, the eigen sizes k actually used, the
// stored whitened LD band (Rt(i,i+1), Rt(i,i+2)) and the Markov precision Omega.
#ifndef GCORREML_BAND_PANEL_HPP
#define GCORREML_BAND_PANEL_HPP

#include <fstream>
#include <string>
#include <vector>
#include "band_omega.hpp"
#include "hblock_bin.hpp"

namespace gcorreml {

struct LdChain {
  std::vector<int> idx;            // panel block indices, in chain order
  std::vector<int> k;              // eigenpairs used per block
  std::vector<MatrixXd> R1, R2;    // stored Rt(i,i+1) (k_i x k_{i+1}), Rt(i,i+2) (k_i x k_{i+2})
  BandMat Om;                      // Markov precision
};

inline std::string h_path(const std::string& dir, int i, int j) {
  return dir + "/H_" + std::to_string(i) + "_" + std::to_string(j) + ".bin";
}

inline bool file_exists(const std::string& p) { return static_cast<bool>(std::ifstream(p)); }

// blocks: panel block numbers (panel order); k: eigenpairs used per panel block.
inline std::vector<LdChain> read_ld_chains(const std::string& dir, const std::vector<int>& blocks,
                                           const std::vector<int>& k, double ridge, int threads) {
  std::vector<LdChain> chains;
  const int B = static_cast<int>(blocks.size());
  for (int b = 0; b < B; ++b) {
    const bool cont = b > 0 && blocks[b] == blocks[b - 1] + 1 && file_exists(h_path(dir, blocks[b - 1], blocks[b]));
    if (!cont) chains.emplace_back();
    chains.back().idx.push_back(b);
    chains.back().k.push_back(k[b]);
  }
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int c = 0; c < static_cast<int>(chains.size()); ++c) {
    LdChain& ch = chains[c];
    const int nb = static_cast<int>(ch.idx.size());
    auto num = [&](int i) { return blocks[ch.idx[i]]; };
    ch.R1.resize(std::max(nb - 1, 0));
    ch.R2.resize(std::max(nb - 2, 0));
    for (int i = 0; i + 1 < nb; ++i) ch.R1[i] = read_h_block(h_path(dir, num(i), num(i + 1)), num(i), num(i + 1), ch.k[i], ch.k[i + 1]);
    for (int i = 0; i + 2 < nb; ++i) ch.R2[i] = read_h_block(h_path(dir, num(i), num(i + 2)), num(i), num(i + 2), ch.k[i], ch.k[i + 2]);
    ch.Om = markov_precision(ch.k, [&](int i, int j) { return j == i + 1 ? ch.R1[i] : ch.R2[i]; }, ridge);
  }
  return chains;
}

}  // namespace gcorreml
#endif
