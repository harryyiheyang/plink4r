// Middle layer: the panel's LD chains. Consecutive panel blocks b, b+1 (by block number) whose
// H_<b>_<b+1>.bin exists belong to one chain (one chromosome); a chain of three or more blocks also
// needs H_<b>_<b+2>.bin. Per chain: the panel block indices, the eigen sizes k actually used and the
// Markov precision Omega, kept as its factor Phi in 16 bits (band_omega.hpp, band16.hpp): built once per panel
// from the stored band (build_ld_chain, gcorreml_omega) and read by every fit (read_ld_chains).
#ifndef GCORREML_BAND_PANEL_HPP
#define GCORREML_BAND_PANEL_HPP

#include <fstream>
#include <string>
#include <vector>
#include "omp_err.hpp"
#include "band_omega.hpp"
#include "band16.hpp"
#include "hblock_bin.hpp"
#include "omega_bin.hpp"

namespace gcorreml {

struct LdChain {
  std::vector<int> idx;            // panel block indices, in chain order
  std::vector<int> k;              // eigenpairs used per block
  Factor16 Om;                     // Markov precision as its factor Phi (Omega = Phi' Phi), FP16
};

inline std::string h_path(const std::string& dir, int i, int j) {
  return dir + "/H_" + std::to_string(i) + "_" + std::to_string(j) + ".bin";
}

inline bool file_exists(const std::string& p) { return static_cast<bool>(std::ifstream(p)); }

// The chains of the panel (block indices and k only; Om not built).
inline std::vector<LdChain> ld_chain_layout(const std::string& dir, const std::vector<int>& blocks,
                                            const std::vector<int>& k) {
  std::vector<LdChain> chains;
  const int B = static_cast<int>(blocks.size());
  for (int b = 0; b < B; ++b) {
    const bool cont = b > 0 && blocks[b] == blocks[b - 1] + 1 && file_exists(h_path(dir, blocks[b - 1], blocks[b]));
    if (!cont) chains.emplace_back();
    chains.back().idx.push_back(b);
    chains.back().k.push_back(k[b]);
  }
  return chains;
}

// The factor Phi of one chain, computed from the stored band: H read as int16, expanded to FP32 block by block
// inside markov_factor (blocks in parallel), not kept. blocks: panel block numbers (panel order).
inline Factor16 build_ld_chain(const std::string& dir, const std::vector<int>& blocks, const LdChain& ch, double ridge,
                               int threads) {
  const int nb = static_cast<int>(ch.idx.size());
  auto num = [&](int i) { return blocks[ch.idx[i]]; };
  std::vector<H16> R1(std::max(nb - 1, 0)), R2(std::max(nb - 2, 0));  // int16 as stored
  OmpErr oe;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
  for (int i = 0; i < 2 * nb; ++i) oe.run([&] {
    const int a = i / 2, s = 1 + i % 2;
    if (a + s < nb) (s == 1 ? R1 : R2)[a] = read_h16(h_path(dir, num(a), num(a + s)), num(a), num(a + s), ch.k[a], ch.k[a + s]);
  });
  oe.rethrow();
  return Factor16::from(markov_factor(ch.k, [&](int i, int j) { return (j == i + 1 ? R1[i] : R2[i]).to_float(); }, ridge,
                                      1e-6, threads));
}

// The chains of the panel with their factor Phi read from the Omega files (omega_bin.hpp) built by gcorreml_omega
// with the same thresh and ridge. blocks: panel block numbers (panel order); k: eigenpairs used per panel block.
// build (optional, one flag per chain of ld_chain_layout): only the flagged chains are read (the rest stay empty).
inline std::vector<LdChain> read_ld_chains(const std::string& dir, const std::string& omega_dir,
                                           const std::vector<int>& blocks, const std::vector<int>& k, double thresh,
                                           double ridge, int threads, const std::vector<char>& build = {}) {
  std::vector<LdChain> chains = ld_chain_layout(dir, blocks, k);
  OmpErr oe;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int c = 0; c < static_cast<int>(chains.size()); ++c) oe.run([&] {
    if (!build.empty() && !build[c]) return;
    LdChain& ch = chains[c];
    ch.Om = read_omega(omega_path(omega_dir, blocks[ch.idx.front()], blocks[ch.idx.back()], thresh, ridge), ch.k);
  });
  oe.rethrow();
  return chains;
}

}  // namespace gcorreml
#endif
