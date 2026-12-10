// Layer 0 of the hap module: contingency tables of two or three variants over haplotype bit vectors. Pure word
// arithmetic, nothing of R or pgenlib. A variant is two bit vectors of nw words over the haplotypes: H = the
// haplotypes that carry its A1, K = the haplotypes whose allele is known (H is a subset of K). A table of k variants
// counts the haplotypes known at all k, by cell sum_v x_v 2^v, x_v = 1 when the haplotype carries A1 of variant v.
#ifndef PLINK4R_HAP_KERNEL_H
#define PLINK4R_HAP_KERNEL_H

#include <cstddef>
#include <cstdint>

namespace plink4r {

inline int hap_popc(std::uint64_t x) { return __builtin_popcountll(x); }

// out[2^k]: cell sum_v x_v 2^v over the k variants v (bit vectors H[v], K[v], nw words each). Per word the known
// haplotypes m are split by one variant after another: cell c keeps the haplotypes whose A1 bits are the bits of c.
// KC: k fixed when compiled, every loop unrolled so the cells stay in registers.
template <int KC>
inline void hap_table_words_k(const std::uint64_t* const* H, const std::uint64_t* const* K, std::size_t nw, int* out) {
  constexpr int NC = 1 << KC;
  int acc[NC] = {0};
  for (std::size_t w = 0; w < nw; ++w) {
    std::uint64_t m = ~std::uint64_t(0), h[KC], cell[NC];
#pragma GCC unroll 8
    for (int v = 0; v < KC; ++v) { m &= K[v][w]; h[v] = H[v][w]; }
    cell[0] = m;
#pragma GCC unroll 8
    for (int v = 0; v < KC; ++v) {
#pragma GCC unroll 64
      for (int c = (1 << v) - 1; c >= 0; --c) { const std::uint64_t x = cell[c]; cell[c | (1 << v)] = x & h[v]; cell[c] = x & ~h[v]; }
    }
#pragma GCC unroll 64
    for (int c = 0; c < NC; ++c) acc[c] += hap_popc(cell[c]);
  }
  for (int c = 0; c < NC; ++c) out[c] = acc[c];
}

// The same for k known only at run time; cell: a work buffer of 2^k words.
inline void hap_table_words_any(const std::uint64_t* const* H, const std::uint64_t* const* K, int k, std::size_t nw,
                                std::uint64_t* cell, int* out) {
  const std::size_t nc = std::size_t(1) << k;
  for (std::size_t c = 0; c < nc; ++c) out[c] = 0;
  for (std::size_t w = 0; w < nw; ++w) {
    std::uint64_t m = ~std::uint64_t(0);
    for (int v = 0; v < k; ++v) m &= K[v][w];
    cell[0] = m;
    for (int v = 0; v < k; ++v) {
      const std::uint64_t h = H[v][w];
      const std::size_t half = std::size_t(1) << v;
      for (std::size_t c = half; c-- > 0;) { const std::uint64_t x = cell[c]; cell[c | half] = x & h; cell[c] = x & ~h; }
    }
    for (std::size_t c = 0; c < nc; ++c) out[c] += hap_popc(cell[c]);
  }
}

// The table of k variants: the unrolled kernel for k <= 6 (the run-time loop is several times slower there), the
// run-time loop above that. Same counts either way.
inline void hap_table_words(const std::uint64_t* const* H, const std::uint64_t* const* K, int k, std::size_t nw,
                            std::uint64_t* cell, int* out) {
  switch (k) {
    case 1: hap_table_words_k<1>(H, K, nw, out); return;
    case 2: hap_table_words_k<2>(H, K, nw, out); return;
    case 3: hap_table_words_k<3>(H, K, nw, out); return;
    case 4: hap_table_words_k<4>(H, K, nw, out); return;
    case 5: hap_table_words_k<5>(H, K, nw, out); return;
    case 6: hap_table_words_k<6>(H, K, nw, out); return;
    default: hap_table_words_any(H, K, k, nw, cell, out); return;
  }
}

}  // namespace plink4r

#endif
