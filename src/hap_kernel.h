// Layer 0 of the hap module: contingency tables of two or three variants over haplotype bit vectors. Pure word
// arithmetic, nothing of R or pgenlib. A variant is two bit vectors of nw words over the haplotypes: H = the
// haplotypes that carry its A1, K = the haplotypes whose allele is known (H is a subset of K). A table counts the
// haplotypes known at every variant of its tuple, by cell x_j + 2 x_k (+ 4 x_l), x = 1 when the haplotype carries A1.
#ifndef PLINK4R_HAP_KERNEL_H
#define PLINK4R_HAP_KERNEL_H

#include <cstddef>
#include <cstdint>

namespace plink4r {

inline int hap_popc(std::uint64_t x) { return __builtin_popcountll(x); }

// out[4]: cells x_j + 2 x_k.
inline void hap_table2_words(const std::uint64_t* Hj, const std::uint64_t* Kj, const std::uint64_t* Hk,
                             const std::uint64_t* Kk, std::size_t nw, int* out) {
  int n = 0, c1 = 0, c2 = 0, c3 = 0;
  for (std::size_t w = 0; w < nw; ++w) {
    const std::uint64_t m = Kj[w] & Kk[w], a = Hj[w] & m, b = Hk[w] & m;
    n += hap_popc(m); c1 += hap_popc(a & ~b); c2 += hap_popc(b & ~a); c3 += hap_popc(a & b);
  }
  out[0] = n - c1 - c2 - c3; out[1] = c1; out[2] = c2; out[3] = c3;
}

// out[8]: cells x_j + 2 x_k + 4 x_l.
inline void hap_table3_words(const std::uint64_t* Hj, const std::uint64_t* Kj, const std::uint64_t* Hk,
                             const std::uint64_t* Kk, const std::uint64_t* Hl, const std::uint64_t* Kl,
                             std::size_t nw, int* out) {
  int n = 0, c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (std::size_t w = 0; w < nw; ++w) {
    const std::uint64_t m = Kj[w] & Kk[w] & Kl[w], a = Hj[w] & m, b = Hk[w] & m, d = Hl[w] & m;
    n += hap_popc(m);
    c[1] += hap_popc(a & ~b & ~d); c[2] += hap_popc(~a & b & ~d); c[3] += hap_popc(a & b & ~d);
    c[4] += hap_popc(~a & ~b & d); c[5] += hap_popc(a & ~b & d); c[6] += hap_popc(~a & b & d);
    c[7] += hap_popc(a & b & d);
  }
  c[0] = n - c[1] - c[2] - c[3] - c[4] - c[5] - c[6] - c[7];
  for (int i = 0; i < 8; ++i) out[i] = c[i];
}

}  // namespace plink4r

#endif
