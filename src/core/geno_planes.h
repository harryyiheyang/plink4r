// The 2-bit genotype planes of a geno object (geno_store.h) and their popcount helpers. A named namespace, so that
// struct Geno (geno_store.h), shared by several compilation units, can hold a Planes; the tile kernels over the
// planes are in geno_kernel.h.
#ifndef PLINK4R_GENO_PLANES_H
#define PLINK4R_GENO_PLANES_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace geno_planes {

using u64 = std::uint64_t;

struct Planes {
  std::size_t words = 0;              // words is a multiple of 4
  std::vector<u64> bits;              // variant j: lo at 2jW, hi at (2j+1)W
  std::vector<std::int64_t> s, v;     // sum x and n*sum x^2 - (sum x)^2
  const u64* lo(std::size_t j) const { return bits.data() + 2 * j * words; }
  const u64* hi(std::size_t j) const { return bits.data() + (2 * j + 1) * words; }
};

inline std::size_t plane_words(std::size_t n) { return ((n + 63) / 64 + 3) / 4 * 4; }

inline int popcount64(u64 x) { return __builtin_popcountll(x); }

// Marks a function whose loops are popcounts: with GCC on x86-64 ELF it is built twice and the copy with the popcnt
// instruction is chosen at load time when the CPU has it (R's default flags target x86-64 without popcnt, where
// __builtin_popcountll is a library call). Elsewhere it is a plain function. It stands at the definition only: a caller in
// another file that saw it would choose between copies that are local to the defining file.
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
#define PLINK4R_POPCNT __attribute__((target_clones("popcnt", "default")))
#else
#define PLINK4R_POPCNT
#endif

inline void reset_planes(Planes& out, std::size_t n, std::size_t m) {
  out.words = plane_words(n);
  out.bits.assign(2 * m * out.words, 0);
  out.s.assign(m, 0);
  out.v.assign(m, 0);
}

}  // namespace geno_planes

#endif
