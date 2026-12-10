// Layer 1 of the hap module: the bits of the haplotypes of a phased PGEN (HapStore), the read rule of one sample
// (hap_call), the store built from a file (hap_build), batches of tables of k variants (hap_tables) and the store
// behind an external pointer (hap_store). Haplotype order: sample 1 h1, sample 1 h2, sample 2 h1, ...; haplotype h is
// bit (h & 63) of word (h >> 6); the bits past the last haplotype are 0 in H and K.
#ifndef PLINK4R_HAP_STORE_H
#define PLINK4R_HAP_STORE_H

#include <Rcpp.h>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "geno_table.h"
#include "hap_kernel.h"
#include "pgen_reader.h"
#include "resources.h"

namespace plink4r {

struct HapStore {
  int nh = 0, p = 0;                         // haplotypes (2 x samples), variants
  std::size_t nw = 0;                        // words per variant = (nh + 63) / 64
  std::vector<std::uint64_t> H, K;           // p x nw: carriers of A1, known haplotypes; variant j from j * nw
  std::vector<int> n_unphased, n_missing;    // per variant: samples of each kind of unknown
};

// The tag symbol of hap external pointers; set once on the main thread when the package loads (hap.cpp).
inline SEXP& hap_tag() { static SEXP tag = R_NilValue; return tag; }

// The read rule of one sample at a variant counting ALT allele a (state, a1, a2 from PgenFile::read_haplotypes):
// 0 known (x1, x2 = the two haplotypes carry a), 1 unphased heterozygote carrying a, 2 missing call (both unknown).
// An unphased heterozygote carrying no a is known: 0, 0.
inline int hap_call(unsigned char state, unsigned char a1, unsigned char a2, unsigned char a, bool& x1, bool& x2) {
  x1 = false; x2 = false;
  if (state == PgenFile::kPhased) { x1 = a1 == a; x2 = a2 == a; return 0; }
  if (state == PgenFile::kNoCall) return 2;
  if (a1 != a && a2 != a) return 0;
  return 1;
}

// The variants vars (0-based rows of the file's variant table, p of them) at the file rows rows (0-based samples,
// n of them, in the order given), read into a HapStore. One loop iteration per variant; each writes its own words.
inline HapStore hap_build(const GenoTable& gt, const int* vars, std::ptrdiff_t p, const int* rows, std::ptrdiff_t n,
                          int threads) {
  if (gt.bed) Rcpp::stop("A BED file holds no phase: " + gt.path);
  threads = resolve_threads(threads);
  PgenFile pf(gt.path, gt.samples.size(), gt.variants.line_alleles, threads);
  HapStore S;
  S.nh = static_cast<int>(2 * n); S.p = static_cast<int>(p); S.nw = (static_cast<std::size_t>(S.nh) + 63) / 64;
  S.H.assign(static_cast<std::size_t>(p) * S.nw, 0); S.K.assign(static_cast<std::size_t>(p) * S.nw, 0);
  S.n_unphased.assign(p, 0); S.n_missing.assign(p, 0);
  long long failed = -1;
  #pragma omp parallel for num_threads(threads) schedule(static)
  for (std::ptrdiff_t j = 0; j < p; ++j) {
    const std::int32_t line = gt.variants.line[vars[j]];
    const unsigned char a = static_cast<unsigned char>(gt.variants.alt[vars[j]]);
    PgenFile::Haplotypes hp;
    if (!pf.read_haplotypes(static_cast<std::size_t>(line), thread_id(), hp)) {
      #pragma omp atomic write
      failed = line;
      continue;
    }
    std::uint64_t* Hj = S.H.data() + static_cast<std::size_t>(j) * S.nw;
    std::uint64_t* Kj = S.K.data() + static_cast<std::size_t>(j) * S.nw;
    int nu = 0, nm = 0;
    for (std::ptrdiff_t i = 0; i < n; ++i) {
      const int r = rows[i];
      bool x1, x2;
      const int st = hap_call(hp.state[r], hp.h1[r], hp.h2[r], a, x1, x2);
      if (st == 1) { ++nu; continue; }
      if (st == 2) { ++nm; continue; }
      const std::size_t h = static_cast<std::size_t>(2 * i);
      const std::uint64_t b1 = std::uint64_t(1) << (h & 63), b2 = std::uint64_t(1) << ((h + 1) & 63);
      Kj[h >> 6] |= b1; Kj[(h + 1) >> 6] |= b2;
      if (x1) Hj[h >> 6] |= b1;
      if (x2) Hj[(h + 1) >> 6] |= b2;
    }
    S.n_unphased[j] = nu; S.n_missing[j] = nm;
  }
  if (failed >= 0) Rcpp::stop(pf.failure(static_cast<std::size_t>(failed)));
  return S;
}

// The largest number of variants of a table: 2^k cells must be an int count of a buffer.
constexpr int kHapMaxK = 30;

// m tables of k variants each into out (2^k m; table i at out[i 2^k ..], cell sum_v x_v 2^v). idx: m x k, column-major
// (variant v of tuple i at idx[v m + i]), 0-based. All indices are checked before anything is written. 0, or 2 (k
// outside [1, kHapMaxK]; m < 0; a NULL buffer with m > 0; an index outside [0, p)). Reads only; one thread.
inline int hap_tables(const HapStore& S, int k, const int* idx, int m, int* out) {
  if (k < 1 || k > kHapMaxK || m < 0) return 2;
  if (m == 0) return 0;
  if (!idx || !out) return 2;
  const std::size_t mk = static_cast<std::size_t>(m) * k;
  for (std::size_t t = 0; t < mk; ++t) if (idx[t] < 0 || idx[t] >= S.p) return 2;
  const std::size_t nc = std::size_t(1) << k, nw = S.nw;
  std::vector<const std::uint64_t*> H(k), K(k);
  std::vector<std::uint64_t> cell(nc);
  for (int i = 0; i < m; ++i) {
    for (int v = 0; v < k; ++v) {
      const std::size_t o = static_cast<std::size_t>(idx[static_cast<std::size_t>(v) * m + i]) * nw;
      H[v] = S.H.data() + o; K[v] = S.K.data() + o;
    }
    hap_table_words(H.data(), K.data(), k, nw, cell.data(), out + nc * static_cast<std::size_t>(i));
  }
  return 0;
}

// The HapStore behind ptr, or nullptr when ptr is not an external pointer with the hap tag or its address is NULL
// (a saved or sent object). Allocates nothing and calls no R function that allocates, so any thread may call it.
inline const HapStore* hap_store(SEXP ptr) {
  if (TYPEOF(ptr) != EXTPTRSXP || R_ExternalPtrTag(ptr) != hap_tag()) return nullptr;
  return static_cast<const HapStore*>(R_ExternalPtrAddr(ptr));
}

}  // namespace plink4r

#endif
