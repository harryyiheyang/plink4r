// Layer 1 of the hap module: the bits of the haplotypes of a phased PGEN (HapStore), the read rule of one sample
// (hap_call), the store built from a file (hap_build), batches of tables (hap_tables2 / hap_tables3) and the store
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

// m tables of pairs / triples into out (4 m / 8 m; table i at out[4 i ..] / out[8 i ..]). All indices are checked
// before anything is written. 0, or 2 (m < 0; a NULL buffer with m > 0; an index outside [0, p)). Reads only.
inline int hap_tables2(const HapStore& S, const int* j, const int* k, int m, int* out) {
  if (m < 0) return 2;
  if (m == 0) return 0;
  if (!j || !k || !out) return 2;
  for (int i = 0; i < m; ++i) if (j[i] < 0 || j[i] >= S.p || k[i] < 0 || k[i] >= S.p) return 2;
  const std::uint64_t* H = S.H.data(); const std::uint64_t* K = S.K.data(); const std::size_t nw = S.nw;
  for (int i = 0; i < m; ++i) {
    const std::size_t oj = static_cast<std::size_t>(j[i]) * nw, ok = static_cast<std::size_t>(k[i]) * nw;
    hap_table2_words(H + oj, K + oj, H + ok, K + ok, nw, out + 4 * static_cast<std::size_t>(i));
  }
  return 0;
}
inline int hap_tables3(const HapStore& S, const int* j, const int* k, const int* l, int m, int* out) {
  if (m < 0) return 2;
  if (m == 0) return 0;
  if (!j || !k || !l || !out) return 2;
  for (int i = 0; i < m; ++i)
    if (j[i] < 0 || j[i] >= S.p || k[i] < 0 || k[i] >= S.p || l[i] < 0 || l[i] >= S.p) return 2;
  const std::uint64_t* H = S.H.data(); const std::uint64_t* K = S.K.data(); const std::size_t nw = S.nw;
  for (int i = 0; i < m; ++i) {
    const std::size_t oj = static_cast<std::size_t>(j[i]) * nw, ok = static_cast<std::size_t>(k[i]) * nw,
                      ol = static_cast<std::size_t>(l[i]) * nw;
    hap_table3_words(H + oj, K + oj, H + ok, K + ok, H + ol, K + ol, nw, out + 8 * static_cast<std::size_t>(i));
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
