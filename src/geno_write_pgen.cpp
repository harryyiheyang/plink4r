// geno_write_pgen_cpp(): the stored cells of a geno object written as a PLINK 2 .pgen by pgenlib's own writer
// (pgenlib/pgenlib_write.cc, the STPgenWriter of plink2), so the file is a standard compressed PGEN: hard calls as
// genovecs (LD-compressed against earlier variants where that is shorter), and dosages only for the cells whose value
// is not a whole genotype. The .pvar / .psam come from R (geno_write()). The values of a batch of variants are
// computed in parallel; pgenlib appends them one by one in order.
#include <Rcpp.h>
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>
#include "geno_write_cell.h"
#include "pgen_reader.h"
#include "pgenlib/pgenlib_write.h"
#include "resources.h"

namespace {

// The record of one variant for pgenlib: genovec (hard calls, 2 bits per sample, missing = 3), dosage_present and
// dosage_main (the cells whose dosage is not a whole genotype), and the cells written as missing.
struct PgenRecord {
  plink4r::AlignedBlock genovec, present, main;
  std::uint32_t dosage_ct = 0;
  std::size_t n_miss_call = 0, n_miss_dosage = 0;
};

// The pgenlib writer, cleaned up (and its partial file removed by pgenlib) when it goes out of scope unfinished.
struct Writer {
  plink2::STPgenWriter w;
  plink4r::AlignedBlock alloc;
  bool open = false;
  Writer() { plink2::PreinitSpgw(&w); }
  ~Writer() {
    if (open) {
      plink2::PglErr e = plink2::kPglRetSuccess;
      plink2::CleanupSpgw(&w, &e);
    }
  }
};

}  // namespace

// ptr: the geno object; path: the .pgen; t: hard-call threshold (>= 0); dosage: store dosages; write_fill: per
// column, whether its missing cells are written with their fill; block: variants per parallel batch. Returns per
// column the cells written as missing hard calls and as missing dosages.
// [[Rcpp::export]]
Rcpp::List geno_write_pgen_cpp(SEXP ptr, std::string path, double t, bool dosage, Rcpp::LogicalVector write_fill,
                               int block, int threads) {
  const plink4r::GenoView v = plink4r::geno_view(ptr);
  const std::size_t n = v.n, p = v.p;
  threads = plink4r::resolve_threads(threads);
  if (static_cast<std::size_t>(write_fill.size()) != p) Rcpp::stop("write_fill needs one entry per column.");
  if (t < 0) Rcpp::stop("a PGEN file needs the hard-call threshold.");
  if (block < 1) Rcpp::stop("block must be at least 1.");
  if (p == 0 || n == 0) Rcpp::stop("nothing to write: the geno object has no variant or no sample.");
  if (p > plink2::kPglMaxVariantCt || n > plink2::kPglMaxSampleCt) Rcpp::stop("too many variants or samples for one PGEN.");
  std::vector<char> wf(p);
  for (std::size_t j = 0; j < p; ++j) wf[j] = write_fill[j] == TRUE;

  Writer W;
  uintptr_t alloc_cl = 0;
  uint32_t max_vrec_len = 0;
  const plink2::PgenGlobalFlags gflags = dosage ? plink2::kfPgenGlobalDosagePresent : plink2::kfPgenGlobal0;
  // nonref flags not stored (REF = the object's A2), as plink2 writes a file whose REF alleles were not checked
  plink2::PglErr e = plink2::SpgwInitPhase1(path.c_str(), nullptr, nullptr, static_cast<uint32_t>(p), static_cast<uint32_t>(n), 2,
                                            plink2::kPgenWriteBackwardSeek, gflags, 0, &W.w, &alloc_cl, &max_vrec_len);
  if (e != plink2::kPglRetSuccess) Rcpp::stop("pgenlib cannot open " + path + " for writing (error " + std::to_string(static_cast<int>(e)) + ").");
  W.open = true;
  if (!W.alloc.take(alloc_cl * plink2::kCacheline)) Rcpp::stop("out of memory for the PGEN writer.");
  plink2::SpgwInitPhase2(max_vrec_len, &W.w, W.alloc.p);

  const uintptr_t geno_bytes = plink2::NypCtToVecCt(n) * plink2::kBytesPerVec;
  const uintptr_t present_bytes = plink2::BitCtToVecCt(n) * plink2::kBytesPerVec;
  const uintptr_t main_bytes = plink2::DivUp(n, 2 * plink2::kInt32PerVec) * plink2::kBytesPerVec;
  const std::size_t B = std::min<std::size_t>(static_cast<std::size_t>(block), p);
  std::vector<PgenRecord> rec(B);
  for (PgenRecord& r : rec)
    if (!r.genovec.take(geno_bytes) || !r.present.take(present_bytes) || !r.main.take(main_bytes))
      Rcpp::stop("out of memory for the PGEN records.");
  Rcpp::NumericVector nm_call(p, NA_REAL), nm_dos(p, NA_REAL);

  for (std::size_t j0 = 0; j0 < p; j0 += B) {
    const std::size_t nb = std::min(B, p - j0);
    #pragma omp parallel num_threads(threads)
    {
      std::vector<double> x(n);
      #pragma omp for schedule(dynamic, 1)
      for (std::ptrdiff_t bb = 0; bb < static_cast<std::ptrdiff_t>(nb); ++bb) {
        const std::size_t j = j0 + static_cast<std::size_t>(bb);
        PgenRecord& r = rec[static_cast<std::size_t>(bb)];
        plink4r::geno_write_column(v, j, wf[j] != 0, x.data());
        uintptr_t* gv = r.genovec.words();
        uintptr_t* pr = r.present.words();
        std::uint16_t* dm = reinterpret_cast<std::uint16_t*>(r.main.p);
        std::fill(gv, gv + geno_bytes / sizeof(uintptr_t), uintptr_t(0));
        std::fill(pr, pr + present_bytes / sizeof(uintptr_t), uintptr_t(0));
        std::uint32_t dc = 0;
        std::size_t mc = 0, md = 0;
        for (std::size_t i = 0; i < n; ++i) {
          const unsigned k = plink4r::hard_call(x[i], t);
          mc += k == 3u;
          gv[i / plink2::kBitsPerWordD2] |= static_cast<uintptr_t>(k) << (2 * (i % plink2::kBitsPerWordD2));
          if (!dosage) continue;
          if (std::isnan(x[i])) { ++md; continue; }
          const std::uint16_t d = plink4r::dosage16(x[i]);
          if (d % 16384u == 0 && k != 3u) continue;  // a whole genotype: the hard call holds it
          pr[i / plink2::kBitsPerWord] |= uintptr_t(1) << (i % plink2::kBitsPerWord);
          dm[dc++] = d;
        }
        r.dosage_ct = dc;
        r.n_miss_call = mc;
        r.n_miss_dosage = md;
      }
    }
    for (std::size_t b = 0; b < nb; ++b) {
      const PgenRecord& r = rec[b];
      e = dosage ? plink2::SpgwAppendBiallelicGenovecDosage16(r.genovec.words(), r.present.words(),
                                                             reinterpret_cast<const std::uint16_t*>(r.main.p), r.dosage_ct, &W.w)
                 : plink2::SpgwAppendBiallelicGenovec(r.genovec.words(), &W.w);
      if (e != plink2::kPglRetSuccess) Rcpp::stop("pgenlib failed to write variant " + std::to_string(j0 + b + 1) + " (error " + std::to_string(static_cast<int>(e)) + ").");
      nm_call[j0 + b] = static_cast<double>(r.n_miss_call);
      if (dosage) nm_dos[j0 + b] = static_cast<double>(r.n_miss_dosage);
    }
    Rcpp::checkUserInterrupt();
  }
  e = plink2::SpgwFinish(&W.w);
  W.open = false;
  {
    plink2::PglErr e2 = plink2::kPglRetSuccess;
    plink2::CleanupSpgw(&W.w, &e2);
  }
  if (e != plink2::kPglRetSuccess) Rcpp::stop("pgenlib failed to finish " + path + " (error " + std::to_string(static_cast<int>(e)) + ").");
  return Rcpp::List::create(Rcpp::Named("n_miss_call") = nm_call, Rcpp::Named("n_miss_dosage") = nm_dos);
}
