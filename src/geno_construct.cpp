// geno_construct_cpp(): a matrix of allele / haplotype counts as a geno object, the object geno_open() gives for the
// same values written to a VCF and converted to PGEN by plink2. Each column becomes the PGEN record plink2 would
// store (pgen_record, the record of geno_write's PGEN writer: hard calls, and dosages in 1/16384 steps where a value
// is not a whole genotype), and the records are encoded by the PGEN reader's own encoder (geno_encode ->
// encode_variant). The object holds dosages when some record holds one, as plink2 flags such a file.
#include <Rcpp.h>
#include <cstdint>
#include <vector>
#include "geno_access.h"
#include "geno_write_cell.h"
#include "resources.h"

// M: n x k counts of A1 (NA / NaN = missing; the caller keeps them in [0, 2]); t: hard-call threshold of the records
// (plink2 --hard-call-threshold). Returns the external pointer of the object.
// [[Rcpp::export]]
SEXP geno_construct_cpp(const Rcpp::NumericMatrix& M, double t, int threads) {
  threads = plink4r::resolve_threads(threads);
  const std::size_t n = static_cast<std::size_t>(M.nrow()), k = static_cast<std::size_t>(M.ncol());
  const std::size_t gw = (n + 31) / 32, pw = (n + 63) / 64;
  std::vector<std::uint64_t> gv(k * gw, 0), present(k * pw, 0);
  std::vector<std::vector<std::uint16_t>> dos(k);
  const double* x = M.begin();
  #pragma omp parallel num_threads(threads)
  {
    std::vector<std::uint16_t> buf(n);
    #pragma omp for schedule(dynamic, 1)
    for (std::ptrdiff_t jj = 0; jj < static_cast<std::ptrdiff_t>(k); ++jj) {
      const std::size_t j = static_cast<std::size_t>(jj);
      std::size_t n_miss_call = 0, n_miss_dosage = 0;
      const std::uint32_t dc = plink4r::pgen_record(x + j * n, n, t, true, gv.data() + j * gw, present.data() + j * pw,
                                                    buf.data(), n_miss_call, n_miss_dosage);
      dos[j].assign(buf.begin(), buf.begin() + dc);
    }
  }
  bool dosage = false;
  std::vector<plink4r::GenoRecord> rec(k);
  for (std::size_t j = 0; j < k; ++j) {
    rec[j] = {gv.data() + j * gw, present.data() + j * pw, dos[j].data(), static_cast<std::uint32_t>(dos[j].size())};
    dosage = dosage || !dos[j].empty();
  }
  return plink4r::geno_encode(n, rec, dosage, threads);
}
