// geno_write_bed_cpp(): the stored cells of a geno object written as the genotype part of a PLINK 1 .bed (SNP-major,
// hard calls only; A1 = .bim column 5). The .bim / .fam come from R (geno_write()). The records of a batch of
// variants are computed in parallel and written in order.
#include <Rcpp.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include "host.h"
#include "geno_write_cell.h"
#include "resources.h"

// ptr: the geno object; path: the .bed; t: hard-call threshold (>= 0); write_fill: per column, whether its missing
// cells are written with their fill (else missing); block: variants per parallel batch. Returns per column the
// cells written as missing.
// [[Rcpp::export]]
Rcpp::List geno_write_bed_cpp(SEXP ptr, std::string path, double t, Rcpp::LogicalVector write_fill, int block, int threads) {
  const plink4r::GenoView v = plink4r::geno_view(ptr);
  const std::size_t n = v.n, p = v.p, sb = (n + 3) / 4;
  threads = plink4r::resolve_threads(threads);
  if (static_cast<std::size_t>(write_fill.size()) != p) plink4r::stop("write_fill needs one entry per column.");
  if (t < 0) plink4r::stop("a BED file takes hard calls: give the hard-call threshold.");
  if (block < 1) plink4r::stop("block must be at least 1.");
  std::vector<char> wf(p);
  for (std::size_t j = 0; j < p; ++j) wf[j] = write_fill[j] == TRUE;
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) plink4r::stop("cannot open " + path + " for writing.");
  bool ok = std::fwrite("\x6c\x1b\x01", 1, 3, f) == 3;
  static const unsigned char kBedCode[4] = {3u, 2u, 0u, 1u};  // A1 count 0 / 1 / 2 / missing -> 11 / 10 / 00 / 01
  Rcpp::NumericVector nm_call(p);
  std::vector<double> c_call(p, 0.0);
  const std::size_t B = std::min<std::size_t>(static_cast<std::size_t>(block), std::max<std::size_t>(p, 1));
  std::vector<std::string> rec(B);
  for (std::size_t j0 = 0; j0 < p && ok; j0 += B) {
    const std::size_t nb = std::min(B, p - j0);
    #pragma omp parallel num_threads(threads)
    {
      std::vector<double> x(n);
      #pragma omp for schedule(dynamic, 1)
      for (std::ptrdiff_t bb = 0; bb < static_cast<std::ptrdiff_t>(nb); ++bb) {
        const std::size_t j = j0 + static_cast<std::size_t>(bb);
        std::string& r = rec[static_cast<std::size_t>(bb)];
        plink4r::geno_write_column(v, j, wf[j] != 0, x.data());
        r.assign(sb, '\0');
        std::size_t mc = 0;
        for (std::size_t i = 0; i < n; ++i) {
          const unsigned k = plink4r::hard_call(x[i], t);
          mc += k == 3u;
          r[i >> 2] = static_cast<char>(static_cast<unsigned char>(r[i >> 2]) | (kBedCode[k] << (2 * (i & 3u))));
        }
        c_call[j] = static_cast<double>(mc);
      }
    }
    for (std::size_t b = 0; b < nb && ok; ++b) ok = std::fwrite(rec[b].data(), 1, rec[b].size(), f) == rec[b].size();
    plink4r::check_interrupt();
  }
  if (std::fclose(f) != 0) ok = false;
  if (!ok) plink4r::stop("write error in " + path + ".");
  for (std::size_t j = 0; j < p; ++j) nm_call[j] = c_call[j];
  return Rcpp::List::create(Rcpp::Named("n_miss_call") = nm_call);
}
