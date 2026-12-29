// The cell values that geno_write() writes, shared by its writers (geno_write_pgen.cpp: PGEN through pgenlib;
// geno_write_bed.cpp: BED; geno_write_vcf.cpp: VCF): a column of a geno object as stored with the cells that were missing in the file
// set back to missing unless its fill is written, the hard call of a value, its dosage in 1/16384 steps, and the PGEN
// record of a column of values (pgen_record).
#ifndef PLINK4R_GENO_WRITE_CELL_H
#define PLINK4R_GENO_WRITE_CELL_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include "geno_access.h"

namespace plink4r {

// Column j of g into x (n values): as stored; when write_fill is false the cells missing in the file are NaN.
inline void geno_write_column(const geno_store::Geno& g, std::size_t j, bool write_fill, double* x) {
  geno_column(g, j, x);
  if (!write_fill)
    for (std::uint32_t i : geno_missing_rows(g, j)) x[i] = std::numeric_limits<double>::quiet_NaN();
}

// Hard call of a value x under threshold t: k = round(x) within 0..2 when |x - k| <= t (plink2
// --hard-call-threshold), else 3 (missing). x NaN or t < 0 (no hard calls) give 3. The 1e-9 absorbs the rounding
// of x itself (a stored dosage is a double), so a value exactly t from k is called.
inline unsigned hard_call(double x, double t) {
  if (t < 0 || std::isnan(x)) return 3u;
  const double k = std::min(2.0, std::max(0.0, std::floor(x + 0.5)));
  return std::fabs(x - k) <= t + 1e-9 ? static_cast<unsigned>(k) : 3u;
}

// x clipped to [0, 2] in 1/16384 steps per allele (0..32768), the dosage unit of PGEN; x must not be NaN.
inline std::uint16_t dosage16(double x) {
  return static_cast<std::uint16_t>(std::lround(std::min(2.0, std::max(0.0, x)) * 16384.0));
}

// The PGEN record of a column of n values x (NaN = missing) under hard-call threshold t: the hard calls into gv
// (2 bits per row, 32 rows per word, first row in the low bits, 3 = missing; (n + 31) / 32 words) and, when dosage,
// the cells whose dosage is not a whole genotype into present (1 bit per row; (n + 63) / 64 words) and main (their
// dosages in 1/16384 steps, row order; room for n). gv and present are zeroed by the caller. n_miss_call: the cells
// written as missing hard calls; n_miss_dosage: the cells without a dosage (0 when not dosage). Returns the count
// of dosages in main.
inline std::uint32_t pgen_record(const double* x, std::size_t n, double t, bool dosage, std::uint64_t* gv,
                                 std::uint64_t* present, std::uint16_t* main, std::size_t& n_miss_call,
                                 std::size_t& n_miss_dosage) {
  constexpr std::size_t kWordBits = std::numeric_limits<std::uint64_t>::digits, kWordRows = kWordBits / 2;
  std::uint32_t dc = 0;
  std::size_t mc = 0, md = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const unsigned k = hard_call(x[i], t);
    mc += k == 3u;
    gv[i / kWordRows] |= static_cast<std::uint64_t>(k) << (2 * (i % kWordRows));
    if (!dosage) continue;
    if (std::isnan(x[i])) { ++md; continue; }
    const std::uint16_t d = dosage16(x[i]);
    if (d % 16384u == 0 && k != 3u) continue;  // a whole genotype: the hard call holds it
    present[i / kWordBits] |= std::uint64_t(1) << (i % kWordBits);
    main[dc++] = d;
  }
  n_miss_call = mc;
  n_miss_dosage = md;
  return dc;
}

}  // namespace plink4r

#endif
