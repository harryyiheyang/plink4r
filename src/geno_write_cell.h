// The cell values that geno_write() writes, shared by its writers (geno_write_pgen.cpp: PGEN through pgenlib;
// geno_write_bed.cpp: BED; geno_write_vcf.cpp: VCF): a column of a geno object as stored with the cells that were missing in the file
// set back to missing unless its fill is written, the hard call of a value, and its dosage in 1/16384 steps.
#ifndef PLINK4R_GENO_WRITE_CELL_H
#define PLINK4R_GENO_WRITE_CELL_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include "geno_access.h"

namespace plink4r {

// Column j of the view into x (n values): as stored; when write_fill is false the cells missing in the file are NaN.
inline void geno_write_column(const GenoView& v, std::size_t j, bool write_fill, double* x) {
  geno_column(v, j, x);
  if (!write_fill)
    for (std::uint32_t i : geno_missing_rows(v, j)) x[i] = std::numeric_limits<double>::quiet_NaN();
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

}  // namespace plink4r

#endif
