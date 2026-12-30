// The two haplotypes of every sample at variants of a phased PGEN or VCF as two 0 / 1 matrices (haplotype.cpp).
#ifndef PLINK4R_HAPLOTYPE_H
#define PLINK4R_HAPLOTYPE_H

#include "geno_table.h"
#include "view.h"

namespace plink4r {

// variants: 0-based variants of the table, the columns (p); samples: 0-based file rows, the rows (n). h1, h2: n x p
// (kMissingInt where unknown); n_unphased, n_missing: p.
void haplotype_matrices(const GenoTable& gt, const View<int>& variants, const View<int>& samples, int* h1, int* h2,
                        int* n_unphased, int* n_missing, int threads);

}  // namespace plink4r

#endif
