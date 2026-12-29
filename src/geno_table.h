// A genotype file as opened once: where it is, what kind (BED, PGEN or VCF), its variants (variant_text.h: a .pvar or
// VCF line with several ALT alleles is one variant per ALT) and its samples; of a VCF also where the genotypes of each
// line stand. geno_file() of R builds it and every entry that
// reads the file takes it behind an external pointer, so the .bim / .pvar and the .fam / .psam are read once.
#ifndef PLINK4R_GENO_TABLE_H
#define PLINK4R_GENO_TABLE_H

#include <Rcpp.h>
#include <string>
#include "host.h"
#include "variant_text.h"
#include "vcf_file.h"

namespace plink4r {

struct GenoTable {
  std::string path;   // the .bed / .pgen / .vcf.gz
  bool bed = false, vcf = false;
  VariantTable variants;
  SampleTable samples;
  std::vector<VcfLine> vcf_lines;  // a VCF: one per file line of `variants`
  bool vcf_dosage = false;         // a VCF: its genotypes are the dosages DS, not GT
};

// The table behind the external pointer of a geno_file() result; an error when the pointer is not of this session.
inline const GenoTable& geno_table(SEXP ptr) {
  if (TYPEOF(ptr) != EXTPTRSXP || !R_ExternalPtrAddr(ptr))
    plink4r::stop("This geno_file() result is not valid in this R session (it holds a pointer, which is neither saved "
               "nor sent to another process): call geno_file() again.");
  return *Rcpp::XPtr<GenoTable>(ptr);
}

}  // namespace plink4r

#endif
