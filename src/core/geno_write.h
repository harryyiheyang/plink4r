// The writers of a geno object: its stored cells as the genotype part of a BED, a PGEN or a VCF. The variant and sample
// texts beside a BED or PGEN are the caller's to write.
#ifndef PLINK4R_GENO_WRITE_H
#define PLINK4R_GENO_WRITE_H

#include <string>
#include <vector>
#include "geno_store.h"
#include "view.h"

namespace plink4r {

// Per column, the cells written as missing hard calls and as missing dosages (missing_real() where the file has none).
struct Written {
  std::vector<double> n_miss_call, n_miss_dosage;
};

// path: the file; t: hard-call threshold (>= 0; a VCF: < 0 for no GT); dosage: store dosages; write_fill: per column,
// whether its missing cells are written with their fill (1), else as missing; block: variants per parallel batch.
Written geno_write_bed(const geno_store::Geno& g, const std::string& path, double t, const View<int>& write_fill, int block,
                       int threads);
Written geno_write_pgen(const geno_store::Geno& g, const std::string& path, double t, bool dosage, const View<int>& write_fill,
                        int block, int threads);
// ds_digits: decimals of DS at most; ac_an: with GT, write INFO AC (ALT alleles in the called genotypes) and AN (alleles in
// them), else INFO is "."; header: the VCF header; line_start: per column, the line up to FILTER; fmt: the FORMAT field;
// level: zlib level.
Written geno_write_vcf(const geno_store::Geno& g, const std::string& path, double t, bool dosage, const View<int>& write_fill,
                       bool ac_an, const std::string& header, const std::vector<std::string>& line_start, const std::string& fmt,
                       int level, int ds_digits, int block, int threads);

}  // namespace plink4r

#endif
