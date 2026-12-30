// A genotype file as opened once: where it is, what kind (BED, PGEN or VCF), its variants (variant_text.h: a .pvar or
// VCF line with several ALT alleles is one variant per ALT) and its samples; of a VCF also where the genotypes of each
// line stand. Every entry that reads the file takes it, so the .bim / .pvar and the .fam / .psam are read once.
#ifndef PLINK4R_GENO_TABLE_H
#define PLINK4R_GENO_TABLE_H

#include <memory>
#include <string>
#include <vector>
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

// path: the .bed / .pgen; bed: whether a BED; variant_text: its .bim / .pvar (plain text); sample_text: its .fam /
// .psam. Reads the two texts.
std::unique_ptr<GenoTable> open_geno_table(const std::string& path, bool bed, const std::string& variant_text,
                                           const std::string& sample_text);

// path: a bgzip VCF; index: its .tbi / .csi, or "" (one thread then reads the file from end to end); labels, beg, end:
// the regions to take (positions 1-based, both ends included), none for the whole file; filter: the values of FILTER to
// take, none for every line; dosage: whether the genotypes to read are DS instead of GT. Reads the samples and the sites,
// not the genotypes; the lines of the table are the lines taken.
std::unique_ptr<GenoTable> open_vcf_table(const std::string& path, const std::string& index,
                                          const std::vector<std::string>& labels, const std::vector<double>& beg,
                                          const std::vector<double>& end, const std::vector<std::string>& filter,
                                          bool dosage, int threads);

}  // namespace plink4r

#endif
