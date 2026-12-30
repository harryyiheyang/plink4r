// The haplotypes of an opened file that holds phase, a PGEN or a VCF: read_haplotypes() of the reader of its kind.
#ifndef PLINK4R_PHASED_FILE_H
#define PLINK4R_PHASED_FILE_H

#include <memory>
#include <string>
#include "host.h"
#include "geno_table.h"
#include "pgen_reader.h"
#include "vcf_file.h"

namespace plink4r {

class PhasedFile {
 public:
  PhasedFile(const GenoTable& gt, int threads) {
    if (gt.bed) plink4r::stop("A BED file holds no phase: " + gt.path);
    if (gt.vcf) vcf_.reset(new VcfFile(gt.path, gt.samples.size(), gt.vcf_lines, gt.variants.line_alleles, false, threads));
    else pgen_.reset(new PgenFile(gt.path, gt.samples.size(), gt.variants.line_alleles, threads));
  }
  bool read_haplotypes(std::size_t line, int thread, PgenFile::Haplotypes& out) {
    return vcf_ ? vcf_->read_haplotypes(line, thread, out) : pgen_->read_haplotypes(line, thread, out);
  }
  std::string failure(std::size_t line) const { return vcf_ ? vcf_->failure(line) : pgen_->failure(line); }

 private:
  std::unique_ptr<PgenFile> pgen_;
  std::unique_ptr<VcfFile> vcf_;
};

}  // namespace plink4r

#endif
