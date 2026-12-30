// haplotype_matrices: the two haplotypes of every sample at the variants of a PGEN or VCF file with phased hard calls, as
// two 0 / 1 matrices (samples x variants): h1 = the variant's counted allele (A1: one ALT allele of its line) on the
// first haplotype, h2 = on the second.
//
// A line is read with its phase (PhasedFile::read_haplotypes: the allele on each haplotype of every sample) and a
// variant, which counts the ALT allele a of that line, takes for each sample:
//   both alleles known and placed (a homozygote, or a heterozygote whose phase the file holds)
//                                  h1 = 1 if the first haplotype carries a, else 0; h2 the same for the second
//   missing call                   h1, h2 missing, counted in n_missing of the variant
//   heterozygote without phase     neither of its alleles is a: h1 = 0, h2 = 0;
//                                  one of them is a: h1, h2 missing, counted in n_unphased of the variant
// so a count over the rows of h1 and h2 is a count of haplotypes and never takes a heterozygote of unknown phase for
// one. n_missing and n_unphased tell the two kinds of NA of a variant apart. Variants are independent, one OpenMP
// loop over them (the variants of one line follow one another and are served by one read); every sample of the
// file is read and the requested rows are taken in the order asked for.
#include <cstdint>
#include <vector>
#include "host.h"
#include "geno_table.h"
#include "hap_store.h"
#include "missing.h"
#include "haplotype.h"
#include "pgen_reader.h"
#include "phased_file.h"
#include "resources.h"

namespace plink4r {

void haplotype_matrices(const GenoTable& gt, const View<int>& variants, const View<int>& samples, int* a1, int* a2, int* unph,
                        int* miss, int threads) {
  threads = resolve_threads(threads);
  PhasedFile pf(gt, threads);
  const std::ptrdiff_t n = samples.size(), p = variants.size();
  const int* rows = samples.begin();
  const int* vars = variants.begin();
  int failed = -1;
  #pragma omp parallel for num_threads(threads) schedule(static)
  for (std::ptrdiff_t j = 0; j < p; ++j) {
    const std::int32_t line = gt.variants.line[vars[j]];
    const unsigned char a = static_cast<unsigned char>(gt.variants.alt[vars[j]]);
    PgenFile::Haplotypes hp;
    if (!pf.read_haplotypes(static_cast<std::size_t>(line), thread_id(), hp)) {
      #pragma omp atomic write
      failed = line;
      continue;
    }
    int* c1 = a1 + j * n;
    int* c2 = a2 + j * n;
    int nu = 0, nm = 0;
    for (std::ptrdiff_t i = 0; i < n; ++i) {
      const int r = rows[i];
      bool x1, x2;
      const int st = hap_call(hp.state[r], hp.h1[r], hp.h2[r], a, x1, x2);
      c1[i] = st == 0 ? x1 : kMissingInt;
      c2[i] = st == 0 ? x2 : kMissingInt;
      nu += st == 1; nm += st == 2;
    }
    unph[j] = nu;
    miss[j] = nm;
  }
  if (failed >= 0) stop(pf.failure(static_cast<std::size_t>(failed)));
}

}  // namespace plink4r
