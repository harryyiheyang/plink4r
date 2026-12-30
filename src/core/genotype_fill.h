// The LD fill of the missing cells of a geno object, over the panel rows of one window that are columns of the object.
#ifndef PLINK4R_GENOTYPE_FILL_H
#define PLINK4R_GENOTYPE_FILL_H

#include <string>
#include <vector>
#include "geno_store.h"

namespace plink4r {

// The working rows, sorted by (block, row): block = panel block (a window over >= 2 blocks; empty for one), row = 0-based
// eigen row inside it, var = 0-based column of the object, af = frequency of the object's counted allele, sign = +1 (counted
// allele = panel alt) or -1, keep = whether the missing cells of the row are filled (the other rows only condition).
struct FillRows {
  std::vector<int> block, row, var, sign;
  std::vector<double> af;
  std::vector<char> keep;
  int size() const { return static_cast<int>(row.size()); }
};
struct FillSettings {
  double thresh = 0, delta = 0, anchor_min_miss = 0;
  int nb_people = 0;
  double mem_gb = 0, dosage_step = 0;
  int threads = 0;
};

// Every sample of the object is used; the genotypes come from its planes, its observed dosage parts (on the dosage_step grid)
// and its missing-cell rows (whatever they hold now), in its current counted-allele orientation. The final fills of the kept
// rows are written into g itself.
// genotype_fill_ld.cpp: one block, its eigen.bin.
void genotype_fill_ld(geno_store::Geno& g, const FillRows& rows, const std::string& eigen_file, const FillSettings& set);
// A window over >= 2 consecutive blocks of one run. eigen_files: one per block first .. last (the blocks of the first and last
// working row, first < last); h_files: H_<t>_<t+1> for t = first .. last - 1.
void genotype_fill_chainD(geno_store::Geno& g, const FillRows& rows, const std::vector<std::string>& eigen_files,
                          const std::vector<std::string>& h_files, const FillSettings& set);
void genotype_fill_chainL(geno_store::Geno& g, const FillRows& rows, const std::vector<std::string>& eigen_files,
                          const std::vector<std::string>& h_files, const FillSettings& set);

// ld_block_k.cpp: the eigenpairs of a block kept under thresh, and whether it has the plink4r int16 layout and this build the
// int16 kernel of route L (x86 SSE2). Read from the header and the eigenvalues only.
struct BlockSize {
  int k = 0;
  bool i16 = false;
};
BlockSize ld_block_size(const std::string& eigen_file, double thresh);

}  // namespace plink4r
#endif
