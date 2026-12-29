// The size of a panel block for the choice of the LD fill model (genotype_fill.h): route L (genotype_fill_chainL.cpp) reads
// the plink4r int16 layout only. U is not read.
#include <fstream>
#include "eigen_bin.h"
#include "genotype_fill.h"
#include "la_dispatch.h"

namespace plink4r {

BlockSize ld_block_size(const std::string& eigen_file, double thresh) {
  std::ifstream in;
  const EigenHeader h = read_eigen_header(in, eigen_file, thresh);
  return {h.k, h.p4r && la().build_C_chainL != nullptr};
}

}  // namespace plink4r
