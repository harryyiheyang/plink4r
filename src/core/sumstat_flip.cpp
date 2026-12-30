// Flip check of GWAS summary statistics from eigen.bin: the typed SNPs whose z has the sign opposite to its
// prediction from the other typed SNPs of the block, far outside the error of that prediction (an allele-flipped
// SNP), are dropped one at a time. The walk over the blocks is sumstat_blocks.h, the step sumstat_flip_step.h; the
// per-block algebra lives in la_kernel.cpp (flip_block), compiled per instruction set.
#include "la_dispatch.h"
#include "resources.h"
#include "sumstat.h"

namespace plink4r {

FlipOut sumstat_flip(SumstatBlocks& B, double thresh, const FlipRule& rule, int threads) {
  const int T = resolve_threads(threads);
  rule.check();
  B.prepare();
  const LaFns& LA = la();
  FlipOut out(B.size());
  sumstat_walk(B, thresh, T, flip_cost,
               [&](int i, const EigenBlock& ld) { flip_step(LA, ld, B.typed[i], B.z[i], rule, i, out); });
  return out;
}

}  // namespace plink4r
