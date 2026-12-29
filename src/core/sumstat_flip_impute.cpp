// Flip check, then imputation, of GWAS summary statistics on one reading of each LD block: the flip step
// (sumstat_flip_step.h) drops the allele-flipped typed SNPs of the block, the imputation step
// (sumstat_impute_step.h) then imputes them with the block's other missing SNPs. The walk over the blocks is
// sumstat_blocks.h.
#include "la_dispatch.h"
#include "resources.h"
#include "sumstat.h"

namespace plink4r {

ImputeOut sumstat_flip_impute(SumstatBlocks& B, double thresh, double delta, const FlipRule& rule, int threads, FlipOut& flip) {
  const int T = resolve_threads(threads);
  if (!(delta > 0)) stop("delta must be > 0");
  rule.check();
  B.prepare();
  const LaFns& LA = la();
  flip = FlipOut(B.size());
  ImputeOut out(B.size());
  const auto cost = [](int m, int k, int nt) { return flip_cost(m, k, nt) + impute_cost(m, k, nt); };
  sumstat_walk(B, thresh, T, cost, [&](int i, const EigenBlock& ld) {
    flip_step(LA, ld, B.typed[i], B.z[i], rule, i, flip);
    impute_step(LA, ld, B.typed[i], B.z[i], delta, i, out);
  });
  return out;
}

}  // namespace plink4r
