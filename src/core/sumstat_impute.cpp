// Summary-statistics imputation from eigen.bin, ported from SBayesRC.QC2 0.1.4 (Yihe Yang).
// Per block: z_M = R_MO (R_OO + delta I)^{-1} z_O with R = U diag(lam) U', solved in the smallest exact space
// (missing-SNP / Woodbury eigen-space / typed-SNP), float32. The walk over the blocks is sumstat_blocks.h (each block
// read once, OpenMP over blocks, costliest first), the step sumstat_impute_step.h; the per-block algebra lives in
// la_kernel.cpp (sumstat_block), compiled per instruction set.
#include "la_dispatch.h"
#include "resources.h"
#include "sumstat.h"

namespace plink4r {

ImputeOut sumstat_impute(SumstatBlocks& B, double thresh, double delta, int threads) {
  const int T = resolve_threads(threads);
  if (!(delta > 0)) stop("delta must be > 0");
  B.prepare();
  const LaFns& LA = la();
  ImputeOut out(B.size());
  sumstat_walk(B, thresh, T, impute_cost,
               [&](int i, const EigenBlock& ld) { impute_step(LA, ld, B.typed[i], B.z[i], delta, i, out); });
  return out;
}

}  // namespace plink4r
