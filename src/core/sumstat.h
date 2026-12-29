// The summary-statistics steps over the LD blocks of a panel. B: the typed SNPs of every block (sumstat_blocks.h); the walk
// fills in the size and seconds of each block. thresh: the eigenpairs of a block kept (eigen_bin.h).
#ifndef PLINK4R_SUMSTAT_H
#define PLINK4R_SUMSTAT_H

#include "sumstat_blocks.h"
#include "sumstat_flip_step.h"
#include "sumstat_impute_step.h"

namespace plink4r {

// sumstat_impute.cpp: the z of the other SNPs of each block and their INFO = w' R_OO w / R_jj, w = (R_OO + delta I)^{-1} R_Oj
// (the null variance of the imputed z relative to the SNP's own, its imputation quality).
ImputeOut sumstat_impute(SumstatBlocks& B, double thresh, double delta, int threads);
// sumstat_flip.cpp: the allele-flipped typed SNPs, which are taken out of B.
FlipOut sumstat_flip(SumstatBlocks& B, double thresh, const FlipRule& rule, int threads);
// sumstat_flip_impute.cpp: both on one reading of each block; the dropped SNPs are imputed with the others.
ImputeOut sumstat_flip_impute(SumstatBlocks& B, double thresh, double delta, const FlipRule& rule, int threads, FlipOut& flip);

}  // namespace plink4r
#endif
