// Summary-statistics imputation from eigen.bin, ported from SBayesRC.QC2 0.1.4 (Yihe Yang).
// Per block: z_M = R_MO (R_OO + delta I)^{-1} z_O with R = U diag(lam) U', solved in the smallest exact space
// (missing-SNP / Woodbury eigen-space / typed-SNP), float32. The walk over the blocks is sumstat_blocks.h (each block
// read once, OpenMP over blocks, costliest first), the step sumstat_impute_step.h; the per-block algebra lives in
// la_kernel.cpp (sumstat_block), compiled per instruction set.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include "host.h"
#include "sumstat_impute_step.h"

// files: the eigen.bin of each block; blocks: their numbers (for messages and the log);
// typed_index: list of 0-based strictly increasing eigen-row indices per block; z: matching z-scores.
// Returns, per block, list(z, INFO) of length m by eigen row: typed rows keep their z with INFO = 1; every other row
// gets the imputed z and INFO = w' R_OO w / R_jj, w = (R_OO + delta I)^{-1} R_Oj (the null variance of the imputed z
// relative to the SNP's own, its imputation quality); attr block_log.
// [[Rcpp::export]]
Rcpp::List sumstat_impute_cpp(Rcpp::CharacterVector files, Rcpp::IntegerVector blocks, Rcpp::List typed_index,
                              Rcpp::List z, double thresh, double delta, int threads) {
  const int T = plink4r::resolve_threads(threads);
  if (!(delta > 0)) plink4r::stop("delta must be > 0");
  plink4r::SumstatBlocks B = plink4r::sumstat_blocks(files, blocks, typed_index, z);
  const int nb = B.size();
  const plink4r::LaFns& LA = plink4r::la();
  plink4r::ImputeOut imp(nb);
  plink4r::sumstat_walk(B, thresh, T, plink4r::impute_cost, [&](int i, const plink4r::EigenBlock& ld) {
    plink4r::impute_step(LA, ld, B.typed[i], B.z[i], delta, i, imp);
  });
  Rcpp::List out(nb);
  Rcpp::IntegerVector ntyped(nb);
  for (int i = 0; i < nb; ++i) {
    out[i] = plink4r::impute_rows(B.m[i], B.typed[i], B.z[i], imp, i);
    ntyped[i] = static_cast<int>(B.typed[i].size());
  }
  out.attr("block_log") = Rcpp::DataFrame::create(Rcpp::_["block"] = B.blocks, Rcpp::_["m"] = B.m, Rcpp::_["k"] = B.k,
                                                  Rcpp::_["n_typed"] = ntyped, Rcpp::_["method"] = imp.method,
                                                  Rcpp::_["seconds"] = B.seconds, Rcpp::_["isa"] = LA.isa);
  return out;
}
