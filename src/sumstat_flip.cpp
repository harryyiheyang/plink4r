// Flip check of GWAS summary statistics from eigen.bin: the typed SNPs whose z has the sign opposite to its
// prediction from the other typed SNPs of the block, far outside the error of that prediction (an allele-flipped
// SNP), are dropped one at a time. The walk over the blocks is sumstat_blocks.h, the step sumstat_flip_step.h; the
// per-block algebra lives in la_kernel.cpp (flip_block), compiled per instruction set.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include "sumstat_flip_step.h"

// files, blocks, typed_index, z: as sumstat_impute_cpp. delta, t_min, z_min, max_frac: the rule (FlipRule).
// Returns, per block, list(index, z, zhat, t, order) of its dropped SNPs (index: 0-based eigen rows; zhat and t
// when dropped; order: rank among the dropped); attr block_log.
// [[Rcpp::export]]
Rcpp::List sumstat_flip_cpp(Rcpp::CharacterVector files, Rcpp::IntegerVector blocks, Rcpp::List typed_index,
                            Rcpp::List z, double thresh, double delta, double t_min, double z_min, double max_frac,
                            int threads) {
  const int T = plink4r::resolve_threads(threads);
  const plink4r::FlipRule rule{delta, t_min, z_min, max_frac};
  rule.check();
  plink4r::SumstatBlocks B = plink4r::sumstat_blocks(files, blocks, typed_index, z);
  const int nb = B.size();
  const plink4r::LaFns& LA = plink4r::la();
  plink4r::FlipOut flip(nb);
  Rcpp::IntegerVector ntyped(nb), ndrop(nb);
  for (int i = 0; i < nb; ++i) ntyped[i] = static_cast<int>(B.typed[i].size());
  plink4r::sumstat_walk(B, thresh, T, plink4r::flip_cost, [&](int i, const plink4r::EigenBlock& ld) {
    plink4r::flip_step(LA, ld, B.typed[i], B.z[i], rule, i, flip);
  });
  Rcpp::List out(nb);
  for (int i = 0; i < nb; ++i) {
    out[i] = plink4r::flip_rows(flip, i);
    ndrop[i] = static_cast<int>(flip.index[i].size());
  }
  out.attr("block_log") = Rcpp::DataFrame::create(Rcpp::_["block"] = B.blocks, Rcpp::_["m"] = B.m, Rcpp::_["k"] = B.k,
                                                  Rcpp::_["n_typed"] = ntyped, Rcpp::_["n_drop"] = ndrop,
                                                  Rcpp::_["capped"] = Rcpp::LogicalVector(flip.capped.begin(), flip.capped.end()),
                                                  Rcpp::_["seconds"] = B.seconds, Rcpp::_["isa"] = LA.isa);
  return out;
}
