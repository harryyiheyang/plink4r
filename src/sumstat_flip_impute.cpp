// Flip check, then imputation, of GWAS summary statistics on one reading of each LD block: the flip step
// (sumstat_flip_step.h) drops the allele-flipped typed SNPs of the block, the imputation step
// (sumstat_impute_step.h) then imputes them with the block's other missing SNPs. The walk over the blocks is
// sumstat_blocks.h.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include "host.h"
#include "sumstat_flip_step.h"
#include "sumstat_impute_step.h"

// files, blocks, typed_index, z, thresh, delta: as sumstat_impute_cpp; flip_delta, t_min, z_min, max_frac: the rule
// of the flip check (FlipRule; flip_delta is its ridge, delta the imputation's).
// Returns, per block, list(z, INFO, flip): z and INFO by eigen row as sumstat_impute_cpp, the dropped SNPs imputed;
// flip = list(index, z, zhat, t, order) of the dropped SNPs as sumstat_flip_cpp; attr block_log.
// [[Rcpp::export]]
Rcpp::List sumstat_flip_impute_cpp(Rcpp::CharacterVector files, Rcpp::IntegerVector blocks, Rcpp::List typed_index,
                                   Rcpp::List z, double thresh, double delta, double flip_delta, double t_min,
                                   double z_min, double max_frac, int threads) {
  const int T = plink4r::resolve_threads(threads);
  if (!(delta > 0)) plink4r::stop("delta must be > 0");
  const plink4r::FlipRule rule{flip_delta, t_min, z_min, max_frac};
  rule.check();
  plink4r::SumstatBlocks B = plink4r::sumstat_blocks(files, blocks, typed_index, z);
  const int nb = B.size();
  const plink4r::LaFns& LA = plink4r::la();
  plink4r::FlipOut flip(nb);
  plink4r::ImputeOut imp(nb);
  const auto cost = [](int m, int k, int nt) { return plink4r::flip_cost(m, k, nt) + plink4r::impute_cost(m, k, nt); };
  plink4r::sumstat_walk(B, thresh, T, cost, [&](int i, const plink4r::EigenBlock& ld) {
    plink4r::flip_step(LA, ld, B.typed[i], B.z[i], rule, i, flip);
    plink4r::impute_step(LA, ld, B.typed[i], B.z[i], delta, i, imp);
  });
  Rcpp::List out(nb);
  Rcpp::IntegerVector ntyped(nb), nflip(nb);
  for (int i = 0; i < nb; ++i) {
    Rcpp::List rows = plink4r::impute_rows(B.m[i], B.typed[i], B.z[i], imp, i);
    rows["flip"] = plink4r::flip_rows(flip, i);
    out[i] = rows;
    ntyped[i] = static_cast<int>(B.typed[i].size());
    nflip[i] = static_cast<int>(flip.index[i].size());
  }
  out.attr("block_log") = Rcpp::DataFrame::create(Rcpp::_["block"] = B.blocks, Rcpp::_["m"] = B.m, Rcpp::_["k"] = B.k,
                                                  Rcpp::_["n_typed"] = ntyped, Rcpp::_["n_flip"] = nflip,
                                                  Rcpp::_["capped"] = Rcpp::LogicalVector(flip.capped.begin(), flip.capped.end()),
                                                  Rcpp::_["method"] = imp.method, Rcpp::_["seconds"] = B.seconds,
                                                  Rcpp::_["isa"] = LA.isa);
  return out;
}
