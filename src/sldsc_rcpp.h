// R-side inputs of the sLDSC entry points (sldsc_univ.cpp, sldsc_multi.cpp): the control list of the R functions
// and the LD blocks as row offsets, turned into the plain structs of sldsc_kernel.h.
#ifndef PLINK4R_SLDSC_RCPP_H
#define PLINK4R_SLDSC_RCPP_H

#include <RcppEigen.h>
#include "sldsc_kernel.h"

namespace plink4r {
namespace sldsc {

inline Control control_from(const Rcpp::List& x) {
  Control ct;
  ct.intercept = Rcpp::as<bool>(x["intercept"]);
  ct.penalize_base = Rcpp::as<bool>(x["penalize_base"]);
  ct.z_max = Rcpp::as<double>(x["z_max"]);
  ct.ld_floor = Rcpp::as<double>(x["ld_floor"]);
  ct.h2_init = Rcpp::as<double>(x["h2_init"]);
  ct.eig_floor = Rcpp::as<double>(x["eig_floor"]);
  ct.n_reweight = Rcpp::as<int>(x["n_reweight"]);
  ct.grid = Rcpp::as<std::vector<double>>(x["lambda_grid"]);
  ct.lambda = Rcpp::as<double>(x["lambda"]);
  ct.tol = Rcpp::as<double>(x["tol"]);
  ct.threads = Rcpp::as<int>(x["threads"]);
  ct.pair_chunk = Rcpp::as<int>(x["pair_chunk"]);
  return ct;
}

// block: 0-based LD block of every row, nondecreasing.
inline std::vector<int> block_starts(const Rcpp::IntegerVector& block) {
  const int M = block.size();
  std::vector<int> st(1, 0);
  for (int j = 1; j < M; ++j) {
    if (block[j] < block[j - 1]) Rcpp::stop("rows must be sorted by LD block");
    if (block[j] != block[j - 1]) st.push_back(j);
  }
  st.push_back(M);
  return st;
}

}  // namespace sldsc
}  // namespace plink4r
#endif
