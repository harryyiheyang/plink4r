// Sizes of panel blocks for the choice of the LD fill model in R (.genotype_fill_ld): per eigen.bin file the eigenpairs
// kept under thresh and whether route L (genotype_fill_chainL.cpp) can read it, from the header and the eigenvalues only
// (U is not read).
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <fstream>
#include <string>
#include "eigen_bin.h"
#include "la_dispatch.h"

// files: eigen.bin of the blocks; thresh as genotype_fill_para(). Returns list(k = eigenpairs kept per block, i16 = TRUE
// when the block has the plink4r int16 layout and this build has the int16 kernel of route L (x86 SSE2)).
// [[Rcpp::export]]
Rcpp::List ld_block_k_cpp(Rcpp::CharacterVector files, double thresh) {
  const int n = files.size();
  Rcpp::IntegerVector k(n);
  Rcpp::LogicalVector i16(n);
  const bool kern = plink4r::la().build_C_chainL != nullptr;
  for (int t = 0; t < n; ++t) {
    std::ifstream in;
    const plink4r::EigenHeader h = plink4r::read_eigen_header(in, Rcpp::as<std::string>(files[t]), thresh);
    k[t] = h.k;
    i16[t] = h.p4r && kern;
  }
  return Rcpp::List::create(Rcpp::Named("k") = k, Rcpp::Named("i16") = i16);
}
