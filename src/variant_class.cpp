// variant_class.cpp: the R entry point of variant_class.h.

#include <Rcpp.h>
#include "host.h"
#include "variant_class.h"

// TRUE for the rows whose A1 and A2 are each one base A, C, G or T (a SNV); FALSE otherwise, NA alleles included.
// [[Rcpp::export]]
Rcpp::LogicalVector variant_is_snv_cpp(Rcpp::CharacterVector A1, Rcpp::CharacterVector A2) {
  const R_xlen_t n = A1.size();
  if (A2.size() != n) plink4r::stop("A1 and A2 must have the same length");
  Rcpp::LogicalVector out(n);
  for (R_xlen_t i = 0; i < n; ++i)
    out[i] = A1[i] != NA_STRING && A2[i] != NA_STRING &&
             plink4r::is_snv(Rcpp::as<std::string>(A1[i]), Rcpp::as<std::string>(A2[i]));
  return out;
}
