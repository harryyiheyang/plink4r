// R's entries to the writers of geno_write() (core/geno_write.h).
#include "geno_write.h"
#include "r_types.h"

using plink4r::geno;
using plink4r::numeric;
using plink4r::view;

static Rcpp::List written(const plink4r::Written& w) {
  return Rcpp::List::create(Rcpp::Named("n_miss_call") = numeric(w.n_miss_call),
                            Rcpp::Named("n_miss_dosage") = numeric(w.n_miss_dosage));
}

// [[Rcpp::export]]
Rcpp::List geno_write_bed_cpp(SEXP ptr, std::string path, double t, Rcpp::LogicalVector write_fill, int block, int threads) {
  const plink4r::Written w = plink4r::geno_write_bed(geno(ptr), path, t, view(write_fill), block, threads);
  return Rcpp::List::create(Rcpp::Named("n_miss_call") = numeric(w.n_miss_call));
}

// [[Rcpp::export]]
Rcpp::List geno_write_pgen_cpp(SEXP ptr, std::string path, double t, bool dosage, Rcpp::LogicalVector write_fill,
                               int block, int threads) {
  return written(plink4r::geno_write_pgen(geno(ptr), path, t, dosage, view(write_fill), block, threads));
}

// [[Rcpp::export]]
Rcpp::List geno_write_vcf_cpp(SEXP ptr, std::string path, double t, bool dosage, Rcpp::LogicalVector write_fill,
                              bool ac_an, std::string header, Rcpp::CharacterVector line_start, std::string fmt,
                              int level, int ds_digits, int block, int threads) {
  return written(plink4r::geno_write_vcf(geno(ptr), path, t, dosage, view(write_fill), ac_an, header,
                                         plink4r::strings(line_start), fmt, level, ds_digits, block, threads));
}
