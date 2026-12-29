// The LD fill of genotype_fill(): the missing cells of a geno object (hard calls or dosages) filled from an eigen.bin LD block
// and written into the object. The algorithm (stage 1 conditional mean, stage 2 anchor) lives in impute_kernel.h;
// the fill once L is built is fill_window (impute_fill.h).
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <vector>
#include "host.h"
#include "impute_kernel.h"
#include "impute_fill.h"

// Working rows (the panel rows of the block / window that are columns of the object, increasing): rows = 0-based eigen row,
// var_idx = 0-based column of the object, af = frequency of the object's counted allele, sign = +1 (counted allele = panel
// alt) or -1, keep_row = whether the missing cells of the row are filled (the other rows only condition). Every row of the
// object is used; the genotypes come from its planes, its observed dosage parts (on the dosage_step grid) and its missing-cell
// rows (whatever they hold now), in its current counted-allele orientation. The final fills of the kept rows are written into
// ptr itself (in place: give a fresh copy nobody else references).
// [[Rcpp::export]]
void genotype_fill_ld_cpp(SEXP ptr, Rcpp::IntegerVector var_idx, const std::string& eigen_file, Rcpp::NumericVector af,
                          Rcpp::IntegerVector sign, double thresh, double delta, double anchor_min_miss,
                          Rcpp::LogicalVector keep_row, int threads, int nb_people, double mem_gb, Rcpp::IntegerVector rows,
                          double dosage_step) {
  const int T = plink4r::resolve_threads(threads);
  const plink4r::EigenBlock eb = plink4r::read_eigen_block(eigen_file, thresh);
  const std::vector<int> rw(rows.begin(), rows.end());
  const int m = static_cast<int>(rw.size());
  if (var_idx.size() != m || af.size() != m || sign.size() != m || keep_row.size() != m)
    plink4r::stop("rows / var_idx / af / sign / keep_row differ in length");
  for (int r : rw) if (r < 0 || r >= eb.m) plink4r::stop("rows out of range of %s", eigen_file);
  const std::vector<int> sg(sign.begin(), sign.end()), vi(var_idx.begin(), var_idx.end());
  const std::vector<double> afv(af.begin(), af.end());
  std::vector<char> kr(m, 0);
  for (int j = 0; j < m; ++j) kr[j] = keep_row[j] ? 1 : 0;
  const plink4r::ImputeLD L = plink4r::build_impute_ld(eb, rw, vi, afv, sg, delta, T);
  plink4r::fill_window(ptr, L, vi, afv, kr, delta, anchor_min_miss, nb_people, mem_gb, dosage_step, T);
}
