// The LD fill of genotype_fill() over a window of >= 2 consecutive panel blocks of one run (consecutive blocks joined by
// their cross-block LD H_<t>_<t+1>.bin; R: .ld_runs), route L: C in the K = sum k_t latents of every block first .. last
// (also one without working rows) with the H of each consecutive pair, block by block (impute_ld_chainL.h, la_kernel.cpp
// build_C_chainL). R (.genotype_fill_ld) takes it for a window over >= 2 blocks with K <= m working rows and the int16
// layout in every block; route D (genotype_fill_chainD.cpp) otherwise. M not positive definite is an error naming the
// blocks. Builds L from the blocks (read_eigen_block_q16: U as its stored int16), the H and build_impute_ld_chainL;
// the fill itself (genotypes, stage 1, stage 2, the fills written into the object) is fill_window (impute_fill.h).
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <exception>
#include <string>
#include <vector>
#include "host.h"
#include "impute_kernel.h"
#include "impute_ld_chainL.h"
#include "impute_fill.h"
#include "ld_cross_bin.h"

// Arguments as genotype_fill_chainD_cpp: working rows sorted by (block, rows), eigen_files one per block first .. last
// (first < last), h_files H_<t>_<t+1> for t = first .. last - 1; the final fills of the kept rows are written into ptr.
// [[Rcpp::export]]
void genotype_fill_chainL_cpp(SEXP ptr, Rcpp::IntegerVector var_idx, Rcpp::CharacterVector eigen_files,
                              Rcpp::CharacterVector h_files, Rcpp::NumericVector af, Rcpp::IntegerVector sign, double thresh,
                              double delta, double anchor_min_miss, Rcpp::LogicalVector keep_row, int threads, int nb_people,
                              double mem_gb, Rcpp::IntegerVector block, Rcpp::IntegerVector rows, double dosage_step) {
  const int T = plink4r::resolve_threads(threads);
  const std::vector<int> rw(rows.begin(), rows.end());
  const int m = static_cast<int>(rw.size());
  if (block.size() != m || var_idx.size() != m || af.size() != m || sign.size() != m || keep_row.size() != m)
    plink4r::stop("block / rows / var_idx / af / sign / keep_row differ in length");
  if (m == 0) plink4r::stop("no working rows (no panel SNP of the window is a column of the geno object)");
  for (int j = 1; j < m; ++j)
    if (block[j] < block[j - 1] || (block[j] == block[j - 1] && rw[j] <= rw[j - 1]))
      plink4r::stop("working rows must be sorted by (block, rows) without repeats");
  const int first = block[0], last = block[m - 1], nb = last - first + 1;
  if (nb < 2) plink4r::stop("route L fills a window over >= 2 blocks (here block %d only)", first);
  if (eigen_files.size() != nb) plink4r::stop("eigen_files needs one file per block %d..%d", first, last);
  if (h_files.size() != nb - 1) plink4r::stop("h_files needs %d files for blocks %d..%d", nb - 1, first, last);
  const std::vector<int> sg(sign.begin(), sign.end()), vi(var_idx.begin(), var_idx.end());
  const std::vector<double> afv(af.begin(), af.end());
  std::vector<char> kr(m, 0);
  for (int j = 0; j < m; ++j) kr[j] = keep_row[j] ? 1 : 0;
  plink4r::ImputeLD L;
  {
    std::vector<std::vector<int>> rb(nb);  // working rows per block
    for (int j = 0; j < m; ++j) rb[block[j] - first].push_back(rw[j]);
    std::vector<plink4r::EigenBlockQ16> eb(nb);
    for (int t = 0; t < nb; ++t) {
      const std::string f = Rcpp::as<std::string>(eigen_files[t]);
      eb[t] = plink4r::read_eigen_block_q16(f, thresh);
      for (int r : rb[t]) if (r < 0 || r >= eb[t].m) plink4r::stop("rows out of range of %s", f);
    }
    std::vector<Eigen::MatrixXd> H(nb - 1);  // H_<t>_<t+1>, cut to the eigenpairs kept
    for (int t = 0; t + 1 < nb; ++t) {
      const std::string f = Rcpp::as<std::string>(h_files[t]);
      const std::string base = f.substr(f.find_last_of("/\\") == std::string::npos ? 0 : f.find_last_of("/\\") + 1);
      try {
        H[t] = plink4r::read_cross_H(f, first + t, first + t + 1, eb[t].k, eb[t + 1].k);
      } catch (const std::exception& e) {
        plink4r::stop("the LD fill of blocks %d and %d needs %s (%s)", first + t, first + t + 1, base, e.what());
      }
    }
    try {
      L = plink4r::build_impute_ld_chainL(eb, H, rb, vi, afv, sg, delta, T);
    } catch (const std::exception& e) {
      plink4r::stop("route L of blocks %d..%d: %s", first, last, e.what());
    }
  }
  plink4r::fill_window(ptr, L, vi, afv, kr, delta, anchor_min_miss, nb_people, mem_gb, dosage_step, T);
}
