// The LD fill of genotype_fill() over a window of >= 2 consecutive panel blocks of one run (consecutive blocks joined by
// their cross-block LD H_<t>_<t+1>.bin; R: .ld_runs), route D: the dense R_SS of the working rows from every block first ..
// last (also one without working rows) and the H of each consecutive pair, C = I - delta (R_SS + delta I)^{-1} by the
// direct route (impute_ld_chainD.h). R (.genotype_fill_ld) takes it for a window over >= 2 blocks that route L
// (genotype_fill_chainL.cpp) does not take: K = sum k_t > m working rows, or a block without the int16 layout. Builds L
// from the blocks, the H, chain_R and build_impute_ld_chainD; the fill itself (genotypes, stage 1, stage 2, the fills
// written into the object) is fill_window (impute_fill.h).
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <exception>
#include <string>
#include <vector>
#include "host.h"
#include "impute_kernel.h"
#include "impute_ld_chainD.h"
#include "impute_fill.h"
#include "ld_cross_bin.h"

// Working rows (the panel rows of the window that are columns of the object), sorted by (block, rows): block = panel
// block (consecutive blocks of one run), rows = 0-based eigen row inside it, var_idx = 0-based column of the object, af =
// frequency of the object's counted allele, sign = +1 (counted allele = panel alt) or -1, keep_row = whether the missing
// cells of the row are filled (the other rows only condition). eigen_files: one per block first .. last (first, last = the
// blocks of the first and last working row, first < last); h_files: H_<t>_<t+1> for t = first .. last - 1. Every row of the
// object is used; the genotypes come from its planes, its observed dosage parts (on the dosage_step grid) and its
// missing-cell rows (whatever they hold now), in its current counted-allele orientation. The final fills of the kept rows
// are written into ptr itself (in place: give a fresh copy nobody else references).
// [[Rcpp::export]]
void genotype_fill_chainD_cpp(SEXP ptr, Rcpp::IntegerVector var_idx, Rcpp::CharacterVector eigen_files,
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
  if (nb < 2) plink4r::stop("route D fills a window over >= 2 blocks (here block %d only)", first);
  if (eigen_files.size() != nb) plink4r::stop("eigen_files needs one file per block %d..%d", first, last);
  if (h_files.size() != nb - 1) plink4r::stop("h_files needs %d files for blocks %d..%d", nb - 1, first, last);
  const std::vector<int> sg(sign.begin(), sign.end()), vi(var_idx.begin(), var_idx.end());
  const std::vector<double> afv(af.begin(), af.end());
  std::vector<char> kr(m, 0);
  for (int j = 0; j < m; ++j) kr[j] = keep_row[j] ? 1 : 0;
  plink4r::ImputeLD L;
  {
    Eigen::MatrixXf Rss;  // R_SS of the working rows
    {  // the eigen blocks are released before C is allocated
      std::vector<std::vector<int>> rb(nb);  // working rows per block
      for (int j = 0; j < m; ++j) rb[block[j] - first].push_back(rw[j]);
      std::vector<plink4r::EigenBlock> eb(nb);
      for (int t = 0; t < nb; ++t) {
        const std::string f = Rcpp::as<std::string>(eigen_files[t]);
        eb[t] = plink4r::read_eigen_block(f, thresh);
        for (int r : rb[t]) if (r < 0 || r >= eb[t].m) plink4r::stop("rows out of range of %s", f);
      }
      std::vector<Eigen::MatrixXf> H(nb - 1);  // H_<t>_<t+1>, cut to the eigenpairs kept
      for (int t = 0; t + 1 < nb; ++t) {
        const std::string f = Rcpp::as<std::string>(h_files[t]);
        const std::string base = f.substr(f.find_last_of("/\\") == std::string::npos ? 0 : f.find_last_of("/\\") + 1);
        try {
          H[t] = plink4r::read_cross_H(f, first + t, first + t + 1, eb[t].k, eb[t + 1].k).cast<float>();
        } catch (const std::exception& e) {
          plink4r::stop("the LD fill of blocks %d and %d needs %s (%s)", first + t, first + t + 1, base, e.what());
        }
      }
      Rss = plink4r::chain_R(eb, H, rb, T);
    }
    L = plink4r::build_impute_ld_chainD(Rss, vi, afv, sg, delta, T);
  }
  plink4r::fill_window(ptr, L, vi, afv, kr, delta, anchor_min_miss, nb_people, mem_gb, dosage_step, T);
}
