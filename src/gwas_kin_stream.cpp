// gwas_kin_stream_cpp: the kinship route of gwas(): mixed-model association of every variant of a PGEN or BED with a
// sparse kinship (fastGWA; Jiang et al. 2019), streamed in blocks; the genotype matrix is never formed and no table of
// the results either (scan_to_text of scan_run.h).
//
// Null model: the plink4r::KinNull left by reml_tau_gaussian.cpp / reml_tau_binomial.cpp / reml_tau_cox.cpp /
// cox_null.cpp / bernstein_null.cpp / reml_tau_bernstein.cpp. With the score c = g' r and the information A = g' P g of
// a variant (kin_scores.h, S = 1),
//   beta = c / A,   se = A^-1/2,   chi2 = c^2 / A
// (generalised least squares; for the logistic and Cox models on the working response, one step from the null). The exact
// statistic, not the GRAMMAR-GAMMA approximation. With a robust null model also se = B^1/2 / A.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <cmath>
#include <string>
#include <vector>
#include "assoc_table.h"
#include "kin_scores.h"
#include "resources.h"
#include "scan_run.h"

// file: the genotype file as opened (geno_table.h; the external pointer of geno_file()): a BED counts A1 = .bim
// column 5, a PGEN the ALT allele of each variant. out: the text file to write: CHR, BP, A1, A2 of each variant, then
// gwas_columns() (assoc_table.h) with the name `statistic` (T or Z) and the normal P; NA for a variant without
// statistics (no variation among the samples, or a linear combination of the covariates: identified.h, rank_tol).
// sample_idx: 0-based file rows of the analysed samples. null: external pointer to the plink4r::KinNull of the analysis
// samples (in the order of sample_idx), projected. block: variants per thread (0 = from mem_gb).
// [[Rcpp::export]]
Rcpp::List gwas_kin_stream_cpp(SEXP file,
                              const std::string& out, const std::string& statistic, Rcpp::IntegerVector sample_idx,
                              SEXP null, double rank_tol, int threads, double mem_gb, int block) {
  const int T = plink4r::resolve_threads(threads);
  mem_gb = plink4r::resolve_mem_gb(mem_gb, T);
  const Rcpp::XPtr<plink4r::KinNull> np(null);
  const plink4r::KinScores scores(*np, sample_idx.size(), nullptr, 1, rank_tol);
  plink4r::ScanFile F(plink4r::geno_table(file), sample_idx, T);
  std::vector<plink4r::KinBlock> wk = scores.workers(F, T, mem_gb, block);
  const bool robust = np->robust;
  return plink4r::scan_to_text(
      F, out, plink4r::gwas_columns(statistic, robust), wk, wk[0].cap, mem_gb,
      [&](plink4r::KinBlock& W, int nb) { scores.compute(W, nb); },
      [&](plink4r::KinBlock& W, int s, double* v) {
        if (W.rank[s] < 1) return false;
        const double A = W.A[s], beta = W.c[s] / A;
        plink4r::put_gwas(v, beta, std::sqrt(1.0 / A), plink4r::kNormal);
        if (robust) plink4r::put_gwas_robust(v, beta, std::sqrt(W.B[s]) / A);
        return true;
      });
}
