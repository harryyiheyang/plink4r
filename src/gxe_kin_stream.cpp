// gxe_kin_stream_cpp: gene-environment interaction of every variant of a PGEN or BED against the null model of
// gwas_kin_stream.cpp (the plink4r::KinNull of kin_sparse.h: linear, logistic, Cox or Bernstein, with a sparse kinship or
// with no related sample), streamed in blocks; the genotype matrix is never formed and no table of the results either
// (scan_to_text of scan_run.h).
//
// The null model is the one of the association test, with the same kinship parameter; the exposures are columns of its
// design. For a variant g and the S columns e_0 = 1, e_1, ..., e_{S-1} (exposures, then interaction covariates),
// Z = [g e_0, ..., g e_{S-1}], with the score c = Z' r and the information A = Z' P Z (kin_scores.h):
//   beta = A^-1 c,   Var(beta) = A^-1   (robust: A^-1 B A^-1):
// one step from the null model for all S coefficients (generalised least squares for the linear model). The first
// entries, c_0 and A_00, are the association test of gwas_kin_stream.cpp (the marginal effect of g); the interaction
// test is the Wald test of the exposure coefficients of beta, the joint test that of g with them.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <cmath>
#include <string>
#include <vector>
#include "assoc_table.h"
#include "kin_scores.h"
#include "resources.h"
#include "scan_run.h"

// file, out, sample_idx, null, rank_tol, block: as gwas_kin_stream_cpp; the columns after A2 are gxe_columns()
// (assoc_table.h), the interaction terms named by the columns of E. NA for a variant without statistics, and all but the
// marginal test for one whose coefficients are not all identified. E: n x (S - 1), the n_exp exposures first, then the
// interaction covariates (columns of the design of the null model, centred or not), with their names.
// [[Rcpp::export]]
Rcpp::List gxe_kin_stream_cpp(SEXP file,
                             const std::string& out, Rcpp::IntegerVector sample_idx, SEXP null,
                             Rcpp::NumericMatrix E, int n_exp, double rank_tol, int threads, double mem_gb, int block) {
  const int T = plink4r::resolve_threads(threads);
  mem_gb = plink4r::resolve_mem_gb(mem_gb, T);
  const int S = E.ncol() + 1;
  if (E.nrow() != sample_idx.size()) Rcpp::stop("the null model does not match the samples");
  if (n_exp < 1 || n_exp > S - 1) Rcpp::stop("n_exp out of range");
  const Rcpp::List dn = E.attr("dimnames");
  if (dn.size() != 2 || Rf_isNull(dn[1])) Rcpp::stop("E has no column names");
  const Rcpp::XPtr<plink4r::KinNull> np(null);
  const plink4r::KinScores scores(*np, sample_idx.size(), E.begin(), S, rank_tol);
  plink4r::ScanFile F(plink4r::geno_table(file), sample_idx, T);
  std::vector<plink4r::KinBlock> wk = scores.workers(F, T, mem_gb, block);
  const bool robust = np->robust;
  return plink4r::scan_to_text(
      F, out, plink4r::gxe_columns(Rcpp::as<std::vector<std::string>>(dn[1]), robust), wk, wk[0].cap, mem_gb,
      [&](plink4r::KinBlock& W, int nb) { scores.compute(W, nb); },
      [&](plink4r::KinBlock& W, int s, double* v) {
        if (W.rank[s] < 1) return false;
        const double A = W.info(s)[0];
        v = plink4r::put_marginal(v, W.score(s)[0] / A, std::sqrt(1.0 / A), plink4r::kNormal, robust,
                                  robust ? std::sqrt(W.meat(s)[0]) / A : 0);
        if (W.rank[s] < S) return false;
        plink4r::put_coefficients(v, plink4r::fit_coefficients(W.info(s), W.score(s), W.meat(s), S), n_exp, robust);
        return true;
      });
}
