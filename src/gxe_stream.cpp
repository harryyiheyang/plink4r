// gxe_stream_cpp: gxe(): gene-environment interaction of every variant of a PGEN or BED against the null model of the
// association test (gwas_stream.cpp; the plink4r::NullModel of null_object.h), streamed in blocks; the genotype matrix is
// never formed and no table of the results either (scan_to_text of scan_run.h).
//
// The main effects of the exposures belong to the null model. For a variant g and the S columns e_0 = 1, e_1, ..., e_{S-1}
// (exposures, then interaction covariates), Z = [g e_0, ..., g e_{S-1}], with the score c = Z' r and the information
// A = Z' P Z (null_scores.h):
//   beta = A^-1 c,   Var(beta) = A^-1   (robust: A^-1 B A^-1):
// one step from the null model for all S coefficients (generalised least squares for the linear model; its residual
// variance as in gwas_stream.cpp). The first entries, c_0 and A_00, are the association test of gwas_stream.cpp (the
// marginal effect of g); the interaction test is the Wald test of the exposure coefficients of beta, the joint test that of
// g with them. The saddlepoint approximation (spa_p) and the anchor as in gwas_stream.cpp, for every coefficient by itself, and so for the
// interaction test of one exposure; the tests of several coefficients are chi-square tests in every model.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <cmath>
#include <string>
#include <vector>
#include "host.h"
#include "assoc_table.h"
#include "null_scores.h"
#include "resources.h"
#include "scan_run.h"

// file, out, sample_idx, null, robust, rank_tol, spa_p, anchor, block: as gwas_stream_cpp; the columns after A2 are gxe_columns()
// (assoc_table.h), the interaction terms named by the columns of E. NA for a variant without statistics, and all but the
// marginal test for one whose coefficients are not all identified. E: n x (S - 1), the n_exp exposures first, then the
// interaction covariates, centred or not, with their names.
// [[Rcpp::export]]
Rcpp::List gxe_stream_cpp(SEXP file, const std::string& out, Rcpp::IntegerVector sample_idx, SEXP null,
                          Rcpp::NumericMatrix E, int n_exp, bool robust, double rank_tol, double spa_p, double anchor,
                          int threads, double mem_gb, int block) {
  const int T = plink4r::resolve_threads(threads);
  mem_gb = plink4r::resolve_mem_gb(mem_gb, T);
  const int S = E.ncol() + 1;
  if (E.nrow() != sample_idx.size()) plink4r::stop("the null model does not match the samples");
  if (n_exp < 1 || n_exp > S - 1) plink4r::stop("n_exp out of range");
  const Rcpp::List dn = E.attr("dimnames");
  if (dn.size() != 2 || Rf_isNull(dn[1])) plink4r::stop("E has no column names");
  const plink4r::NullScores scores(plink4r::given_null(null, sample_idx.size()), E.begin(), S, robust, rank_tol, spa_p, anchor);
  plink4r::ScanFile F(plink4r::geno_table(file), sample_idx, T);
  std::vector<plink4r::NullBlock> wk = scores.workers(F, T, mem_gb, block);
  return plink4r::scan_to_text(
      F, out, plink4r::gxe_columns(Rcpp::as<std::vector<std::string>>(dn[1]), robust), wk, wk[0].cap, mem_gb,
      [&](plink4r::NullBlock& W, int nb) { scores.compute(W, nb); },
      [&](plink4r::NullBlock& W, int s, double* v) {
        if (W.rank[s] < 1) return false;
        std::vector<plink4r::NullScores::Written> b(S);
        const plink4r::CoefFit m = scores.fit(W, s, 1);
        scores.write(W, s, 1, m, b.data());
        v = plink4r::put_marginal(v, b[0].beta, b[0].se, scores.df(1), robust, robust ? std::sqrt(m.Vr(0, 0)) : 0);
        if (W.rank[s] < S) return false;
        const plink4r::CoefFit f = scores.fit(W, s, S);
        scores.write(W, s, S, f, b.data());
        for (int j = 0; j < S; ++j) v = plink4r::put_coefficient(v, b[j].beta, b[j].se, robust, robust ? std::sqrt(f.Vr(j, j)) : 0);
        plink4r::put_tests(v, f, n_exp, b[1].beta / b[1].se, robust);
        return true;
      });
}
