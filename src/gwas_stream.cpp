// gwas_stream_cpp: gwas(): the association of one trait with every variant of a PGEN or BED against a null model that has
// been fitted once (plink4r::NullModel of null_object.h, whatever made it), streamed in blocks; the genotype matrix is
// never formed and no table of the results either (scan_to_text of scan_run.h).
//
// With the score c = g' r and the information A = g' P g of a variant (null_scores.h, S = 1),
//   beta = c / A,   se = A^-1/2:
// generalised least squares for a linear model, one step from the null model for the others; c^2 / A is the score test. A
// linear model of unrelated samples estimates its residual variance with the variant in the model: then these are the
// numbers of lm(). With a kinship the statistic is the exact one, not the GRAMMAR-GAMMA approximation. robust: also
// se = B^1/2 / A.
// A logistic or Cox model with few events: the normal distribution is not that of the score far out, and a P value of at
// most spa_p is computed by the saddlepoint approximation (event_score.h, spa.h); beta of
// a logistic model is then held by an anchor of `anchor` samples (anchor.h; < 0: the square root of the number of cases,
// 0: none), and se is |beta| over the |z| of P.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <cmath>
#include <string>
#include <vector>
#include "assoc_table.h"
#include "null_scores.h"
#include "resources.h"
#include "scan_run.h"

// file: the genotype file as opened (geno_table.h; the external pointer of geno_file()): a BED counts A1 = .bim
// column 5, a PGEN the ALT allele of each variant. out: the text file to write: CHR, BP, A1, A2 of each variant, then
// gwas_columns() (assoc_table.h) with the name `statistic` (T or Z); NA for a variant without statistics (no variation
// among the samples, or a linear combination of the covariates: identified.h, rank_tol). sample_idx: 0-based file rows of
// the samples of the null model, in its order. null: external pointer to the plink4r::NullModel. spa_p, anchor: see above; 0 for none.
// block: variants per thread (0 = from mem_gb).
// [[Rcpp::export]]
Rcpp::List gwas_stream_cpp(SEXP file, const std::string& out, const std::string& statistic,
                           Rcpp::IntegerVector sample_idx, SEXP null, bool robust, double rank_tol, double spa_p,
                           double anchor, int threads, double mem_gb, int block) {
  const int T = plink4r::resolve_threads(threads);
  mem_gb = plink4r::resolve_mem_gb(mem_gb, T);
  const plink4r::NullScores scores(plink4r::given_null(null, sample_idx.size()), nullptr, 1, robust, rank_tol, spa_p, anchor);
  plink4r::ScanFile F(plink4r::geno_table(file), sample_idx, T);
  std::vector<plink4r::NullBlock> wk = scores.workers(F, T, mem_gb, block);
  return plink4r::scan_to_text(
      F, out, plink4r::gwas_columns(statistic, robust), wk, wk[0].cap, mem_gb,
      [&](plink4r::NullBlock& W, int nb) { scores.compute(W, nb); },
      [&](plink4r::NullBlock& W, int s, double* v) {
        if (W.rank[s] < 1) return false;
        const plink4r::CoefFit f = scores.fit(W, s, 1);
        plink4r::NullScores::Written b;
        scores.write(W, s, 1, f, &b);
        plink4r::put_gwas(v, b.beta, b.se, scores.df(1));
        if (robust) plink4r::put_gwas_robust(v, f.beta[0], std::sqrt(f.Vr(0, 0)));
        return true;
      });
}
