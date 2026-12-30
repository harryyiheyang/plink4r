// gwas_scan(): the association of one trait with every variant of a PGEN or BED against a null model that has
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
#include <Eigen/Dense>
#include <cmath>
#include <string>
#include <vector>
#include "assoc_table.h"
#include "null_scores.h"
#include "resources.h"
#include "scan_run.h"
#include "scans.h"

namespace plink4r {

ScanReport gwas_scan(const GenoTable& file, const std::string& out, const std::string& statistic, const View<int>& sample_idx,
                     const NullModel& null, const AssocSettings& set) {
  const int T = resolve_threads(set.threads);
  const double mem_gb = resolve_mem_gb(set.mem_gb, T);
  const bool robust = set.robust;
  check_null(null, sample_idx.size());
  const NullScores scores(null, nullptr, 1, robust, set.rank_tol, set.spa_p, set.anchor);
  ScanFile F(file, sample_idx, T);
  std::vector<NullBlock> wk = scores.workers(F, T, mem_gb, set.block);
  return scan_to_text(
      F, out, gwas_columns(statistic, robust), wk, wk[0].cap, mem_gb,
      [&](NullBlock& W, int nb) { scores.compute(W, nb); },
      [&](NullBlock& W, int s, double* v) {
        if (W.rank[s] < 1) return false;
        const CoefFit f = scores.fit(W, s, 1);
        NullScores::Written b;
        scores.write(W, s, 1, f, &b);
        put_gwas(v, b.beta, b.se, scores.df(1));
        if (robust) put_gwas_robust(v, f.beta[0], std::sqrt(f.Vr(0, 0)));
        return true;
      });
}

}  // namespace plink4r
