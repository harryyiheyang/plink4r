// gxe_scan(): gene-environment interaction of every variant of a PGEN or BED against the null model of the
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
#include <Eigen/Dense>
#include <cmath>
#include <string>
#include <vector>
#include "host.h"
#include "assoc_table.h"
#include "null_scores.h"
#include "resources.h"
#include "scan_run.h"
#include "scans.h"

namespace plink4r {

ScanReport gxe_scan(const GenoTable& file, const std::string& out, const View<int>& sample_idx, const NullModel& null,
                    const MatrixView<double>& E, const std::vector<std::string>& terms, int n_exp, const AssocSettings& set) {
  const int T = resolve_threads(set.threads);
  const double mem_gb = resolve_mem_gb(set.mem_gb, T);
  const bool robust = set.robust;
  const int S = E.ncol() + 1;
  if (E.nrow() != sample_idx.size()) stop("the null model does not match the samples");
  if (n_exp < 1 || n_exp > S - 1) stop("n_exp out of range");
  if (static_cast<int>(terms.size()) != S - 1) stop("E has no column names");
  check_null(null, sample_idx.size());
  const NullScores scores(null, E.begin(), S, robust, set.rank_tol, set.spa_p, set.anchor);
  ScanFile F(file, sample_idx, T);
  std::vector<NullBlock> wk = scores.workers(F, T, mem_gb, set.block);
  return scan_to_text(
      F, out, gxe_columns(terms, robust), wk, wk[0].cap, mem_gb,
      [&](NullBlock& W, int nb) { scores.compute(W, nb); },
      [&](NullBlock& W, int s, double* v) {
        if (W.rank[s] < 1) return false;
        std::vector<NullScores::Written> b(S);
        const CoefFit m = scores.fit(W, s, 1);
        scores.write(W, s, 1, m, b.data());
        v = put_marginal(v, b[0].beta, b[0].se, scores.df(1), robust, robust ? std::sqrt(m.Vr(0, 0)) : 0);
        if (W.rank[s] < S) return false;
        const CoefFit f = scores.fit(W, s, S);
        scores.write(W, s, S, f, b.data());
        for (int j = 0; j < S; ++j) v = put_coefficient(v, b[j].beta, b[j].se, robust, robust ? std::sqrt(f.Vr(j, j)) : 0);
        put_tests(v, f, n_exp, b[1].beta / b[1].se, robust);
        return true;
      });
}

}  // namespace plink4r
