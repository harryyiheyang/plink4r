// gwas_stream_cpp, gxe_stream_cpp: single-trait association (GWAS, S = 1) and G x E (S > 1) of every variant
// of a PGEN or BED with a linear or logistic null model of unrelated samples, streamed in blocks; the genotype matrix is
// never formed and no table of the results either (scan_to_text of scan_run.h).
//
// Ported from the StreamBlock scheme of GEM 2 (GPL >= 3; Hong, Chen, Pham, Pan, Salehi Nasab). For a variant let
// Z = [g, g e_1, ..., g e_{S-1}] (n x S), X the covariates (n x k, columns 0..S-1 are the intercept and the e_j),
// W = diag(w) (w = mu (1 - mu) for a logistic null model, 1 for a linear one) and r the null-model residual.
// With a basis V of span(X), V'WV = I (column_basis of W^{1/2} X, covariates.h):
//   A = Z'WZ - M'M,  c = Z'r - M'V'r,  M = V'WZ                  (A = Zt'W Zt, c = Zt'r, Zt = Z - V M)
//   B = Z'R2 Z - M2'M - M'M2 + M'(V'R2 V)M,  M2 = V'R2 Z, R2 = diag(r^2)          (robust, linear only)
// from the block products of scan_matrices.h and score_block.h with Q = WV and F = R2 V. A variant whose A_jj lost too
// much to the subtraction (kKappaMax: strong collinearity with the covariates) is recomputed from Zt. Which of the S
// coefficients have statistics: identified.h, rank_tol.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include "assoc_table.h"
#include "covariates.h"
#include "identified.h"
#include "resources.h"
#include "scan_run.h"
#include "score_block.h"

namespace {

using plink4r::ScoreBlock;

// The null model, shared by all threads, and the scores of a block of variants against it.
struct GlmScores {
  int n = 0, S = 0;
  bool logistic = false, robust = false;
  double rank_tol = 0, rr = 0;             // rr = r'r
  plink4r::Basis V;                        // W^{1/2} X's basis times W^{-1/2}
  std::vector<double> E, w, r, Vr, HV;     // n x S: 1, e_1, ...; w empty for a linear model; V'r; V'R2 V (k x k)
  std::vector<double> Q, F;                // WV and R2 V
  plink4r::ScanMatrices L;

  GlmScores(const Rcpp::NumericMatrix& X, int S_, const Rcpp::NumericVector& resid, const Rcpp::NumericVector& wt,
            bool robust_, double tol)
      : n(X.nrow()), S(S_), logistic(wt.size() > 0), robust(robust_), rank_tol(tol),
        E(X.begin(), X.begin() + static_cast<std::size_t>(X.nrow()) * S_), w(wt.begin(), wt.end()),
        r(resid.begin(), resid.end()) {
    const std::size_t N = n;
    std::vector<double> sw(N, 1.0);
    if (logistic) for (std::size_t i = 0; i < N; ++i) sw[i] = std::sqrt(w[i]);
    {
      Eigen::MatrixXd A(n, X.ncol());
      for (int c = 0; c < X.ncol(); ++c)
        for (int i = 0; i < n; ++i) A(i, c) = X(i, c) * sw[i];
      V = plink4r::column_basis(A);
    }
    const int k = V.k;
    Q.resize(N * k);
    if (robust) F.resize(N * k);
    for (int c = 0; c < k; ++c)
      for (std::size_t i = 0; i < N; ++i) {
        const double u = V.V[c * N + i];
        V.V[c * N + i] = u / sw[i];
        Q[c * N + i] = u * sw[i];
        if (robust) F[c * N + i] = r[i] * r[i] * V.V[c * N + i];
      }
    L.build(n, k, S, Q.data(), r.data(), robust ? F.data() : nullptr, logistic ? w.data() : nullptr, E.data());
    rr = plink4r::dot(r.data(), r.data(), n);
    Vr.resize(k);
    for (int c = 0; c < k; ++c) Vr[c] = plink4r::dot(&V.V[c * N], r.data(), n);
    if (!robust) return;
    HV.resize(static_cast<std::size_t>(k) * k);
    for (int a = 0; a < k; ++a)
      for (int b = a; b < k; ++b) HV[a + b * k] = HV[b + a * k] = plink4r::dot(&F[a * N], &V.V[b * N], n);
  }

  // c, A, B and rank of the nb slots of W.
  void compute(ScoreBlock& W, int nb) const {
    const int k = L.k;
    W.products(L, nb);
    std::vector<double> zz(S);
    for (int s = 0; s < nb; ++s) {
      if (W.mono[s]) continue;
      const double* M = L.M(W.c1(s));
      const double* zr = L.Zr(W.c1(s));
      double* c = W.score(s);
      double* A = W.info(s);
      if (plink4r::information(L.ZWZ(W.c2(s)), nullptr, M, k, S, A, zz.data())) {
        const double* Zt = W.projected(s, E.data(), V.V.data(), M, k);
        for (int j = 0; j < S; ++j) c[j] = plink4r::dot(Zt + static_cast<std::size_t>(j) * n, r.data(), n);
        plink4r::weighted_cross(Zt, logistic ? w.data() : nullptr, n, S, A);
        if (robust) plink4r::weighted_cross(Zt, r2(), n, S, W.meat(s));
        ++W.n_explicit;
      } else {
        for (int j = 0; j < S; ++j) c[j] = zr[j] - plink4r::dot(M + j * k, Vr.data(), k);
        if (robust) plink4r::sandwich_meat(L.ZR2Z(W.c2(s)), M, L.M2(W.c1(s)), HV.data(), k, S, W.meat(s));
      }
      W.rank[s] = plink4r::identified_columns(A, zz.data(), S, rank_tol);
    }
  }

  // The coefficients of slot s with the residual variance of the full model (df degrees of freedom; 1 for logistic).
  plink4r::CoefFit fit(ScoreBlock& W, int s, double df) const {
    plink4r::CoefFit f = plink4r::fit_coefficients(W.info(s), W.score(s), W.meat(s), S);
    if (!logistic) f.V *= residual_variance(Eigen::Map<const Eigen::VectorXd>(W.score(s), S).dot(f.beta), df);
    return f;
  }
  // explained: the part of r'r that the variant's terms take.
  double residual_variance(double explained, double df) const { return std::max(0.0, rr - explained) / df; }

 private:
  const double* r2() const { return L.L2 + static_cast<std::size_t>(n) * (S * (S + 1) / 2); }  // r^2 o e_0 o e_0
};

// What the two scans share: the checks, the null model, the file, the workers. stat: as scan_to_text(), given the
// scores first. Arguments: file, out: the genotype file as opened (geno_table.h; the external pointer of geno_file(): a
// BED counts A1 = .bim column 5, a PGEN the ALT allele of each variant) and the text file to write, with the columns
// `statistics` after CHR, BP, A1, A2. sample_idx: 0-based file rows of the analysed samples. X: n x kX covariates,
// columns 0..S-1 = intercept and the interaction variables (the exposures first, then the interaction covariates).
// resid: null residual y - mu. w: mu (1 - mu) for a logistic null, empty for linear. block: variants per thread
// (0 = from mem_gb).
template <class Stat>
Rcpp::List scan(SEXP file, const std::string& out, const std::vector<std::string>& statistics,
                const Rcpp::IntegerVector& sample_idx, const Rcpp::NumericMatrix& X, int S,
                const Rcpp::NumericVector& resid, const Rcpp::NumericVector& w, bool robust, double rank_tol, int threads,
                double mem_gb, int block, Stat stat) {
  const int T = plink4r::resolve_threads(threads), ns = sample_idx.size();
  mem_gb = plink4r::resolve_mem_gb(mem_gb, T);
  if (X.nrow() != ns || resid.size() != ns || (w.size() && w.size() != ns)) Rcpp::stop("X / resid / w do not match");
  if (S < 1 || S > X.ncol()) Rcpp::stop("S out of range");
  if (robust && w.size()) Rcpp::stop("robust standard errors are for the linear model only");
  plink4r::ScanFile F(plink4r::geno_table(file), sample_idx, T);
  const GlmScores G(X, S, resid, w, robust, rank_tol);
  const double N = ns, k = G.L.k;
  const double shared = 8.0 * N * (G.L.m1 + G.L.m2 + (robust ? 3 : 2) * k + S + 4) + 8.0 * N * X.ncol() * 2;
  const double per_thread = 8.0 * N * (1 + S) + F.thread_bytes();
  const int b = plink4r::scan_block_size(block, mem_gb, shared, per_thread, ScoreBlock::var_bytes(G.L, F.dosage),
                                         static_cast<int>(F.vi.size()), ns, T);
  std::vector<ScoreBlock> wk(T);
  for (ScoreBlock& W : wk) W.init(G.L, b, F.dosage);
  Rcpp::List res = plink4r::scan_to_text(
      F, out, statistics, wk, b, mem_gb, [&](ScoreBlock& W, int nb) { G.compute(W, nb); },
      [&](ScoreBlock& W, int s, double* v) { return stat(G, W, s, v); });
  res["df"] = N - k - S; res["df_marginal"] = N - k - 1; res["rank"] = G.L.k;
  return res;
}

}  // namespace

// The association of one trait with every variant of the file (S = 1): gwas_columns() (assoc_table.h) with T and its t
// distribution (linear) or Z and the normal (logistic). Arguments as scan().
// [[Rcpp::export]]
Rcpp::List gwas_stream_cpp(SEXP file,
                           const std::string& out, Rcpp::IntegerVector sample_idx, Rcpp::NumericMatrix X,
                           Rcpp::NumericVector resid, Rcpp::NumericVector w, bool robust, double rank_tol, int threads, double mem_gb,
                           int block) {
  return scan(file, out, plink4r::gwas_columns(w.size() ? "Z" : "T", robust), sample_idx, X, 1, resid, w, robust,
              rank_tol, threads, mem_gb, block, [](const GlmScores& G, ScoreBlock& W, int s, double* v) {
                if (W.rank[s] < 1) return false;
                const double df = static_cast<double>(G.n) - G.L.k - 1;
                const plink4r::CoefFit f = G.fit(W, s, df);
                plink4r::put_gwas(v, f.beta[0], std::sqrt(f.V(0, 0)), G.logistic ? plink4r::kNormal : df);
                if (G.robust) plink4r::put_gwas_robust(v, f.beta[0], std::sqrt(f.Vr(0, 0)));
                return true;
              });
}

// Gene-environment interaction of one trait with every variant of the file: gxe_columns() (assoc_table.h), the
// interaction terms named by terms (columns 1..S-1 of X, the n_exp exposures first). Arguments as scan().
// [[Rcpp::export]]
Rcpp::List gxe_stream_cpp(SEXP file,
                          const std::string& out, Rcpp::IntegerVector sample_idx, Rcpp::NumericMatrix X, int S,
                          int n_exp, Rcpp::CharacterVector terms, Rcpp::NumericVector resid, Rcpp::NumericVector w,
                          bool robust, double rank_tol, int threads, double mem_gb, int block) {
  if (terms.size() != S - 1) Rcpp::stop("terms do not match S");
  if (n_exp < 1 || n_exp > S - 1) Rcpp::stop("n_exp out of range");
  return scan(file, out, plink4r::gxe_columns(Rcpp::as<std::vector<std::string>>(terms), robust), sample_idx, X, S, resid,
              w, robust, rank_tol, threads, mem_gb, block, [n_exp](const GlmScores& G, ScoreBlock& W, int s, double* v) {
                if (W.rank[s] < 1) return false;
                // the marginal test of g: the model without the interaction terms
                const double a = W.info(s)[0], c = W.score(s)[0];
                const double df = static_cast<double>(G.n) - G.L.k - 1;
                const double s2 = G.logistic ? 1.0 : G.residual_variance(c * c / a, df);
                v = plink4r::put_marginal(v, c / a, std::sqrt(s2 / a), G.logistic ? plink4r::kNormal : df, G.robust,
                                          G.robust ? std::sqrt(W.meat(s)[0] / (a * a)) : 0);
                if (W.rank[s] < G.S) return false;
                plink4r::put_coefficients(v, G.fit(W, s, static_cast<double>(G.n) - G.L.k - G.S), n_exp, G.robust);
                return true;
              });
}
