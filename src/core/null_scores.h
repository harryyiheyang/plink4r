// The scores of a block of variants against a plink4r::NullModel (null_object.h), for gwas_stream.cpp (S = 1) and
// gxe_stream.cpp. For a variant g (centred, missing call = mean), e_0 = 1 and Z = [g e_0, ..., g e_{S-1}]:
//   c = Z' r,   A = Z' P Z = Z' Omega Z - (Q'Z)'(Q'Z).
// Z_j' Omega Z_l has two parts: sum_i om_i e_ij e_il g_i^2 over the samples without a relative (om is 0 at the others),
// and u_j' u_l, u_j = L^-1 (s_r o g_r o e_j), over the related ones: S sparse triangular solves per variant with the
// Cholesky factor of H_rr found by the null model. A variant whose A_jj lost too much to the subtraction (kKappaMax) is
// recomputed from Zt = Z - Vb Q'Z when the null model has Vb; else A is kept. The sandwich variance (robust) needs
//   B = sum_i (r_i Z_i - Phi_i M)'(r_i Z_i - Phi_i M),   M = Q'Z      (sandwich_meat of score_block.h, F = r o Phi).
// The block products are those of the StreamBlock scheme of GEM 2 (GPL >= 3; Hong, Chen, Pham, Pan, Salehi Nasab), see
// scan_matrices.h.
#ifndef PLINK4R_NULL_SCORES_H
#define PLINK4R_NULL_SCORES_H
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include "nmath/dist.h"
#include "host.h"
#include "coef_fit.h"
#include "event_score.h"
#include "identified.h"
#include "null_object.h"
#include "score_block.h"

namespace plink4r {

struct NullBlock : ScoreBlock {
  EventCarriers carriers;  // of the variant whose P value is computed sample by sample (event_score.h)
  Eigen::MatrixXd U, R;  // nr x S: the related samples' scaled columns of Z, then L^-1 of them; S x S: U'U
};

class NullScores {
 public:
  ScanMatrices L;

  // E: the S - 1 interaction columns (n rows; nullptr for S = 1). robust: also B (a null model with `sandwich`).
  // spa_p: in a model of events, a P value of at most spa_p is that of the saddlepoint approximation (0: none is),
  // and the coefficient of a logistic model is then held by an anchor of `anchor` samples (event_score.h, beta()).
  NullScores(const NullModel& null, const double* E, int S, bool robust, double rank_tol, double spa_p,
             double anchor)
      : N_(null), tol_(rank_tol), anchor_(anchor) {
    if (robust && !N_.sandwich)
      plink4r::stop("Robust standard errors are for the linear and the Bernstein model of unrelated samples.");
    const std::size_t n = N_.n;
    E_.assign(n * S, 1.0);
    if (S > 1) std::copy(E, E + n * (S - 1), E_.begin() + n);
    Eigen::MatrixXd F;
    if (robust) {
      F = N_.phi();
      PhiPhi_.noalias() = F.transpose() * F;
      F.array().colwise() *= Eigen::Map<const Eigen::ArrayXd>(N_.r(), N_.n);
    }
    L.build(N_.n, N_.p, S, N_.Q(), N_.r(), robust ? F.data() : nullptr, N_.om.data(), E_.data());
    Er_.resize(N_.K.nr, S);
    for (int q = 0; q < N_.K.nr; ++q)
      for (int j = 0; j < S; ++j) Er_(q, j) = N_.ss[q] * E_[j * n + N_.rs[q]];
    if (N_.events != NullModel::kNone && spa_p > 0) {
      events_.init(N_, E_.data(), S);
      z_spa_ = -p4r_qnorm5(0.5 * std::min(1.0, spa_p), 0.0, 1.0, 1, 0);
    }
  }

  // The coefficients of the first S1 columns of Z (1: g alone; S: all) for slot s, with their variances. The variance of the
  // residuals is estimated with these terms in the model when the null model says so (df).
  CoefFit fit(NullBlock& W, int s, int S1) const {
    CoefFit f = fit_coefficients(W.info(s), W.score(s), W.meat(s), S1);
    if (std::isfinite(N_.df))
      f.V *= std::max(0.0, N_.rr - Eigen::Map<const Eigen::VectorXd>(W.score(s), S1).dot(f.beta)) / df(S1);
    return f;
  }
  // The degrees of freedom of the t distribution of a coefficient of that model (infinite: normal).
  double df(int S1) const { return N_.df - S1; }

  // The coefficients of fit() as they are written: beta and its standard error. Where the saddlepoint approximation applies,
  // beta is that of the anchored model, which has all S1 terms, and |beta| / se the |z| of the P value of the
  // approximation. V and the tests of several coefficients stay those of the normal approximation. S1: as fit().
  struct Written { double beta, se; };
  void write(NullBlock& W, int s, int S1, const CoefFit& f, Written* out) const {
    std::vector<double> z(S1, 0.0);  // |z| of the coefficients that take the approximation
    bool any = false;
    for (int j = 0; j < S1; ++j) {
      out[j] = {f.beta[j], std::sqrt(f.V(j, j))};
      const double zj = f.beta[j] / out[j].se;
      if (!(std::fabs(zj) >= z_spa_)) continue;
      if (W.carriers.slot != s) events_.load(W, s, N_.related ? nullptr : L.M(W.c1(s)), W.info(s), W.carriers);
      Eigen::VectorXd a = Eigen::VectorXd::Zero(L.S);
      a.head(S1) = f.V.col(j) / f.V(j, j);  // the score of coefficient j given the others is a' c, its variance 1 / V_jj
      events_.direct(W.carriers, a);
      z[j] = events_.tail_z(W.carriers, zj);
      any = true;
    }
    if (!any) return;
    const Eigen::VectorXd b = events_.beta(W.carriers, f.beta.head(S1), anchor_);
    for (int j = 0; j < S1; ++j)
      if (z[j] > 0) out[j] = {b[j], std::fabs(b[j]) / z[j]};
  }

  // One worker per thread, and the variants per thread that fit the memory budget (scan_block_size).
  std::vector<NullBlock> workers(const ScanFile& F, int T, double mem_gb, int block) const {
    const double n = N_.n, nr = N_.K.nr;
    const double shared = 8.0 * n * (L.m1 + L.m2 + L.S + (N_.Vb.empty() ? 1.0 : 2.0) * L.k + 1.0) +
                          16.0 * (2.0 * N_.K.pairs + nr) * 3 + 8.0 * nr * L.S +
                          (std::isfinite(z_spa_) ? EventScore::shared_bytes(N_.n, 2 * L.k) : 0.0);
    const double per_thread = 8.0 * n * (1 + L.S) + 8.0 * nr * L.S + F.thread_bytes() +
                              (std::isfinite(z_spa_) ? EventScore::thread_bytes(N_.n, L.S) : 0.0);
    const int b = scan_block_size(block, mem_gb, shared, per_thread, ScoreBlock::var_bytes(L, F.dosage),
                                  static_cast<int>(F.vi.size()), N_.n, T);
    std::vector<NullBlock> wk(T);
    for (NullBlock& W : wk) { W.init(L, b, F.dosage); W.U.resize(N_.K.nr, L.S); }
    return wk;
  }

  // c, A, B and rank of the nb slots of W.
  void compute(NullBlock& W, int nb) const {
    const int S = L.S, k = L.k, nr = N_.K.nr;
    W.products(L, nb);
    W.carriers.slot = -1;
    std::vector<double> zz(S);
    for (int s = 0; s < nb; ++s) {
      if (W.mono[s]) continue;
      const double* M = L.M(W.c1(s));
      double* A = W.info(s);
      std::copy(L.Zr(W.c1(s)), L.Zr(W.c1(s)) + S, W.score(s));
      if (nr > 0) {
        for (int q = 0; q < nr; ++q) W.U.row(q) = W.value(s, N_.rs[q]) * Er_.row(q);
        N_.related_cross(W.U, W.R);
      }
      const bool ill = information(L.ZWZ(W.c2(s)), nr > 0 ? W.R.data() : nullptr, M, k, S, A, zz.data());
      if (L.robust) sandwich_meat(L.ZR2Z(W.c2(s)), M, L.M2(W.c1(s)), PhiPhi_.data(), k, S, W.meat(s));
      if (ill && !N_.Vb.empty()) { from_projection(W, s, M); ++W.n_explicit; }
      W.rank[s] = identified_columns(A, zz.data(), S, tol_);
    }
  }

 private:
  // c = Zt' r, A = Zt' Omega Zt, B = Zt' diag(r^2) Zt, Zt = Z - Vb M.
  void from_projection(NullBlock& W, int s, const double* M) const {
    const int n = N_.n, S = L.S, nr = N_.K.nr;
    double* A = W.info(s);
    const double* Zt = W.projected(s, E_.data(), N_.Vb.data(), M, L.k);
    for (int j = 0; j < S; ++j) W.score(s)[j] = dot(Zt + static_cast<std::size_t>(j) * n, N_.r(), n);
    weighted_cross(Zt, N_.om.data(), n, S, A);
    if (L.robust) weighted_cross(Zt, L.L2 + static_cast<std::size_t>(n) * (S * (S + 1) / 2), n, S, W.meat(s));
    if (nr == 0) return;
    for (int q = 0; q < nr; ++q)
      for (int j = 0; j < S; ++j) W.U(q, j) = N_.ss[q] * Zt[static_cast<std::size_t>(j) * n + N_.rs[q]];
    N_.related_cross(W.U, W.R);
    Eigen::Map<Eigen::MatrixXd>(A, S, S) += W.R;
  }

  const NullModel& N_;
  Eigen::MatrixXd PhiPhi_;  // p x p: Phi'Phi
  double tol_, anchor_;
  EventScore events_;
  double z_spa_ = std::numeric_limits<double>::infinity();  // the |z| of spa_p
  std::vector<double> E_;  // n x S: 1, e_1, ..., e_{S-1}
  Eigen::MatrixXd Er_;     // nr x S: s_q e_j of the related samples, in the order of the factor
};

}  // namespace plink4r
#endif
