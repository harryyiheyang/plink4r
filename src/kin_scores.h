// The scores of a block of variants against a plink4r::KinNull (kin_sparse.h), for gwas_kin_stream.cpp (S = 1) and
// gxe_kin_stream.cpp. Null model: Omega = V^-1 = S H^-1 S, P = Omega - Omega X (X' Omega X)^-1 X' Omega, r = P y (y the
// response, or the working response of the logistic and Cox models), Q = Omega X La^-T and Vb = X La^-T with
// X' Omega X = La La'. For a variant g (centred, missing call = mean), e_0 = 1 and Z = [g e_0, ..., g e_{S-1}]:
//   c = Z' r,   A = Z' P Z = Z' Omega Z - (Q'Z)'(Q'Z).
// Z_j' Omega Z_l has two parts: sum_i om_i e_ij e_il g_i^2 over the samples without a relative (om is 0 at the others),
// and u_j' u_l, u_j = L^-1 (s_r o g_r o e_j), over the related ones: S sparse triangular solves per variant with the
// Cholesky factor of H_rr found by the null model. A variant whose A_jj lost too much to the subtraction (kKappaMax) is
// recomputed from Z - Vb Q'Z when the null model has Vb. The life-table Cox model (its columns vary within a sample) and
// the Bernstein models (Q'Z is not a projection) have none: there A is kept. A robust null model also gives
//   B = sum_i (r_i Z_i - Phi_i M)'(r_i Z_i - Phi_i M),   M = Q'Z      (sandwich_meat of score_block.h, F = r o Phi).
#ifndef PLINK4R_KIN_SCORES_H
#define PLINK4R_KIN_SCORES_H
#include <RcppEigen.h>
#include <vector>
#include "identified.h"
#include "kin_sparse.h"
#include "score_block.h"

namespace plink4r {

struct KinBlock : ScoreBlock {
  Eigen::MatrixXd U, R;  // nr x S: the related samples' scaled columns of Z, then L^-1 of them; S x S: U'U
};

class KinScores {
 public:
  ScanMatrices L;

  // E: the S - 1 interaction columns (n rows; nullptr for S = 1).
  KinScores(const KinNull& null, int ns, const double* E, int S, double rank_tol) : N_(null), tol_(rank_tol) {
    if (N_.n != ns || !N_.projected()) Rcpp::stop("the null model does not match the samples");
    const std::size_t n = N_.n;
    E_.assign(n * S, 1.0);
    if (S > 1) std::copy(E, E + n * (S - 1), E_.begin() + n);
    L.build(N_.n, N_.p, S, N_.Q(), N_.r(), N_.r_phi(), N_.om.data(), E_.data());
    Er_.resize(N_.K.nr, S);
    for (int q = 0; q < N_.K.nr; ++q)
      for (int j = 0; j < S; ++j) Er_(q, j) = N_.ss[q] * E_[j * n + N_.rs[q]];
  }

  // One worker per thread, and the variants per thread that fit the memory budget (scan_block_size).
  std::vector<KinBlock> workers(const ScanFile& F, int T, double mem_gb, int block) const {
    const double n = N_.n, nr = N_.K.nr;
    const double shared = 8.0 * n * (L.m1 + L.m2 + L.S + L.k + 1.0) + 16.0 * (2.0 * N_.K.pairs + nr) * 3 + 8.0 * nr * L.S;
    const double per_thread = 8.0 * n * (1 + L.S) + 8.0 * nr * L.S + F.thread_bytes();
    const int b = scan_block_size(block, mem_gb, shared, per_thread, ScoreBlock::var_bytes(L, F.dosage),
                                  static_cast<int>(F.vi.size()), N_.n, T);
    std::vector<KinBlock> wk(T);
    for (KinBlock& W : wk) { W.init(L, b, F.dosage); W.U.resize(N_.K.nr, L.S); }
    return wk;
  }

  // c, A, B and rank of the nb slots of W.
  void compute(KinBlock& W, int nb) const {
    const int S = L.S, k = L.k, nr = N_.K.nr;
    W.products(L, nb);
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
      if (ill && !N_.Vb.empty()) { from_projection(W, s, M, A); ++W.n_explicit; }
      W.rank[s] = identified_columns(A, zz.data(), S, tol_);
      if (L.robust)
        sandwich_meat(L.ZR2Z(W.c2(s)), M, L.M2(W.c1(s)), N_.PhiPhi.data(), k, S, W.meat(s));
    }
  }

 private:
  // A = Zt' Omega Zt, Zt = Z - Vb M.
  void from_projection(KinBlock& W, int s, const double* M, double* A) const {
    const int n = N_.n, S = L.S, nr = N_.K.nr;
    const double* Zt = W.projected(s, E_.data(), N_.Vb.data(), M, L.k);
    weighted_cross(Zt, N_.om.data(), n, S, A);
    if (nr == 0) return;
    for (int q = 0; q < nr; ++q)
      for (int j = 0; j < S; ++j) W.U(q, j) = N_.ss[q] * Zt[static_cast<std::size_t>(j) * n + N_.rs[q]];
    N_.related_cross(W.U, W.R);
    Eigen::Map<Eigen::MatrixXd>(A, S, S) += W.R;
  }

  const KinNull& N_;
  double tol_;
  std::vector<double> E_;  // n x S: 1, e_1, ..., e_{S-1}
  Eigen::MatrixXd Er_;     // nr x S: s_q e_j of the related samples, in the order of the factor
};

}  // namespace plink4r
#endif
