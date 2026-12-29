// The null model as a scan reads it, whatever it was fitted with. With n samples, Omega = V^-1 the inverse covariance of the
// (working) response and P = Omega - Omega X (X' Omega X)^-1 X' Omega (X the covariates; with a smoothing penalty S,
// X' Omega X + S in its place), a scan needs, for a column z of the genotypes (or of their products with an exposure),
//   z' r,   z' P z = z' Omega z - |Q' z|^2:
//   r    P y (y - mu, weighted by Omega),
//   om   the diagonal of Omega at the samples without a relative (0 at the others),
//   Q    n x p, Q Q' = Omega X (X' Omega X [+ S])^-1 X' Omega,
//   the Cholesky factor L of H_rr and the scales s_r of the related samples (kin_sparse.h; none without a kinship):
//        z' Omega z = sum om_i z_i^2 + |L^-1 (s_r o z_r)|^2.
// Makers: null_from_fit.cpp (a fit of lm, glm, gam), reml_tau_gaussian.cpp, reml_tau_binomial.cpp, reml_tau_cox.cpp,
// cox_null.cpp, bernstein_null.cpp, reml_tau_bernstein.cpp. Reader: null_scores.h.
#ifndef PLINK4R_NULL_OBJECT_H
#define PLINK4R_NULL_OBJECT_H

#include <RcppEigen.h>
#include <limits>
#include <vector>
#include "host.h"
#include "dense_ops.h"
#include "kin_sparse.h"

namespace plink4r {

// The estimator's part (KinGls) goes on living with the null model, whose factor of H is the one it left.
struct NullModel : KinGls {
  std::vector<double> om;  // n
  std::vector<double> L1;  // n x (p + 1): Q, r
  // n x p, Q = Omega Vb, Vb' Omega Vb = I: a variant can be projected itself, z - Vb Q'z. Empty when Q'z is not a
  // projection (a penalised fit, a Bernstein model) or the columns of X vary within a sample (reml_tau_cox.cpp).
  std::vector<double> Vb;
  std::vector<int> rs;     // related samples in the order of the factor
  std::vector<double> ss;  // their scale s
  // A linear model whose residual variance is estimated with the variant in the model: Omega = I, rr = y' P y and df
  // the residual degrees of freedom of the null model. df infinite: the variance is known, statistics are normal.
  double rr = 0, df = std::numeric_limits<double>::infinity();
  // Sandwich variance of the score: sample i adds u_i = r_i z_i - Phi_i Q'z, Phi = r o Q - [0 | Dr]; Dr holds the last
  // columns of Phi's second part (empty: none). Models with Omega = I only (sandwich).
  bool sandwich = false;
  std::vector<double> Dr;
  // A model of events: the outcome of sample i has mean mu_i and variance mu_i (1 - mu_i) (kBinary; logistic) or mu_i
  // (kCount; Cox, the events of the sample). event_score.h reads it, with the basis V of the covariates in these
  // variances: Vb, or Ve where that is not the one. Q = W V, except with a kinship (related), whose Q belongs to the
  // covariance of the relatives: the distribution of a score is then taken as that of unrelated samples with the same means,
  // scaled to its variance (as SAIGE, Zhou et al. 2018).
  enum Events { kNone, kBinary, kCount } events = kNone;
  std::vector<double> mu, Ve;
  bool related = false;
  double event_variance(double m) const { return events == kBinary ? m * (1.0 - m) : m; }
  const double* event_basis() const { return Ve.empty() ? Vb.data() : Ve.data(); }
  int event_rank() const { return static_cast<int>((Ve.empty() ? Vb.size() : Ve.size()) / n); }

  // After solve(h) at the estimate: om, L1 = [Q | r], Vb for S = a diag(s0) (s0 = nullptr: 1), from the unscaled
  // X (n x p) and y. set_data must have been given diag(s0) X, diag(s0) y.
  void project(const double* X, const double* y, const double* s0, double a) {
    const int nr = K.nr, m = p + 1;
    const std::size_t N = n;
    om.resize(N);
    for (int i = 0; i < n; ++i) om[i] = a * a * c * (s0 ? s0[i] * s0[i] : 1.0);
    rs.resize(nr);
    ss.resize(nr);
    for (int q = 0; q < nr; ++q) {
      const int pos = llt.permutationP().indices()[q];
      rs[pos] = K.rel[q];
      ss[pos] = a * (s0 ? s0[K.rel[q]] : 1.0);
    }
    Vb.resize(N * p);
    L1.resize(N * m);
    Eigen::Map<const Eigen::MatrixXd> Xm(X, n, p);
    Eigen::Map<const Eigen::VectorXd> yv(y, n);
    Eigen::Map<Eigen::MatrixXd> Vm(Vb.data(), n, p), Lm(L1.data(), n, m);
    Eigen::MatrixXd Li = Eigen::MatrixXd::Identity(p, p);
    xox.matrixL().solveInPlace(Li);
    Vm.noalias() = Xm * (Li.transpose() / a);
    Lm.leftCols(p) = Vm;
    Lm.col(p) = yv;
    Lm.col(p).noalias() -= Xm * beta;
    // Omega applied to the columns of L1
    Eigen::MatrixXd T(nr, m);
    for (int cc = 0; cc < m; ++cc) {
      double* col = L1.data() + cc * N;
      for (int q = 0; q < nr; ++q) T(q, cc) = ss[q] * col[rs[q]];
      for (std::size_t i = 0; i < N; ++i) col[i] *= om[i];
    }
    if (nr > 0) {
      llt.matrixL().solveInPlace(T);
      llt.matrixU().solveInPlace(T);
    }
    for (int cc = 0; cc < m; ++cc) {
      double* col = L1.data() + cc * N;
      for (int q = 0; q < nr; ++q) col[rs[q]] = ss[q] * T(q, cc);
    }
    for (int q = 0; q < nr; ++q) om[rs[q]] = 0.0;
  }

  // A model of unrelated samples: Omega = diag(w) (w empty: 1) and V (n x p) with Q = Omega V.
  void set_unrelated(std::vector<double>&& V, const std::vector<double>& w, const double* resid) {
    const std::size_t N = n;
    p = static_cast<int>(V.size() / N);
    if (w.empty()) om.assign(N, 1.0); else om = w;
    L1.resize(N * (p + 1));
    scale_rows(V.data(), om.data(), N, p, L1.data());
    std::copy(resid, resid + N, L1.begin() + N * p);
    Vb = std::move(V);
  }

  // The events of a model with a kinship from their means and the design X (n x q): Ve with
  // Ve Ve' = X (X' diag(variance) X [+ S])^-1 X'.
  void set_related_events(Events what, std::vector<double>&& means, const Eigen::Ref<const Eigen::MatrixXd>& X) {
    events = what; mu = std::move(means); related = true;
    const int q = static_cast<int>(X.cols());
    Eigen::ArrayXd s(n);
    for (int i = 0; i < n; ++i) s[i] = std::sqrt(event_variance(mu[i]));
    const Eigen::MatrixXd sX = (X.array().colwise() * s).matrix();
    Eigen::MatrixXd C = sX.transpose() * sX;
    if (S.size()) C += S;
    const Eigen::LLT<Eigen::MatrixXd> R(C);
    if (R.info() != Eigen::Success) plink4r::stop("the covariates are collinear at the weights of the null model");
    Ve.resize(static_cast<std::size_t>(n) * q);
    Eigen::Map<Eigen::MatrixXd> V(Ve.data(), n, q);
    V = X;
    R.matrixU().solveInPlace<Eigen::OnTheRight>(V);
  }

  bool ready() const { return p > 0 && L1.size() == static_cast<std::size_t>(n) * (p + 1); }
  const double* Q() const { return L1.data(); }
  const double* r() const { return L1.data() + static_cast<std::size_t>(n) * p; }

  // Phi (n x p) of the sandwich variance.
  Eigen::MatrixXd phi() const {
    Eigen::MatrixXd F = Eigen::Map<const Eigen::MatrixXd>(Q(), n, p);
    F.array().colwise() *= Eigen::Map<const Eigen::ArrayXd>(r(), n);
    const int q = static_cast<int>(Dr.size() / n);
    if (q > 0) F.rightCols(q) -= Eigen::Map<const Eigen::MatrixXd>(Dr.data(), n, q);
    return F;
  }
};

// The null model object every estimator starts from: n samples and the kinship pairs (ki, kj, kv), diagonal kd.
inline Rcpp::XPtr<NullModel> new_null(int n, const int* ki, const int* kj, const double* kv, std::size_t pairs,
                                      double kd) {
  Rcpp::XPtr<NullModel> null(new NullModel, true);
  try {
    null->init(build_kin(n, ki, kj, kv, pairs, kd));
  } catch (const std::exception& e) { plink4r::stop(e.what()); }
  return null;
}
// Without a related sample.
inline Rcpp::XPtr<NullModel> new_null(int n) { return new_null(n, nullptr, nullptr, nullptr, 0, 1.0); }

// The null model a scan is given. It lives in memory only: one read back by readRDS() or load() is empty.
inline const NullModel& given_null(SEXP null, int ns) {
  if (TYPEOF(null) != EXTPTRSXP || !R_ExternalPtrAddr(null))
    plink4r::stop("The null model is not in memory: it does not survive saving. Make it again with null_model() or null_fit().");
  const NullModel& N = *Rcpp::XPtr<NullModel>(null);
  if (N.n != ns || !N.ready()) plink4r::stop("the null model does not match the samples");
  return N;
}

}  // namespace plink4r
#endif
