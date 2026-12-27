// The null model of a Gaussian transformation model for unrelated samples ("most likely transformation"; Hothorn,
// Moest & Buehlmann 2018), with an increasing Bernstein polynomial as the transformation of the phenotype:
//   h(y) = X beta + e,   e ~ N(0, 1),
// by maximum likelihood in (h, beta). With t = (y - a) / (b - a), a and b the `tail` and 1 - `tail` quantiles of y,
//   h(y) = sum_j delta_j C_j(t),   C_j = sum_{k >= j} B_{k,M}(t),   h'(t) = sum_j delta_j M B_{j-1,M-1}(t)
// (j = 1..M, M = order; the constant of h is the intercept of X, the scale of h the residual variance 1), and
// outside [a, b] h goes on as the straight line of its value and slope at the end, so C and D = dC/dt keep one row
// per sample and h, h' stay linear in delta. h increases when every delta_j >= 0. The slopes at a and b are
// M delta_1 and M delta_M, strictly positive at the fit: the smallest and largest phenotypes have only that term in
// h', and log h' is in the likelihood. An increment in between may be 0.
//
// beta is eliminated: with Ct = C - X (X'X)^-1 X'C and K = Ct'Ct,
//   f(delta) = delta' K delta / 2 - sum_i log(D_i delta),   delta >= 0,
// convex in M variables. Newton's method (bernstein_fit.h). At the fit delta' K delta = n: the residuals r = h(y) - X beta have mean square 1.
//
// For a variant g added to the model, beta and the increments that are not 0 are nuisance parameters. With
// J = D' diag(1 / h'^2) D and K + J = R'R (over those increments), the information of g is
//   A = g'g - |V'g|^2 - |(Ct R^-1)'g|^2      (V an orthonormal basis of X),
// the last term being what the estimation of the transformation costs, and its score is c = g'r. This is the form
// of plink4r::KinNull with no related sample, om = 1 and Q = [V | Ct R^-1], so the variants are streamed by
// gwas_kin_stream.cpp / gxe_kin_stream.cpp. Vb stays empty: (Ct R^-1) is not orthonormal, A is not the square of a
// projected g.
//
// Sandwich variance of the score (robust), for residuals whose variance or shape is not that of the model: sample i
// adds r_i x_i to the score of beta and d_i - r_i Ct_i to that of delta, d_i = D_i / h'_i, so it adds
//   u_i = r_i (g_i - V_i V'g - Ct_i R^-1 a) + d_i R^-1 a,   a = (Ct R^-1)'g,
// to c given the nuisance parameters, u_i = r_i g_i - Phi_i Q'g with Phi_i = [r_i V_i | r_i Ct_i R^-1 - d_i R^-1].
// B = sum_i u_i^2 and Var(beta) = B / A^2: the form of the linear model (assoc_stream.cpp), where Phi = r o V.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include "bernstein_fit.h"
#include "kin_sparse.h"

// y: n phenotypes; X: n x p covariates with the intercept as the first column; order: the degree M; tail: a and b are
// the quantiles tail and 1 - tail of y; max_iter: Newton steps; tol: the fit has converged when the next step is
// expected to raise the log-likelihood by less than tol; rank_tol: as reml_tau_gaussian_cpp. proj: also the null model
// for the association stream; robust: with what the sandwich variance needs.
// Returns delta, support (a, b), loglik (of y), beta, keep (1-based columns of X used), iterations, converged, hy (the
// transformed phenotype, without a constant) and null (external pointer to the plink4r::KinNull).
// [[Rcpp::export]]
Rcpp::List bernstein_null_cpp(const Rcpp::NumericVector& y, const Rcpp::NumericMatrix& X, int order, double tail,
                              int max_iter, double tol, double rank_tol, bool proj, bool robust) {
  const int n = y.size(), M = order;
  int p = X.ncol();
  const std::size_t N = n;
  if (X.nrow() != n || p < 1) Rcpp::stop("y / X do not match");
  for (int i = 0; i < n; ++i)
    if (X(i, 0) != 1.0) Rcpp::stop("the first column of X must be the intercept");
  const std::vector<double> yv(y.begin(), y.end());
  plink4r::Transformation h_y(yv, order, tail);

  // an orthonormal basis V of the covariates
  Rcpp::XPtr<plink4r::KinNull> null(new plink4r::KinNull, true);
  plink4r::KinNull& F = *null;
  F.init(plink4r::build_kin(n, nullptr, nullptr, nullptr, 0, 1.0));  // no related sample
  const double* Xp = X.begin();
  F.set_data(Xp, yv.data(), p);
  const std::vector<int> keep = F.independent(rank_tol);
  std::vector<double> Xc;
  if (static_cast<int>(keep.size()) < p) {
    p = static_cast<int>(keep.size());
    Xc.resize(N * p);
    for (int c = 0; c < p; ++c) std::copy(Xp + keep[c] * N, Xp + (keep[c] + 1) * N, &Xc[c * N]);
    Xp = Xc.data();
    F.set_data(Xp, yv.data(), p);
  }
  if (n <= p + M) Rcpp::stop("more parameters than samples");
  if (!F.solve(0.0)) Rcpp::stop("the covariates cannot be fitted");
  F.project(Xp, yv.data(), nullptr, 1.0);

  Eigen::MatrixXd Ct = h_y.C;
  {
    Eigen::Map<const Eigen::MatrixXd> V(F.Vb.data(), n, p);
    for (int pass = 0; pass < 2; ++pass) {  // the second pass removes the rounding error of the first
      const Eigen::MatrixXd VC = V.transpose() * Ct;
      Ct.noalias() -= V * VC;
    }
  }
  const Eigen::MatrixXd K = Ct.transpose() * Ct;

  h_y.minimise(K, max_iter, tol);
  const Eigen::VectorXd& delta = h_y.delta;

  // beta and the residuals at the fit
  Eigen::VectorXd h = h_y.C * delta;
  F.set_data(Xp, h.data(), p);
  if (!F.solve(0.0)) Rcpp::stop("the covariates cannot be fitted");
  const Rcpp::NumericVector beta(F.beta.data(), F.beta.data() + p);
  if (proj) {
    F.project(Xp, h.data(), nullptr, 1.0);
    const std::vector<int> fr = h_y.free_increments();
    const int q = static_cast<int>(fr.size());
    Eigen::MatrixXd Hf(q, q), Cf(n, q);
    for (int u = 0; u < q; ++u) {
      Cf.col(u) = Ct.col(fr[u]);
      for (int v = 0; v < q; ++v) Hf(u, v) = K(fr[u], fr[v]) + h_y.J(fr[u], fr[v]);
    }
    const Eigen::LLT<Eigen::MatrixXd> R(Hf);
    if (R.info() != Eigen::Success) Rcpp::stop("the information of the transformation is singular");
    Eigen::MatrixXd Ri = Eigen::MatrixXd::Identity(q, q);
    R.matrixU().solveInPlace(Ri);
    // L1 = [V | r]  ->  [V | Ct R^-1 | r]
    F.L1.resize(N * (p + q + 1));
    std::copy(F.L1.begin() + p * N, F.L1.begin() + (p + 1) * N, F.L1.begin() + (p + q) * N);
    Eigen::Map<Eigen::MatrixXd>(F.L1.data() + p * N, n, q).noalias() = Cf * Ri;
    F.p = p + q;
    if (robust) {  // L1 = [V | Ct R^-1 | r | r o Phi]
      F.robust = true;
      F.L1.resize(N * (2 * F.p + 1));
      const Eigen::Map<const Eigen::MatrixXd> Q(F.L1.data(), n, F.p);
      const Eigen::Map<const Eigen::ArrayXd> r(F.L1.data() + F.p * N, n);
      Eigen::Map<Eigen::MatrixXd> Phi(F.L1.data() + (F.p + 1) * N, n, F.p);
      Phi = Q.array().colwise() * r;
      const Eigen::ArrayXd slope = (h_y.D * delta).array();
      Eigen::MatrixXd Df(n, q);
      for (int u = 0; u < q; ++u) Df.col(u) = h_y.D.col(fr[u]).array() / slope;
      Phi.rightCols(q).noalias() -= Df * Ri;
      F.PhiPhi.noalias() = Phi.transpose() * Phi;
      Phi.array().colwise() *= r;
    }
  }
  std::vector<double>().swap(F.Vb);

  Rcpp::IntegerVector kp(keep.begin(), keep.end());
  kp = kp + 1;
  const double loglik = -h_y.f - n * (std::log(h_y.b - h_y.a) + 0.5 * std::log(2.0 * M_PI));
  return Rcpp::List::create(
      Rcpp::Named("delta") = Rcpp::NumericVector(delta.data(), delta.data() + M),
      Rcpp::Named("support") = Rcpp::NumericVector::create(h_y.a, h_y.b), Rcpp::Named("loglik") = loglik,
      Rcpp::Named("beta") = beta, Rcpp::Named("keep") = kp, Rcpp::Named("iterations") = h_y.steps,
      Rcpp::Named("converged") = h_y.converged, Rcpp::Named("hy") = Rcpp::NumericVector(h.data(), h.data() + n),
      Rcpp::Named("null") = null);
}
