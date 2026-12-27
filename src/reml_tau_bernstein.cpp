// The Gaussian transformation model with a sparse kinship K:
//   h(y) = X beta + b + e,   Var(b + e) = H(rho) = (1 - rho) I + rho K,
// h the increasing Bernstein polynomial of bernstein_fit.h; the scale of h is that of the variance 1. It is a Gaussian
// likelihood of all its parameters, so delta (the transformation) and rho are the joint minimiser of one function: with
// beta eliminated (generalised least squares) and integrated out of the determinant (REML),
//   F(rho, delta) = delta' K_rho delta / 2 - sum_i log(D_i delta) + log|H| / 2 + log|X' H^-1 X| / 2,
//   K_rho = C' P_rho C,   P_rho = H^-1 - H^-1 X (X' H^-1 X)^-1 X' H^-1.
// For a given rho, F is convex in delta (Newton's method, started at the delta of the previous rho); the minimum over
// delta is a function of rho alone, minimised by Brent's search on [0, h_bound]. At rho = 0 the fit of (delta, beta) is
// that of bernstein_null.cpp.
//
// K_rho costs one sparse factorisation: the columns [V | Ct] (V an orthonormal basis of X, Ct = C - V V'C) are given to
// plink4r::KinNull as its X, whose Cholesky factor at rho, La La' = [V | Ct]' H^-1 [V | Ct], has the factor of X' H^-1 X
// (up to a constant) as its leading block and that of K_rho as its trailing one, Lk Lk' = K_rho.
//
// For the association streams, at the estimate, over the increments that are not 0: KinNull::project gives
// Q = [Q1 | Q2], Q1 the columns of X and Q2 = P C Lk^-T. A variant g has the score g' r, r = P h(y) = Q2 Lk' delta, and,
// with J = D' diag(1 / h'^2) D and K_rho + J = R'R, the information
//   A = g' H^-1 g - |Q1' g|^2 - |(P C R^-1)' g|^2,   P C R^-1 = Q2 Lk' R^-1,
// so Q2 is replaced by Q2 Lk' R^-1. rho is held at its estimate, as in the other models with kinship.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include "bernstein_fit.h"
#include "brent.h"
#include "kin_sparse.h"

// y, X, order, tail, max_iter, tol, rank_tol: as bernstein_null_cpp; ki, kj, kv, kdiag: the kinship, h_max, h_tol and
// max_eval: the search for rho, as reml_tau_gaussian_cpp (h_max, tol, max_eval). proj: also the null model for the
// association streams.
// Returns delta, support, loglik (of y at the estimates, without the REML term), h (= rho), h_bound, m2l and m2l_0
// (2 F at rho and at 0), evals, beta, keep, iterations (Newton steps in all), converged, hy (the transformed phenotype,
// without a constant), n_related, pairs and null (external pointer to the plink4r::KinNull).
// [[Rcpp::export]]
Rcpp::List reml_tau_bernstein_cpp(const Rcpp::NumericVector& y, const Rcpp::NumericMatrix& X,
                                  const Rcpp::IntegerVector& ki, const Rcpp::IntegerVector& kj,
                                  const Rcpp::NumericVector& kv, double kdiag, int order, double tail, int max_iter,
                                  double tol, double h_max, double h_tol, int max_eval, double rank_tol, bool proj) {
  const int n = y.size(), M = order;
  int p = X.ncol();
  const std::size_t N = n;
  if (X.nrow() != n || p < 1) Rcpp::stop("y / X do not match");
  if (ki.size() != kj.size() || ki.size() != kv.size()) Rcpp::stop("kinship triplets do not match");
  if (!(h_max > 0 && h_max < 1)) Rcpp::stop("h_max must lie in (0, 1)");
  for (int i = 0; i < n; ++i)
    if (X(i, 0) != 1.0) Rcpp::stop("the first column of X must be the intercept");
  const std::vector<double> yv(y.begin(), y.end());
  plink4r::Transformation h_y(yv, order, tail);

  Rcpp::XPtr<plink4r::KinNull> null(new plink4r::KinNull, true);
  plink4r::KinNull& F = *null;
  try {
    F.init(plink4r::build_kin(n, ki.begin(), kj.begin(), kv.begin(), ki.size(), kdiag));
  } catch (const std::exception& e) { Rcpp::stop(e.what()); }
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

  // Z = [V | Ct]
  Eigen::MatrixXd Z(n, p + M);
  {
    Eigen::Map<const Eigen::MatrixXd> Xm(Xp, n, p);
    const Eigen::LLT<Eigen::MatrixXd> xx(F.Gall.topLeftCorner(p, p));
    if (xx.info() != Eigen::Success) Rcpp::stop("the covariates cannot be fitted");
    Z.leftCols(p) = Xm;
    xx.matrixU().solveInPlace<Eigen::OnTheRight>(Z.leftCols(p));
    Z.rightCols(M) = h_y.C;
    for (int pass = 0; pass < 2; ++pass) {  // the second pass removes the rounding error of the first
      const Eigen::MatrixXd VC = Z.leftCols(p).transpose() * Z.rightCols(M);
      Z.rightCols(M).noalias() -= Z.leftCols(p) * VC;
    }
  }
  F.set_data(Z.data(), yv.data(), p + M);

  const double big = 1e300;
  const double h_top = F.h_bound(h_max, h_tol);
  auto lower = [&](int q) { return Eigen::MatrixXd(F.xox.matrixL()).bottomRightCorner(q, q).eval(); };  // Lk
  auto m2l = [&](double rho) {
    if (!F.solve(rho)) return big;
    const Eigen::MatrixXd Lk = lower(M);
    h_y.minimise(Lk * Lk.transpose(), max_iter, tol);
    double lx = 0;
    for (int j = 0; j < p; ++j) lx += 2 * std::log(F.xox.matrixLLT()(j, j));
    return 2 * h_y.f + F.logdet + lx;
  };
  const double f0 = m2l(0.0);
  if (f0 >= big) Rcpp::stop("the null model without kinship cannot be fitted");
  const plink4r::BrentResult br = plink4r::brent_min(m2l, 0.0, h_top, h_tol, h_tol * 1e-2, max_eval);
  double rho = br.x, fh = br.fx;
  if (!(fh < f0)) { rho = 0.0; fh = f0; }
  if (m2l(rho) >= big) Rcpp::stop("H is not positive definite at the estimate");
  const double loglik = -h_y.f - 0.5 * F.logdet - n * (std::log(h_y.b - h_y.a) + 0.5 * std::log(2.0 * M_PI));

  const Eigen::VectorXd hy = h_y.C * h_y.delta;
  F.set_data(Xp, hy.data(), p);
  if (!F.solve(rho)) Rcpp::stop("the covariates cannot be fitted");
  const Rcpp::NumericVector beta(F.beta.data(), F.beta.data() + p);
  if (proj) {
    const std::vector<int> fr = h_y.free_increments();
    const int q = static_cast<int>(fr.size());
    Eigen::VectorXd df(q);
    Eigen::MatrixXd Jf(q, q);
    for (int u = 0; u < q; ++u) {
      if (fr[u] != u) Z.col(p + u) = Z.col(p + fr[u]);  // fr ascending: no column is overwritten before it is read
      df[u] = h_y.delta[fr[u]];
      for (int v = 0; v < q; ++v) Jf(u, v) = h_y.J(fr[u], fr[v]);
    }
    F.set_data(Z.data(), hy.data(), p + q);
    if (!F.solve(rho)) Rcpp::stop("the null model cannot be projected");
    const Eigen::MatrixXd Lk = lower(q);
    const Eigen::LLT<Eigen::MatrixXd> R(Lk * Lk.transpose() + Jf);
    if (R.info() != Eigen::Success) Rcpp::stop("the information of the transformation is singular");
    F.project(Z.data(), hy.data(), nullptr, 1.0);
    // L1 = [Q1 | Q2 | *]  ->  [Q1 | Q2 Lk' R^-1 | Q2 Lk' delta]
    Eigen::Map<Eigen::MatrixXd> L1(F.L1.data(), n, p + q + 1);
    const Eigen::MatrixXd PC = L1.middleCols(p, q) * Lk.transpose();
    L1.col(p + q).noalias() = PC * df;
    L1.middleCols(p, q) = PC;
    R.matrixU().solveInPlace<Eigen::OnTheRight>(L1.middleCols(p, q));
  }
  std::vector<double>().swap(F.Vb);

  Rcpp::IntegerVector kp(keep.begin(), keep.end());
  kp = kp + 1;
  return Rcpp::List::create(
      Rcpp::Named("delta") = Rcpp::NumericVector(h_y.delta.data(), h_y.delta.data() + M),
      Rcpp::Named("support") = Rcpp::NumericVector::create(h_y.a, h_y.b), Rcpp::Named("loglik") = loglik,
      Rcpp::Named("h") = rho, Rcpp::Named("h_bound") = h_top, Rcpp::Named("m2l") = fh, Rcpp::Named("m2l_0") = f0,
      Rcpp::Named("evals") = br.evals + 1, Rcpp::Named("beta") = beta, Rcpp::Named("keep") = kp,
      Rcpp::Named("iterations") = h_y.steps, Rcpp::Named("converged") = h_y.converged,
      Rcpp::Named("hy") = Rcpp::NumericVector(hy.data(), hy.data() + n), Rcpp::Named("n_related") = F.K.nr,
      Rcpp::Named("pairs") = static_cast<double>(F.K.pairs), Rcpp::Named("null") = null);
}
