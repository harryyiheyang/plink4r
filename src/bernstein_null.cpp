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
// convex in M variables. Newton's method, each step the minimiser over delta >= 0 of the quadratic model (nonnegative_qp),
// followed by a line search. At the fit delta' K delta = n: the residuals r = h(y) - X beta have mean square 1.
//
// For a variant g added to the model, beta and the increments that are not 0 are nuisance parameters. With
// J = D' diag(1 / h'^2) D and K + J = R'R (over those increments), the information of g is
//   A = g'g - |V'g|^2 - |(Ct R^-1)'g|^2      (V an orthonormal basis of X),
// the last term being what the estimation of the transformation costs, and its score is c = g'r. This is the form
// of plink4r::KinNull with no related sample, om = 1 and Q = [V | Ct R^-1], so the variants are streamed by
// gwas_kin_stream.cpp / gxe_kin_stream.cpp. Vb stays empty: (Ct R^-1) is not orthonormal, A is not the square of a
// projected g.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include "kin_sparse.h"

namespace {

// Quantile q of y (as quantile() of R, type 7).
double quantile7(std::vector<double> y, double q) {
  const double pos = q * (static_cast<double>(y.size()) - 1.0);
  const std::size_t lo = static_cast<std::size_t>(pos);
  std::nth_element(y.begin(), y.begin() + lo, y.end());
  const double v = y[lo], w = pos - static_cast<double>(lo);
  if (!(w > 0)) return v;
  return v + w * (*std::min_element(y.begin() + lo + 1, y.end()) - v);
}

// The Bernstein polynomials B_{0,m}(t) .. B_{m,m}(t), t in [0, 1], into b (m + 1).
void bernstein(double t, int m, double* b) {
  b[0] = 1.0;
  for (int d = 1; d <= m; ++d) {
    b[d] = t * b[d - 1];
    for (int k = d - 1; k > 0; --k) b[k] = (1.0 - t) * b[k] + t * b[k - 1];
    b[0] *= 1.0 - t;
  }
}

// C and D (n x M) of the phenotype y.
void transformation_basis(const std::vector<double>& y, double a, double b, int M, Eigen::MatrixXd& C,
                          Eigen::MatrixXd& D) {
  const int n = static_cast<int>(y.size());
  C.resize(n, M);
  D.resize(n, M);
  std::vector<double> bm(M + 1), bd(M);
  for (int i = 0; i < n; ++i) {
    const double t = (y[i] - a) / (b - a), s = std::min(1.0, std::max(0.0, t));
    bernstein(s, M, bm.data());
    bernstein(s, M - 1, bd.data());
    double tail = 0.0;
    for (int j = M; j >= 1; --j) {
      tail += bm[j];
      const double d = M * bd[j - 1];
      D(i, j - 1) = d;
      C(i, j - 1) = tail + d * (t - s);
    }
  }
}

// The minimiser of z'Hz / 2 - q'z over z >= 0 (H positive definite), by the active-set method of Lawson and Hanson.
// Entries on the bound are exactly 0.
Eigen::VectorXd nonnegative_qp(const Eigen::MatrixXd& H, const Eigen::VectorXd& q) {
  const int m = static_cast<int>(q.size());
  const double eps = 1e-12;
  Eigen::VectorXd z = Eigen::VectorXd::Zero(m);
  std::vector<char> in(m, 0);
  std::vector<int> P;
  for (int outer = 0; outer < 10 * m; ++outer) {
    int add = -1;
    double best = 0.0;
    for (int j = 0; j < m; ++j) {
      if (in[j]) continue;
      const double w = (q[j] - H.row(j).dot(z)) / std::sqrt(H(j, j));
      const double scale = (std::fabs(q[j]) + H.row(j).cwiseAbs().dot(z)) / std::sqrt(H(j, j));
      if (w > eps * scale && w > best) { best = w; add = j; }
    }
    if (add < 0) break;
    in[add] = 1;
    for (;;) {
      P.clear();
      for (int j = 0; j < m; ++j) if (in[j]) P.push_back(j);
      const int k = static_cast<int>(P.size());
      Eigen::MatrixXd Hp(k, k);
      Eigen::VectorXd qp(k);
      for (int u = 0; u < k; ++u) {
        qp[u] = q[P[u]];
        for (int v = 0; v < k; ++v) Hp(u, v) = H(P[u], P[v]);
      }
      const Eigen::VectorXd s = Hp.llt().solve(qp);
      double step = 1.0;
      for (int u = 0; u < k; ++u)
        if (!(s[u] > 0)) step = std::min(step, z[P[u]] / (z[P[u]] - s[u]));
      if (step >= 1.0) {
        for (int u = 0; u < k; ++u) z[P[u]] = s[u];
        break;
      }
      bool removed = false;
      for (int u = 0; u < k; ++u) {
        const double old = z[P[u]];
        z[P[u]] = old + step * (s[u] - old);
        if (!(s[u] > 0) && old / (old - s[u]) <= step) { z[P[u]] = 0.0; in[P[u]] = 0; removed = true; }
      }
      if (!removed) break;
    }
  }
  return z;
}

}  // namespace

// y: n phenotypes; X: n x p covariates with the intercept as the first column; order: the degree M; tail: a and b are
// the quantiles tail and 1 - tail of y; max_iter: Newton steps; tol: the fit has converged when the next step is
// expected to raise the log-likelihood by less than tol; rank_tol: as reml_tau_gaussian_cpp. proj: also the null model
// for the association stream.
// Returns delta, support (a, b), loglik (of y), beta, keep (1-based columns of X used), iterations, converged, h (the
// transformed phenotype, without a constant) and null (external pointer to the plink4r::KinNull).
// [[Rcpp::export]]
Rcpp::List bernstein_null_cpp(const Rcpp::NumericVector& y, const Rcpp::NumericMatrix& X, int order, double tail,
                              int max_iter, double tol, double rank_tol, bool proj) {
  const int n = y.size(), M = order;
  int p = X.ncol();
  const std::size_t N = n;
  if (X.nrow() != n || p < 1) Rcpp::stop("y / X do not match");
  for (int i = 0; i < n; ++i)
    if (X(i, 0) != 1.0) Rcpp::stop("the first column of X must be the intercept");
  if (M < 1) Rcpp::stop("order must be at least 1");
  if (!(tail >= 0 && tail < 0.5)) Rcpp::stop("tail must lie in [0, 0.5)");

  const std::vector<double> yv(y.begin(), y.end());
  const double a = quantile7(yv, tail), b = quantile7(yv, 1.0 - tail);
  if (!(b > a)) Rcpp::stop("The %g and %g quantiles of the phenotype are equal.", tail, 1.0 - tail);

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

  Eigen::MatrixXd C, D;
  transformation_basis(yv, a, b, M, C, D);
  Eigen::MatrixXd Ct = C;
  {
    Eigen::Map<const Eigen::MatrixXd> V(F.Vb.data(), n, p);
    for (int pass = 0; pass < 2; ++pass) {  // the second pass removes the rounding error of the first
      const Eigen::MatrixXd VC = V.transpose() * Ct;
      Ct.noalias() -= V * VC;
    }
  }
  const Eigen::MatrixXd K = Ct.transpose() * Ct;

  // f(delta), its slopes h' = D delta into s; infinite outside its domain
  auto value = [&](const Eigen::VectorXd& d, Eigen::VectorXd& s) {
    s.noalias() = D * d;
    double l = 0.0;
    for (int i = 0; i < n; ++i) {
      if (!(s[i] > 0)) return std::numeric_limits<double>::infinity();
      l += std::log(s[i]);
    }
    return 0.5 * d.dot(K * d) - l;
  };
  // J = D' diag(1 / h'^2) D
  Eigen::MatrixXd Ds(n, M);
  auto jacobian_information = [&](const Eigen::VectorXd& s) {
    Ds = D.array().colwise() / s.array();
    return Eigen::MatrixXd(Ds.transpose() * Ds);
  };

  Eigen::VectorXd delta = Eigen::VectorXd::Ones(M), s(n), s1(n);  // from the straight line, scaled to delta'K delta = n
  const double q0 = delta.dot(K * delta);
  if (!(q0 > 0)) Rcpp::stop("The phenotype is a linear combination of the covariates.");
  delta *= std::sqrt(n / q0);
  double f = value(delta, s);
  Eigen::MatrixXd J;
  int steps = 0;
  bool conv = false;
  for (;;) {
    J = jacobian_information(s);  // Ds: D / h'
    const Eigen::VectorXd grad = K * delta - Ds.colwise().sum().transpose();
    const Eigen::MatrixXd H = K + J;
    const Eigen::VectorXd z = nonnegative_qp(H, H * delta - grad);
    const Eigen::VectorXd dir = z - delta;
    const double slope = grad.dot(dir);
    if (!(-slope > tol)) { conv = true; break; }
    if (steps == max_iter) break;
    ++steps;
    double t = 1.0, f1 = value(z, s1);
    Eigen::VectorXd d1 = z;
    while (!(f1 <= f + 1e-4 * t * slope) && t > 1e-10) {
      t *= 0.5;
      d1 = delta + t * dir;
      f1 = value(d1, s1);
    }
    if (!(f1 < f)) break;
    delta = d1;
    s = s1;
    f = f1;
  }

  // beta and the residuals at the fit
  Eigen::VectorXd h = C * delta;
  F.set_data(Xp, h.data(), p);
  if (!F.solve(0.0)) Rcpp::stop("the covariates cannot be fitted");
  const Rcpp::NumericVector beta(F.beta.data(), F.beta.data() + p);
  if (proj) {
    F.project(Xp, h.data(), nullptr, 1.0);
    std::vector<int> fr;  // the increments that are not on the bound
    for (int j = 0; j < M; ++j) if (delta[j] > 0) fr.push_back(j);
    const int q = static_cast<int>(fr.size());
    Eigen::MatrixXd Hf(q, q), Cf(n, q);
    for (int u = 0; u < q; ++u) {
      Cf.col(u) = Ct.col(fr[u]);
      for (int v = 0; v < q; ++v) Hf(u, v) = K(fr[u], fr[v]) + J(fr[u], fr[v]);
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
  }
  std::vector<double>().swap(F.Vb);

  Rcpp::IntegerVector kp(keep.begin(), keep.end());
  kp = kp + 1;
  const double loglik = -f - n * (std::log(b - a) + 0.5 * std::log(2.0 * M_PI));
  return Rcpp::List::create(
      Rcpp::Named("delta") = Rcpp::NumericVector(delta.data(), delta.data() + M),
      Rcpp::Named("support") = Rcpp::NumericVector::create(a, b), Rcpp::Named("loglik") = loglik,
      Rcpp::Named("beta") = beta, Rcpp::Named("keep") = kp, Rcpp::Named("iterations") = steps,
      Rcpp::Named("converged") = conv, Rcpp::Named("h") = Rcpp::NumericVector(h.data(), h.data() + n),
      Rcpp::Named("null") = null);
}
