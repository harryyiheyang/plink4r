// The transformation of the Gaussian transformation models (bernstein_null.cpp, reml_tau_bernstein.cpp): an increasing
// Bernstein polynomial h(y) = sum_j delta_j C_j(t), t = (y - a) / (b - a), on [a, b], continued as a straight line
// outside, its derivative h'(t) = sum_j delta_j D_j(t), and the minimiser over delta >= 0 of
//   f(delta) = delta' K delta / 2 - sum_i log(D_i delta),
// K the cross-products of C after the covariates (and the covariance of the residuals) are taken out. f is convex.
#ifndef PLINK4R_BERNSTEIN_FIT_H
#define PLINK4R_BERNSTEIN_FIT_H

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include "host.h"

namespace plink4r {

// Quantile q of y (as quantile() of R, type 7).
inline double quantile7(std::vector<double> y, double q) {
  const double pos = q * (static_cast<double>(y.size()) - 1.0);
  const std::size_t lo = static_cast<std::size_t>(pos);
  std::nth_element(y.begin(), y.begin() + lo, y.end());
  const double v = y[lo], w = pos - static_cast<double>(lo);
  if (!(w > 0)) return v;
  return v + w * (*std::min_element(y.begin() + lo + 1, y.end()) - v);
}

// The Bernstein polynomials B_{0,m}(t) .. B_{m,m}(t), t in [0, 1], into b (m + 1).
inline void bernstein(double t, int m, double* b) {
  b[0] = 1.0;
  for (int d = 1; d <= m; ++d) {
    b[d] = t * b[d - 1];
    for (int k = d - 1; k > 0; --k) b[k] = (1.0 - t) * b[k] + t * b[k - 1];
    b[0] *= 1.0 - t;
  }
}

// C and D (n x M) of the phenotype y.
inline void transformation_basis(const std::vector<double>& y, double a, double b, int M, Eigen::MatrixXd& C,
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
inline Eigen::VectorXd nonnegative_qp(const Eigen::MatrixXd& H, const Eigen::VectorXd& q) {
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

// h of a phenotype y (n values): the basis, and the fit of delta for a given K.
struct Transformation {
  int n = 0, M = 0;
  double a = 0, b = 0;
  Eigen::MatrixXd C, D;
  Eigen::VectorXd delta;  // the fit of the last minimise(), its start when not empty
  Eigen::MatrixXd J;      // D' diag(1 / h'^2) D at delta
  double f = 0;
  int steps = 0;          // Newton steps, summed over the calls of minimise()
  bool converged = false; // of the last call

  // order: the degree M; a and b are the quantiles tail and 1 - tail of y.
  Transformation(const std::vector<double>& y, int order, double tail) : n(static_cast<int>(y.size())), M(order) {
    if (M < 1) plink4r::stop("order must be at least 1");
    if (!(tail >= 0 && tail < 0.5)) plink4r::stop("tail must lie in [0, 0.5)");
    a = quantile7(y, tail);
    b = quantile7(y, 1.0 - tail);
    if (!(b > a)) plink4r::stop("The %g and %g quantiles of the phenotype are equal.", tail, 1.0 - tail);
    transformation_basis(y, a, b, M, C, D);
  }

  // Newton's method from delta (from the straight line when it is empty), each step the minimiser over delta >= 0 of the
  // quadratic model, then a line search; stops when the next step is expected to lower f by less than tol.
  void minimise(const Eigen::MatrixXd& K, int max_iter, double tol) {
    if (delta.size() == 0) {
      delta = Eigen::VectorXd::Ones(M);
      const double q0 = delta.dot(K * delta);
      if (!(q0 > 0)) plink4r::stop("The phenotype is a linear combination of the covariates.");
      delta *= std::sqrt(n / q0);  // delta' K delta = n at the fit
    }
    Eigen::VectorXd s(n), s1(n);
    auto value = [&](const Eigen::VectorXd& d, Eigen::VectorXd& slope) {  // infinite outside the domain of f
      slope.noalias() = D * d;
      double l = 0.0;
      for (int i = 0; i < n; ++i) {
        if (!(slope[i] > 0)) return std::numeric_limits<double>::infinity();
        l += std::log(slope[i]);
      }
      return 0.5 * d.dot(K * d) - l;
    };
    f = value(delta, s);
    converged = false;
    for (int it = 0;; ++it) {
      Ds = D.array().colwise() / s.array();
      J.noalias() = Ds.transpose() * Ds;
      const Eigen::VectorXd grad = K * delta - Ds.colwise().sum().transpose();
      const Eigen::MatrixXd H = K + J;
      const Eigen::VectorXd z = nonnegative_qp(H, H * delta - grad);
      const Eigen::VectorXd dir = z - delta;
      const double fall = grad.dot(dir);
      if (!(-fall > tol)) { converged = true; return; }
      if (it == max_iter) return;
      ++steps;
      double t = 1.0, f1 = value(z, s1);
      Eigen::VectorXd d1 = z;
      while (!(f1 <= f + 1e-4 * t * fall) && t > 1e-10) {
        t *= 0.5;
        d1 = delta + t * dir;
        f1 = value(d1, s1);
      }
      if (!(f1 < f)) return;
      delta = d1;
      s = s1;
      f = f1;
    }
  }

  // The increments that are not 0: with beta, the nuisance parameters of a variant's test.
  std::vector<int> free_increments() const {
    std::vector<int> fr;
    for (int j = 0; j < M; ++j) if (delta[j] > 0) fr.push_back(j);
    return fr;
  }

 private:
  Eigen::MatrixXd Ds;
};

}  // namespace plink4r
#endif
