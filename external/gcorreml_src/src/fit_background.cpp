// [[Rcpp::depends(RcppEigen)]]
// y_l = (w_l - offset_l)^2, Var(w_l) = v h_b lambda_l + e [1 + rho_b max(h_b - 1, 0)] + tau (lambda_1b / lambda_l)^delta_b / lambda_l.
// The excess h_b - 1 of a block is divided between signal and noise; rho_b is the share sent to the noise (0: all of it is signal).
// Mixed per block: h_b, IG-CS prior with a spike at 1 (log prior log_ph on the grid h); delta_b and rho_b, one of the levels delta and
// rho, prior = product of the fixed weights. At h_b <= 1 rho_b does nothing: the levels of rho share one evaluation and one prior mass.
// All integrated numerically per block. v, e >= e_min, tau >= 0: Newton steps on the expected likelihood.
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include "ig_cs_prior.h"
#include "offset_file.h"
#ifdef _OPENMP
#include <omp.h>
#endif
using Eigen::ArrayXd; using Eigen::ArrayXXd; using Eigen::Matrix3d; using Eigen::Vector3d; using Eigen::MatrixXd; using Eigen::VectorXd;

namespace {

inline double noise_factor(double h, double rho) { return 1 + rho * std::max(h - 1, 0.); }

struct Model {
  std::vector<std::int32_t> start; ArrayXd lam, y, delta, rho;
  // state k = level of delta (k % D) and level of rho (k / D); K = D * number of levels of rho
  int B, D, K, threads; ArrayXXd h, R;
  ArrayXd leak(int b, int d) const {
    const int f = start[b], n = start[b + 1] - f; const ArrayXd l = lam.segment(f, n);
    return (delta[d] * (l[0] / l).log()).exp() / l;
  }
  // expected log-likelihood, score, expected information, sum over blocks of squared scores
  double eval(const Vector3d& t, Vector3d& s, Matrix3d& I, Matrix3d& J) const {
    std::vector<Vector3d> sb(B); std::vector<Matrix3d> ib(B); std::vector<double> lb(B);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
    for (int b = 0; b < B; ++b) {
      sb[b].setZero(); ib[b].setZero(); lb[b] = 0;
      const int f = start[b], n = start[b + 1] - f; const auto yb = y.segment(f, n);
      for (int k = 0; k < K; ++k) if (R(b, k) > 1e-8) {
        const ArrayXd x1 = h(b, k) * lam.segment(f, n), x3 = leak(b, k % D), i = (t[0] * x1 + t[1] * noise_factor(h(b, k), rho[k / D]) + t[2] * x3).inverse(), i2 = i * i, z = (yb * i - 1) * i;
        const double p = .5 * R(b, k), c2 = noise_factor(h(b, k), rho[k / D]);
        lb[b] += p * (i.log() - yb * i).sum();
        sb[b] += p * Vector3d((z * x1).sum(), c2 * z.sum(), (z * x3).sum());
        const double a = c2 * (i2 * x1).sum(), c = c2 * (i2 * x3).sum(), d = (i2 * x1 * x3).sum();
        Matrix3d q; q << (i2 * x1 * x1).sum(), a, d, a, c2 * c2 * i2.sum(), c, d, c, (i2 * x3 * x3).sum();
        ib[b] += p * q;
      }
    }
    double ll = 0; s.setZero(); I.setZero(); J.setZero();
    for (int b = 0; b < B; ++b) { ll += lb[b]; s += sb[b]; I += ib[b]; J += sb[b] * sb[b].transpose(); }
    return ll;
  }
};


struct Fit { Vector3d th; Matrix3d cov; ArrayXXd h, R; double lik = 0, change = 0; int it = 0; bool conv = false; };

// first: 0-based level of delta that starts the fit
Fit fit_from(const gcorreml::Projection& p, const ArrayXd& delta, const ArrayXd& delta_weight, const ArrayXd& h, const ArrayXd& log_ph, const ArrayXd& rho, const ArrayXd& rho_weight, int first,
             double v, double e, double tau, double e_min, int maxit, double tol, int threads) {
  Model m{p.start, p.lambda.cast<double>(), (p.w - p.offset).cast<double>().square(), delta, rho, (int)p.trace.size(), (int)delta.size(), (int)(delta.size() * rho.size()), threads, ArrayXXd(), ArrayXXd()};
  const int B = m.B, D = m.D, K = m.K, Q = rho.size(), H = h.size(); const std::vector<std::int32_t>& start = m.start; const ArrayXd &y = m.y, &lambda = m.lam;
  m.h = ArrayXXd::Ones(B, K); m.R = ArrayXXd::Zero(B, K); for (int r = 0; r < Q; ++r) m.R.col(first + D * r) = rho_weight[r];
  const Vector3d lo(1e-10, e_min, 0);
  Vector3d th(v, std::max(e, e_min), tau); Matrix3d cov = Matrix3d::Zero();
  auto newton = [&]() {
    Vector3d s, s2; Matrix3d I, J, I2, J2; double ll = m.eval(th, s, I, J);
    for (int it = 0; it < 60; ++it) {
      std::vector<int> f; for (int q = 0; q < 3; ++q) if (!(th[q] <= lo[q] && s[q] <= 0)) f.push_back(q);
      const int nf = f.size(); if (!nf) return;
      MatrixXd If(nf, nf), Jf(nf, nf); VectorXd sf(nf);
      for (int i = 0; i < nf; ++i) { sf[i] = s[f[i]]; for (int j = 0; j < nf; ++j) { If(i, j) = I(f[i], f[j]); Jf(i, j) = J(f[i], f[j]); } }
      const VectorXd g = If.diagonal().array().sqrt().inverse();
      const MatrixXd V = g.asDiagonal() * (g.asDiagonal() * If * g.asDiagonal()).inverse() * g.asDiagonal(), C = V * Jf * V;
      const VectorXd d = V * sf;
      cov.setZero(); for (int i = 0; i < nf; ++i) for (int j = 0; j < nf; ++j) cov(f[i], f[j]) = C(i, j);
      if (d.dot(sf) < 1e-5) return;
      bool ok = false; double st = 1;
      for (int q = 0; q < 30; ++q, st /= 2) {
        Vector3d t = th; for (int i = 0; i < nf; ++i) t[f[i]] = std::max(lo[f[i]], t[f[i]] + st * d[i]);
        const double l2 = m.eval(t, s2, I2, J2);
        if (l2 >= ll - 1e-7) { th = t; ll = l2; s = s2; I = I2; J = J2; ok = true; break; }
      }
      if (!ok) return;
    }
  };
  newton();
  const ArrayXd lh = h.log(); double lik = 0, change = 0; int it = 0; bool conv = false;
  while (it < maxit) {
    ArrayXXd P(B, K);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
    for (int b = 0; b < B; ++b) {
      const int f = start[b], n = start[b + 1] - f; const auto yb = y.segment(f, n); const ArrayXd x = th[0] * lambda.segment(f, n);
      for (int d = 0; d < D; ++d) {
        const ArrayXd o = th[2] * m.leak(b, d); ArrayXd q(H);
        for (int r = 0; r < Q; ++r) {
          for (int j = 0; j < H; ++j) if (r == 0 || h[j] > 1) { const ArrayXd i = (h[j] * x + th[1] * noise_factor(h[j], rho[r]) + o).inverse(); q[j] = .5 * (i.log() - yb * i).sum() + log_ph[j]; }
          const int k = d + D * r; const double mx = q.maxCoeff(); const ArrayXd c = (q - mx).exp(); const double z = c.sum();
          m.h(b, k) = std::exp((c * lh).sum() / z); P(b, k) = mx + std::log(z) + std::log(delta_weight[d]) + std::log(rho_weight[r]);
        }
      }
    }
    lik = 0;
    for (int b = 0; b < B; ++b) { const double mx = P.row(b).maxCoeff(); const ArrayXd q = (P.row(b).transpose() - mx).exp(); lik += mx + std::log(q.sum()); m.R.row(b) = (q / q.sum()).transpose(); }
    if (!std::isfinite(lik)) throw std::runtime_error("the likelihood is not finite; check y and lambda");
    const Vector3d old = th; newton(); ++it;
    change = std::max({std::fabs(th[0] - old[0]) / std::max(old[0], 1e-8), std::fabs(th[1] - old[1]) / old[1], std::fabs(th[2] - old[2]) / std::max(old[2], 1e-3)});
    if (change < tol) { conv = true; break; }
    Rcpp::checkUserInterrupt();
  }
  Fit f; f.th = th; f.cov = cov; f.h = m.h; f.R = m.R; f.lik = lik; f.change = change; f.it = it; f.conv = conv;
  return f;
}

}  // namespace

// file: offset file of the trait; first: 1-based levels of delta to start from, the best likelihood is kept.
// [[Rcpp::export]]
Rcpp::List fit_background_cpp(const std::string& file, const Eigen::ArrayXd& delta, const Eigen::ArrayXd& delta_weight, const Eigen::ArrayXd& h,
                              double sparsity, int prior_nodes, const Eigen::ArrayXd& rho, const Eigen::ArrayXd& rho_weight, const std::vector<int>& first, double e_min, int maxit, double tol, int threads) {
  const gcorreml::Projection p = gcorreml::read_projection(file);
  const int B = p.trace.size();
  if (delta.size() != delta_weight.size() || rho.size() != rho_weight.size() || !delta.size() || !rho.size() || first.empty()) Rcpp::stop("one weight per level of delta and of rho and a start are needed");
  if (!(delta_weight > 0).all() || !(rho_weight > 0).all() || !(rho >= 0).all()) Rcpp::stop("weights must be positive and rho must not be negative");
  for (int k : first) if (k < 1 || k > delta.size()) Rcpp::stop("first must name levels of delta");
  const ArrayXd prior = ig_cs_log_prior(h, B, sparsity, prior_nodes), dw = delta_weight / delta_weight.sum(), rw = rho_weight / rho_weight.sum();
  Fit f; bool have = false; const double v0 = .1 / p.lambda.cast<double>().mean();
  for (int k : first) {
    const Fit g = fit_from(p, delta, dw, h, prior, rho, rw, k - 1, v0, 1.05, 1e-3, e_min, maxit, tol, threads);
    if (!have || g.lik > f.lik) { f = g; have = true; }
  }
  const ArrayXd hb = (f.h * f.R).rowwise().sum(), db = f.R.matrix() * delta.matrix().replicate(rho.size(), 1);
  const int D = delta.size(), Q = rho.size(); Rcpp::NumericMatrix rp(B, Q);
  for (int r = 0; r < Q; ++r) for (int b = 0; b < B; ++b) rp(b, r) = f.R.row(b).segment(D * r, D).sum();
  Rcpp::NumericVector fixed(B);
  double excess = 0, offset = 0;
  for (int b = 0; b < B; ++b) {
    const int a = p.start[b], k = p.start[b + 1] - a;
    fixed[b] = p.offset.segment(a, k).cast<double>().square().sum() / p.n; offset += fixed[b];
    excess += (hb[b] - 1) * p.lambda.segment(a, k).cast<double>().sum() * f.th[0] / p.n;
  }
  const double bg = f.th[0] * p.m / p.n; const VectorXd se = f.cov.diagonal().cwiseMax(0.).cwiseSqrt();
  return Rcpp::List::create(
    Rcpp::Named("h2") = Rcpp::NumericVector::create(Rcpp::Named("background") = bg, Rcpp::Named("excess") = excess, Rcpp::Named("offset") = offset, Rcpp::Named("total") = bg + excess + offset),
    Rcpp::Named("h2_background_se") = se[0] * p.m / p.n, Rcpp::Named("e") = f.th[1], Rcpp::Named("e_se") = se[1], Rcpp::Named("tau") = f.th[2],
    Rcpp::Named("ldsc_e") = p.e, Rcpp::Named("blocks") = Rcpp::DataFrame::create(Rcpp::Named("h") = Rcpp::wrap(hb), Rcpp::Named("delta") = Rcpp::wrap(db), Rcpp::Named("offset_h2") = fixed), Rcpp::Named("rho_prob") = rp,
    Rcpp::Named("iterations") = f.it, Rcpp::Named("converged") = f.conv, Rcpp::Named("change") = f.change, Rcpp::Named("loglik") = f.lik);
}
