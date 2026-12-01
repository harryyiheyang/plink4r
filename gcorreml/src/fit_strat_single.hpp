// Middle layer, model: single-trait stratified SREML-Eigen (T = 1).
// Per block b: w ~ N(0, V), V = g Y diag(d) Y' + e I, d_j = 1 + sum_c tau_c (a_jc - abar_c),
// Y = Lam^{1/2} U' (k x m). Parameters theta = [tau (C), g, e].
//
// With one trait no rotation is needed: one Cholesky of V per block per pass. With Yt = L^{-1} Y,
// H = Yt' Yt (m x m) and u = Y' V^{-1} w, every derivative direction Y diag(x) Y' gives
//   score_x = -1/2 sum_j x_j (H_jj - u_j^2),   info_{x x'} = 1/2 x' (H o H) x',
// so all C annotations share the same H: the cost per pass does not grow with C beyond m^2 C.
// The e terms follow from V^{-1} = (I - g V^{-1} F) / e, F = Y diag(d) Y'.
//
// Shrinkage of tau: the normal scale mixture of the multi-trait layer, with the global scale phi
// chosen by K-fold cross-validation over LD blocks along a path from strong to weak shrinkage.
// Each phi is warm-started at the previous solution. Fold fits are one penalized Fisher step from
// the full-data solution at that phi (per-block scores and informations are already there), so the
// cross-validation adds no pass over the data. LOBO jackknife in the same way.
#ifndef GCORREML_FIT_STRAT_SINGLE_HPP
#define GCORREML_FIT_STRAT_SINGLE_HPP

#include <cmath>
#include <limits>
#include <omp.h>
#include "linalg.hpp"
#include "y16.hpp"

extern "C" {
void ssyrk_(const char* uplo, const char* trans, const int* n, const int* k, const float* alpha,
            const float* a, const int* lda, const float* beta, float* c, const int* ldc);
void spotrf_(const char* uplo, const int* n, float* a, const int* lda, int* info);
void strsm_(const char* side, const char* uplo, const char* transa, const char* diag, const int* m,
            const int* n, const float* alpha, const float* a, const int* lda, float* b, const int* ldb);
void strsv_(const char* uplo, const char* trans, const char* diag, const int* n, const float* a,
            const int* lda, float* x, const int* incx);
void ssymm_(const char* side, const char* uplo, const int* m, const int* n, const float* alpha,
            const float* a, const int* lda, const float* b, const int* ldb, const float* beta, float* c,
            const int* ldc);
}

namespace gcorreml {

struct SingleBlock {
  Y16 Y;               // k x m: Lam^{1/2} U', 16-bit (the eigen.bin payload)
  VectorXd w;          // k whitened scores
  Eigen::MatrixXf Ac;  // m x C annotations, centered at the global means
};

struct SingleOpts {
  int maxit = 60;
  double tol = 1e-6;  // relative change of the objective; above the FP32 noise of the block passes
  int threads = 1;
  std::vector<double> mix_v = {1.0, 10.0, 100.0};      // variance grid  [PI's call]
  std::vector<double> mix_share = {45.0, 35.0, 20.0};  // total-variance shares [PI's call]
  std::vector<double> phi_grid = {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0};  // strong to weak
  int cv_folds = 5;      // blocks are assigned to folds in turn (block index modulo folds)
  int cv_patience = 2;   // stop the path after this many phi in a row below the best CV value (0 = never)
  int inner_maxit = 200; // EM iterations of the penalized step on the local quadratic model
};

struct SinglePathPoint {
  double phi = 0, ll = 0, cv = 0;
  int passes = 0;
  VectorXd theta;
  std::vector<double> cv_fold;  // held-out log-likelihood of each fold
};

struct SingleFit {
  VectorXd theta;                  // [tau, g, e] at the selected phi
  double phi = 0, ll = 0;
  int passes = 0;                  // passes over the data, all phi together
  MatrixXd resp;                   // C x M mixture responsibilities at the solution
  std::vector<VectorXd> theta_jk;  // LOBO one-step vectors
  std::vector<SinglePathPoint> path;
};

namespace detail {

struct SingleTerms {
  double ll = 0;
  VectorXd sc;  // C + 2
  MatrixXd I;   // (C + 2) x (C + 2), symmetric
};

inline SingleTerms single_terms(const SingleBlock& bd, const VectorXd& theta) {
  const int k = bd.Y.k, m = bd.Y.m;
  const int C = static_cast<int>(theta.size()) - 2, np = C + 2, c1 = C + 1;
  const double g = theta[C], e = theta[C + 1];
  const float onef = 1.0f, zerof = 0.0f;
  const int inc = 1;
  SingleTerms r;
  r.sc = VectorXd::Zero(np);
  r.I = MatrixXd::Zero(np, np);
  VectorXd d = VectorXd::Ones(m);
  if (C > 0) d += bd.Ac.cast<double>() * theta.head(C);
  if (g <= 0 || e <= 0 || (d.array() <= 1e-8).any()) { r.ll = -std::numeric_limits<double>::infinity(); return r; }

  // FP32 workspace: the block's Y expanded from 16 bits (one k x m buffer, expanded twice), all
  // products, the Cholesky factor and the solves in FP32 (FP32 accumulation); sums over blocks in double.
  Eigen::MatrixXf Yt;
  bd.Y.to_float(Yt);

  // V = g Y diag(d) Y' + e I and its Cholesky factor (lower triangle of V)
  Yt = Yt * (g * d).cwiseSqrt().cast<float>().asDiagonal();
  Eigen::MatrixXf V(k, k);
  ssyrk_("L", "N", &k, &m, &onef, Yt.data(), &k, &zerof, V.data(), &k);
  V.diagonal().array() += static_cast<float>(e);
  int info = 0;
  spotrf_("L", &k, V.data(), &k, &info);
  if (info != 0) { r.ll = -std::numeric_limits<double>::infinity(); return r; }
  double logdet = 0;
  for (int i = 0; i < k; ++i) logdet += 2.0 * std::log(static_cast<double>(V(i, i)));

  // Yt = L^{-1} Y, a = L^{-1} w
  bd.Y.to_float(Yt);
  strsm_("L", "L", "N", "N", &k, &m, &onef, V.data(), &k, Yt.data(), &k);
  Eigen::VectorXf a = bd.w.cast<float>();
  strsv_("L", "N", "N", &k, V.data(), &k, a.data(), &inc);
  r.ll = -0.5 * (logdet + a.cast<double>().squaredNorm());
  const VectorXd h = Yt.colwise().squaredNorm().transpose().cast<double>();  // H_jj = y_j' V^{-1} y_j
  const VectorXd u = (Yt.transpose() * a).cast<double>();                    // Y' V^{-1} w
  Eigen::VectorXf pwf = a;
  strsv_("L", "T", "N", &k, V.data(), &k, pwf.data(), &inc);                 // V^{-1} w
  const VectorXd pw = pwf.cast<double>();

  // scores
  const VectorXd q = h - u.cwiseAbs2();
  if (C > 0) r.sc.head(C) = -0.5 * g * (bd.Ac.cast<double>().transpose() * q);
  r.sc[C] = -0.5 * d.dot(q);
  const double dh = d.dot(h);
  const double trP = (k - g * dh) / e;
  r.sc[C + 1] = -0.5 * (trP - pw.squaredNorm());

  // expected information: X' (H o H) X / 2 with X = [g Ac, d]
  Eigen::MatrixXf H(m, m);
  ssyrk_("L", "T", &m, &k, &onef, Yt.data(), &k, &zerof, H.data(), &m);
  for (int j = 0; j < m; ++j) {
    float* col = H.data() + static_cast<std::size_t>(j) * m;
    for (int i = j; i < m; ++i) col[i] *= col[i];
  }
  Eigen::MatrixXf X(m, c1), SX(m, c1);
  if (C > 0) X.leftCols(C) = static_cast<float>(g) * bd.Ac;
  X.col(C) = d.cast<float>();
  ssymm_("L", "L", &m, &c1, &onef, H.data(), &m, X.data(), &m, &zerof, SX.data(), &m);
  MatrixXd XSX = X.cast<double>().transpose() * SX.cast<double>();
  XSX = (0.5 * (XSX + XSX.transpose())).eval();
  r.I.topLeftCorner(c1, c1) = 0.5 * XSX;
  const VectorXd xh = X.cast<double>().transpose() * h;
  const VectorXd cross = 0.5 * (xh - g * XSX.col(C)) / e;     // tr(V^{-2} Y diag(x) Y') / 2
  r.I.col(C + 1).head(c1) = cross;
  r.I.row(C + 1).head(c1) = cross.transpose();
  const double trPFP = (dh - g * XSX(C, C)) / e;
  r.I(C + 1, C + 1) = 0.5 * (trP - g * trPFP) / e;
  return r;
}

// Normal scale mixture on tau with global scale phi (phi = inf: no shrinkage).
struct Mixture {
  VectorXd pi, v;
  double logprior(const VectorXd& tau, double phi) const {
    if (!std::isfinite(phi)) return 0.0;
    double s = 0;
    for (int c = 0; c < tau.size(); ++c) {
      double z = 0;
      for (int m = 0; m < pi.size(); ++m) {
        const double vv = phi * v[m];
        z += pi[m] * std::exp(-0.5 * tau[c] * tau[c] / vv) / std::sqrt(2.0 * M_PI * vv);
      }
      s += std::log(z);
    }
    return s;
  }
  // responsibilities (C x M) and the adaptive ridge precision of each tau
  VectorXd precision(const VectorXd& tau, double phi, MatrixXd* resp = nullptr) const {
    const int C = static_cast<int>(tau.size()), M = static_cast<int>(pi.size());
    VectorXd prec = VectorXd::Zero(C);
    if (resp) resp->setZero(C, M);
    if (!std::isfinite(phi)) return prec;
    VectorXd rr(M);
    for (int c = 0; c < C; ++c) {
      for (int m = 0; m < M; ++m) {
        const double vv = phi * v[m];
        rr[m] = pi[m] * std::exp(-0.5 * tau[c] * tau[c] / vv) / std::sqrt(vv);
      }
      rr /= rr.sum();
      for (int m = 0; m < M; ++m) prec[c] += rr[m] / (phi * v[m]);
      if (resp) resp->row(c) = rr.transpose();
    }
    return prec;
  }
};

// Penalized Fisher step on the local quadratic model at theta0:
// maximize s' delta - delta' I delta / 2 + logprior(tau0 + delta_tau) by EM (adaptive ridge).
inline VectorXd penalized_step(const VectorXd& theta0, const VectorXd& s, const MatrixXd& I,
                               const Mixture& mix, double phi, int maxit) {
  const int np = static_cast<int>(theta0.size()), C = np - 2;
  VectorXd delta = VectorXd::Zero(np);
  for (int it = 0; it < maxit; ++it) {
    const VectorXd prec = mix.precision(theta0.head(C) + delta.head(C), phi);
    MatrixXd A = I + 1e-10 * MatrixXd::Identity(np, np);
    VectorXd rhs = s;
    for (int c = 0; c < C; ++c) { A(c, c) += prec[c]; rhs[c] -= prec[c] * theta0[c]; }
    const VectorXd dn = A.ldlt().solve(rhs);
    const double change = (dn - delta).cwiseAbs().maxCoeff();
    delta = dn;
    if (change < 1e-12 * (1.0 + delta.cwiseAbs().maxCoeff())) break;
  }
  return delta;
}

}  // namespace detail

// theta0 = [0, g0, e0] from the flat fit.
inline SingleFit fit_strat_single(const std::vector<SingleBlock>& blocks, double g0, double e0,
                                  const SingleOpts& o) {
  using detail::SingleTerms;
  const int B = static_cast<int>(blocks.size());
  const int C = static_cast<int>(blocks[0].Ac.cols()), np = C + 2;
  detail::Mixture mix;
  const int M = static_cast<int>(o.mix_v.size());
  mix.pi.resize(M); mix.v.resize(M);
  for (int m = 0; m < M; ++m) { mix.v[m] = o.mix_v[m]; mix.pi[m] = o.mix_share[m] / o.mix_v[m]; }
  mix.pi /= mix.pi.sum();

  struct Total { double ll = 0; VectorXd sc; MatrixXd I; };
  int passes = 0;
  // One pass over the data at theta; false when theta is outside the admissible region.
  auto pass = [&](const VectorXd& th, std::vector<SingleTerms>& bt, Total& tot) {
    if (th[C] <= 0 || th[C + 1] <= 0) return false;
    bool feasible = true;
    if (C > 0) {
#pragma omp parallel for schedule(static) num_threads(o.threads) reduction(&& : feasible)
      for (int b = 0; b < B; ++b)
        feasible = feasible && ((blocks[b].Ac.cast<double>() * th.head(C)).array() > 1e-8 - 1.0).all();
    }
    if (!feasible) return false;
    ++passes;
#pragma omp parallel for schedule(dynamic) num_threads(o.threads)
    for (int b = 0; b < B; ++b) bt[b] = detail::single_terms(blocks[b], th);
    tot.ll = 0; tot.sc = VectorXd::Zero(np); tot.I = MatrixXd::Zero(np, np);
    for (int b = 0; b < B; ++b) { tot.ll += bt[b].ll; tot.sc += bt[b].sc; tot.I += bt[b].I; }
    return std::isfinite(tot.ll);
  };

  SingleFit out;
  VectorXd theta = VectorXd::Zero(np);
  theta[C] = g0; theta[C + 1] = e0;
  std::vector<SingleTerms> cur(B), trial(B), best(B);
  Total tc, tt, tb;
  if (!pass(theta, cur, tc)) throw std::runtime_error("flat start is not admissible");

  double best_cv = -std::numeric_limits<double>::infinity();
  int worse = 0;
  for (double phi : o.phi_grid) {
    const int passes0 = passes;
    double obj = tc.ll + mix.logprior(theta.head(C), phi);
    for (int it = 0; it < o.maxit; ++it) {
      const VectorXd delta = detail::penalized_step(theta, tc.sc, tc.I, mix, phi, o.inner_maxit);
      // gain predicted by the local model; below the tolerance the current point is the solution
      const double gain = delta.dot(tc.sc) - 0.5 * delta.dot(tc.I * delta) +
                          mix.logprior(theta.head(C) + delta.head(C), phi) - mix.logprior(theta.head(C), phi);
      if (gain < o.tol * (1.0 + std::abs(obj))) break;
      bool ok = false;
      double objn = obj;
      VectorXd tn;
      for (int h = 0; h < 30 && !ok; ++h) {
        tn = theta + delta / std::pow(2.0, h);
        if (!pass(tn, trial, tt)) continue;
        objn = tt.ll + mix.logprior(tn.head(C), phi);
        ok = objn >= obj - 1e-9 * (1.0 + std::abs(obj));
      }
      if (!ok) break;
      const bool conv = std::abs(objn - obj) < o.tol * (1.0 + std::abs(objn));
      theta = tn; obj = objn;
      cur.swap(trial); std::swap(tc, tt);
      if (conv) break;
    }

    // K-fold cross-validation: held-out log-likelihood after one penalized step without the fold
    double cv = 0;
    std::vector<double> cv_fold;
    for (int f = 0; f < o.cv_folds; ++f) {
      double llf = 0;
      VectorXd sf = VectorXd::Zero(np);
      MatrixXd If = MatrixXd::Zero(np, np);
      for (int b = f; b < B; b += o.cv_folds) { llf += cur[b].ll; sf += cur[b].sc; If += cur[b].I; }
      const VectorXd df = detail::penalized_step(theta, tc.sc - sf, tc.I - If, mix, phi, o.inner_maxit);
      cv_fold.push_back(llf + sf.dot(df) - 0.5 * df.dot(If * df));
      cv += cv_fold.back();
    }
    SinglePathPoint pt;
    pt.cv_fold = cv_fold;
    pt.phi = phi; pt.ll = tc.ll; pt.cv = cv; pt.passes = passes - passes0; pt.theta = theta;
    out.path.push_back(pt);
    if (cv > best_cv) {
      best_cv = cv; worse = 0;
      best = cur; tb = tc;
      out.theta = theta; out.phi = phi; out.ll = tc.ll;
    } else if (o.cv_patience > 0 && ++worse >= o.cv_patience) {
      break;
    }
  }
  out.passes = passes;
  mix.precision(out.theta.head(C), out.phi, &out.resp);

  // LOBO jackknife: one penalized step per left-out block from the selected solution
  out.theta_jk.resize(B);
#pragma omp parallel for schedule(static) num_threads(o.threads)
  for (int b = 0; b < B; ++b)
    out.theta_jk[b] = out.theta + detail::penalized_step(out.theta, tb.sc - best[b].sc, tb.I - best[b].I,
                                                         mix, out.phi, o.inner_maxit);
  return out;
}

}  // namespace gcorreml
#endif
