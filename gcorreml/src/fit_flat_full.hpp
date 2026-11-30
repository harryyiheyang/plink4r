// Middle layer, model: flat gcorREML with the full (Markov-completed) cross-block LD.
// Per LD chain, x = Om w (Om the Markov precision, w the stacked whitened projections) has
//   Cov(x) = E (x) Om + G (x) Lam,   Lam = stacked eigenvalues,
// chains independent. With M E M' = I and M G M' = Gamma (M = P' chol(E)^{-1}, P the eigenvectors of
// chol(E)^{-1} G chol(E)^{-T}), the rotated traits decouple: column t of x M' has covariance
// S_t = Om + gamma_t Lam, block-banded. Per evaluation and trait: block-banded Cholesky (log-det,
// solves); the score traces need diag(S_t^{-1}) only, from the selected inverse
// (tr(S^{-1} Om) = K - gamma tr(S^{-1} Lam)); the step uses the average information
// AI_ab = u' V_a V^{-1} V_b u / 2 (solves only) [my call]. SEs: AI^{-1} at the optimum.
#ifndef GCORREML_FIT_FLAT_FULL_HPP
#define GCORREML_FIT_FLAT_FULL_HPP

#include <cmath>
#include <limits>
#include "band_chol.hpp"
#include "linalg.hpp"

namespace gcorreml {

struct FullChain {
  BandMat Om;      // Markov precision (lower band)
  VectorXd lam;    // stacked eigenvalues
  MatrixXd X;      // Om w, K x T
};

struct FlatFullFit {
  MatrixXd G, E;
  int iters = 0;
  double ll = 0;
  MatrixXd cov_ml;  // AI^{-1}, layout [vechG, vechE]
};

namespace detail {

struct Rotation {
  MatrixXd M;      // M E M' = I, M G M' = diag(gamma)
  VectorXd gamma;
  double logdetE = 0;
  bool ok = false;
};

inline Rotation rotate(const MatrixXd& G, const MatrixXd& E) {
  Rotation r;
  Eigen::LLT<MatrixXd> le(E);
  if (le.info() != Eigen::Success) return r;
  const MatrixXd A = le.matrixL().solve(MatrixXd::Identity(E.rows(), E.cols()));
  Eigen::SelfAdjointEigenSolver<MatrixXd> es(A * G * A.transpose());
  r.gamma = es.eigenvalues();
  r.M = es.eigenvectors().transpose() * A;
  r.logdetE = 2.0 * MatrixXd(le.matrixL()).diagonal().array().log().sum();
  r.ok = true;
  return r;
}

inline BandMat shifted(const FullChain& ch, double gamma) {
  BandMat S = ch.Om;
  for (int i = 0; i < S.n(); ++i) S.D[i].diagonal() += gamma * ch.lam.segment(S.off[i], S.k[i]);
  return S;
}

// Log-likelihood over all chains (constants dropped); -inf when some S_t is not positive definite.
inline double full_ll(const std::vector<FullChain>& ch, const Rotation& r, int threads) {
  if (!r.ok) return -std::numeric_limits<double>::infinity();
  const int T = static_cast<int>(r.gamma.size()), NC = static_cast<int>(ch.size());
  double ll = 0;
  bool bad = false;
#pragma omp parallel for collapse(2) schedule(dynamic) num_threads(threads) reduction(+ : ll) reduction(|| : bad)
  for (int c = 0; c < NC; ++c)
    for (int t = 0; t < T; ++t) {
      BandMat L = shifted(ch[c], r.gamma[t]);
      if (!band_chol(L)) { bad = true; continue; }
      MatrixXd xt = ch[c].X * r.M.row(t).transpose();
      MatrixXd u = xt;
      band_solve(L, u);
      ll += -0.5 * (band_logdet(L) + xt.col(0).dot(u.col(0)));
    }
  if (bad) return -std::numeric_limits<double>::infinity();
  double K = 0;
  for (const auto& c : ch) K += c.Om.dim();
  return ll - 0.5 * K * r.logdetE;
}

struct FullTerms {
  double ll = 0;
  VectorXd sc;   // score, [vechG, vechE]
  MatrixXd AI;   // average information
  bool ok = false;
};

inline double tr_vech(const MatrixXd& X, int k, int l) { return k == l ? X(k, k) : 2.0 * X(k, l); }

inline FullTerms full_terms(const std::vector<FullChain>& ch, const MatrixXd& G, const MatrixXd& E,
                            const Vech& vh, int threads) {
  FullTerms out;
  const Rotation r = rotate(G, E);
  if (!r.ok) return out;
  const int T = vh.T, p = vh.p, NC = static_cast<int>(ch.size());
  VectorXd trL = VectorXd::Zero(T), trO = VectorXd::Zero(T);
  MatrixXd QL = MatrixXd::Zero(T, T), QO = MatrixXd::Zero(T, T);
  out.AI = MatrixXd::Zero(2 * p, 2 * p);
  double ll = 0, Ktot = 0;
  for (int c = 0; c < NC; ++c) {
    const FullChain& C = ch[c];
    const int K = C.Om.dim();
    Ktot += K;
    // pass 1 per rotated trait: factor, log-det, solve, diag of the inverse
    MatrixXd Ut(K, T);
    std::vector<double> lt(T, 0.0), tl(T, 0.0);
    bool bad = false;
#pragma omp parallel for schedule(dynamic) num_threads(threads) reduction(|| : bad)
    for (int t = 0; t < T; ++t) {
      BandMat L = shifted(C, r.gamma[t]);
      if (!band_chol(L)) { bad = true; continue; }
      MatrixXd xt = C.X * r.M.row(t).transpose();
      MatrixXd u = xt;
      band_solve(L, u);
      Ut.col(t) = u.col(0);
      const BandMat Z = band_selinv(L);
      double s = 0;
      for (int i = 0; i < Z.n(); ++i) s += Z.D[i].diagonal().dot(C.lam.segment(C.Om.off[i], C.Om.k[i]));
      tl[t] = s;
      lt[t] = -0.5 * (band_logdet(L) + xt.col(0).dot(u.col(0)));
    }
    if (bad) return out;
    for (int t = 0; t < T; ++t) {
      ll += lt[t];
      trL[t] += tl[t];
      trO[t] += K - r.gamma[t] * tl[t];
    }
    const MatrixXd U = Ut * r.M;            // V^{-1} x as K x T
    const MatrixXd LU = C.lam.asDiagonal() * U;
    const MatrixXd OU = band_symv(C.Om, U);
    QL.noalias() += U.transpose() * LU;
    QO.noalias() += U.transpose() * OU;
    // V_a u for every parameter (K x T each), rotated: R_a = (V_a u) M'
    std::vector<MatrixXd> Ra(2 * p);
    for (int a = 0; a < 2 * p; ++a) {
      const MatrixXd& B = a < p ? LU : OU;
      const int k = vh.ki[a % p], l = vh.li[a % p];
      MatrixXd Va = MatrixXd::Zero(K, T);
      Va.col(k) += B.col(l);
      if (k != l) Va.col(l) += B.col(k);
      Ra[a] = Va * r.M.transpose();
    }
    // pass 2 per rotated trait: AI += R_t' S_t^{-1} R_t / 2
    std::vector<MatrixXd> AIt(T, MatrixXd::Zero(2 * p, 2 * p));
#pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int t = 0; t < T; ++t) {
      BandMat L = shifted(C, r.gamma[t]);
      band_chol(L);
      MatrixXd R(K, 2 * p);
      for (int a = 0; a < 2 * p; ++a) R.col(a) = Ra[a].col(t);
      MatrixXd Y = R;
      band_solve(L, Y);
      AIt[t] = 0.5 * R.transpose() * Y;
    }
    for (int t = 0; t < T; ++t) out.AI += AIt[t];
  }
  out.ll = ll - 0.5 * Ktot * r.logdetE;
  const MatrixXd TL = r.M.transpose() * trL.asDiagonal() * r.M;
  const MatrixXd TO = r.M.transpose() * trO.asDiagonal() * r.M;
  out.sc.resize(2 * p);
  for (int a = 0; a < p; ++a) {
    const int k = vh.ki[a], l = vh.li[a];
    out.sc[a] = 0.5 * (tr_vech(QL, k, l) - tr_vech(TL, k, l));
    out.sc[p + a] = 0.5 * (tr_vech(QO, k, l) - tr_vech(TO, k, l));
  }
  out.ok = true;
  return out;
}

}  // namespace detail

// G0, E0: starting values (e.g. the block-diagonal flat fit).
inline FlatFullFit fit_flat_full(const std::vector<FullChain>& ch, const MatrixXd& G0, const MatrixXd& E0,
                                 int maxit, double tol, int threads) {
  const int T = static_cast<int>(G0.rows());
  Vech vh(T);
  const int p = vh.p;
  MatrixXd G = G0, E = E0;
  FlatFullFit out;
  double ll_old = -std::numeric_limits<double>::infinity();
  detail::FullTerms tm;
  for (int it = 0; it < maxit; ++it) {
    out.iters = it + 1;
    tm = detail::full_terms(ch, G, E, vh, threads);
    if (!tm.ok) throw std::runtime_error("fit_flat_full: covariance not positive definite at the current point");
    const VectorXd step = (tm.AI + 1e-10 * MatrixXd::Identity(2 * p, 2 * p)).ldlt().solve(tm.sc);
    MatrixXd Gn, En;
    double lln = -std::numeric_limits<double>::infinity();
    bool ok = false;
    for (int h = 0; h < 40 && !ok; ++h) {
      const VectorXd st = step / std::pow(2.0, h);
      Gn = G; En = E;
      for (int a = 0; a < p; ++a) {
        Gn(vh.ki[a], vh.li[a]) += st[a]; Gn(vh.li[a], vh.ki[a]) = Gn(vh.ki[a], vh.li[a]);
        En(vh.ki[a], vh.li[a]) += st[p + a]; En(vh.li[a], vh.ki[a]) = En(vh.ki[a], vh.li[a]);
      }
      lln = detail::full_ll(ch, detail::rotate(Gn, En), threads);
      ok = std::isfinite(lln) && lln >= tm.ll - 1e-9;
    }
    if (!ok) break;
    G = Gn; E = En;
    out.ll = lln;
    if (std::abs(lln - ll_old) < tol * (1.0 + std::abs(lln))) break;
    ll_old = lln;
  }
  out.G = G; out.E = E;
  tm = detail::full_terms(ch, G, E, vh, threads);
  out.ll = tm.ll;
  out.cov_ml = (tm.AI + 1e-10 * MatrixXd::Identity(2 * p, 2 * p)).ldlt().solve(MatrixXd::Identity(2 * p, 2 * p));
  return out;
}

}  // namespace gcorreml
#endif
