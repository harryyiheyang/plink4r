// FM score test (Phase 0 of the FM extension): at the converged partition fit (tau, G, E),
// score of the linear-directions alternative, which replaces tau_c * G by a free symmetric
// Theta_c per annotation: Cov(w) = G (x) F(tau) + sum_c Theta_c (x) F_c + E (x) I, with
// F_c = Y' diag(a_c) Y built from the centered annotations, so Theta_c = tau_c G is exactly
// the null. Per block, in the F(tau) eigenbasis (Q, mu), with u_i = (mu_i G + E)^{-1} v_i:
//   score wrt Theta_c(k,l)  =  -1/2 * vech2( TrP_c - M_c ),
//   TrP_c = sum_i dAll(i,c) P_i   (dAll(i,c) = diag of the rotated F_c),
//   M_c   = t1' diag(a_c) t1,     t1 = Z u  (m x T),  Z = Y' Q,
// where vech2 doubles off-diagonal entries. Projecting the per-annotation score block onto G
// reproduces the tau_c score exactly (checked at runtime), so after the empirical nuisance
// projection each annotation block has one exact null direction and df = p(p+1)/2 - 1.
// The statistic is quasi-likelihood-robust [PI: always sandwich]: per-block test scores are
// residualized on the per-block nuisance scores (tau, vechG, vechE) by least squares across
// blocks, and the effective scores enter a Hotelling T^2 with their empirical covariance
// (eigen-truncated for the exact null direction), referred to an F distribution.
#ifndef GCORREML_TEST_FM_HPP
#define GCORREML_TEST_FM_HPP

#include "fit_strat.hpp"

namespace gcorreml {

namespace detail {

// Regularized incomplete beta I_x(a, b) by Lentz's continued fraction.
inline double betacf(double a, double b, double x) {
  const double eps = 3e-14, fpmin = 1e-300;
  const double qab = a + b, qap = a + 1.0, qam = a - 1.0;
  double c = 1.0, d = 1.0 - qab * x / qap;
  if (std::abs(d) < fpmin) d = fpmin;
  d = 1.0 / d;
  double h = d;
  for (int m = 1; m <= 300; ++m) {
    const int m2 = 2 * m;
    double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1.0 + aa * d; if (std::abs(d) < fpmin) d = fpmin;
    c = 1.0 + aa / c; if (std::abs(c) < fpmin) c = fpmin;
    d = 1.0 / d;
    h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1.0 + aa * d; if (std::abs(d) < fpmin) d = fpmin;
    c = 1.0 + aa / c; if (std::abs(c) < fpmin) c = fpmin;
    d = 1.0 / d;
    const double del = d * c;
    h *= del;
    if (std::abs(del - 1.0) < eps) break;
  }
  return h;
}

inline double betai(double a, double b, double x) {
  if (x <= 0.0) return 0.0;
  if (x >= 1.0) return 1.0;
  const double bt = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                             a * std::log(x) + b * std::log1p(-x));
  if (x < (a + 1.0) / (a + b + 2.0)) return bt * betacf(a, b, x) / a;
  return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

// P(F_{d1,d2} > f)
inline double f_sf(double f, double d1, double d2) {
  if (!(f > 0)) return 1.0;
  return betai(0.5 * d2, 0.5 * d1, d2 / (d2 + d1 * f));
}

// Test and nuisance scores of one block at the null fit.
struct FmBlockScore {
  VectorXd s_nuis;  // C + 2p
  VectorXd s_test;  // C * p, annotation-major
  bool ok = false;
};

inline FmBlockScore fm_block_score(const BlockData& bd, const VectorXd& tau, const MatrixXd& G,
                                   const MatrixXd& E, const Vech& vh) {
  const int C = static_cast<int>(tau.size()), T = vh.T, p = vh.p;
  FmBlockScore r;
  r.s_nuis = VectorXd::Zero(C + 2 * p);
  r.s_test = VectorXd::Zero(C * p);
  const bool tau0 = C == 0 || tau.isZero(0.0);
  MatrixXd Q;
  VectorXd mu;
  if (tau0) {
    mu = bd.lam.cwiseMax(0.0);
  } else {
    MatrixXf Qf;
    if (!block_F(bd, tau, Qf)) return r;
    VectorXf muf;
    eigh_inplace(Qf, muf);
    Q = Qf.cast<double>();  // [my call] the fm modules still compute in double (not yet converted)
    mu = muf.cast<double>();
    mu = mu.cwiseMax(0.0);
  }
  const MatrixXd v = tau0 ? bd.W : MatrixXd(Q.transpose() * bd.W);
  PairTerms t = pair_terms(mu, v, G, E, vh, true);
  if (!std::isfinite(t.ll)) return r;
  r.s_nuis.segment(C, 2 * p) = t.sc;
  const int K = static_cast<int>(mu.size());
  MatrixXd Z;
  if (tau0) Z = bd.Y.to_double().transpose();
  else Z.noalias() = bd.Y.to_double().transpose() * Q;
  MatrixXd dAll(K, C);
  const MatrixXd Acd = bd.Ac.cast<double>();
  dAll.noalias() = Z.cwiseAbs2().transpose() * Acd;
  MatrixXd t1;  // m x T
  t1.noalias() = Z * t.u;
  // tau scores (nuisance) and M_c = t1' diag(a_c) t1 (the quadratic part of the test score)
  std::vector<MatrixXd> M(C);
  for (int c = 0; c < C; ++c) {
    M[c].noalias() = t1.transpose() * (Acd.col(c).asDiagonal() * t1);
    const MatrixXd Bu = Z.transpose() * (Acd.col(c).asDiagonal() * t1);
    const double quad = (t.uG.array() * Bu.array()).sum();
    r.s_nuis[c] = -0.5 * (dAll.col(c).dot(t.trPG) - quad);
  }
  // TrP_c = sum_i dAll(i, c) P_i
  std::vector<MatrixXd> TrP(C, MatrixXd::Zero(T, T));
  MatrixXd Ct(T, T), P(T, T);
  const MatrixXd Id = MatrixXd::Identity(T, T);
  for (int i = 0; i < K; ++i) {
    Ct = mu[i] * G + E;
    Eigen::LLT<MatrixXd> llt(Ct);
    if (llt.info() != Eigen::Success) return r;
    P = llt.solve(Id);
    for (int c = 0; c < C; ++c) TrP[c].noalias() += dAll(i, c) * P;
  }
  for (int c = 0; c < C; ++c)
    for (int q = 0; q < p; ++q) {
      const int k = vh.ki[q], l = vh.li[q];
      const double val = TrP[c](k, l) - M[c](k, l);
      r.s_test[c * p + q] = -0.5 * (k == l ? val : 2.0 * val);
    }
  r.ok = true;
  return r;
}

}  // namespace detail

struct FmTestRow {
  std::string name;  // annotation, or "GLOBAL"
  double T2 = 0, F = 0, p = 1;
  int df1 = 0, df2 = 0;
};

struct FmTest {
  std::vector<FmTestRow> rows;
  double check = 0;  // max |G-projection of a test block - tau score| over blocks/annotations
};

// Hotelling F of the summed effective scores in the columns `cols` of St (B x q blocks).
// The empirical covariance comes from residuals on nuis_dim estimated nuisance regressors,
// so its Wishart degrees of freedom are nu = B - 1 - nuis_dim; without this correction the
// test is anticonservative (checked by Monte Carlo of the plug-in setting: the uncorrected
// version rejects ~35% at the 5% level with B = 591, nuis_dim = 113, q = 55; the corrected
// one is uniform, KS p = 0.24).
inline FmTestRow fm_hotelling(const MatrixXd& St, const std::vector<int>& cols,
                              const std::string& name, int nuis_dim) {
  const int B = static_cast<int>(St.rows()), q = static_cast<int>(cols.size());
  VectorXd a = VectorXd::Zero(q);
  MatrixXd S(B, q);
  for (int j = 0; j < q; ++j) {
    S.col(j) = St.col(cols[j]);
    a[j] = S.col(j).sum();
  }
  const VectorXd m = S.colwise().mean();
  S.rowwise() -= m.transpose();
  MatrixXd V = S.transpose() * S;  // (B-1) * empirical covariance
  Eigen::SelfAdjointEigenSolver<MatrixXd> es(V);
  const VectorXd ev = es.eigenvalues();
  const double emax = ev.tail(1)(0);
  // the exact null directions (tau_c inside each annotation block) come out as zero
  // eigenvalues up to roundoff; expected_null_dims of them are dropped by construction,
  // anything else below the relative floor is a numerically degenerate direction.
  const double floor_ = std::max(1e-9 * emax, 0.0);
  double quad = 0;  // a' V^-1 a on the kept eigenspace
  int kept = 0;
  for (int j = 0; j < q; ++j) {
    if (ev[j] <= floor_) continue;
    const double proj = es.eigenvectors().col(j).dot(a);
    quad += proj * proj / ev[j];
    ++kept;
  }
  const int nu = B - 1 - nuis_dim;
  FmTestRow r;
  r.name = name;
  r.df1 = kept;
  r.df2 = nu - kept + 1;
  r.T2 = quad * nu / B;  // Hotelling T^2 with Shat = V / nu and the mean a / B
  r.F = quad * r.df2 / (static_cast<double>(B) * std::max(kept, 1));
  // too few blocks to support the empirical covariance: no valid reference distribution
  r.p = r.df2 >= 1 ? detail::f_sf(r.F, r.df1, r.df2)
                   : std::numeric_limits<double>::quiet_NaN();
  return r;
}

inline FmTest fm_score_test(const std::vector<BlockData>& blocks, const VectorXd& tau,
                            const MatrixXd& G, const MatrixXd& E, const Vech& vh,
                            const std::vector<std::string>& names, int threads) {
  const int B = static_cast<int>(blocks.size()), C = static_cast<int>(tau.size()), p = vh.p;
  const int np = C + 2 * p, q = C * p;
  MatrixXd Sm(B, q), Gm(B, np);
  std::vector<int> bad(B, 0);
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) {
    detail::FmBlockScore s = detail::fm_block_score(blocks[b], tau, G, E, vh);
    if (!s.ok) { bad[b] = 1; continue; }
    Sm.row(b) = s.s_test.transpose();
    Gm.row(b) = s.s_nuis.transpose();
  }
  for (int b = 0; b < B; ++b)
    if (bad[b]) throw std::runtime_error("fm score test: block " + std::to_string(b) + " failed");

  FmTest out;
  // consistency: the G-projection of each annotation's test block equals its tau score
  for (int b = 0; b < B; ++b)
    for (int c = 0; c < C; ++c) {
      double proj = 0;
      for (int a = 0; a < p; ++a) proj += G(vh.ki[a], vh.li[a]) * Sm(b, c * p + a);
      out.check = std::max(out.check, std::abs(proj - Gm(b, c)) /
                                          std::max(1.0, std::abs(Gm(b, c))));
    }

  // residualize the test scores on the nuisance scores across blocks (centered OLS)
  const VectorXd gmean = Gm.colwise().mean(), smean = Sm.colwise().mean();
  MatrixXd Gc = Gm.rowwise() - gmean.transpose();
  MatrixXd Scen = Sm.rowwise() - smean.transpose();
  MatrixXd Bhat = Gc.transpose() * Gc;
  Bhat.diagonal().array() += 1e-10 * Bhat.trace() / np;
  const MatrixXd Chat = Scen.transpose() * Gc;
  const MatrixXd proj = Bhat.ldlt().solve(Chat.transpose()).transpose();  // q x np
  MatrixXd St = Sm - Gm * proj.transpose();

  std::vector<int> all(q);
  for (int c = 0; c < C; ++c) {
    std::vector<int> cols(p);
    for (int a = 0; a < p; ++a) { cols[a] = c * p + a; all[c * p + a] = c * p + a; }
    out.rows.push_back(fm_hotelling(St, cols, names[c], np));
  }
  if (C > 1) out.rows.push_back(fm_hotelling(St, all, "GLOBAL", np));
  return out;
}

}  // namespace gcorreml
#endif
