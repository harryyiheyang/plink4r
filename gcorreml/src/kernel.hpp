// Middle layer, shared computing unit: the per-eigenpair Gaussian pieces.
// Model of one eigenpair i: v_i ~ N(0, C_i), C_i = mu_i * G + E (T x T).
// Accumulates the log-likelihood, the score and the expected information over vech(G), vech(E),
// and (for the stratified layer above) keeps the per-pair quantities its tau terms need.
#ifndef GCORREML_KERNEL_HPP
#define GCORREML_KERNEL_HPP

#include "linalg.hpp"

namespace gcorreml {

struct PairTerms {
  double ll = 0;
  VectorXd sc;    // 2p: vech(G) then vech(E)
  MatrixXd I;     // 2p x 2p
  // per-pair extras for the tau layer (kept when want_tau):
  MatrixXd u, uG;   // K x T: u_i = P_i v_i, uG_i = u_i' G
  VectorXd trPG;    // K: tr(P_i G)
  MatrixXd Xmat;    // K x T*T: X_i = P_i G, row-major flattening
  MatrixXd XmatP;   // K x T*T: X_i' flattened the same way
  MatrixXd qG;      // K x p: tr(P_i G P_i J_a)
};

// mu: K effective eigenvalues; v: K x T whitened (rotated) scores.
inline PairTerms pair_terms(const VectorXd& mu, const MatrixXd& v, const MatrixXd& G,
                            const MatrixXd& E, const Vech& vh, bool want_tau) {
  const int K = static_cast<int>(mu.size()), T = vh.T, p = vh.p;
  PairTerms r;
  r.sc = VectorXd::Zero(2 * p);
  r.I = MatrixXd::Zero(2 * p, 2 * p);
  if (want_tau) {
    r.u.resize(K, T); r.uG.resize(K, T); r.trPG.resize(K);
    r.Xmat.resize(K, T * T); r.XmatP.resize(K, T * T); r.qG.resize(K, p);
  }
  std::vector<double> sfac(p);
  for (int a = 0; a < p; ++a) sfac[a] = vh.ki[a] == vh.li[a] ? 1.0 / std::sqrt(2.0) : std::sqrt(2.0);
  MatrixXd C(T, T), P(T, T), X(T, T), XP(T, T), Qd(T, T);
  VectorXd u(T);
  for (int i = 0; i < K; ++i) {
    C = mu[i] * G + E;
    Eigen::LLT<MatrixXd> llt(C);
    if (llt.info() != Eigen::Success) { r.ll = -std::numeric_limits<double>::infinity(); return r; }
    P = llt.solve(MatrixXd::Identity(T, T));
    double ld = 0;
    for (int t = 0; t < T; ++t) ld += 2.0 * std::log(llt.matrixL()(t, t));
    u = P * v.row(i).transpose();
    r.ll += -0.5 * (ld + v.row(i).dot(u));
    Qd = P - u * u.transpose();
    X = P * G;
    XP = X * P;
    for (int a = 0; a < p; ++a) {
      const int k = vh.ki[a], l = vh.li[a];
      const double trQJ = k == l ? Qd(k, k) : 2.0 * Qd(k, l);
      r.sc[a] += -0.5 * mu[i] * trQJ;
      r.sc[p + a] += -0.5 * trQJ;
    }
    for (int a = 0; a < p; ++a) {
      const int ka = vh.ki[a], la = vh.li[a];
      for (int b = a; b < 2 * p; ++b) {
        const int b0 = b < p ? b : b - p;
        const int kb = vh.ki[b0], lb = vh.li[b0];
        const double t = P(ka, kb) * P(la, lb) + P(ka, lb) * P(la, kb);
        const double w = sfac[a] * sfac[b0] * t;
        const double wa = mu[i];                      // a always in the G block here (a < p)
        const double wb = b < p ? mu[i] : 1.0;
        if (a < p) r.I(a, b) += 0.5 * wa * wb * w;
      }
      // E-block rows (a in E block): same t with weights 1 and (mu or 1)
      for (int b = p + a; b < 2 * p; ++b) {
        const int b0 = b - p;
        const int kb = vh.ki[b0], lb = vh.li[b0];
        const double t = P(ka, kb) * P(la, lb) + P(ka, lb) * P(la, kb);
        r.I(p + a, b) += 0.5 * sfac[a] * sfac[b0] * t;
      }
    }
    if (want_tau) {
      r.u.row(i) = u.transpose();
      r.uG.row(i) = (G * u).transpose();
      r.trPG[i] = X.trace();
      for (int a0 = 0; a0 < T; ++a0)
        for (int b0 = 0; b0 < T; ++b0) {
          r.Xmat(i, a0 * T + b0) = X(a0, b0);
          r.XmatP(i, a0 * T + b0) = X(b0, a0);
        }
      for (int a = 0; a < p; ++a) {
        const int k = vh.ki[a], l = vh.li[a];
        r.qG(i, a) = k == l ? XP(k, k) : XP(k, l) + XP(l, k);
      }
    }
  }
  return r;
}

// Binned sufficient statistics of the flat model: eigenpairs grouped by lambda, per bin the
// count n, the mean lambda and S = sum of v v'. Exact up to replacing lambda by its bin mean.
struct BinStats {
  VectorXd lam, n;           // per bin
  std::vector<MatrixXd> S;   // per bin, T x T
};

// pair_terms over bins: every per-pair formula summed within a bin at its mean lambda,
// using sum_i Qd_i = n P - P S P and the info scaled by n.
inline PairTerms bin_terms(const BinStats& bs, const MatrixXd& G, const MatrixXd& E,
                           const Vech& vh) {
  const int T = vh.T, p = vh.p;
  PairTerms r;
  r.sc = VectorXd::Zero(2 * p);
  r.I = MatrixXd::Zero(2 * p, 2 * p);
  std::vector<double> sfac(p);
  for (int a = 0; a < p; ++a) sfac[a] = vh.ki[a] == vh.li[a] ? 1.0 / std::sqrt(2.0) : std::sqrt(2.0);
  MatrixXd C(T, T), P(T, T), Qd(T, T);
  for (int i = 0; i < bs.lam.size(); ++i) {
    const double nb = bs.n[i];
    if (nb <= 0) continue;
    const double mu = bs.lam[i];
    C = mu * G + E;
    Eigen::LLT<MatrixXd> llt(C);
    if (llt.info() != Eigen::Success) { r.ll = -std::numeric_limits<double>::infinity(); return r; }
    P = llt.solve(MatrixXd::Identity(T, T));
    double ld = 0;
    for (int t = 0; t < T; ++t) ld += 2.0 * std::log(llt.matrixL()(t, t));
    r.ll += -0.5 * (nb * ld + (P.array() * bs.S[i].array()).sum());
    Qd = nb * P - P * bs.S[i] * P;
    for (int a = 0; a < p; ++a) {
      const int k = vh.ki[a], l = vh.li[a];
      const double trQJ = k == l ? Qd(k, k) : 2.0 * Qd(k, l);
      r.sc[a] += -0.5 * mu * trQJ;
      r.sc[p + a] += -0.5 * trQJ;
    }
    for (int a = 0; a < p; ++a) {
      const int ka = vh.ki[a], la = vh.li[a];
      for (int b = a; b < 2 * p; ++b) {
        const int b0 = b < p ? b : b - p;
        const int kb = vh.ki[b0], lb = vh.li[b0];
        const double t = P(ka, kb) * P(la, lb) + P(ka, lb) * P(la, kb);
        const double wb = b < p ? mu : 1.0;
        r.I(a, b) += 0.5 * nb * mu * wb * sfac[a] * sfac[b0] * t;
      }
      for (int b = p + a; b < 2 * p; ++b) {
        const int b0 = b - p;
        const int kb = vh.ki[b0], lb = vh.li[b0];
        const double t = P(ka, kb) * P(la, lb) + P(ka, lb) * P(la, kb);
        r.I(p + a, b) += 0.5 * nb * sfac[a] * sfac[b0] * t;
      }
    }
  }
  return r;
}

// Binned log-likelihood alone (for line searches).
inline double bin_ll(const BinStats& bs, const MatrixXd& G, const MatrixXd& E) {
  const int T = static_cast<int>(G.rows());
  double ll = 0;
  MatrixXd C(T, T), P(T, T);
  for (int i = 0; i < bs.lam.size(); ++i) {
    const double nb = bs.n[i];
    if (nb <= 0) continue;
    C = bs.lam[i] * G + E;
    Eigen::LLT<MatrixXd> llt(C);
    if (llt.info() != Eigen::Success) return -std::numeric_limits<double>::infinity();
    P = llt.solve(MatrixXd::Identity(T, T));
    double ld = 0;
    for (int t = 0; t < T; ++t) ld += 2.0 * std::log(llt.matrixL()(t, t));
    ll += -0.5 * (nb * ld + (P.array() * bs.S[i].array()).sum());
  }
  return ll;
}

// Log-likelihood alone (for line searches).
inline double pair_ll(const VectorXd& mu, const MatrixXd& v, const MatrixXd& G, const MatrixXd& E) {
  const int K = static_cast<int>(mu.size()), T = static_cast<int>(G.rows());
  double ll = 0;
  MatrixXd C(T, T);
  for (int i = 0; i < K; ++i) {
    C = mu[i] * G + E;
    Eigen::LLT<MatrixXd> llt(C);
    if (llt.info() != Eigen::Success) return -std::numeric_limits<double>::infinity();
    double ld = 0;
    for (int t = 0; t < T; ++t) ld += 2.0 * std::log(llt.matrixL()(t, t));
    ll += -0.5 * (ld + v.row(i).dot(llt.solve(v.row(i).transpose()).col(0)));
  }
  return ll;
}

}  // namespace gcorreml
#endif
