// Generalised least squares with a sparse kinship K over n samples, in the one form all families use:
//   Omega = V^-1 = S H(h)^-1 S,   H(h) = (1 - h) I + h K,   S = diag(s)
// (linear model: s = 1 / sigma; logistic model: s_i = sqrt(w_i) of the working response; Cox model: the same on
// the records of the life table, summed over the records of a sample, see reml_tau_cox.cpp).
//
// Most samples have no relative in the data: their row of K is its diagonal entry kd alone, so H is the scalar
// 1 - h + h kd there. The related samples (any off-diagonal entry; a few thousand in a biobank) are held together
// as one sparse symmetric matrix H_rr, factorised by a sparse Cholesky (Eigen SimplicialLLT, fill-reducing
// ordering analysed once, numeric factorisation per h); no splitting into families.
//
// Nothing of size n is redone per h. With the scaled data Z = [S X | S y] (set_data, once per working data):
//   Gu = Z_u' Z_u (unrelated samples),  Zr = Z_r (related rows),
// and at any h (solve), with c = 1 / (1 - h + h kd) and H_rr = L L':
//   Z' H^-1 Z = c Gu + |L^-1 Zr|^2  ->  X' Omega X, X' Omega y, y' Omega y  ->  beta, y' P y, log|X' Omega X|,
//   log|H| = (n - nr) log(1 - h + h kd) + 2 sum log L_ii.
// This is the working part of an estimator (reml_tau_*.cpp, cox_null.cpp, bernstein_null.cpp); what a scan reads of the
// fitted model is made of it by plink4r::NullModel (null_object.h).
#ifndef PLINK4R_KIN_SPARSE_H
#define PLINK4R_KIN_SPARSE_H

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>
#include "host.h"
#include "covariates.h"
#include "la_dispatch.h"
#include "view.h"

namespace plink4r {

typedef Eigen::SparseMatrix<double> KinSp;

struct Kin {
  int n = 0, nr = 0;
  double kd = 1;            // diagonal of K
  std::vector<int> rel;     // related samples (0-based, ascending)
  KinSp Krr;                // nr x nr, both triangles and the diagonal
  std::size_t pairs = 0;    // off-diagonal pairs
};

// The off-diagonal entries of a kinship: 0-based samples i != j, each pair once, and its value.
struct KinPairs {
  View<int> i, j;
  View<double> v;
  void check() const { if (i.size() != j.size() || i.size() != v.size()) plink4r::stop("kinship triplets do not match"); }
};

// ki, kj, kv: the nk entries of KinPairs; kd: the diagonal.
inline Kin build_kin(int n, const int* ki, const int* kj, const double* kv, std::size_t nk, double kd) {
  Kin K;
  K.n = n;
  K.kd = kd;
  std::vector<int> pos(n, -1);
  for (std::size_t e = 0; e < nk; ++e) {
    if (ki[e] < 0 || ki[e] >= n || kj[e] < 0 || kj[e] >= n || ki[e] == kj[e])
      throw std::runtime_error("kinship pair out of range");
    if (kv[e] == 0) continue;
    pos[ki[e]] = 0;
    pos[kj[e]] = 0;
  }
  for (int i = 0; i < n; ++i)
    if (pos[i] == 0) { pos[i] = static_cast<int>(K.rel.size()); K.rel.push_back(i); }
  K.nr = static_cast<int>(K.rel.size());
  std::vector<Eigen::Triplet<double>> tr;
  tr.reserve(2 * nk + K.nr);
  for (std::size_t e = 0; e < nk; ++e) {
    if (kv[e] == 0) continue;
    const int a = pos[ki[e]], b = pos[kj[e]];
    tr.emplace_back(a, b, kv[e]);
    tr.emplace_back(b, a, kv[e]);
    ++K.pairs;
  }
  for (int a = 0; a < K.nr; ++a) tr.emplace_back(a, a, kd);
  K.Krr.resize(K.nr, K.nr);
  K.Krr.setFromTriplets(tr.begin(), tr.end());
  K.Krr.makeCompressed();
  return K;
}

struct KinGls {
  Kin K;
  int n = 0, p = 0;

  // ---- H_rr(h) = L L'
  KinSp H;                  // pattern of Krr, values of H_rr(h)
  std::vector<int> dpos;    // position of each diagonal entry among the values of H
  Eigen::SimplicialLLT<KinSp> llt;
  double h = 0, c = 1, logdet = 0;  // c = 1 / (1 - h + h kd); logdet = log|H(h)|

  // ---- scaled data
  Eigen::MatrixXd Gall, Gu, Zr, Wr, G;  // Z'Z, Z_u'Z_u ((p + 1) x (p + 1)); Z_r, L^-1 Z_r (nr x (p + 1))

  // ---- a penalty b' S b / s2 on the coefficients (p x p; empty: none), of rank rank_S: X' Omega X + S takes the place of
  // X' Omega X, which is generalised least squares with b as random effects of precision S / s2
  Eigen::MatrixXd S;
  int rank_S = 0;

  // ---- the fit at h
  Eigen::LLT<Eigen::MatrixXd> xox;      // X' S H^-1 S X = La La'
  Eigen::VectorXd beta;
  double quad = 0, logdet_xox = 0;      // (S y)' P_H (S y); log|X' S H^-1 S X|

  void init(Kin&& kin) {
    K = std::move(kin);
    n = K.n;
    H = K.Krr;
    dpos.resize(K.nr);
    for (int a = 0; a < K.nr; ++a)
      for (int q = H.outerIndexPtr()[a]; q < H.outerIndexPtr()[a + 1]; ++q)
        if (H.innerIndexPtr()[q] == a) dpos[a] = q;
    if (K.nr > 0) llt.analyzePattern(H);
  }

  // H(h) factorised; false when it is not positive definite.
  bool factor(double hh) {
    h = hh;
    const double v = 1.0 - h + h * K.kd;
    if (!(v > 0)) return false;
    c = 1.0 / v;
    logdet = (n - K.nr) * std::log(v);
    if (K.nr == 0) return true;
    const double* kx = K.Krr.valuePtr();
    double* hx = H.valuePtr();
    const Eigen::Index nz = H.nonZeros();
    for (Eigen::Index q = 0; q < nz; ++q) hx[q] = h * kx[q];
    for (int a = 0; a < K.nr; ++a) hx[dpos[a]] += 1.0 - h;
    llt.factorize(H);
    if (llt.info() != Eigen::Success) return false;
    const KinSp& L = llt.matrixL().nestedExpression();
    for (int a = 0; a < K.nr; ++a) {
      const double l = L.coeff(a, a);
      if (!(l > 0)) return false;
      logdet += 2 * std::log(l);
    }
    return true;
  }

  // The upper end of the search for h: the largest h <= h_max at which H(h) is positive definite. The eigenvalues
  // of H(h) are 1 + h (lambda - 1), lambda those of K, so H is positive definite on [0, 1 / (1 - lambda_min)) and
  // the end is found by bisection on the factorisation (to tol).
  double h_bound(double h_max, double tol) {
    if (factor(h_max)) return h_max;
    double lo = 0.0, hi = h_max;
    while (hi - lo > tol) {
      const double mid = 0.5 * (lo + hi);
      if (factor(mid)) lo = mid; else hi = mid;
    }
    return lo;
  }

  // The scaled data: Xs = S X (n x pp column-major), ys = S y.
  void set_data(const double* Xs, const double* ys, int pp) {
    p = pp;
    const int nr = K.nr, m = p + 1;
    Gall.resize(m, m);
    const LaFns& LA = plink4r::la();
    LA.dgemm_tn(Xs, n, p, n, Xs, p, n, Gall.data(), m, 0);
    LA.dgemm_tn(Xs, n, p, n, ys, 1, n, Gall.data() + static_cast<std::size_t>(p) * m, m, 0);
    double yy = 0;
    for (int i = 0; i < n; ++i) yy += ys[i] * ys[i];
    Gall(p, p) = yy;
    for (int a = 0; a < p; ++a) Gall(p, a) = Gall(a, p);
    Zr.resize(nr, m);
    for (int cc = 0; cc < m; ++cc) {
      const double* col = cc < p ? Xs + static_cast<std::size_t>(cc) * n : ys;
      for (int a = 0; a < nr; ++a) Zr(a, cc) = col[K.rel[a]];
    }
    Gu = Gall;
    if (nr > 0) Gu.noalias() -= Zr.transpose() * Zr;
  }

  // The scaled data given by its cross-products, for a model whose rows are not the samples (reml_tau_cox.cpp):
  // ZtZ = Z'Z over all rows ((pp + 1) x (pp + 1)) and Zrel (nr x (pp + 1)), the related samples' rows of the part of
  // Z on which H acts, so that Z' H^-1 Z = (ZtZ - Zrel' Zrel) + |L^-1 Zrel|^2.
  void set_cross(const Eigen::MatrixXd& ZtZ, const Eigen::MatrixXd& Zrel, int pp) {
    p = pp;
    Gall = ZtZ;
    Zr = Zrel;
    Gu = Gall;
    if (K.nr > 0) Gu.noalias() -= Zr.transpose() * Zr;
  }

  // The penalty of a fit without kinship whose coefficients have the covariance Vp = s2 (X'WX + S)^-1, X'WX being that of
  // the data given last (at its weights). Eigenvalues of S that are rounding errors against X'WX are taken as 0.
  void set_penalty(const Eigen::MatrixXd& Vp, double s2, double tol = 1e-6) {
    const Eigen::ArrayXd d = Gall.diagonal().head(p).array().sqrt(), di = d.inverse();
    const Eigen::LLT<Eigen::MatrixXd> C(d.matrix().asDiagonal() * Vp * d.matrix().asDiagonal() / s2);
    if (!(d > 0).all() || C.info() != Eigen::Success) throw std::runtime_error("the covariance of the coefficients of the fit is singular");
    const Eigen::MatrixXd P = C.solve(Eigen::MatrixXd::Identity(p, p)) -
                              di.matrix().asDiagonal() * Gall.topLeftCorner(p, p) * di.matrix().asDiagonal();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (P + P.transpose()));
    const Eigen::ArrayXd l = (es.eigenvalues().array() > tol).select(es.eigenvalues().array(), 0.0);
    rank_S = static_cast<int>((l > 0).count());
    const Eigen::MatrixXd B = d.matrix().asDiagonal() * es.eigenvectors() * l.sqrt().matrix().asDiagonal();
    S.noalias() = B * B.transpose();
  }

  // Columns of the scaled X that are not a linear combination of earlier ones.
  std::vector<int> independent(double tol) const { return independent_columns(Gall.data(), p + 1, p, nullptr, tol); }

  // Generalised least squares of the scaled data at h: beta, quad, logdet_xox (and logdet); false on failure.
  bool solve(double hh) {
    if (!factor(hh)) return false;
    G = c * Gu;
    if (K.nr > 0) {
      Wr = llt.permutationP() * Zr;
      llt.matrixL().solveInPlace(Wr);
      G.noalias() += Wr.transpose() * Wr;
    }
    if (S.size()) G.topLeftCorner(p, p) += S;
    xox.compute(G.topLeftCorner(p, p));
    if (xox.info() != Eigen::Success) return false;
    logdet_xox = 0;
    for (int a = 0; a < p; ++a) {
      const double l = xox.matrixLLT()(a, a);
      if (!(l > 0)) return false;
      logdet_xox += 2 * std::log(l);
    }
    beta = xox.solve(G.col(p).head(p));
    quad = G(p, p) - G.col(p).head(p).dot(beta);
    return true;
  }

  // R = U'U of U := L^-1 U, U the related samples' scaled values (in the order of the factor), one column per vector.
  void related_cross(Eigen::MatrixXd& U, Eigen::MatrixXd& R) const {
    llt.matrixL().solveInPlace(U);
    R.noalias() = U.transpose() * U;
  }
};

// Leaves the aliased columns out of X (n x p; `store` holds the copy, p its columns). set() gives N the scaled data of
// the current X; it has been called when this returns. Returns the columns kept, 0-based. Vp not empty: the design of a
// penalised fit, all of whose columns are kept (the penalty tells them apart), with its penalty (set_penalty).
template <class Set>
std::vector<int> drop_aliased(KinGls& N, const double*& X, int& p, std::vector<double>& store, double tol,
                              const MatrixView<double>& Vp, double s2, Set set) {
  set();
  if (Vp.nrow() > 0) {
    if (Vp.nrow() != p || Vp.ncol() != p) plink4r::stop("Vp does not match X");
    N.set_penalty(Eigen::Map<const Eigen::MatrixXd>(Vp.begin(), p, p), s2);
    std::vector<int> all(p);
    for (int a = 0; a < p; ++a) all[a] = a;
    return all;
  }
  const std::vector<int> keep = N.independent(tol);
  if (static_cast<int>(keep.size()) < p) {
    X = take_columns(X, N.n, p, keep, store);
    p = static_cast<int>(keep.size());
    set();
  }
  return keep;
}

template <class Set>
std::vector<int> drop_aliased(KinGls& N, const double*& X, int& p, std::vector<double>& store, double tol, Set set) {
  return drop_aliased(N, X, p, store, tol, MatrixView<double>(), 1.0, set);
}

}  // namespace plink4r
#endif
