// Stratified LD score regression of T traits jointly by generalized least squares, the shared core of
// sldsc_univ.cpp (T = 1) and sldsc_multi.cpp. Pure Eigen (no Rcpp), so it compiles and is tested on its own.
//
// Model. With b_j = (z_j1 / sqrt(N_1), ..., z_jT / sqrt(N_T)) (one sample size per trait),
//   E[b_j b_j'] = E + sum_c L_jc Omega_c,
// L_jc the LD score of annotation c (column 0 the all-ones annotation), Omega_c (T x T) the per-SNP genetic
// covariance of annotation c, E the intercept matrix (a_st = E_st sqrt(N_s N_t): s = t the LDSC intercept, s != t
// the cross-trait intercept, ecov). Totals Omega = sum_c acov_c Omega_c (h2 on the diagonal, gcov off it),
// acov_c = sum of annotation c over the reference SNPs.
//
// Joint GLS. The working covariance of b_j is V_j = E + s_j Omega, s_j = L_j0 / M (LDSC's aggregate). With Q
// diagonalizing E and Omega together (Q'EQ = I, Q'Omega Q = diag(lam)), the rotated b~_j = Q'b_j has independent
// coordinates under V_j, so the T(T+1)/2 products b~_k b~_l (k <= l) are uncorrelated, with variance
// (1 + s_j lam_k)(1 + s_j lam_l)(1 + [k = l]). Their means E~ + sum_c L_jc Omega~_c (E~ = Q'EQ, Omega~_c = Q'Omega_c Q)
// share the regressors (1, L_j), so the joint GLS of all pairs splits exactly into T(T+1)/2 scalar weighted
// regressions (weights also times 1 / max(ld_floor, L_j0)), solved together: for an LD block and all rotated
// pairs, with W, W y the m x P weight matrices, X'WX = (1'W, L'W, Q2'W) (Q2 the row-wise products L_jc L_jd) and
// X'Wy = (1'Wy, L'Wy) are three matrix products. The estimates rotate back by Omega_c = Q^{-T} Omega~_c Q^{-1}.
// E, Omega (hence Q) are updated n_reweight times from unpenalized fits, then held fixed. T = 1 is the usual
// LDSC weight 1 / (2 (E + s_j Omega)^2).
//
// Ridge (universal, as polyfun): every rotated regression gets the penalty lambda sum_c d_c tau~_c^2 on its
// penalized columns, d_c the squared norm of its weighted column after projecting out the intercept (polyfun's
// standardization); one lambda for all pairs, chosen from `grid` by leave-one-LD-block-out (LOBO) held-out
// weighted squared error summed over the rotated pairs (independent and on one scale). Every fold is solved along
// the whole grid from one eigendecomposition. Standard errors: LOBO jackknife at the chosen lambda, the rotation
// held fixed.
#ifndef PLINK4R_SLDSC_KERNEL_H
#define PLINK4R_SLDSC_KERNEL_H

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace plink4r {
namespace sldsc {

using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
const double NaN = std::numeric_limits<double>::quiet_NaN();

// ---------------------------------------------------------------------------------------------------------------
// Layer 1: basic units
// ---------------------------------------------------------------------------------------------------------------

struct Input {
  Mat L;                   // M x C LD scores, column 0 the all-ones (base) LD score
  Mat Z;                   // M x T z-scores (no missing values)
  Vec N;                   // T sample sizes
  std::vector<int> start;  // B + 1 row offsets of the LD blocks (rows sorted by block)
  Vec acov;                // C: sum of each annotation over the reference SNPs (acov[0] = M_ref)
  double M_ref = 0;        // number of reference SNPs
  int T() const { return static_cast<int>(Z.cols()); }
  int C() const { return static_cast<int>(L.cols()); }
  int B() const { return static_cast<int>(start.size()) - 1; }
};

struct Control {
  bool intercept = true;       // false: a_ss fixed at 1, a_st (s != t) fixed at 0
  bool penalize_base = false;  // true: the base column is penalized too
  double z_max = 50;           // |z| truncated at z_max
  double ld_floor = 1;         // weights use 1 / max(ld_floor, L_j0)
  double h2_init = 0.1;        // h2 of every trait in the first weights
  double eig_floor = 1e-6;     // E kept positive definite: eigenvalues at least eig_floor * max eigenvalue
  int n_reweight = 3;          // weight updates from unpenalized fits before the final fit
  std::vector<double> grid;    // candidate lambda
  double lambda = NaN;         // NaN: chosen by LOBO over grid
  double tol = 1e-12;          // columns with d_c <= tol * max d are dropped (tau_c = 0)
  int threads = 1;
  int pair_chunk = 64;         // rotated pairs whose block sums are held in memory at once
};

// Pairs k <= l in the order (0,0), (0,1), ..., (0,T-1), (1,1), ...
struct Pairs {
  std::vector<int> s, t;
  Eigen::MatrixXi index;  // T x T: pair of (k, l), symmetric
  explicit Pairs(int T) : index(T, T) {
    for (int a = 0; a < T; ++a)
      for (int b = a; b < T; ++b) {
        index(a, b) = index(b, a) = static_cast<int>(s.size());
        s.push_back(a);
        t.push_back(b);
      }
  }
  int P() const { return static_cast<int>(s.size()); }
};

// Packed sums of one regression over some rows: the upper triangle of X'WX (row-major, K(K+1)/2) then X'Wy (K).
inline int packed_len(int K) { return K * (K + 1) / 2 + K; }

inline void unpack(const double* v, int K, Mat& A, Vec& h) {
  A.resize(K, K);
  h.resize(K);
  int q = 0;
  for (int i = 0; i < K; ++i)
    for (int j = i; j < K; ++j) { A(i, j) = A(j, i) = v[q++]; }
  for (int i = 0; i < K; ++i) h[i] = v[q++];
}

// Symmetric T x T matrix from one value per pair, and back.
inline Mat to_matrix(const Pairs& pr, int T, const Eigen::Ref<const Vec>& v) {
  Mat X(T, T);
  for (int p = 0; p < pr.P(); ++p) X(pr.s[p], pr.t[p]) = X(pr.t[p], pr.s[p]) = v[p];
  return X;
}
inline Vec to_pairs(const Pairs& pr, const Mat& X) {
  Vec v(pr.P());
  for (int p = 0; p < pr.P(); ++p) v[p] = X(pr.s[p], pr.t[p]);
  return v;
}

// The joint rotation: Q with Q'EQ = I and Q'Omega Q = diag(lam), from E = R R' and R^{-1} Omega R^{-T} = U lam U'.
struct Rotation {
  Mat Q, Qinv;  // T x T
  Vec lam;      // T
};

inline Rotation make_rotation(const Mat& E, const Mat& Om) {
  Eigen::LLT<Mat> ll(E);
  if (ll.info() != Eigen::Success) throw std::runtime_error("intercept matrix is not positive definite");
  const Mat Rinv = ll.matrixL().solve(Mat::Identity(E.rows(), E.cols()));
  Eigen::SelfAdjointEigenSolver<Mat> es(Rinv * Om * Rinv.transpose());
  Rotation r;
  r.Q = Rinv.transpose() * es.eigenvectors();
  r.Qinv = r.Q.inverse();
  r.lam = es.eigenvalues();
  return r;
}

// Symmetric matrix with its eigenvalues raised to at least lo (absolute) or lo_rel * max eigenvalue.
inline Mat floor_eigen(const Mat& X, double lo, double lo_rel) {
  Eigen::SelfAdjointEigenSolver<Mat> es(X);
  const double f = std::max(lo, lo_rel * es.eigenvalues().maxCoeff());
  const Vec ev = es.eigenvalues().cwiseMax(f);
  return es.eigenvectors() * ev.asDiagonal() * es.eigenvectors().transpose();
}

// Packed sums of LD block b for the rotated pairs pid[0..Pc-1]; out: packed_len(K) x Pc (one column per pair,
// contiguous). Bt: M x T rotated b~.
inline void block_pair_sums(const Input& in, const Control& ct, const Rotation& rot, const Mat& Bt, const Pairs& pr,
                            const std::vector<int>& pid, int b, Mat& out) {
  const int r0 = in.start[b], m = in.start[b + 1] - r0, C = in.C(), K = C + 1, Pc = static_cast<int>(pid.size());
  const int Cq = C * (C + 1) / 2;
  out.setZero(packed_len(K), Pc);
  if (m == 0) return;
  const Mat Lb = in.L.middleRows(r0, m);
  Mat Q2(m, Cq);
  {
    int q = 0;
    for (int c = 0; c < C; ++c)
      for (int d = c; d < C; ++d) Q2.col(q++) = Lb.col(c).cwiseProduct(Lb.col(d));
  }
  Mat W(m, Pc), WY(m, Pc);
  for (int i = 0; i < m; ++i) {
    const double l0 = Lb(i, 0), s = l0 / in.M_ref, lw = 1.0 / std::max(ct.ld_floor, l0);
    for (int q = 0; q < Pc; ++q) {
      const int k = pr.s[pid[q]], l = pr.t[pid[q]];
      const double var = (1.0 + s * rot.lam[k]) * (1.0 + s * rot.lam[l]) * (k == l ? 2.0 : 1.0);
      if (!(var > 0)) throw std::runtime_error("non-positive variance in the regression weights");
      W(i, q) = lw / var;
      WY(i, q) = W(i, q) * Bt(r0 + i, k) * Bt(r0 + i, l);
    }
  }
  const Eigen::RowVectorXd G00 = W.colwise().sum(), h0 = WY.colwise().sum();
  const Mat G0c = Lb.transpose() * W, Gcd = Q2.transpose() * W, hc = Lb.transpose() * WY;
  for (int q = 0; q < Pc; ++q) {
    int k = 0;
    out(k++, q) = G00[q];
    for (int c = 0; c < C; ++c) out(k++, q) = G0c(c, q);
    int qq = 0;
    for (int c = 0; c < C; ++c)
      for (int d = c; d < C; ++d) out(k++, q) = Gcd(qq++, q);
    out(k++, q) = h0[q];
    for (int c = 0; c < C; ++c) out(k++, q) = hc(c, q);
  }
}

// Column roles of one regression: intercept fixed (value a_fix) or free; columns 1..C free-unpenalized, penalized
// (d_c > 0) or dropped (absent from the data).
struct Design {
  bool ic_free = true;
  double a_fix = 0;
  std::vector<int> F, Pn;
  Vec d;  // K: penalty diagonal (0 off Pn)
};

inline Design make_design(const Mat& A, bool ic_free, double a_fix, bool penalize_base, double tol) {
  const int K = static_cast<int>(A.rows());
  Design ds;
  ds.ic_free = ic_free;
  ds.a_fix = a_fix;
  ds.d = Vec::Zero(K);
  Vec dd = Vec::Zero(K);
  for (int c = 1; c < K; ++c) dd[c] = ic_free ? A(c, c) - A(c, 0) * A(c, 0) / A(0, 0) : A(c, c);
  const double dmax = dd.tail(K - 1).maxCoeff();
  if (ic_free) ds.F.push_back(0);
  for (int c = 1; c < K; ++c) {
    if (!(dd[c] > tol * dmax)) continue;
    if (c == 1 && !penalize_base) {
      ds.F.push_back(c);
    } else {
      ds.Pn.push_back(c);
      ds.d[c] = dd[c];
    }
  }
  return ds;
}

inline Mat sub(const Mat& A, const std::vector<int>& r, const std::vector<int>& c) {
  Mat S(r.size(), c.size());
  for (std::size_t i = 0; i < r.size(); ++i)
    for (std::size_t j = 0; j < c.size(); ++j) S(i, j) = A(r[i], c[j]);
  return S;
}
inline Vec sub(const Vec& v, const std::vector<int>& r) {
  Vec s(r.size());
  for (std::size_t i = 0; i < r.size(); ++i) s[i] = v[r[i]];
  return s;
}

// ---------------------------------------------------------------------------------------------------------------
// Layer 2: basic functions
// ---------------------------------------------------------------------------------------------------------------

// Rotated b~ = diag(1/sqrt(N)) Z truncated, times Q: M x T.
inline Mat rotate(const Input& in, const Control& ct, const Rotation& rot) {
  Mat Bz = in.Z.cwiseMax(-ct.z_max).cwiseMin(ct.z_max);
  for (int t = 0; t < in.T(); ++t) Bz.col(t) /= std::sqrt(in.N[t]);
  return Bz * rot.Q;
}

// Block sums of the rotated pairs pid for every block: B entries of packed_len(K) x Pc.
inline std::vector<Mat> chunk_sums(const Input& in, const Control& ct, const Rotation& rot, const Mat& Bt,
                                   const Pairs& pr, const std::vector<int>& pid) {
  const int B = in.B(), nt = std::max(1, ct.threads);
  std::vector<Mat> bs(B);
  bool failed = false;
  std::string msg;
#pragma omp parallel for num_threads(nt) schedule(dynamic)
  for (int b = 0; b < B; ++b) {
    if (failed) continue;
    try {
      block_pair_sums(in, ct, rot, Bt, pr, pid, b, bs[b]);
    } catch (const std::exception& e) {
#pragma omp critical
      { failed = true; msg = e.what(); }
    }
  }
  if (failed) throw std::runtime_error(msg);
  return bs;
}

// Ridge solutions of (A, h) along the grid lam (K x G): free-unpenalized columns profiled out, the penalized block
// solved from one eigendecomposition of D^{-1/2} S D^{-1/2}.
// The solve runs on the unit-diagonal scale (A -> S A S, S = diag(A)^{-1/2}), which leaves the solution unchanged.
inline Mat ridge_path(const Mat& A0, const Vec& h0, const Design& ds0, const std::vector<double>& lam) {
  const int K = static_cast<int>(A0.rows()), G = static_cast<int>(lam.size());
  Vec sc(K);
  for (int i = 0; i < K; ++i) sc[i] = A0(i, i) > 0 ? 1.0 / std::sqrt(A0(i, i)) : 1.0;
  const Mat A = sc.asDiagonal() * A0 * sc.asDiagonal();
  Vec h = sc.cwiseProduct(h0);
  Design ds = ds0;
  ds.d = ds0.d.cwiseProduct(sc).cwiseProduct(sc);
  ds.a_fix = ds0.a_fix / sc[0];
  if (!ds.ic_free) h -= ds.a_fix * A.col(0);
  const std::vector<int>& F = ds.F;
  const std::vector<int>& Pn = ds.Pn;
  const int nf = static_cast<int>(F.size()), np = static_cast<int>(Pn.size());
  Mat out = Mat::Zero(K, G);
  if (!ds.ic_free) out.row(0).setConstant(ds.a_fix);
  Eigen::LDLT<Mat> Ff;
  Mat AFP;
  Vec hF;
  if (nf) {
    Ff.compute(sub(A, F, F));
    if (Ff.info() != Eigen::Success || Ff.vectorD().minCoeff() <= 0)
      throw std::runtime_error("singular regression (unpenalized columns)");
    AFP = sub(A, F, Pn);
    hF = sub(h, F);
  }
  if (np == 0) {
    const Vec bF = Ff.solve(hF);
    for (int g = 0; g < G; ++g)
      for (int i = 0; i < nf; ++i) out(F[i], g) = bF[i];
    return sc.asDiagonal() * out;
  }
  Mat S = sub(A, Pn, Pn);
  Vec r = sub(h, Pn);
  if (nf) {
    S -= AFP.transpose() * Ff.solve(AFP);
    r -= AFP.transpose() * Ff.solve(hF);
  }
  Vec dis(np);
  for (int i = 0; i < np; ++i) dis[i] = 1.0 / std::sqrt(ds.d[Pn[i]]);
  Eigen::SelfAdjointEigenSolver<Mat> es(dis.asDiagonal() * S * dis.asDiagonal());
  const Vec ev = es.eigenvalues();
  const Mat& V = es.eigenvectors();
  const Vec gv = V.transpose() * dis.cwiseProduct(r);
  for (int g = 0; g < G; ++g) {
    const Vec den = ev.array() + lam[g];
    if (!(den.minCoeff() > 0))  throw std::runtime_error("singular regression at this lambda (penalized columns)");
    const Vec tP = dis.cwiseProduct(V * gv.cwiseQuotient(den));
    for (int i = 0; i < np; ++i) out(Pn[i], g) = tP[i];
    if (nf) {
      const Vec bF = Ff.solve(hF - AFP * tP);
      for (int i = 0; i < nf; ++i) out(F[i], g) = bF[i];
    }
  }
  return sc.asDiagonal() * out;
}

// Back-rotation of one coefficient over all pairs: v~ (P, rotated) -> v (P, original), X = Q^{-T} X~ Q^{-1}.
inline Vec unrotate(const Pairs& pr, int T, const Rotation& rot, const Eigen::Ref<const Vec>& vt) {
  return to_pairs(pr, rot.Qinv.transpose() * to_matrix(pr, T, vt) * rot.Qinv);
}

inline double jk_se(const Eigen::Ref<const Vec>& e) {
  const int n = static_cast<int>(e.size());
  if (n < 2 || !e.allFinite()) return NaN;
  return std::sqrt((n - 1.0) / n * (e.array() - e.mean()).square().sum());
}

// ---------------------------------------------------------------------------------------------------------------
// Layer 3: the joint fit
// ---------------------------------------------------------------------------------------------------------------

struct Result {
  Mat coef, se;          // K x P (original pairs): row 0 the intercept a_st (z scale), rows 1..C tau_c^{st}
  Vec total, total_se;   // P: h2 (s = t) or gcov (s != t)
  Mat jk_total, jk_int;  // B x P leave-one-block-out estimates of the total and of the intercept a_st
  double lambda = NaN;
  Vec cv;                // G: LOBO error minus its minimum (empty with a given lambda)
  Mat E, Omega;          // the final working intercept (b scale) and total covariance
  std::vector<int> dropped;  // LD-score columns (1-based in 1..C) dropped as absent from the data
};

inline Result fit_joint(const Input& in, const Control& ct) {
  const int T = in.T(), C = in.C(), K = C + 1, B = in.B();
  const Pairs pr(T);
  const int P = pr.P();
  if (in.acov.size() != C) throw std::runtime_error("acov must have one entry per LD-score column");
  if (in.N.size() != T) throw std::runtime_error("N must have one entry per trait");
  if (B < 2) throw std::runtime_error("at least 2 LD blocks are needed");
  const bool cv_on = std::isnan(ct.lambda);
  if (cv_on && ct.grid.empty()) throw std::runtime_error("lambda grid is empty");
  const Vec isN = in.N.cwiseSqrt().cwiseInverse();
  const int chunk = std::max(1, ct.pair_chunk);

  // working E and Omega: start, then n_reweight updates from unpenalized (rotated) fits
  Mat E0 = isN.cwiseProduct(isN).asDiagonal();  // a = 1, ecov = 0
  Mat E = E0, Om = Mat::Identity(T, T) * ct.h2_init;
  const std::vector<double> zero(1, 0.0);
  for (int it = 0; it < ct.n_reweight; ++it) {
    const Rotation rot = make_rotation(E, Om);
    const Mat Bt = rotate(in, ct, rot);
    Vec a_t(P), g_t(P);
    for (int p0 = 0; p0 < P; p0 += chunk) {
      const int Pc = std::min(chunk, P - p0);
      std::vector<int> pid(Pc);
      for (int q = 0; q < Pc; ++q) pid[q] = p0 + q;
      const std::vector<Mat> bs = chunk_sums(in, ct, rot, Bt, pr, pid);
      for (int q = 0; q < Pc; ++q) {
        Vec tv = Vec::Zero(packed_len(K));
        for (int b = 0; b < B; ++b) tv += bs[b].col(q);
        Mat A;
        Vec h;
        unpack(tv.data(), K, A, h);
        const int p = pid[q];
        const double afix = pr.s[p] == pr.t[p] ? 1.0 : 0.0;  // rotated E of the fixed intercept is I
        const Vec bb = ridge_path(A, h, make_design(A, ct.intercept, afix, true, ct.tol), zero).col(0);
        a_t[p] = bb[0];
        g_t[p] = bb.tail(C).dot(in.acov);
      }
    }
    if (ct.intercept) E = floor_eigen(to_matrix(pr, T, unrotate(pr, T, rot, a_t)), 0.0, ct.eig_floor);
    Mat Omn = to_matrix(pr, T, unrotate(pr, T, rot, g_t));
    for (int s = 0; s < T; ++s) Omn(s, s) = std::max(0.0, std::min(1.0, Omn(s, s)));
    Om = floor_eigen(Omn, 0.0, 0.0);  // positive semidefinite, so every 1 + s_j lam_k > 0
  }

  const Rotation rot = make_rotation(E, Om);
  const Mat Bt = rotate(in, ct, rot);
  const int nt = std::max(1, ct.threads);
  const int G = cv_on ? static_cast<int>(ct.grid.size()) : 0;

  // pass 1 (lambda by LOBO): CV error of every rotated pair along the grid, summed
  Vec err = Vec::Zero(G);
  std::vector<Design> design(P);
  double lam = ct.lambda;
  auto pass = [&](bool cv_pass, Mat& est_rot, Mat& jk_rot) {
    for (int p0 = 0; p0 < P; p0 += chunk) {
      const int Pc = std::min(chunk, P - p0);
      std::vector<int> pid(Pc);
      for (int q = 0; q < Pc; ++q) pid[q] = p0 + q;
      const std::vector<Mat> bs = chunk_sums(in, ct, rot, Bt, pr, pid);
      bool failed = false;
      std::string msg;
      std::vector<Vec> e_q(Pc, Vec::Zero(G));
#pragma omp parallel for num_threads(nt) schedule(dynamic)
      for (int q = 0; q < Pc; ++q) {
        if (failed) continue;
        try {
          const int p = pid[q];
          Vec tv = Vec::Zero(packed_len(K));
          for (int b = 0; b < B; ++b) tv += bs[b].col(q);
          Mat A, Ab;
          Vec h, hb;
          unpack(tv.data(), K, A, h);
          const double afix = pr.s[p] == pr.t[p] ? 1.0 : 0.0;
          design[p] = make_design(A, ct.intercept, afix, ct.penalize_base, ct.tol);
          if (cv_pass) {
            for (int b = 0; b < B; ++b) {
              unpack(bs[b].col(q).data(), K, Ab, hb);
              const Mat f = ridge_path(A - Ab, h - hb, design[p], ct.grid);
              for (int g = 0; g < G; ++g) e_q[q][g] += -2.0 * f.col(g).dot(hb) + f.col(g).dot(Ab * f.col(g));
            }
          } else {
            const std::vector<double> one(1, lam);
            est_rot.col(p) = ridge_path(A, h, design[p], one).col(0);
            for (int b = 0; b < B; ++b) {
              unpack(bs[b].col(q).data(), K, Ab, hb);
              jk_rot.block(static_cast<Eigen::Index>(b) * K, p, K, 1) = ridge_path(A - Ab, h - hb, design[p], one);
            }
          }
        } catch (const std::exception& e) {
#pragma omp critical
          { failed = true; msg = e.what(); }
        }
      }
      if (failed) throw std::runtime_error(msg);
      if (cv_pass)
        for (int q = 0; q < Pc; ++q) err += e_q[q];
    }
  };
  Mat est_rot(K, P), jk_rot(static_cast<Eigen::Index>(B) * K, P);  // rotated estimates, delete-block estimates
  Result res;
  if (cv_on) {
    pass(true, est_rot, jk_rot);
    int best = 0;
    err.minCoeff(&best);
    lam = ct.grid[best];
    res.cv = err.array() - err[best];
  }
  pass(false, est_rot, jk_rot);

  // back-rotation: coefficients, totals, intercepts on the z scale (a_st = E_st sqrt(N_s N_t))
  Vec zs(P);
  for (int p = 0; p < P; ++p) zs[p] = 1.0 / (isN[pr.s[p]] * isN[pr.t[p]]);
  res.coef.resize(K, P);
  for (int k = 0; k < K; ++k) res.coef.row(k) = unrotate(pr, T, rot, est_rot.row(k).transpose()).transpose();
  res.coef.row(0) = res.coef.row(0).cwiseProduct(zs.transpose());
  res.total = res.coef.bottomRows(C).transpose() * in.acov;
  res.se.resize(K, P);
  res.jk_total.resize(B, P);
  res.jk_int.resize(B, P);
  std::vector<Mat> jk(K, Mat(B, P));  // per coefficient, B x P original delete-block estimates
  for (int b = 0; b < B; ++b) {
    const Mat eb = jk_rot.middleRows(static_cast<Eigen::Index>(b) * K, K);  // K x P rotated
    Vec tot = Vec::Zero(P);
    for (int k = 0; k < K; ++k) {
      Vec v = unrotate(pr, T, rot, eb.row(k).transpose());
      if (k == 0) v = v.cwiseProduct(zs);
      else tot += in.acov[k - 1] * v;
      jk[k].row(b) = v.transpose();
    }
    res.jk_total.row(b) = tot.transpose();
  }
  res.jk_int = jk[0];
  for (int k = 0; k < K; ++k)
    for (int p = 0; p < P; ++p) res.se(k, p) = ct.intercept || k > 0 ? jk_se(jk[k].col(p)) : 0.0;
  res.total_se.resize(P);
  for (int p = 0; p < P; ++p) res.total_se[p] = jk_se(res.jk_total.col(p));
  // a column dropped in any rotated regression: its tau is not estimated
  for (int c = 1; c < K; ++c) {
    bool used = true;
    for (int p = 0; p < P; ++p)
      used = used && (std::find(design[p].F.begin(), design[p].F.end(), c) != design[p].F.end() ||
                      std::find(design[p].Pn.begin(), design[p].Pn.end(), c) != design[p].Pn.end());
    if (!used) {
      res.dropped.push_back(c);
      res.coef.row(c).setConstant(NaN);
      res.se.row(c).setConstant(NaN);
    }
  }
  res.lambda = lam;
  res.E = E;
  res.Omega = Om;
  return res;
}

// x_st / sqrt(x_ss x_tt) of pair p (rg from the totals, the intercept correlation from the intercepts) and its LOBO
// jackknife standard error from the B x P delete-block estimates jk.
inline void pair_ratio(const Vec& x, const Mat& jk, const Pairs& pr, int p, double& r, double& se) {
  const int ps = pr.index(pr.s[p], pr.s[p]), pt = pr.index(pr.t[p], pr.t[p]);
  r = (x[ps] > 0 && x[pt] > 0) ? x[p] / std::sqrt(x[ps] * x[pt]) : NaN;
  const int B = static_cast<int>(jk.rows());
  Vec e(B);
  for (int b = 0; b < B; ++b)
    e[b] = (jk(b, ps) > 0 && jk(b, pt) > 0) ? jk(b, p) / std::sqrt(jk(b, ps) * jk(b, pt)) : NaN;
  se = jk_se(e);
}

}  // namespace sldsc
}  // namespace plink4r
#endif
