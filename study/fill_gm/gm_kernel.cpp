// Test-only kernels for the G, M study (not part of plink4r). Whitened coordinates u_t of block t (k_t), stored
// cross-block LD H_{s,t} = cov(u_s, u_t) (k_s x k_t) for t - s = 1, 2. Order-2 block Markov completion:
//   u_t = G_t [u_{t-2}; u_{t-1}] + M_t e,  G_t = [G1 G2] (k_t x (k_{t-2} + k_{t-1})),  M_t M_t' = I - G_t C G_t',
//   C = [I H_{t-2,t-1}; H' I].
// Compiled twice by t1_fill_gm.R: as the package compiles Eigen (R's flags, EIGEN_DONT_PARALLELIZE) and with
// -O3 -mavx2 -mfma and OpenMP.
// [[Rcpp::depends(RcppEigen)]]
// [[Rcpp::plugins(openmp)]]
#include <RcppEigen.h>
#include <chrono>
#include <cmath>
#include <cstdint>
using Eigen::MatrixXd;
typedef Eigen::Map<MatrixXd> MapM;
static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void lower_only(MatrixXd& L) { L.triangularView<Eigen::StrictlyUpper>().setZero(); }

// [[Rcpp::export]]
void gm_threads(int n) { Eigen::setNbThreads(n); }

// L22 = chol(I - H'H) of one adjacent pair (what fill2 needs; also M of the 2nd block of a chromosome).
// [[Rcpp::export]]
Rcpp::List gm_l22(const MapM H) {
  const int kb = H.cols();
  double t0 = now();
  MatrixXd S = -(H.transpose() * H);
  S.diagonal().array() += 1.0;
  double t1 = now();
  Eigen::LLT<Eigen::Ref<MatrixXd>> llt(S);
  double t2 = now();
  if (llt.info() != Eigen::Success) Rcpp::stop("I - H'H not positive definite");
  lower_only(S);
  return Rcpp::List::create(Rcpp::Named("L22") = S, Rcpp::Named("secs_prod") = t1 - t0, Rcpp::Named("secs_llt") = t2 - t1,
                            Rcpp::Named("min_piv") = S.diagonal().minCoeff(), Rcpp::Named("k") = kb);
}

// G_t, M_t from H1p = H_{t-2,t-1}, H2 = H_{t-2,t}, H1 = H_{t-1,t}.
// [[Rcpp::export]]
Rcpp::List gm_solve(const MapM H1p, const MapM H2, const MapM H1) {
  const int k2 = H1p.rows(), k1 = H1p.cols(), kt = H1.cols();
  if (H2.rows() != k2 || H2.cols() != kt || H1.rows() != k1) Rcpp::stop("H sizes do not match");
  double t0 = now();
  MatrixXd P = -(H1p.transpose() * H1p);
  P.diagonal().array() += 1.0;
  Eigen::LLT<Eigen::Ref<MatrixXd>> lp(P);
  if (lp.info() != Eigen::Success) Rcpp::stop("C not positive definite");
  const double pivC = P.diagonal().minCoeff();
  MatrixXd X = H1 - H1p.transpose() * H2;  // k1 x kt
  lp.solveInPlace(X);                      // G2' = P^-1 (H1 - H1p' H2)
  MatrixXd G(kt, k2 + k1);
  G.rightCols(k1) = X.transpose();
  G.leftCols(k2) = H2.transpose() - X.transpose() * H1p.transpose();
  MatrixXd S = -(G.leftCols(k2) * H2 + G.rightCols(k1) * H1);
  S = (0.5 * (S + S.transpose())).eval();
  S.diagonal().array() += 1.0;
  Eigen::LLT<Eigen::Ref<MatrixXd>> ls(S);
  if (ls.info() != Eigen::Success) Rcpp::stop("S_t not positive definite");
  lower_only(S);
  double t1 = now();
  return Rcpp::List::create(Rcpp::Named("G") = G, Rcpp::Named("M") = S, Rcpp::Named("secs") = t1 - t0,
                            Rcpp::Named("min_piv_C") = pivC, Rcpp::Named("min_piv_S") = S.diagonal().minCoeff());
}

// H_{t-2,t} and H_{t-1,t} back from G_t and H1p = H_{t-2,t-1}; dev = max |G C G' + M M' - I| (whitened diagonal block).
// [[Rcpp::export]]
Rcpp::List gm_recover(const MapM G, const MapM M, const MapM H1p) {
  const int k2 = H1p.rows(), k1 = H1p.cols(), kt = G.rows();
  if (G.cols() != k2 + k1) Rcpp::stop("G does not match H1p");
  MatrixXd B2 = G.leftCols(k2) + G.rightCols(k1) * H1p.transpose();  // H_{t-2,t}'
  MatrixXd B1 = G.leftCols(k2) * H1p + G.rightCols(k1);              // H_{t-1,t}'
  MatrixXd D = G.leftCols(k2) * B2.transpose() + G.rightCols(k1) * B1.transpose() + M * M.transpose();
  D.diagonal().array() -= 1.0;
  MatrixXd H2 = B2.transpose(), H1 = B1.transpose();
  return Rcpp::List::create(Rcpp::Named("H2") = H2, Rcpp::Named("H1") = H1, Rcpp::Named("dev") = D.cwiseAbs().maxCoeff(),
                            Rcpp::Named("kt") = kt);
}

// The value a matrix has after int16 storage with one float32 scale per column (the layout of H and of U).
// [[Rcpp::export]]
Eigen::MatrixXd gm_q16(const MapM X) {
  MatrixXd Y(X.rows(), X.cols());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int j = 0; j < X.cols(); ++j) {
    const float sc = static_cast<float>(X.col(j).cwiseAbs().maxCoeff() / 32767.0);
    if (!(sc > 0)) { Y.col(j).setZero(); continue; }
    for (int i = 0; i < X.rows(); ++i) {
      double q = std::nearbyint(X(i, j) / sc);
      q = std::max(-32767.0, std::min(32767.0, q));
      Y(i, j) = q * static_cast<double>(sc);
    }
  }
  return Y;
}

// fill3, H route: the dense Cholesky of the joint M of blocks a, b, c (as impute_ld_joint3.h does it).
// [[Rcpp::export]]
Rcpp::List gm_dense3(const MapM Hab, const MapM Hac, const MapM Hbc) {
  const int ka = Hab.rows(), kb = Hab.cols(), kc = Hac.cols(), K = ka + kb + kc;
  MatrixXd M = MatrixXd::Identity(K, K);
  M.block(ka, 0, kb, ka) = Hab.transpose();
  M.block(ka + kb, 0, kc, ka) = Hac.transpose();
  M.block(ka + kb, ka, kc, kb) = Hbc.transpose();
  double t0 = now();
  Eigen::LLT<Eigen::Ref<MatrixXd>> llt(M);
  double t1 = now();
  if (llt.info() != Eigen::Success) Rcpp::stop("joint M not positive definite");
  lower_only(M);
  return Rcpp::List::create(Rcpp::Named("L") = M, Rcpp::Named("secs_llt") = t1 - t0);
}

// fill3, G, M route: the same factor from Hab, L22 = chol(I - Hab'Hab), G_c and M_c: rows of block c are
// [G1 + G2 Hab', G2 L22, M_c]; rows of a and b are [I 0; Hab' L22].
// [[Rcpp::export]]
Rcpp::List gm_stitch3(const MapM Hab, const MapM L22, const MapM Gc, const MapM Mc) {
  const int ka = Hab.rows(), kb = Hab.cols(), kc = Gc.rows(), K = ka + kb + kc;
  MatrixXd L = MatrixXd::Zero(K, K);
  L.topLeftCorner(ka, ka).setIdentity();
  L.block(ka, 0, kb, ka) = Hab.transpose();
  L.block(ka, ka, kb, kb) = L22;
  double t0 = now();
  L.block(ka + kb, 0, kc, ka) = Gc.leftCols(ka) + Gc.rightCols(kb) * Hab.transpose();
  L.block(ka + kb, ka, kc, kb) = Gc.rightCols(kb) * L22.triangularView<Eigen::Lower>();
  double t1 = now();
  L.block(ka + kb, ka + kb, kc, kc) = Mc;
  return Rcpp::List::create(Rcpp::Named("L") = L, Rcpp::Named("secs_prod") = t1 - t0);
}

// [[Rcpp::export]]
double gm_maxdiff(const MapM A, const MapM B) { return (A - B).cwiseAbs().maxCoeff(); }
// [[Rcpp::export]]
double gm_relF(const MapM A, const MapM B) { return (A - B).norm() / B.norm(); }
