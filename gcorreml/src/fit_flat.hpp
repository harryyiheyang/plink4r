// Middle layer, model: flat gcorREML. w_i ~ N(0, lam_i G + E) independently across the
// eigenpairs of every block; Fisher scoring on vech(G), vech(E); LOBO jackknife over blocks.
// The iterations run on 2^12 global log-spaced lambda bins [PI's call]: per bin the count and
// S = sum v v' are accumulated once, so a pass costs O(bins) instead of O(sum k); the final
// LOBO pass stays per block and unbinned.
#ifndef GCORREML_FIT_FLAT_HPP
#define GCORREML_FIT_FLAT_HPP

#include <functional>
#include "kernel.hpp"

namespace gcorreml {

struct FlatFit {
  MatrixXd G, E;
  int iters = 0;
  double ll = 0;
  std::vector<VectorXd> theta_jk;   // LOBO one-step parameter vectors (tau-free layout: vechG, vechE)
  MatrixXd cov_ml;                  // I^{-1}: likelihood-based (model-trusting) covariance
  MatrixXd cov_sw;                  // I^{-1} J I^{-1}, J = sum_b centered score outer products (sandwich)
};

// lam[b], W[b]: per-block eigenvalues and whitened scores.
inline FlatFit fit_flat(const std::vector<VectorXd>& lam, const std::vector<MatrixXd>& W,
                        int T, int maxit, double tol, int threads) {
  const int B = static_cast<int>(lam.size());
  Vech vh(T);
  const int p = vh.p;
  // moment initialization
  double mean_lam = 0; long K = 0;
  VectorXd m2 = VectorXd::Zero(T);
  for (int b = 0; b < B; ++b) {
    mean_lam += lam[b].sum(); K += lam[b].size();
    for (int t = 0; t < T; ++t) m2[t] += W[b].col(t).squaredNorm();
  }
  mean_lam /= K;
  MatrixXd G = MatrixXd::Zero(T, T), E = MatrixXd::Identity(T, T);
  for (int t = 0; t < T; ++t) G(t, t) = std::max((m2[t] / K - 1.0) / mean_lam, 1e-8);

  // global lambda bins and their sufficient statistics (lambda is fixed, so this is done once)
  const int NB = 4096;
  double lmin = std::numeric_limits<double>::infinity(), lmax = 0;
  for (int b = 0; b < B; ++b) {
    lmin = std::min(lmin, lam[b].minCoeff());
    lmax = std::max(lmax, lam[b].maxCoeff());
  }
  lmin = std::max(lmin, 1e-12);
  const double llo = std::log(lmin), span = std::max(std::log(lmax) - llo, 0.0);
  BinStats bs;
  bs.lam = VectorXd::Zero(NB); bs.n = VectorXd::Zero(NB);
  bs.S.assign(NB, MatrixXd::Zero(T, T));
  auto bin_of = [&](double l) {
    if (span <= 0) return 0;
    int i = static_cast<int>((std::log(std::max(l, lmin)) - llo) / span * NB);
    return std::min(std::max(i, 0), NB - 1);
  };
#pragma omp parallel num_threads(threads)
  {
    VectorXd lamL = VectorXd::Zero(NB), nL = VectorXd::Zero(NB);
    std::vector<MatrixXd> SL(NB, MatrixXd::Zero(T, T));
#pragma omp for schedule(dynamic)
    for (int b = 0; b < B; ++b)
      for (int i = 0; i < lam[b].size(); ++i) {
        const int j = bin_of(lam[b][i]);
        lamL[j] += lam[b][i]; nL[j] += 1.0;
        SL[j].noalias() += W[b].row(i).transpose() * W[b].row(i);
      }
#pragma omp critical
    {
      bs.lam += lamL; bs.n += nL;
      for (int j = 0; j < NB; ++j) bs.S[j] += SL[j];
    }
  }
  for (int j = 0; j < NB; ++j)
    if (bs.n[j] > 0) bs.lam[j] /= bs.n[j];

  FlatFit out;
  double ll_old = -std::numeric_limits<double>::infinity(), lln = 0;
  for (int it = 0; it < maxit; ++it) {
    out.iters = it + 1;
    PairTerms t = bin_terms(bs, G, E, vh);
    MatrixXd I = t.I.selfadjointView<Eigen::Upper>();
    VectorXd step = (I + 1e-10 * MatrixXd::Identity(2 * p, 2 * p)).ldlt().solve(t.sc);
    MatrixXd Gn, En;
    bool ok = false;
    for (int h = 0; h < 40 && !ok; ++h) {
      VectorXd st = step / std::pow(2.0, h);
      Gn = G; En = E;
      for (int a = 0; a < p; ++a) {
        Gn(vh.ki[a], vh.li[a]) += st[a]; Gn(vh.li[a], vh.ki[a]) = Gn(vh.ki[a], vh.li[a]);
        En(vh.ki[a], vh.li[a]) += st[p + a]; En(vh.li[a], vh.ki[a]) = En(vh.ki[a], vh.li[a]);
      }
      lln = bin_ll(bs, Gn, En);
      ok = std::isfinite(lln) && lln >= t.ll - 1e-9;
    }
    if (!ok) break;
    G = Gn; E = En;
    if (std::abs(lln - ll_old) < tol * (1.0 + std::abs(lln))) break;
    ll_old = lln;
  }
  out.G = G; out.E = E; out.ll = lln;

  // LOBO: one Fisher step per left-out block from the full-data optimum, per block and unbinned.
  std::vector<PairTerms> per_block(B);
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) per_block[b] = pair_terms(lam[b], W[b], G, E, vh, false);
  VectorXd g = VectorXd::Zero(2 * p);
  MatrixXd I = MatrixXd::Zero(2 * p, 2 * p);
  for (int b = 0; b < B; ++b) { g += per_block[b].sc; I += per_block[b].I; }
  I = I.selfadjointView<Eigen::Upper>();
  out.cov_ml = (I + 1e-10 * MatrixXd::Identity(2 * p, 2 * p)).ldlt()
                   .solve(MatrixXd::Identity(2 * p, 2 * p));
  MatrixXd J = MatrixXd::Zero(2 * p, 2 * p);
  for (int b = 0; b < B; ++b) {
    const VectorXd sb = per_block[b].sc - g / B;
    J.noalias() += sb * sb.transpose();
  }
  out.cov_sw = out.cov_ml * J * out.cov_ml;
  VectorXd th0(2 * p);
  vh.pack(G, th0.data()); vh.pack(E, th0.data() + p);
  out.theta_jk.resize(B);
  for (int b = 0; b < B; ++b) {
    MatrixXd Ib = per_block[b].I.selfadjointView<Eigen::Upper>();
    out.theta_jk[b] = th0 + (I - Ib + 1e-10 * MatrixXd::Identity(2 * p, 2 * p))
                                .ldlt().solve(g - per_block[b].sc);
  }
  return out;
}

}  // namespace gcorreml
#endif
