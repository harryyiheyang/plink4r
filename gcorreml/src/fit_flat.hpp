// Middle layer, model: flat gcorREML. w_i ~ N(0, lam_i G + E) independently across the
// eigenpairs of every block; Fisher scoring on vech(G), vech(E); LOBO jackknife over blocks.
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

  auto total_ll = [&](const MatrixXd& Gx, const MatrixXd& Ex) {
    double s = 0;
#pragma omp parallel for reduction(+ : s) schedule(dynamic) num_threads(threads)
    for (int b = 0; b < B; ++b) s += pair_ll(lam[b], W[b], Gx, Ex);
    return s;
  };

  FlatFit out;
  double ll_old = -std::numeric_limits<double>::infinity(), lln = 0;
  std::vector<PairTerms> per_block(B);
  for (int it = 0; it < maxit; ++it) {
    out.iters = it + 1;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int b = 0; b < B; ++b) per_block[b] = pair_terms(lam[b], W[b], G, E, vh, false);
    VectorXd sc = VectorXd::Zero(2 * p);
    MatrixXd I = MatrixXd::Zero(2 * p, 2 * p);
    double ll = 0;
    for (int b = 0; b < B; ++b) { sc += per_block[b].sc; I += per_block[b].I; ll += per_block[b].ll; }
    I = I.selfadjointView<Eigen::Upper>();
    VectorXd step = (I + 1e-10 * MatrixXd::Identity(2 * p, 2 * p)).ldlt().solve(sc);
    MatrixXd Gn, En;
    bool ok = false;
    for (int h = 0; h < 40 && !ok; ++h) {
      VectorXd st = step / std::pow(2.0, h);
      Gn = G; En = E;
      for (int a = 0; a < p; ++a) {
        Gn(vh.ki[a], vh.li[a]) += st[a]; Gn(vh.li[a], vh.ki[a]) = Gn(vh.ki[a], vh.li[a]);
        En(vh.ki[a], vh.li[a]) += st[p + a]; En(vh.li[a], vh.ki[a]) = En(vh.ki[a], vh.li[a]);
      }
      lln = total_ll(Gn, En);
      ok = lln >= ll - 1e-9;
    }
    if (!ok) break;
    G = Gn; E = En;
    if (std::abs(lln - ll_old) < tol * (1.0 + std::abs(lln))) break;
    ll_old = lln;
  }
  out.G = G; out.E = E; out.ll = lln;

  // LOBO: one Fisher step per left-out block from the full-data optimum.
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) per_block[b] = pair_terms(lam[b], W[b], G, E, vh, false);
  VectorXd g = VectorXd::Zero(2 * p);
  MatrixXd I = MatrixXd::Zero(2 * p, 2 * p);
  for (int b = 0; b < B; ++b) { g += per_block[b].sc; I += per_block[b].I; }
  I = I.selfadjointView<Eigen::Upper>();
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
