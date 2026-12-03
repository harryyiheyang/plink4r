// Middle layer, model (GPU + MPI): the flat gcorREML fit with the full (Markov-completed) cross-block LD
// over several processes, each holding some LD chains in its own memory and using one GPU of its node
// [PI: "为啥不可以MPI？"]. Chains are independent, so the log-likelihood, the score and the average
// information are sums over chains: every pass computes the sums of the local chains on the local GPU
// (fit_flat_full_gpu.cuh) and MPI_Allreduce adds them; every rank then takes the same step.
// A copy of gpu::fit_flat_full with the sums reduced; the model, rotation, score, AI and step are the same.
#ifndef GCORREML_FIT_FLAT_FULL_MPI_CUH
#define GCORREML_FIT_FLAT_FULL_MPI_CUH

#include <mpi.h>
#include "fit_flat_full_gpu.cuh"

namespace gcorreml {
namespace gpu {

namespace detail_mpi {

inline double allreduce_sum(double x, MPI_Comm comm) {
  double y = 0;
  MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_SUM, comm);
  return y;
}

// local terms of the local chains, summed over ranks (ok = every rank ok)
inline gcorreml::detail::FullTerms full_terms(Ctx& c, const std::vector<FullChain>& ch, const MatrixXd& G,
                                              const MatrixXd& E, const Vech& vh, MPI_Comm comm) {
  gcorreml::detail::FullTerms t = detail_gpu::full_terms(c, ch, G, E, vh);
  int ok = t.ok ? 1 : 0, all_ok = 0;
  MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
  gcorreml::detail::FullTerms out;
  if (!all_ok) return out;
  const int np = 2 * vh.p;
  out.ll = allreduce_sum(t.ll, comm);
  out.sc = VectorXd::Zero(np);
  out.AI = MatrixXd::Zero(np, np);
  MPI_Allreduce(t.sc.data(), out.sc.data(), np, MPI_DOUBLE, MPI_SUM, comm);
  MPI_Allreduce(t.AI.data(), out.AI.data(), np * np, MPI_DOUBLE, MPI_SUM, comm);
  out.ok = true;
  return out;
}

inline double full_ll(Ctx& c, const std::vector<FullChain>& ch, const gcorreml::detail::Rotation& r, MPI_Comm comm) {
  const double l = detail_gpu::full_ll(c, ch, r);
  // -inf on any rank -> -inf
  const double lmin = [&] { double y = 0; MPI_Allreduce(&l, &y, 1, MPI_DOUBLE, MPI_MIN, comm); return y; }();
  if (!std::isfinite(lmin)) return -std::numeric_limits<double>::infinity();
  return allreduce_sum(l, comm);
}

}  // namespace detail_mpi

// ch: the chains of this rank. G0, E0: the same starting values on every rank.
inline FlatFullFit fit_flat_full_mpi(Ctx& c, const std::vector<FullChain>& ch, const MatrixXd& G0, const MatrixXd& E0,
                                     int maxit, double tol, MPI_Comm comm) {
  const int T = static_cast<int>(G0.rows());
  Vech vh(T);
  const int p = vh.p;
  MatrixXd G = G0, E = E0;
  FlatFullFit out;
  double ll_old = -std::numeric_limits<double>::infinity();
  gcorreml::detail::FullTerms tm;
  for (int it = 0; it < maxit; ++it) {
    out.iters = it + 1;
    tm = detail_mpi::full_terms(c, ch, G, E, vh, comm);
    if (!tm.ok) break;  // E not positive definite at a trial point: stop at the last accepted point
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
      lln = detail_mpi::full_ll(c, ch, gcorreml::detail::rotate(Gn, En), comm);
      ok = std::isfinite(lln) && lln >= tm.ll - 1e-9 * (1.0 + std::abs(tm.ll));
    }
    if (!ok) break;
    G = Gn; E = En;
    out.ll = lln;
    if (std::abs(lln - ll_old) < tol * (1.0 + std::abs(lln))) break;
    ll_old = lln;
  }
  out.G = G; out.E = E;
  tm = detail_mpi::full_terms(c, ch, G, E, vh, comm);
  out.ll = tm.ll;
  out.cov_ml = (tm.AI + 1e-10 * MatrixXd::Identity(2 * p, 2 * p)).ldlt().solve(MatrixXd::Identity(2 * p, 2 * p));
  return out;
}

}  // namespace gpu
}  // namespace gcorreml
#endif
