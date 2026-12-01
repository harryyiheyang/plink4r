// Middle layer, model (GPU): the flat gcorREML fit with the full (Markov-completed) cross-block LD,
// fit_flat_full.hpp with every per-trait banded operation on the GPU (band_gpu: FP16-input / FP32
// products, FP32 factor and solves); likelihood, scores and AI are summed in double on the host.
// Same model, rotation, score, AI and step as fit_flat_full; traits run one after another on one GPU.
#ifndef GCORREML_FIT_FLAT_FULL_GPU_CUH
#define GCORREML_FIT_FLAT_FULL_GPU_CUH

#include <limits>
#include "../fit_flat_full.hpp"
#include "band_gpu.cuh"

namespace gcorreml {
namespace gpu {

struct FullChainGpu {
  BandGpu Om;
  Buf<float> lam;  // stacked eigenvalues (dim)
};

inline std::vector<FullChainGpu> upload_chains(Ctx& c, const std::vector<FullChain>& ch) {
  std::vector<FullChainGpu> g(ch.size());
  for (std::size_t i = 0; i < ch.size(); ++i) {
    g[i].Om.upload(c, ch[i].Om);
    const int K = ch[i].Om.dim();
    g[i].lam.resize(K);
    std::vector<float> h(ch[i].lam.data(), ch[i].lam.data() + K);
    check_cuda(cudaMemcpy(g[i].lam.p, h.data(), sizeof(float) * K, cudaMemcpyHostToDevice), "upload lam");
  }
  return g;
}

namespace detail_gpu {

// L <- factor of Om + gamma Lam; false when not positive definite.
inline bool shifted_factor(Ctx& c, const FullChainGpu& g, double gamma, BandGpu& L) {
  L.copy_from(c, g.Om);
  for (int i = 0; i < L.n(); ++i) add_diag(c, L.k[i], L.D[i].p, L.k[i], g.lam.p + L.off[i], static_cast<float>(gamma));
  return band_chol(c, L);
}

// X (K x r host double) -> A^{-1} X with the factor L.
inline MatrixXd solve_host(Ctx& c, const BandGpu& L, const MatrixXd& X, Buf<float>& buf) {
  const int K = static_cast<int>(X.rows()), r = static_cast<int>(X.cols());
  buf.resize((std::size_t)K * r);
  std::vector<float> h(X.data(), X.data() + X.size());
  check_cuda(cudaMemcpyAsync(buf.p, h.data(), sizeof(float) * h.size(), cudaMemcpyHostToDevice, c.stream), "up");
  band_solve(c, L, buf.p, r);
  check_cuda(cudaMemcpyAsync(h.data(), buf.p, sizeof(float) * h.size(), cudaMemcpyDeviceToHost, c.stream), "down");
  c.sync();
  MatrixXd Y(K, r);
  for (std::size_t t = 0; t < h.size(); ++t) Y.data()[t] = h[t];
  return Y;
}

inline double full_ll(Ctx& c, const std::vector<FullChain>& ch, const std::vector<FullChainGpu>& g,
                      const gcorreml::detail::Rotation& r) {
  if (!r.ok) return -std::numeric_limits<double>::infinity();
  const int T = static_cast<int>(r.gamma.size());
  double ll = 0, K = 0;
  BandGpu L;
  Buf<float> buf;
  for (std::size_t ci = 0; ci < ch.size(); ++ci) {
    K += ch[ci].Om.dim();
    for (int t = 0; t < T; ++t) {
      if (!shifted_factor(c, g[ci], r.gamma[t], L)) return -std::numeric_limits<double>::infinity();
      const MatrixXd xt = ch[ci].X * r.M.row(t).transpose();
      const MatrixXd u = solve_host(c, L, xt, buf);
      ll += -0.5 * (band_logdet(c, L) + xt.col(0).dot(u.col(0)));
    }
  }
  return ll - 0.5 * K * r.logdetE;
}

inline gcorreml::detail::FullTerms full_terms(Ctx& c, const std::vector<FullChain>& ch,
                                              const std::vector<FullChainGpu>& g, const MatrixXd& G,
                                              const MatrixXd& E, const Vech& vh) {
  gcorreml::detail::FullTerms out;
  const gcorreml::detail::Rotation r = gcorreml::detail::rotate(G, E);
  if (!r.ok) return out;
  const int T = vh.T, p = vh.p, NC = static_cast<int>(ch.size());
  VectorXd trL = VectorXd::Zero(T), trO = VectorXd::Zero(T);
  MatrixXd QL = MatrixXd::Zero(T, T), QO = MatrixXd::Zero(T, T);
  out.AI = MatrixXd::Zero(2 * p, 2 * p);
  double ll = 0, Ktot = 0;
  BandGpu L;
  Buf<float> buf;
  for (int ci = 0; ci < NC; ++ci) {
    const FullChain& C = ch[ci];
    const int K = C.Om.dim();
    Ktot += K;
    MatrixXd Ut(K, T);
    for (int t = 0; t < T; ++t) {  // pass 1: factor, log-det, solve, trace of the inverse against Lam
      if (!shifted_factor(c, g[ci], r.gamma[t], L)) return out;
      const MatrixXd xt = C.X * r.M.row(t).transpose();
      const MatrixXd u = solve_host(c, L, xt, buf);
      Ut.col(t) = u.col(0);
      const double tl = band_selinv_trace(c, L, g[ci].lam.p);
      ll += -0.5 * (band_logdet(c, L) + xt.col(0).dot(u.col(0)));
      trL[t] += tl;
      trO[t] += K - r.gamma[t] * tl;
    }
    const MatrixXd U = Ut * r.M;
    const MatrixXd LU = C.lam.asDiagonal() * U;
    const MatrixXd OU = band_symv(C.Om, U);
    QL.noalias() += U.transpose() * LU;
    QO.noalias() += U.transpose() * OU;
    std::vector<MatrixXd> Ra(2 * p);
    for (int a = 0; a < 2 * p; ++a) {
      const MatrixXd& B = a < p ? LU : OU;
      const int k = vh.ki[a % p], l = vh.li[a % p];
      MatrixXd Va = MatrixXd::Zero(K, T);
      Va.col(k) += B.col(l);
      if (k != l) Va.col(l) += B.col(k);
      Ra[a] = Va * r.M.transpose();
    }
    for (int t = 0; t < T; ++t) {  // pass 2: AI += R_t' S_t^{-1} R_t / 2
      shifted_factor(c, g[ci], r.gamma[t], L);
      MatrixXd R(K, 2 * p);
      for (int a = 0; a < 2 * p; ++a) R.col(a) = Ra[a].col(t);
      const MatrixXd Y = solve_host(c, L, R, buf);
      out.AI.noalias() += 0.5 * R.transpose() * Y;
    }
  }
  out.AI = 0.5 * (out.AI + out.AI.transpose()).eval();
  out.ll = ll - 0.5 * Ktot * r.logdetE;
  const MatrixXd TL = r.M.transpose() * trL.asDiagonal() * r.M;
  const MatrixXd TO = r.M.transpose() * trO.asDiagonal() * r.M;
  out.sc.resize(2 * p);
  for (int a = 0; a < p; ++a) {
    const int k = vh.ki[a], l = vh.li[a];
    out.sc[a] = 0.5 * (gcorreml::detail::tr_vech(QL, k, l) - gcorreml::detail::tr_vech(TL, k, l));
    out.sc[p + a] = 0.5 * (gcorreml::detail::tr_vech(QO, k, l) - gcorreml::detail::tr_vech(TO, k, l));
  }
  out.ok = true;
  return out;
}

}  // namespace detail_gpu

// G0, E0: starting values (the block-diagonal flat fit). Same iteration as fit_flat_full.
inline FlatFullFit fit_flat_full(Ctx& c, const std::vector<FullChain>& ch, const MatrixXd& G0, const MatrixXd& E0,
                                 int maxit, double tol) {
  const std::vector<FullChainGpu> g = upload_chains(c, ch);
  const int T = static_cast<int>(G0.rows());
  Vech vh(T);
  const int p = vh.p;
  MatrixXd G = G0, E = E0;
  FlatFullFit out;
  double ll_old = -std::numeric_limits<double>::infinity();
  gcorreml::detail::FullTerms tm;
  for (int it = 0; it < maxit; ++it) {
    out.iters = it + 1;
    tm = detail_gpu::full_terms(c, ch, g, G, E, vh);
    if (!tm.ok) throw std::runtime_error("fit_flat_full (GPU): covariance not positive definite at the current point");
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
      lln = detail_gpu::full_ll(c, ch, g, gcorreml::detail::rotate(Gn, En));
      ok = std::isfinite(lln) && lln >= tm.ll - 1e-9 * (1.0 + std::abs(tm.ll));
    }
    if (!ok) break;
    G = Gn; E = En;
    out.ll = lln;
    if (std::abs(lln - ll_old) < tol * (1.0 + std::abs(lln))) break;
    ll_old = lln;
  }
  out.G = G; out.E = E;
  tm = detail_gpu::full_terms(c, ch, g, G, E, vh);
  out.ll = tm.ll;
  out.cov_ml = (tm.AI + 1e-10 * MatrixXd::Identity(2 * p, 2 * p)).ldlt().solve(MatrixXd::Identity(2 * p, 2 * p));
  return out;
}

}  // namespace gpu
}  // namespace gcorreml
#endif
