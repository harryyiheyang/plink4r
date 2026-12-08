// EPR (Eigenspace Projection Regression), middle layer: the single-trait additive model of one LD block under LD
// mismatch. A copy of gcorreml's add_terms (../../gcorreml/src/add_terms.hpp, commit ba8a9cc), edited
// [PI: "我觉得你直接改它 ... 把我们最关心的LD mismatch参数n_eff和gamma考虑进去"]. gcorreml's model: per block the whitened
// scores w = Lambda^{-1/2} U' z ~ N(0, K(v) + e I), K(v) = v_0 F_0 + sum_c v_c F_c (parameter-free kernels, v_0 > 0,
// v_c >= 0). With a reference panel of effective size n_eff (nu = 1 / n_eff) the block's law becomes
//   w ~ N(0, V),   V = P K(v) P + e_t P,   P = diag(rho_l),
//   (a) rho_l = 1 before the tail (the leading eigenpairs up to the first whose cumulative share of the block's trace
//       reaches tail_start), rho_l = (lambda_0 / lambda_l)^(1 - gamma_t) in the tail (lambda_0 the eigenvalue where the
//       tail starts), gamma_t = 1 - 2 nu k_t / L, L = -log(1 - thresh), k_t the eigenpairs kept at the cutoff thresh;
//   (b) e_t = a + nu (v_0 m_t + sum_c v_c n_tc): the intercept a plus nu times the block's own genetic variance
//       (m_t SNPs, n_tc = sum of annotation c over them; v carries N, as in gcorreml).
// theta = [v_0, v_1..v_K, a] (gcorreml's layout, its e replaced by a); nu is not in theta: it is held in the blocks
// (epr_set_nu) and chosen by the entry's outer profile. nu = 0 is gcorreml's model exactly.
// Computation: V = P^{1/2} (P^{1/2} K P^{1/2} + e_t I) P^{1/2}, so with wt = P^{-1/2} w and the kernels rescaled
// (r_l sqrt(rho_l) for the dense ones, sqrt(rho_l) on the rows of the factors) the pass is gcorreml's, and
//   log L = -1/2 (log det Vt + wt' Vt^{-1} wt) - 1/2 sum_l log rho_l.
#ifndef EPR_TERMS_HPP
#define EPR_TERMS_HPP

#include "add_terms.hpp"

namespace gcorreml {

struct EprBlock {
  AddBlock k;             // gcorreml's block: kernels (F0r, Fdr, Gc), their shared scaling k.r, whitened scores k.w
  VectorXd lam;           // the kept eigenvalues, descending
  double sum_lambda = 0;  // the trace of the block's LD
  VectorXd cnt;           // K + 1: m_t, n_t1..n_tK
  // for the current nu (epr_set_nu)
  double nu = 0, gamma = 1, logrho = 0;  // logrho = sum_l log rho_l
  std::vector<float> sr;  // sqrt(rho_l)
  std::vector<float> r;   // k.r[l] sqrt(rho_l)
  VectorXd w;             // k.w[l] / sqrt(rho_l)
};

// Sets nu in a block: gamma_t, rho and the rescaled r and w (model (a) above). gamma_min bounds gamma_t from below.
inline void epr_set_nu(EprBlock& bd, double nu, double thresh, double tail_start, double gamma_min) {
  const int k = static_cast<int>(bd.lam.size());
  bd.nu = nu;
  bd.gamma = std::max(gamma_min, 1.0 - 2.0 * nu * k / (-std::log(1.0 - thresh)));
  int l0 = k;  // where the tail starts
  double cum = 0;
  for (int l = 0; l < k; ++l) {
    cum += bd.lam[l];
    if (cum >= tail_start * bd.sum_lambda) { l0 = l; break; }
  }
  bd.sr.resize(k); bd.r.resize(k); bd.w.resize(k);
  bd.logrho = 0;
  for (int l = 0; l < k; ++l) {
    const double lr = l > l0 ? (1.0 - bd.gamma) * std::log(bd.lam[l0] / bd.lam[l]) : 0.0;  // log rho_l
    bd.logrho += lr;
    bd.sr[l] = static_cast<float>(std::exp(0.5 * lr));
    bd.r[l] = bd.k.r[l] * bd.sr[l];
    bd.w[l] = bd.k.w[l] * std::exp(-0.5 * lr);
  }
}

namespace detail {

// One block at theta (see the header): gcorreml's add_terms on the rescaled kernels and scores, with the noise e_t and
// its derivatives. Returns gcorreml's AddTerms (log L, score, average information over [v_0, v_1..v_K, a]).
inline AddTerms epr_terms(const EprBlock& bd, const VectorXd& th, const std::vector<char>* active = nullptr) {
  const int k = static_cast<int>(bd.w.size()), K = static_cast<int>(bd.k.Fdr.size()), np = K + 2, ie = K + 1;
  const float onef = 1.f;
  const int inc = 1;
  AddTerms r;
  const double t_in = omp_get_wtime();
  r.sc = VectorXd::Zero(np);
  // (b) the noise of the block: the intercept a plus nu times the block's own genetic variance
  double e = th[ie];
  for (int x = 0; x <= K; ++x) e += bd.nu * bd.cnt[x] * th[x];
  // V (lower triangle used): dense kernels added, factor kernels one column at a time
  MatrixXf V(k, k);
  using FMap = Eigen::Map<Eigen::VectorXf>;
  Eigen::VectorXf col(k);
  // lower triangle of V += a F
  auto add_sym = [&](const AddBlock::PackR& F, float a, bool first) {
    for (int j = 0; j < k; ++j) {
      const int len = k - j;
      const std::int16_t* p = F.q.data() + SymI16::off(k, j);
      const float aj = a * F.g[j] * bd.r[j];
      const float* rr = bd.r.data() + j;
      float* v = V.data() + static_cast<std::size_t>(j) * k + j;
      if (first) for (int l = 0; l < len; ++l) v[l] = aj * rr[l] * static_cast<float>(p[l]);
      else for (int l = 0; l < len; ++l) v[l] += aj * rr[l] * static_cast<float>(p[l]);
    }
  };
  // column t of a ColsI16 into col
  auto fac_col = [&](const ColsI16& G, int t) {
    const std::int16_t* p = G.col(t);
    for (int l = 0; l < k; ++l) col[l] = G.s[t] * bd.sr[l] * static_cast<float>(p[l]);
  };
  add_sym(bd.k.F0r, static_cast<float>(th[0]), true);
  for (int c = 0; c < K; ++c) {
    const float vc = static_cast<float>(th[1 + c]);
    if (vc == 0.f) continue;
    if (bd.k.Fdr[c].k > 0) {
      add_sym(bd.k.Fdr[c], vc, false);
    } else if (bd.k.Gc[c].cols() > 0) {  // lower triangle of V += v_c g g' for every column g
      for (int t = 0; t < bd.k.Gc[c].cols(); ++t) {
        fac_col(bd.k.Gc[c], t);
        for (int j = 0; j < k; ++j) {
          const float a = vc * col[j];
          if (a != 0.f) FMap(V.data() + static_cast<std::size_t>(j) * k + j, k - j) += a * col.segment(j, k - j);
        }
      }
    }
  }
  V.diagonal().array() += static_cast<float>(e);
  int info = 0;
  const double t_f = omp_get_wtime();
  spotrf_("L", &k, V.data(), &k, &info);
  if (info != 0) {  // V not positive definite: no likelihood here; score and information stay zero
    r.ll = -std::numeric_limits<double>::infinity();
    r.I = MatrixXd::Zero(np, np);
    return r;
  }
  double logdet = 0;
  for (int i = 0; i < k; ++i) logdet += 2.0 * std::log(static_cast<double>(V(i, i)));
  Eigen::VectorXf a = bd.w.cast<float>();
  strsv_("L", "N", "N", &k, V.data(), &k, a.data(), &inc);   // L^{-1} w
  r.ll = -0.5 * (logdet + a.cast<double>().squaredNorm()) - 0.5 * bd.logrho;
  Eigen::VectorXf t = a;
  strsv_("L", "T", "N", &k, V.data(), &k, t.data(), &inc);   // t = V^{-1} w
  MatrixXf Vi = V;
  spotri_("L", &k, Vi.data(), &k, &info);                      // V^{-1} (lower)
  r.t_fac = omp_get_wtime() - t_f;
  // <V^{-1}, F> over the full symmetric matrices from their lower triangles; F_x t from the lower triangle
  // one sweep over a packed kernel: tr(V^{-1} F) (full symmetric, from the lower triangles) and F t
  // P = R V^{-1} R (lower, packed, one scale per column) and u = R t quantized once per pass;
  // tr(V^{-1} F) = sum_j g_j p_j (2 q_j . P_j - q_jj P_jj) and F t = R (G u): per column j the contiguous part
  // g_j us (q_j . u) and the other half, rows below j, by column pairs (axpy2_i16, v = g o u quantized per kernel)
  std::vector<std::int16_t> Pq(static_cast<std::size_t>(k) * (k + 1) / 2), uq(k), vq(k);
  std::vector<float> ps(k), buf(k), vb(k), zf(k);
  for (int j = 0; j < k; ++j) {
    const int len = k - j;
    for (int l = 0; l < len; ++l) buf[l] = bd.r[j + l] * bd.r[j] * Vi(j + l, j);
    ps[j] = quant16(buf.data(), len, Pq.data() + SymI16::off(k, j));
  }
  for (int l = 0; l < k; ++l) buf[l] = bd.r[l] * t[l];
  const float us = quant16(buf.data(), k, uq.data());
  auto sweep_dense = [&](const AddBlock::PackR& F, double& tr, Eigen::VectorXf& y) {
    double s = 0;
    std::fill(zf.begin(), zf.end(), 0.0f);
    for (int l = 0; l < k; ++l) vb[l] = F.g[l] * us * static_cast<float>(uq[l]);
    const float vs = quant16(vb.data(), k, vq.data());
    for (int j = 0; j < k; ++j) {
      const std::int16_t* qj = F.q.data() + SymI16::off(k, j);
      const std::int16_t* pj = Pq.data() + SymI16::off(k, j);
      const int len = k - j;
      s += static_cast<double>(F.g[j] * ps[j]) *
           (2.0 * dot_i16(qj, pj, len) - static_cast<double>(qj[0]) * static_cast<double>(pj[0]));
      zf[j] += F.g[j] * us * dot_i16(qj, uq.data() + j, len);
    }
    // rows below the diagonal: z_i += sum_{j < i} q_ij v_j, two columns at a time (raw int sums, scaled by vs)
    std::vector<float>& acc = buf;
    std::fill(acc.begin(), acc.end(), 0.0f);
    int j = 0;
    for (; j + 1 < k; j += 2) {
      const std::int16_t* qa = F.q.data() + SymI16::off(k, j);       // column j from row j
      const std::int16_t* qb = F.q.data() + SymI16::off(k, j + 1);   // column j + 1 from row j + 1
      acc[j + 1] += static_cast<float>(static_cast<std::int32_t>(qa[1]) * vq[j]);
      axpy2_i16(qa + 2, qb + 1, vq[j], vq[j + 1], k - j - 2, acc.data() + j + 2);
    }
    for (; j < k; ++j) {
      const std::int16_t* qa = F.q.data() + SymI16::off(k, j);
      for (int l = 1; l < k - j; ++l) acc[j + l] += static_cast<float>(static_cast<std::int32_t>(qa[l]) * vq[j]);
    }
    y.resize(k);
    for (int l = 0; l < k; ++l) y[l] = bd.r[l] * (zf[l] + vs * acc[l]);
    tr = s;
  };
  MatrixXf R(k, np);
  auto term = [&](int x, double tr, const Eigen::VectorXf& Ft) {
    r.sc[x] = -0.5 * (tr - static_cast<double>(t.dot(Ft)));
    R.col(x) = Ft;
  };
  Eigen::VectorXf Ft(k);
  double tr = 0;
  sweep_dense(bd.k.F0r, tr, Ft);
  term(0, tr, Ft);
  for (int c = 0; c < K; ++c) {
    if (active && !(*active)[c]) {
      r.sc[1 + c] = 0;
      R.col(1 + c).setZero();
    } else if (bd.k.Fdr[c].k > 0) {
      sweep_dense(bd.k.Fdr[c], tr, Ft);
      term(1 + c, tr, Ft);
    } else if (bd.k.Gc[c].cols() > 0) {
      // tr(V^{-1} G G') = sum over columns g of |L^{-1} g|^2; F t = sum_g g (g' t); one column at a time
      double trz = 0;
      Ft.setZero(k);
      for (int u = 0; u < bd.k.Gc[c].cols(); ++u) {
        fac_col(bd.k.Gc[c], u);
        Ft += col.dot(t) * col;
        strsv_("L", "N", "N", &k, V.data(), &k, col.data(), &inc);
        trz += static_cast<double>(col.squaredNorm());
      }
      term(1 + c, trz, Ft);
    } else {
      r.sc[1 + c] = 0;
      R.col(1 + c).setZero();
    }
  }
  double trVi = 0;
  for (int i = 0; i < k; ++i) trVi += Vi(i, i);
  term(ie, trVi, t);
  // (b): dV/dv_x = F_x + nu cnt_x I, so the score and R_x of v_x gain nu cnt_x times the intercept's
  for (int x = 0; x <= K; ++x) {
    if (x >= 1 && active && !(*active)[x - 1]) continue;
    const double f = bd.nu * bd.cnt[x];
    if (f == 0) continue;
    r.sc[x] += f * r.sc[ie];
    R.col(x) += static_cast<float>(f) * t;
  }
  // R_x = L^{-1} F_x t
  strsm_("L", "L", "N", "N", &k, &np, &onef, V.data(), &k, R.data(), &k);
  r.I = 0.5 * (R.transpose() * R).cast<double>();
  r.t_all = omp_get_wtime() - t_in;
  return r;
}

}  // namespace detail
}  // namespace gcorreml
#endif
