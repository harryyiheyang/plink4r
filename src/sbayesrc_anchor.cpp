// SBayesRC with anchored single effects (top layer; a copy of sbayesrc_noisechain.cpp, edited). Effect of SNP j:
//   beta_j = beta_j^S + sum_a 1(g_a = j) b_a
// beta^S, the diffuse part: zero class and the non-zero classes gam_k * sigma2 with prior shares held at pi0 (each sweep
// draws every SNP's class from prior x likelihood). Anchored single effects: the anchors a are the SNPs with
// |z| >= anchor_z picked greedily by |z| at least anchor_sep SNPs apart (same chromosome); anchor a has a window of
// anchor_window SNPs around it (same chromosome, blocks crossed) and an indicator g_a in {none, the window's SNPs} with
// P(none) = 1 - piL and P(j) = piL / W; b_a ~ N(0, V). piL ~ Beta(piL_a, piL_b) and V ~ IG(V_a, V_b) are drawn every
// sweep from their conjugate conditionals (V from the b_a of the anchors with an effect). Per sweep: the diffuse part along
// every chromosome chain (Markov completion of the LD between blocks, as noisechain), then every anchor in turn: b_a taken
// off the residual, the single-effect log Bayes factor of every window SNP on the residual (the SER of susieR / susiecore
// ibss.h: lbf_j = 1/2 log(v_j / V) + 1/2 mu_j^2 / v_j, v_j = 1 / (n d_j + 1 / V), mu_j = v_j n r_j, on the noise-whitened
// data), g_a drawn from prior x exp(lbf), b_a from N(mu, v), put back; then sigma2, V, piL, the noise (e, tau2) of every
// block. The cross-block part of an anchor's move reaches the neighbouring blocks at the next sweep's chain pass.
// Weights: the Rao-Blackwell mean of beta^S plus, per anchor, alpha_aj mu_aj, averaged after burn-in.
// Noise of eigen direction t of block b: (e_b + tau2_b / lambda_t) / n, the pair from e_grid x tau2_grid (fixed weights).
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "eigen_int16.h"
#include "eigen_noise.h"
#include "eigen_noise_fit.h"
#include "ld_bins.h"
#include "resources.h"

using plink4r::Block16;

namespace {

// ---------------------------------------------------------------- random numbers
// Own streams (mt19937_64), or a replay of recorded draws (validation against the original, which draws with numpy).
struct Rng {
  virtual ~Rng() {}
  virtual double normal() = 0;
  virtual unsigned long long block_seed() = 0;  // in [1, 2^62)
  virtual double chisq(double df) = 0;
  virtual void restart_fit() = 0;  // a new fit starts its own stream (sbrc_mc.fit: default_rng(seed) per call)
};

struct RngStd : Rng {
  std::mt19937_64 pseudo, fit;
  unsigned long long fit_seed;
  RngStd(unsigned long long pseudo_seed, unsigned long long fit_seed_) : pseudo(pseudo_seed), fit(fit_seed_), fit_seed(fit_seed_) {}
  double normal() override { return std::normal_distribution<double>()(pseudo); }
  unsigned long long block_seed() override {
    return std::uniform_int_distribution<unsigned long long>(1ull, (1ull << 62) - 1)(fit);
  }
  double chisq(double df) override { return std::chi_squared_distribution<double>(df)(fit); }
  void restart_fit() override { fit.seed(fit_seed); }
};

struct RngReplay : Rng {
  std::vector<double> nrm, chi;
  std::vector<unsigned long long> sd;
  std::size_t in = 0, ic = 0, is = 0;
  double normal() override {
    if (in >= nrm.size()) throw std::runtime_error("replay: normals exhausted");
    return nrm[in++];
  }
  unsigned long long block_seed() override {
    if (is >= sd.size()) throw std::runtime_error("replay: seeds exhausted");
    return sd[is++];
  }
  double chisq(double) override {
    if (ic >= chi.size()) throw std::runtime_error("replay: chi-square draws exhausted");
    return chi[ic++];
  }
  void restart_fit() override {}
};

// ---------------------------------------------------------------- int16 row kernels (kernel.cpp)

inline float dot16(const int16_t* q, const float* rc, int k) {
  float acc = 0.f;
#pragma omp simd reduction(+ : acc)
  for (int t = 0; t < k; t++) acc += (float)q[t] * rc[t];
  return acc;
}

inline void axpy16(const int16_t* q, const float* c2, float* rc, float f, int k) {
#pragma omp simd
  for (int t = 0; t < k; t++) rc[t] -= c2[t] * (float)q[t] * f;
}

// d_j = sum_t (q_jt c_t)^2 over the first k columns
void diag16(int m, int ld, int k, const int16_t* Q, const float* c2, double* d) {
  for (int j = 0; j < m; j++) {
    const int16_t* q = Q + (size_t)j * ld;
    float acc = 0.f;
#pragma omp simd reduction(+ : acc)
    for (int t = 0; t < k; t++) acc += (float)q[t] * (float)q[t] * c2[t];
    d[j] = acc;
  }
}

// cross-block factor H of blocks a, a + 1 (panel H_<a>_<a+1>.bin, int16 column-major ka x kb, h = q * scale[col])
struct Cross {
  int ka = 0, kb = 0;  // stored sizes (0: no link)
  std::vector<int16_t> q;
  std::vector<float> sc;
};

Cross read_cross(const std::string& path, int a, int b) {
  Cross X;
  std::ifstream in(path.c_str(), std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open " + path);
  const std::uint64_t size = static_cast<std::uint64_t>(in.tellg());
  in.seekg(0);
  int32_t hd[4] = {0, 0, 0, 0};
  in.read(reinterpret_cast<char*>(hd), sizeof hd);
  if (!in || hd[2] <= 0 || hd[3] <= 0 || size != 16ull + 4ull * hd[3] + 2ull * (std::uint64_t)hd[2] * hd[3])
    throw std::runtime_error("bad H file: " + path);
  if (hd[0] != a || hd[1] != b) throw std::runtime_error("H file names other blocks: " + path);
  X.ka = hd[2]; X.kb = hd[3];
  X.sc.resize(X.kb); X.q.resize((size_t)X.ka * X.kb);
  in.read(reinterpret_cast<char*>(X.sc.data()), 4ull * X.kb);
  in.read(reinterpret_cast<char*>(X.q.data()), 2ull * X.ka * X.kb);
  if (!in) throw std::runtime_error("short H file: " + path);
  return X;
}

// out (na) = H[0:na, 0:nb] x (nb)
void cross_mul(const Cross& X, const double* x, int na, int nb, double* out) {
  std::fill(out, out + na, 0.0);
  for (int j = 0; j < nb; ++j) {
    const double v = x[j] * X.sc[j];
    if (v == 0) continue;
    const int16_t* col = X.q.data() + (size_t)j * X.ka;
    for (int i = 0; i < na; ++i) out[i] += col[i] * v;
  }
}

// out (nb) = H[0:na, 0:nb]' y (na)
void cross_tmul(const Cross& X, const double* y, int na, int nb, double* out) {
  for (int j = 0; j < nb; ++j) {
    const int16_t* col = X.q.data() + (size_t)j * X.ka;
    double s = 0;
    for (int i = 0; i < na; ++i) s += col[i] * y[i];
    out[j] = s * X.sc[j];
  }
}

// the panel chain over the fitted blocks: H[b] links fitted block b to b + 1 (ka = 0: none); runs = maximal sets of
// consecutive fitted blocks joined by H
struct Chain {
  std::vector<Cross> H;
  std::vector<std::vector<int>> runs;
};

// anchors: window [lo, hi) of fitted SNPs (0-based, one chromosome) of each anchor, the anchor SNP itself; per fitted SNP
// its block and row (for the window scans)
struct Anchors {
  std::vector<int64_t> pos, lo, hi;
  std::vector<int> blk, row;
  double piL_a = 1, piL_b = 1, V_a = 1, V_b = 0, piL0 = 0.5, V0 = 0;
};

// beta' R beta of the completed LD on the stored panel: sum_t g_t' g_t + 2 g_t' l_t, g_t = F_t' beta_t
double prs_var_chain(const std::vector<Block16>& P, const std::vector<int64_t>& off, const std::vector<double>& beta,
                     const Chain& ch, int threads) {
  const int nb = (int)P.size();
  std::vector<std::vector<double>> g(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
  for (int b = 0; b < nb; ++b) {
    const Block16& B = P[b];
    std::vector<float> acc(B.ld, 0.f);
    for (int j = 0; j < B.nk; ++j) {
      const float x = (float)beta[off[b] + j];
      if (x == 0.f) continue;
      const int16_t* qj = B.Q.data() + (size_t)j * B.ld;
      for (int t = 0; t < B.ld; ++t) acc[t] += (float)qj[t] * x;
    }
    g[b].resize(B.ld);
    for (int t = 0; t < B.ld; ++t) g[b][t] = (double)B.c[t] * acc[t];
  }
  double tot = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : tot) num_threads(threads)
#endif
  for (int r = 0; r < (int)ch.runs.size(); ++r) {
    const std::vector<int>& run = ch.runs[r];
    std::vector<double> l, nxt;
    for (std::size_t i = 0; i < run.size(); ++i) {
      const int b = run[i], k = P[b].ld;
      double s = 0;
      for (int t = 0; t < k; ++t) s += g[b][t] * g[b][t] + (l.empty() ? 0.0 : 2 * g[b][t] * l[t]);
      tot += s;
      if (i + 1 < run.size()) {
        const Cross& X = ch.H[b];
        const int na = std::min(k, X.ka), nn = std::min(P[run[i + 1]].ld, X.kb);
        std::vector<double> y(na);
        for (int t = 0; t < na; ++t) y[t] = g[b][t] + (l.empty() ? 0.0 : l[t]);
        nxt.assign(P[run[i + 1]].ld, 0.0);
        cross_tmul(X, y.data(), na, nn, nxt.data());
        l.swap(nxt);
      }
    }
  }
  return tot;
}

// One Gibbs sweep of one block: sample delta_j ~ phi_j and beta_j | delta_j, residual updated with the sampled beta
// (rc = c * r, scaled); rb gets the Rao-Blackwell mean, phi the class probabilities, cnt the class counts,
// ssb += sum beta^2 / gam.
void gibbs_block16(int m, int ld, int k, int K, const int16_t* Q, const float* c2, const double* d, float* rc, double* mb,
                   const double* logpi, double s2, const double* gam, double prec, double* rb, double* cnt, double* ssb,
                   double* phi, unsigned long long seed) {
  std::mt19937_64 eng(seed);
  std::uniform_real_distribution<double> U01(0.0, 1.0);
  std::normal_distribution<double> N01;
  std::vector<double> lw(K), mu(K), v(K);
  for (int j = 0; j < m; j++) {
    const int16_t* q = Q + (size_t)j * ld;
    const double dj = d[j];
    const double xr = (double)dot16(q, rc, k) + dj * mb[j];
    const double* lp = logpi + (size_t)j * K;
    double mx = -INFINITY;
    for (int c = 0; c < K; c++) {
      if (gam[c] == 0) { lw[c] = lp[c]; mu[c] = 0; v[c] = 0; }
      else {
        const double g = gam[c] * s2;
        v[c] = 1.0 / (prec * dj + 1.0 / g);
        mu[c] = v[c] * prec * xr;
        lw[c] = lp[c] + 0.5 * std::log(v[c] / g) + 0.5 * mu[c] * mu[c] / v[c];
      }
      mx = std::max(mx, lw[c]);
    }
    double sw = 0;
    for (int c = 0; c < K; c++) { lw[c] = std::exp(lw[c] - mx); sw += lw[c]; }
    double u = U01(eng) * sw, acc = 0, rbm = 0;
    int cs = K - 1;
    for (int c = 0; c < K; c++) { rbm += lw[c] / sw * mu[c]; phi[(size_t)j * K + c] = lw[c] / sw; }
    for (int c = 0; c < K; c++) { acc += lw[c]; if (u <= acc) { cs = c; break; } }
    const double bnew = gam[cs] == 0 ? 0.0 : mu[cs] + std::sqrt(v[cs]) * N01(eng);
    rb[j] = rbm;
    cnt[cs] += 1;
    if (gam[cs] > 0) ssb[0] += bnew * bnew / gam[cs];
    const double dm = bnew - mb[j];
    if (dm != 0) { axpy16(q, c2, rc, (float)dm, k); mb[j] = bnew; }
  }
}

// ---------------------------------------------------------------- annotation prior (logistic nested structure)

struct Ctl {
  std::vector<double> gam, pi0;
  std::vector<double> e_grid, weights;  // block noise scales and their fixed prior weights
  std::vector<double> tau2_grid, tau2_weights;  // block tau2 values and their fixed prior weights
  bool class_prob = false;     // record the posterior probability of every beta class per SNP (M x K)
  std::vector<int> resid_idx;  // positions (in the fitted blocks) of the blocks whose residual per direction is recorded
  int noise_every;  // mixture updated every noise_every iterations
  double e_floor;   // lower bound of e
  unsigned long long noise_seed;
  double het_floor, lam_eps, vg_floor, ridge_prec, ssl_ratio, ssl_l1, nu, eta_clip, w_floor, h_floor, pen_intercept, cd_tol, irls_tol;
  int warm, newton_steps, hess_every, slope_start, cd_maxit;
  std::vector<double> ssl_a, ssl_b;  // Beta mixture prior of the SSL slab weight
  double ssl_gs, ssl_gr, ssl_th_lo, ssl_th_hi;
};

// log pi (M x K): pi_j0 = 1 - p_1, pi_jk = p_1..p_k (1 - p_{k+1}), pi_j,K-1 = p_1..p_{K-1}, p_k = logistic(f_j' th_k)
void logit_logpi(int M, int K, int q, const double* F, const double* th, double clip, double* out, int threads) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
  for (int j = 0; j < M; j++) {
    const double* f = F + (size_t)j * q;
    double* o = out + (size_t)j * K;
    double cum = 0;
    for (int k = 0; k < K - 1; k++) {
      double eta = 0;
      const double* t = th + (size_t)k * q;
      for (int c = 0; c < q; c++) eta += f[c] * t[c];
      eta = std::min(std::max(eta, -clip), clip);
      const double lup = eta > 0 ? -std::log1p(std::exp(-eta)) : eta - std::log1p(std::exp(eta));
      o[k] = cum + lup - eta;
      cum += lup;
    }
    o[K - 1] = cum;
  }
}

// gradient g (L x q) and, with want_G, Gram G (L x q x q) of sum_j s_lj log p_lj + f_lj log(1 - p_lj) at th (L x q)
void logit_stats_multi(int M, int q, int L, const double* F, const double* th, const double* s, const double* fl,
                       bool want_G, double clip, double w_floor, double h_floor, double* g, double* G, int threads) {
  std::fill(g, g + (size_t)L * q, 0.0);
  if (want_G) std::fill(G, G + (size_t)L * q * q, 0.0);
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
  {
    std::vector<double> gl((size_t)L * q, 0.0), Gl(want_G ? (size_t)L * q * q : 0, 0.0);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int j = 0; j < M; j++) {
      const double* f = F + (size_t)j * q;
      for (int l = 0; l < L; l++) {
        const double sj = s[(size_t)l * M + j], w = sj + fl[(size_t)l * M + j];
        if (w <= w_floor) continue;
        const double* t = th + (size_t)l * q;
        double eta = 0;
        for (int c = 0; c < q; c++) eta += f[c] * t[c];
        eta = std::min(std::max(eta, -clip), clip);
        const double p = 1.0 / (1.0 + std::exp(-eta)), gj = sj - w * p;
        double* gg = &gl[(size_t)l * q];
        for (int a = 0; a < q; a++) gg[a] += f[a] * gj;
        if (want_G) {
          const double hj = std::max(w * p * (1 - p), h_floor);
          double* GG = &Gl[(size_t)l * q * q];
          for (int a = 0; a < q; a++) {
            const double ha = hj * f[a];
            for (int b = a; b < q; b++) GG[(size_t)a * q + b] += ha * f[b];
          }
        }
      }
    }
#ifdef _OPENMP
#pragma omp critical
#endif
    {
      for (size_t i = 0; i < gl.size(); i++) g[i] += gl[i];
      for (size_t i = 0; i < Gl.size(); i++) G[i] += Gl[i];
    }
  }
  if (want_G)
    for (int l = 0; l < L; l++) {
      double* GG = G + (size_t)l * q * q;
      for (int a = 0; a < q; a++)
        for (int b = 0; b < a; b++) GG[(size_t)a * q + b] = GG[(size_t)b * q + a];
    }
}

// max_b g'(b - th) - 1/2 (b - th)' G (b - th) - sum lam_c |b_c| by coordinate descent with soft thresholding
std::vector<double> cd_quad(int q, const std::vector<double>& G, const std::vector<double>& g, const std::vector<double>& th,
                            const std::vector<double>& lam, int maxit, double tol) {
  std::vector<double> r(q), b(q);
  for (int c = 0; c < q; c++) { b[c] = th[c]; r[c] = g[c]; }
  for (int it = 0; it < maxit; it++) {
    double dmax = 0;
    for (int c = 0; c < q; c++) {
      const double Gcc = G[(size_t)c * q + c];
      const double z = b[c] + r[c] / Gcc;
      const double nb = lam[c] > 0 ? (z > 0 ? 1 : -1) * std::max(std::fabs(z) - lam[c] / Gcc, 0.0) : z;
      const double dl = nb - b[c];
      if (dl != 0) {
        for (int a = 0; a < q; a++) r[a] -= G[(size_t)a * q + c] * dl;
        b[c] = nb;
        dmax = std::max(dmax, std::fabs(dl));
      }
    }
    if (dmax < tol) break;
  }
  return b;
}

// intercept-only level M-step (sbrc_vi._irls_cd with one column of ones): Newton steps with the ridge pen
double irls_intercept(int M, const double* s, const double* fl, double th, double pen, const Ctl& c, int threads) {
  const std::vector<double> ones(M, 1.0);
  for (int o = 0; o < c.newton_steps; ++o) {
    std::vector<double> g0(1), G0(1);
    logit_stats_multi(M, 1, 1, ones.data(), &th, s, fl, true, c.eta_clip, c.w_floor, c.h_floor, g0.data(), G0.data(),
                      threads);
    const std::vector<double> b = cd_quad(1, {G0[0] + pen}, {g0[0] - pen * th}, {th}, {0.0}, c.cd_maxit, c.cd_tol);
    const double step = b[0] - th;
    th = b[0];
    if (std::fabs(step) < c.irls_tol) break;
  }
  return th;
}

// intercepts of the nested regressions that reproduce a global pi
std::vector<double> theta_from_pi(const std::vector<double>& pi) {
  const int K = (int)pi.size();
  std::vector<double> th(K - 1);
  for (int k = 1; k < K; ++k) {
    double a = 0, b = 0;
    for (int l = k; l < K; ++l) a += pi[l];
    for (int l = k - 1; l < K; ++l) b += pi[l];
    const double p = std::min(std::max(a / b, 1e-10), 1 - 1e-10);
    th[k - 1] = std::log(p / (1 - p));
  }
  return th;
}

// adaptive spike-and-slab lasso on the slopes of one level (featprs): lam0 = ratio lam1, lam1 ~ Gamma MAP, slab weight
// ~ equal mixture of Beta priors
struct SSL {
  double ratio, l1, th;
  const Ctl* c;
  SSL(const Ctl& c_) : ratio(c_.ssl_ratio), l1(c_.ssl_l1), c(&c_) {
    double m = 0;
    for (std::size_t i = 0; i < c->ssl_a.size(); ++i) m += c->ssl_a[i] / (c->ssl_a[i] + c->ssl_b[i]);
    th = m / c->ssl_a.size();
  }
  double pstar(double a) const {
    const double l0 = ratio * l1;
    const double ls = std::log(th) + std::log(l1 / 2) - l1 * std::fabs(a);
    const double lp = std::log(1 - th) + std::log(l0 / 2) - l0 * std::fabs(a);
    return 1 / (1 + std::exp(lp - ls));
  }
  double weight(double a) const {
    const double p = pstar(a);
    return p * l1 + (1 - p) * ratio * l1;
  }
  void update(const std::vector<double>& a) {
    const double K = (double)a.size();
    double s = 0, pa = 0;
    for (double x : a) { const double p = pstar(x); s += p; pa += p * std::fabs(x); }
    const int nb = (int)c->ssl_a.size();
    std::vector<double> lml(nb);
    double mx = -INFINITY;
    for (int i = 0; i < nb; ++i) {
      const double x = c->ssl_a[i], y = c->ssl_b[i];
      lml[i] = std::lgamma(x + s) + std::lgamma(y + K - s) - std::lgamma(x + y + K) - std::lgamma(x) - std::lgamma(y) +
               std::lgamma(x + y);
      mx = std::max(mx, lml[i]);
    }
    double sw = 0, e = 0;
    for (int i = 0; i < nb; ++i) { lml[i] = std::exp(lml[i] - mx); sw += lml[i]; }
    for (int i = 0; i < nb; ++i) e += lml[i] / sw * ((c->ssl_a[i] + s) / (c->ssl_a[i] + c->ssl_b[i] + K));
    th = std::min(std::max(e, c->ssl_th_lo), c->ssl_th_hi);
    l1 = (s + c->ssl_gs - 1) / (pa + c->ssl_gr);
  }
};

// ---------------------------------------------------------------- one fit (sbrc_mc.fit, int16 path, qn M-step)

struct FitState {  // warm start carried between fits (cutoff chain)
  std::vector<double> beta_last, theta;  // M; (K-1) x q
  double s2 = 0;
  std::vector<double> ssl_l1, ssl_th;
  std::vector<double> ce, ct, pi;  // noise components (e_k, tau2) and weights at the end of the fit
  std::vector<int> z;               // component of each block
  std::vector<double> eb, tb;       // e and tau2 of each block
  std::vector<int64_t> ag;          // anchored single effects: chosen SNP of each anchor (-1: none)
  std::vector<double> ab;           // and its effect
  double V = -1, piL = -1;          // variance of the single effects, their prior inclusion probability (-1: none yet)
};

struct FitOut {
  std::vector<double> beta;  // Rao-Blackwell posterior mean after burn-in
  std::vector<double> pip;   // Rao-Blackwell posterior inclusion probability (1 - phi of the zero class) after burn-in
  // per-iteration record (main fit only): rec_* are niter x nrec (iteration-major) for the recorded SNPs: sampled beta,
  // Rao-Blackwell mean, 1 - phi of the zero class; tr_theta niter x (L q); tr_bb = beta' bhat of the sampled beta
  std::vector<double> rec_beta, rec_rb, rec_pip, tr_theta, tr_bb;
  FitState st;
  std::vector<double> tr_vg, tr_nnz, tr_s2;
  double sigma_eig = 0;  // n ||w - X' beta||^2 / sum k at the last draw, on the data as fitted (about 1 when its noise holds)
  std::vector<double> tr_pi;           // per iteration: weights (iteration-major)
  std::vector<double> ce_mean, ct_mean, pi_mean, zprob;  // after burn-in: components, weights, P(z_b = k) (nb x C)
  std::vector<double> eb_mean, tb_mean;                 // after burn-in: mean e and tau2 of each block
  std::vector<double> class_prob;                       // after burn-in, if recorded: mean phi (M x K, SNP-major)
  std::vector<double> beta_large, pip_large;            // after burn-in: sum_a alpha_aj mu_aj and sum_a alpha_aj per SNP
  std::vector<double> anc_pnone, anc_top, anc_toppip;   // per anchor after burn-in: P(none), most probable SNP, its alpha
  std::vector<double> tr_V, tr_piL, tr_nact;            // per iteration: V, piL, anchors with an effect
  // recorded blocks (resid_idx): per kept direction the eigenvalue and the mean after burn-in of the standardised squared
  // residual n r_t^2 / v_t of the block's current component
  std::vector<std::vector<double>> res_lam, res_std;
};

FitOut fit(const std::vector<Block16>& P, const std::vector<int64_t>& off, const std::vector<int>& kact, const Chain& ch,
           const Anchors& an,
           const std::vector<std::vector<double>>& W, double n, const std::vector<double>& F, int q, int niter, int burn,
           const FitState* init, const std::vector<char>& sup, const Ctl& c, Rng& rng, int threads, int thin = 1,
           const std::vector<int64_t>& rec = std::vector<int64_t>(), const std::vector<double>* bh = nullptr) {
  const int nb = (int)P.size();
  // noise (e, tau2): start from the warm state or the control; direction t of w and of X scaled by s_t; vg on the
  // unscaled LD; the noise likelihood over the directions with lambda > lam_eps (w = 0 at the others)
  const int NE = (int)c.e_grid.size(), NT = (int)c.tau2_grid.size(), NC = NE * NT;  // component k: e_grid[k / NT], tau2_grid[k % NT]
  std::vector<double> ce, ct, pic, eb, tb;
  std::vector<int> zb;
  if (init && !init->ce.empty()) { ce = init->ce; ct = init->ct; pic = init->pi; zb = init->z; eb = init->eb; tb = init->tb; }
  else {
    double sa = 0, st = 0;
    for (double a : c.weights) sa += a;
    for (double a : c.tau2_weights) st += a;
    for (int ke = 0; ke < NE; ++ke)
      for (int kt = 0; kt < NT; ++kt) {
        ce.push_back(c.e_grid[ke]); ct.push_back(c.tau2_grid[kt]);
        pic.push_back(c.weights[ke] / sa * c.tau2_weights[kt] / st);
      }
    zb.assign(nb, 0);
    eb.assign(nb, ce[0]); tb.assign(nb, ct[0]);
  }
  std::vector<std::vector<float>> sw(nb);
  std::vector<double> lamv, y2;
  std::vector<std::size_t> doff(nb + 1, 0);  // directions of block b in lamv / y2: [doff[b], doff[b + 1])
  for (int b = 0; b < nb; ++b) {
    sw[b].resize(kact[b]);
    for (int t = 0; t < kact[b]; ++t) {
      sw[b][t] = plink4r::eigen_noise_scale(P[b].lambda[t], eb[b], tb[b]);
      if (P[b].lambda[t] > c.lam_eps) lamv.push_back(std::max((double)P[b].lambda[t], 1e-8));
    }
    doff[b + 1] = lamv.size();
  }
  y2.resize(lamv.size());
  auto sc = [&](int b, int t) -> double { return (double)sw[b][t]; };
  std::mt19937_64 neng(c.noise_seed);
  std::vector<double> zsum((size_t)nb * NC, 0.0), zp((size_t)nb * NC, 0.0), ebsum(nb, 0.0), tbsum(nb, 0.0);
  const int64_t M = off[nb];
  const bool any_sup = !sup.empty();
  const int K = (int)c.gam.size(), L = K - 1;
  std::vector<bool> nz(K);
  for (int k = 0; k < K; ++k) nz[k] = c.gam[k] > 0;
  std::vector<bool> slopes(q, false);
  for (int a = 1; a < q; ++a) slopes[a] = true;
  const bool use_ssl = q > 1;
  std::vector<SSL> ssls;
  if (use_ssl) for (int l = 0; l < L; ++l) ssls.emplace_back(c);
  std::vector<double> th((size_t)L * q, 0.0);
  const std::vector<double> th0 = theta_from_pi(c.pi0);
  for (int l = 0; l < L; ++l) th[(size_t)l * q] = th0[l];
  const double prec = n;
  double vg0 = 0, pg = 0;
  for (int b = 0; b < nb; ++b) {
    double ww = 0;
    for (int t = 0; t < kact[b]; ++t) { const double x = W[b][t] * sc(b, t); ww += x * x; }
    vg0 += std::max(ww - kact[b] / prec, 0.0);
  }
  for (int k = 0; k < K; ++k) pg += c.pi0[k] * c.gam[k];
  double s2 = std::max(vg0, c.vg_floor) / M / pg;
  const bool has_init = init != nullptr;
  if (has_init) {
    th = init->theta;
    s2 = init->s2;
    for (int l = 0; l < (int)ssls.size() && l < (int)init->ssl_l1.size(); ++l) { ssls[l].l1 = init->ssl_l1[l]; ssls[l].th = init->ssl_th[l]; }
  }
  // per-block state: scaled residual rc = c r (float), d, current beta
  std::vector<std::vector<float>> rc(nb), c2(nb), cc(nb);
  std::vector<std::vector<double>> d(nb), mb(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
  for (int b = 0; b < nb; ++b) {
    const Block16& B = P[b];
    const int ka = kact[b];
    cc[b].resize(ka);
    for (int t = 0; t < ka; ++t) cc[b][t] = (float)(B.c[t] * sc(b, t));
    c2[b].resize(ka);
    for (int t = 0; t < ka; ++t) c2[b][t] = cc[b][t] * cc[b][t];
    d[b].resize(B.nk);
    diag16(B.nk, B.ld, ka, B.Q.data(), c2[b].data(), d[b].data());
    mb[b].assign(B.nk, 0.0);
    bool any = false;
    if (has_init)
      for (int j = 0; j < B.nk; ++j) { mb[b][j] = init->beta_last[off[b] + j]; any = any || mb[b][j] != 0; }
    std::vector<double> r(ka);
    for (int t = 0; t < ka; ++t) r[t] = W[b][t] * sc(b, t);
    if (any) {  // r = w - c * (Q' m) (float32 product, as the original)
      std::vector<float> acc(ka, 0.f);
      for (int j = 0; j < B.nk; ++j) {
        const float mj = (float)mb[b][j];
        if (mj == 0.f) continue;
        const int16_t* qj = B.Q.data() + (size_t)j * B.ld;
        for (int t = 0; t < ka; ++t) acc[t] += (float)qj[t] * mj;
      }
      for (int t = 0; t < ka; ++t) r[t] -= (double)cc[b][t] * acc[t];
    }
    rc[b].resize(ka);
    for (int t = 0; t < ka; ++t) rc[b][t] = (float)(cc[b][t] * r[t]);
  }
  // anchored single effects: state from the warm start (put into the residual) or none
  const int NA = (int)an.pos.size();
  std::vector<int64_t> ag(NA, -1);
  std::vector<double> ab(NA, 0.0);
  double V = an.V0, piL = an.piL0;
  if (init && (int)init->ag.size() == NA) {
    ag = init->ag; ab = init->ab; V = init->V; piL = init->piL;
    for (int a = 0; a < NA; ++a)
      if (ag[a] >= 0) {
        const int b = an.blk[ag[a]], jj = an.row[ag[a]];
        axpy16(P[b].Q.data() + (size_t)jj * P[b].ld, c2[b].data(), rc[b].data(), (float)ab[a], kact[b]);
      }
  }
  std::vector<double> lsum(NA > 0 ? M : 0, 0.0), lpsum(NA > 0 ? M : 0, 0.0), anone(NA, 0.0);
  std::vector<std::vector<double>> aalpha(NA);  // per anchor: sum of alpha over the window after burn-in
  // chain state per block (unscaled w units): o = l + p taken off the data, l, p, gamma = F' beta (= W - o - u, u the
  // unscaled residual rc / (cc s))
  std::vector<std::vector<double>> o(nb), lft(nb), rgt(nb), gm(nb);
  for (int b = 0; b < nb; ++b) { o[b].assign(kact[b], 0.0); lft[b].assign(kact[b], 0.0); rgt[b].assign(kact[b], 0.0); gm[b].assign(kact[b], 0.0); }
  auto gamma_of = [&](int b) {
    for (int t = 0; t < kact[b]; ++t) {
      const double s = sc(b, t), u = cc[b][t] > 0 ? rc[b][t] / ((double)cc[b][t] * s) : 0.0;
      gm[b][t] = W[b][t] - o[b][t] - u;
    }
  };
  std::vector<double> logpi((size_t)M * K), phi((size_t)M * K, 0.0), rb(M, 0.0), bsum(M, 0.0), psum(M, 0.0);
  if (q > 1) throw std::runtime_error("sbayesrc_anchor: the prior shares are held at pi0, no annotations");
  std::vector<double> csum(c.class_prob ? (size_t)M * K : 0, 0.0);
  const int k0 = (int)(std::find(c.gam.begin(), c.gam.end(), 0.0) - c.gam.begin());  // zero class (K: none)
  std::vector<double> Sg((size_t)L * M, 0.0), Fs((size_t)L * M, 0.0), gA((size_t)L * q), GA((size_t)L * q * q);
  std::vector<std::vector<double>> Hc;
  int nsum = 0;
  bool first = true;
  FitOut out;
  rng.restart_fit();
  // recorded SNPs: block and row inside it
  std::vector<int> rec_b(rec.size()), rec_r(rec.size());
  for (std::size_t i = 0; i < rec.size(); ++i) {
    rec_b[i] = (int)(std::upper_bound(off.begin(), off.end(), rec[i]) - off.begin()) - 1;
    rec_r[i] = (int)(rec[i] - off[rec_b[i]]);
  }
  std::vector<double> cnts((size_t)nb * K), ssbs(nb);
  std::vector<unsigned long long> seeds(nb);
  for (int it = 1; it <= niter; ++it) {
    logit_logpi((int)M, K, q, F.data(), th.data(), c.eta_clip, logpi.data(), threads);
    if (any_sup)  // suppressed SNPs: all prior mass on the zero class
      for (int64_t j = 0; j < M; ++j)
        if (sup[j]) {
          double* lp = logpi.data() + (size_t)j * K;
          for (int k = 0; k < K; ++k) lp[k] = c.gam[k] == 0 ? 0.0 : -INFINITY;
        }
    std::fill(cnts.begin(), cnts.end(), 0.0);
    std::fill(ssbs.begin(), ssbs.end(), 0.0);
    for (int b = 0; b < nb; ++b) seeds[b] = rng.block_seed();
    // one sweep along every chain: p by a backward pass, then left to right with l_t + p_t off the data of block t
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
    for (int r = 0; r < (int)ch.runs.size(); ++r) {
      const std::vector<int>& run = ch.runs[r];
      const int nr = (int)run.size();
      for (int i = 0; i < nr; ++i) gamma_of(run[i]);
      std::fill(rgt[run[nr - 1]].begin(), rgt[run[nr - 1]].end(), 0.0);
      for (int i = nr - 2; i >= 0; --i) {
        const int b = run[i], b1 = run[i + 1];
        std::vector<double> y(kact[b1]);
        for (int t = 0; t < kact[b1]; ++t) y[t] = gm[b1][t] + rgt[b1][t];
        cross_mul(ch.H[b], y.data(), kact[b], kact[b1], rgt[b].data());
      }
      std::fill(lft[run[0]].begin(), lft[run[0]].end(), 0.0);
      for (int i = 0; i < nr; ++i) {
        const int b = run[i];
        const Block16& B = P[b];
        for (int t = 0; t < kact[b]; ++t) {
          const double on = lft[b][t] + rgt[b][t], dlt = on - o[b][t];
          if (dlt != 0) { rc[b][t] -= (float)((double)cc[b][t] * sc(b, t) * dlt); o[b][t] = on; }
        }
        const int64_t i0 = off[b];
        gibbs_block16(B.nk, B.ld, kact[b], K, B.Q.data(), c2[b].data(), d[b].data(), rc[b].data(), mb[b].data(),
                      logpi.data() + (size_t)i0 * K, s2, c.gam.data(), prec, rb.data() + i0, cnts.data() + (size_t)b * K,
                      &ssbs[b], phi.data() + (size_t)i0 * K, seeds[b]);
        gamma_of(b);
        if (i + 1 < nr) {
          const int b1 = run[i + 1];
          std::vector<double> y(kact[b]);
          for (int t = 0; t < kact[b]; ++t) y[t] = gm[b][t] + lft[b][t];
          cross_tmul(ch.H[b], y.data(), kact[b], kact[b1], lft[b1].data());
        }
      }
    }
    // anchored single effects, every anchor in turn on the current residual
    const bool keepit = it > burn && (it - burn - 1) % thin == 0;
    if (NA > 0) {
      std::mt19937_64 aeng(rng.block_seed());
      std::uniform_real_distribution<double> U01a(0.0, 1.0);
      std::normal_distribution<double> N01a;
      int nact = 0;
      double sb2 = 0;
      for (int a = 0; a < NA; ++a) {
        if (ag[a] >= 0) {  // take b_a off
          const int b = an.blk[ag[a]], jj = an.row[ag[a]];
          axpy16(P[b].Q.data() + (size_t)jj * P[b].ld, c2[b].data(), rc[b].data(), (float)(-ab[a]), kact[b]);
        }
        const int64_t lo = an.lo[a], Wn = an.hi[a] - an.lo[a];
        std::vector<double> lw(Wn + 1), mu(Wn), vv(Wn);
        const double lpj = std::log(piL / (double)Wn), lp0 = std::log1p(-piL);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (int64_t i = 0; i < Wn; ++i) {
          const int64_t j = lo + i;
          if (any_sup && sup[j]) { lw[i + 1] = -INFINITY; mu[i] = 0; vv[i] = 0; continue; }
          const int b = an.blk[j], jj = an.row[j];
          const double dj = d[b][jj];
          const double xr = (double)dot16(P[b].Q.data() + (size_t)jj * P[b].ld, rc[b].data(), kact[b]);
          vv[i] = 1.0 / (prec * dj + 1.0 / V);
          mu[i] = vv[i] * prec * xr;
          lw[i + 1] = lpj + 0.5 * std::log(vv[i] / V) + 0.5 * mu[i] * mu[i] / vv[i];
        }
        lw[0] = lp0;
        double mx = -INFINITY, sw = 0;
        for (double x : lw) mx = std::max(mx, x);
        for (double& x : lw) { x = std::exp(x - mx); sw += x; }
        double u = U01a(aeng) * sw, acc = 0;
        int64_t pick = Wn - 1;
        for (int64_t i = 0; i <= Wn; ++i) { acc += lw[i]; if (u <= acc) { pick = i - 1; break; } }
        if (pick >= 0) {
          const int64_t j = lo + pick;
          const int b = an.blk[j], jj = an.row[j];
          ab[a] = mu[pick] + std::sqrt(vv[pick]) * N01a(aeng);
          ag[a] = j;
          axpy16(P[b].Q.data() + (size_t)jj * P[b].ld, c2[b].data(), rc[b].data(), (float)ab[a], kact[b]);
          ++nact; sb2 += ab[a] * ab[a];
        } else { ag[a] = -1; ab[a] = 0; }
        if (keepit) {
          if (aalpha[a].empty()) aalpha[a].assign(Wn, 0.0);
          anone[a] += lw[0] / sw;
          for (int64_t i = 0; i < Wn; ++i) {
            const double al = lw[i + 1] / sw;
            lsum[lo + i] += al * mu[i]; lpsum[lo + i] += al; aalpha[a][i] += al;
          }
        }
      }
      // V | b ~ IG(V_a + nact / 2, V_b + sum b^2 / 2); piL | nact ~ Beta(piL_a + nact, piL_b + NA - nact)
      std::gamma_distribution<double> gV(an.V_a + 0.5 * nact, 1.0);
      V = std::max((an.V_b + 0.5 * sb2) / gV(aeng), 1e-12);
      std::gamma_distribution<double> ga(an.piL_a + nact, 1.0), gb(an.piL_b + NA - nact, 1.0);
      const double xa = ga(aeng), xb = gb(aeng);
      piL = std::min(std::max(xa / (xa + xb), 1e-12), 1 - 1e-12);
      out.tr_V.push_back(V); out.tr_piL.push_back(piL); out.tr_nact.push_back(nact);
    }
    double nnz = 0, ssb = 0;
    for (int b = 0; b < nb; ++b) {
      for (int k = 0; k < K; ++k) if (nz[k]) nnz += cnts[(size_t)b * K + k];
      ssb += ssbs[b];
    }
    // sigma^2 and SAEM M-step for theta
    s2 = (ssb + c.nu * s2) / rng.chisq(nnz + c.nu);
    const double a = (it <= burn || first) ? 1.0 : 1.0 / (it - burn + 1);
    first = false;
    const bool slopes_on = it > c.slope_start || has_init;
    const bool in_warm = use_ssl && it <= c.slope_start + c.warm && !has_init;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int64_t j = 0; j < M; ++j) {
      if (any_sup && sup[j]) continue;  // left out of the regression (soft counts stay 0)
      const double* p = phi.data() + (size_t)j * K;
      double up = 0;
      for (int l = K - 1; l >= 1; --l) {
        up += p[l];
        Sg[(size_t)(l - 1) * M + j] = (1 - a) * Sg[(size_t)(l - 1) * M + j] + a * up;
        Fs[(size_t)(l - 1) * M + j] = (1 - a) * Fs[(size_t)(l - 1) * M + j] + a * p[l - 1];
      }
    }
    const bool fused = slopes_on || q == 1;
    if (fused) {
      const bool want = Hc.empty() || it % c.hess_every == 0;
      logit_stats_multi((int)M, q, L, F.data(), th.data(), Sg.data(), Fs.data(), want, c.eta_clip, c.w_floor, c.h_floor,
                        gA.data(), GA.data(), threads);
      if (want) {
        Hc.assign(L, std::vector<double>((size_t)q * q));
        for (int l = 0; l < L; ++l) std::copy(GA.begin() + (size_t)l * q * q, GA.begin() + (size_t)(l + 1) * q * q, Hc[l].begin());
      }
    }
    for (int k = 1; k < K; ++k) {
      SSL* sk = (use_ssl && !in_warm) ? &ssls[k - 1] : nullptr;
      std::vector<double> pk(q);
      for (int a2 = 0; a2 < q; ++a2) pk[a2] = (slopes[a2] && in_warm) ? c.ridge_prec : (a2 == 0 ? c.pen_intercept : 0.0);
      double* tk = th.data() + (size_t)(k - 1) * q;
      if (fused) {
        std::vector<double> t0(tk, tk + q), lam(q, 0.0), G = Hc[k - 1], g(q);
        if (sk) for (int a2 = 1; a2 < q; ++a2) lam[a2] = sk->weight(t0[a2]);
        for (int a2 = 0; a2 < q; ++a2) { G[(size_t)a2 * q + a2] += pk[a2]; g[a2] = gA[(size_t)(k - 1) * q + a2] - pk[a2] * t0[a2]; }
        const std::vector<double> nb2 = cd_quad(q, G, g, t0, lam, c.cd_maxit, c.cd_tol);
        std::copy(nb2.begin(), nb2.end(), tk);
      } else {
        tk[0] = irls_intercept((int)M, Sg.data() + (size_t)(k - 1) * M, Fs.data() + (size_t)(k - 1) * M, tk[0], pk[0], c,
                               threads);
      }
      if (sk && it > c.slope_start) sk->update(std::vector<double>(tk + 1, tk + q));
    }
    // the prior shares of the beta classes are held at pi0 (no update): every sweep draws each SNP's class from prior x
    // likelihood, as for the noise levels
    for (int l = 0; l < L; ++l) th[(size_t)l * q] = th0[l];
    // noise step: residual of this draw on the unscaled data, r_t = (rc / cc) / s_t, then (e, tau2) | r and the new
    // scaling (cc, c2, rc = cc s r, d)
    if (c.noise_every > 0 && it % c.noise_every == 0) {
      std::size_t i = 0;
      for (int b = 0; b < nb; ++b)
        for (int t = 0; t < kact[b]; ++t) {
          if (!(P[b].lambda[t] > c.lam_eps)) continue;
          const double rs = cc[b][t] > 0 ? rc[b][t] / (double)cc[b][t] : 0.0, r = rs / sw[b][t];
          y2[i++] = n * r * r;
        }
      // z_b | r, pi
      std::vector<double> llb((size_t)nb * NC);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
      for (int b = 0; b < nb; ++b)
        for (int k = 0; k < NC; ++k) llb[(size_t)b * NC + k] = plink4r::noise_ll_range(y2, lamv, doff[b], doff[b + 1], ce[k], ct[k]);
      std::vector<int> zold = zb;
      std::vector<double> cnt(NC, 0.0);
      std::uniform_real_distribution<double> U01(0.0, 1.0);
      for (int b = 0; b < nb; ++b) {
        double mx = -INFINITY, sp = 0;
        for (int k = 0; k < NC; ++k) mx = std::max(mx, std::log(pic[k]) + llb[(size_t)b * NC + k]);
        for (int k = 0; k < NC; ++k) { const double v = std::exp(std::log(pic[k]) + llb[(size_t)b * NC + k] - mx); zp[(size_t)b * NC + k] = v; sp += v; }
        double u = U01(neng) * sp, acc = 0;
        int kk = NC - 1;
        for (int k = 0; k < NC; ++k) { zp[(size_t)b * NC + k] /= sp; acc += zp[(size_t)b * NC + k] * sp; if (u <= acc) { kk = k; break; } }
        zb[b] = kk; cnt[kk] += 1;
        eb[b] = ce[kk]; tb[b] = ct[kk];
      }
      // rescale every block to its component (cc, c2, rc = cc s r, d)
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
      for (int b = 0; b < nb; ++b) {
        const Block16& B = P[b];
        bool moved = false;
        for (int t = 0; t < kact[b]; ++t) {
          const float snew = plink4r::eigen_noise_scale(B.lambda[t], eb[b], tb[b]), ratio = snew / sw[b][t];
          if (ratio == 1.0f) continue;
          moved = true;
          cc[b][t] *= ratio;
          c2[b][t] = cc[b][t] * cc[b][t];
          rc[b][t] *= ratio * ratio;
          sw[b][t] = snew;
        }
        if (moved) diag16(B.nk, B.ld, kact[b], B.Q.data(), c2[b].data(), d[b].data());
      }
    }
    out.tr_pi.insert(out.tr_pi.end(), pic.begin(), pic.end());
    double vg = 0;  // gamma' gamma + 2 gamma' l over the chains (l from this sweep)
    for (int b = 0; b < nb; ++b) {
      gamma_of(b);
      for (int t = 0; t < kact[b]; ++t) vg += gm[b][t] * gm[b][t] + 2 * gm[b][t] * lft[b][t];
    }
    out.tr_vg.push_back(vg); out.tr_nnz.push_back(nnz); out.tr_s2.push_back(s2);
    if (!rec.empty() || bh) {
      for (std::size_t i = 0; i < rec.size(); ++i) {
        const int64_t j = rec[i];
        out.rec_beta.push_back(mb[rec_b[i]][rec_r[i]]);
        out.rec_rb.push_back(rb[j]);
        out.rec_pip.push_back(k0 < K ? 1 - phi[(size_t)j * K + k0] : 1.0);
      }
      out.tr_theta.insert(out.tr_theta.end(), th.begin(), th.end());
      if (bh) {
        double bb = 0;
        for (int b = 0; b < nb; ++b)
          for (int r = 0; r < (int)mb[b].size(); ++r) bb += mb[b][r] * (*bh)[off[b] + r];
        out.tr_bb.push_back(bb);
      }
    }
    if (it > burn && (it - burn - 1) % thin == 0) {
      for (int64_t j = 0; j < M; ++j) {
        bsum[j] += rb[j];
        psum[j] += k0 < K ? 1 - phi[(size_t)j * K + k0] : 1.0;
        if (c.class_prob) for (int k = 0; k < K; ++k) csum[(size_t)j * K + k] += phi[(size_t)j * K + k];
      }
      for (std::size_t i = 0; i < zsum.size(); ++i) zsum[i] += zp[i];
      for (int b = 0; b < nb; ++b) { ebsum[b] += eb[b]; tbsum[b] += tb[b]; }
      if (out.res_std.size() != c.resid_idx.size()) {
        out.res_std.assign(c.resid_idx.size(), std::vector<double>());
        out.res_lam.assign(c.resid_idx.size(), std::vector<double>());
        for (std::size_t g = 0; g < c.resid_idx.size(); ++g) {
          const int b = c.resid_idx[g];
          out.res_lam[g].assign(lamv.begin() + doff[b], lamv.begin() + doff[b + 1]);
          out.res_std[g].assign(doff[b + 1] - doff[b], 0.0);
        }
      }
      for (std::size_t g = 0; g < c.resid_idx.size(); ++g) {
        const int b = c.resid_idx[g];
        for (std::size_t i = doff[b]; i < doff[b + 1]; ++i)
          out.res_std[g][i - doff[b]] += y2[i] / (eb[b] + tb[b] / lamv[i]);
      }
      ++nsum;
    }
  }
  {
    double q2 = 0, kk = 0;
    for (int b = 0; b < nb; ++b)
      for (int t = 0; t < kact[b]; ++t) {
        kk += 1;
        if (cc[b][t] > 0) { const double x = rc[b][t] / (double)cc[b][t]; q2 += x * x; }
      }
    out.sigma_eig = n * q2 / std::max(kk, 1.0);
  }
  out.beta.resize(M);
  out.pip.resize(M);
  for (int64_t j = 0; j < M; ++j) { out.beta[j] = bsum[j] / std::max(nsum, 1); out.pip[j] = psum[j] / std::max(nsum, 1); }
  if (NA > 0) {  // the anchored single effects added to the weights
    out.beta_large.resize(M); out.pip_large.resize(M);
    for (int64_t j = 0; j < M; ++j) {
      out.beta_large[j] = lsum[j] / std::max(nsum, 1); out.pip_large[j] = lpsum[j] / std::max(nsum, 1);
      out.beta[j] += out.beta_large[j];
    }
    for (int a = 0; a < NA; ++a) {
      out.anc_pnone.push_back(anone[a] / std::max(nsum, 1));
      int64_t bi = 0;
      for (int64_t i = 1; i < (int64_t)aalpha[a].size(); ++i) if (aalpha[a][i] > aalpha[a][bi]) bi = i;
      out.anc_top.push_back(aalpha[a].empty() ? -1.0 : (double)(an.lo[a] + bi + 1));
      out.anc_toppip.push_back(aalpha[a].empty() ? 0.0 : aalpha[a][bi] / std::max(nsum, 1));
    }
  }
  out.class_prob.resize(csum.size());
  for (std::size_t i = 0; i < csum.size(); ++i) out.class_prob[i] = csum[i] / std::max(nsum, 1);
  out.st.beta_last.resize(M);
  for (int b = 0; b < nb; ++b) std::copy(mb[b].begin(), mb[b].end(), out.st.beta_last.begin() + off[b]);
  out.st.theta = th;
  out.st.s2 = s2;
  out.st.ce = ce; out.st.ct = ct; out.st.pi = pic; out.st.z = zb; out.st.eb = eb; out.st.tb = tb;
  out.st.ag = ag; out.st.ab = ab; out.st.V = V; out.st.piL = piL;
  const double ns = std::max(nsum, 1);
  for (int k = 0; k < NC; ++k) {
    out.ce_mean.push_back(ce[k]);
    out.ct_mean.push_back(ct[k]);
    out.pi_mean.push_back(pic[k]);
  }
  for (auto& v : out.res_std) for (double& x : v) x /= std::max(nsum, 1);
  out.zprob.resize(zsum.size());
  for (std::size_t i = 0; i < zsum.size(); ++i) out.zprob[i] = zsum[i] / ns;
  for (int b = 0; b < nb; ++b) { out.eb_mean.push_back(ebsum[b] / ns); out.tb_mean.push_back(tbsum[b] / ns); }
  for (auto& x : ssls) { out.st.ssl_l1.push_back(x.l1); out.st.ssl_th.push_back(x.th); }
  return out;
}

// ---------------------------------------------------------------- panel-level helpers (fast_chain.py)

// w_b = c * (Q' b_b) / lambda (lambda <= 1e-8 -> 0), Q' b in float32
std::vector<std::vector<double>> wfull(const std::vector<Block16>& P, const std::vector<int64_t>& off,
                                       const std::vector<double>& bh, double lam_eps, int threads) {
  const int nb = (int)P.size();
  std::vector<std::vector<double>> W(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
  for (int b = 0; b < nb; ++b) {
    const Block16& B = P[b];
    std::vector<float> acc(B.ld, 0.f);
    for (int j = 0; j < B.nk; ++j) {
      const float x = (float)bh[off[b] + j];
      const int16_t* qj = B.Q.data() + (size_t)j * B.ld;
      for (int t = 0; t < B.ld; ++t) acc[t] += (float)qj[t] * x;
    }
    W[b].resize(B.ld);
    for (int t = 0; t < B.ld; ++t) W[b][t] = B.lambda[t] > lam_eps ? (double)B.c[t] * acc[t] / B.lambda[t] : 0.0;
  }
  return W;
}

// beta' R beta on the full stored panel = sum_b ||X_b' beta_b||^2
double prs_var(const std::vector<Block16>& P, const std::vector<int64_t>& off, const std::vector<double>& beta,
               int threads) {
  const int nb = (int)P.size();
  double tot = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : tot) num_threads(threads)
#endif
  for (int b = 0; b < nb; ++b) {
    const Block16& B = P[b];
    std::vector<float> acc(B.ld, 0.f);
    for (int j = 0; j < B.nk; ++j) {
      const float x = (float)beta[off[b] + j];
      if (x == 0.f) continue;
      const int16_t* qj = B.Q.data() + (size_t)j * B.ld;
      for (int t = 0; t < B.ld; ++t) acc[t] += (float)qj[t] * x;
    }
    double s = 0;
    for (int t = 0; t < B.ld; ++t) { const double v = (double)B.c[t] * acc[t]; s += v * v; }
    tot += s;
  }
  return tot;
}

// eigen components kept at cutoff cut: all stored when cut >= file cutoff, else the fewest leading ones with
// cumsum(lambda) >= cut * sumLambda
std::vector<int> kcut(const std::vector<Block16>& P, double cut) {
  std::vector<int> k(P.size());
  for (std::size_t b = 0; b < P.size(); ++b) {
    const Block16& B = P[b];
    if (cut >= B.file_cut - 1e-9) { k[b] = B.ld; continue; }
    double cum = 0;
    int i = 0;
    for (; i < B.ld; ++i) { cum += B.lambda[i]; if (cum >= cut * B.sum_lambda) break; }
    k[b] = std::min(B.ld, i + 1);
  }
  return k;
}

// niter x ncol matrix from an iteration-major vector
Rcpp::NumericMatrix rec_mat(const std::vector<double>& v, int niter, int ncol) {
  Rcpp::NumericMatrix m(niter, ncol);
  if ((int64_t)v.size() != (int64_t)niter * ncol) return Rcpp::NumericMatrix(0, ncol);
  for (int i = 0; i < niter; ++i)
    for (int j = 0; j < ncol; ++j) m(i, j) = v[(size_t)i * ncol + j];
  return m;
}

Ctl read_ctl(const Rcpp::List& x) {
  Ctl c;
  c.gam = Rcpp::as<std::vector<double>>(x["gam"]);
  c.pi0 = Rcpp::as<std::vector<double>>(x["pi0"]);
  c.e_grid = Rcpp::as<std::vector<double>>(x["e_grid"]);
  c.tau2_grid = Rcpp::as<std::vector<double>>(x["tau2_grid"]);
  c.tau2_weights = Rcpp::as<std::vector<double>>(x["tau2_weights"]);
  c.weights = Rcpp::as<std::vector<double>>(x["weights"]);
  c.noise_every = Rcpp::as<int>(x["noise_every"]);
  c.e_floor = Rcpp::as<double>(x["e_floor"]);
  c.noise_seed = (unsigned long long)Rcpp::as<double>(x["noise_seed"]);
  c.class_prob = Rcpp::as<bool>(x["class_prob"]);

  if (c.e_grid.empty() || c.weights.size() != c.e_grid.size()) Rcpp::stop("weights: one value per e_grid entry");
  for (double e : c.e_grid) if (!(e >= c.e_floor)) Rcpp::stop("e_grid entries must be >= e_floor");
  if (c.tau2_grid.empty() || c.tau2_weights.size() != c.tau2_grid.size()) Rcpp::stop("tau2_weights: one value per tau2_grid entry");
  for (double t : c.tau2_grid) if (!(t >= 0)) Rcpp::stop("tau2_grid entries must be >= 0");
  for (double a : c.tau2_weights) if (!(a > 0)) Rcpp::stop("tau2_weights must be positive");
  for (double a : c.weights) if (!(a > 0)) Rcpp::stop("weights must be positive");
  c.het_floor = Rcpp::as<double>(x["het_floor"]);
  c.lam_eps = Rcpp::as<double>(x["lam_eps"]);
  c.vg_floor = Rcpp::as<double>(x["vg_floor"]);
  c.ridge_prec = Rcpp::as<double>(x["ridge_prec"]);
  c.ssl_ratio = Rcpp::as<double>(x["ssl_ratio"]);
  c.ssl_l1 = Rcpp::as<double>(x["ssl_l1"]);
  c.nu = Rcpp::as<double>(x["nu"]);
  c.eta_clip = Rcpp::as<double>(x["eta_clip"]);
  c.w_floor = Rcpp::as<double>(x["w_floor"]);
  c.h_floor = Rcpp::as<double>(x["h_floor"]);
  c.pen_intercept = Rcpp::as<double>(x["pen_intercept"]);
  c.cd_tol = Rcpp::as<double>(x["cd_tol"]);
  c.irls_tol = Rcpp::as<double>(x["irls_tol"]);
  c.warm = Rcpp::as<int>(x["warm"]);
  c.newton_steps = Rcpp::as<int>(x["newton_steps"]);
  c.hess_every = Rcpp::as<int>(x["hess_every"]);
  c.slope_start = Rcpp::as<int>(x["slope_start"]);
  c.cd_maxit = Rcpp::as<int>(x["cd_maxit"]);
  Rcpp::NumericMatrix sb = x["ssl_beta"];
  for (int i = 0; i < sb.nrow(); ++i) { c.ssl_a.push_back(sb(i, 0)); c.ssl_b.push_back(sb(i, 1)); }
  Rcpp::NumericVector sg = x["ssl_gamma"];
  c.ssl_gs = sg[0]; c.ssl_gr = sg[1];
  Rcpp::NumericVector sr = x["ssl_th_range"];
  c.ssl_th_lo = sr[0]; c.ssl_th_hi = sr[1];
  if (c.gam.size() < 2 || c.gam.size() != c.pi0.size()) Rcpp::stop("gam and pi0 must have the same length >= 2");
  return c;
}

}  // namespace

// SBayesRC pipeline of fast_chain.py with the noise mixture over blocks (see the top of the file). blocks / keep: panel blocks and their 0-based eigen rows with data; z, n: z-score
// and sample size per kept SNP (blocks concatenated): bhat = z / sqrt(n + z^2) (summarystat_impute BETA), N = median n;
// af: effect-allele frequency; A: kept SNPs x C annotation matrix (C may be 0); bin_file: LD-bin list ("" = no
// suppression), bin_start: first panel row of each block in it, n_panel: panel SNPs; control: sbayesrc_control();
// replay: NULL, or list(normal, seed (character), chisq) of recorded draws (validation against the original only).
// [[Rcpp::export]]
Rcpp::List sbayesrc_anchor_cpp(const std::vector<std::string>& files, const std::vector<std::string>& cross, Rcpp::IntegerVector blocks, Rcpp::List keep, Rcpp::NumericVector z,
                        Rcpp::IntegerVector chr,
                        Rcpp::NumericVector n, Rcpp::NumericVector af, Rcpp::NumericMatrix A, const std::string& bin_file,
                        Rcpp::NumericVector bin_start, double n_panel, Rcpp::List control,
                        Rcpp::Nullable<Rcpp::List> replay, int threads) {
  const int T = plink4r::resolve_threads(threads);
  Ctl c = read_ctl(control);
  const std::vector<double> cutoffs = Rcpp::as<std::vector<double>>(control["cutoffs"]);
  const int chain_iter = Rcpp::as<int>(control["chain_iter"]), chain_burn = Rcpp::as<int>(control["chain_burn"]);
  const int main_iter = Rcpp::as<int>(control["main_iter"]), main_burn = Rcpp::as<int>(control["main_burn"]);
  const int main_thin = Rcpp::as<int>(control["main_thin"]);
  const std::vector<int> rec1 = Rcpp::as<std::vector<int>>(control["record"]);
  const double train_frac = Rcpp::as<double>(control["train_frac"]), rel_r_min = Rcpp::as<double>(control["rel_r_min"]);
  const int nb = blocks.size();
  for (int id : Rcpp::as<std::vector<int>>(control["resid_blocks"]))
    for (int b = 0; b < nb; ++b) if (blocks[b] == id) c.resid_idx.push_back(b);
  if (keep.size() != nb) Rcpp::stop("blocks and keep differ in length");
  std::vector<std::vector<int>> kv(nb);
  std::vector<int64_t> off(nb + 1, 0);
  for (int b = 0; b < nb; ++b) { kv[b] = Rcpp::as<std::vector<int>>(keep[b]); off[b + 1] = off[b] + (int64_t)kv[b].size(); }
  const int64_t M = off[nb];
  if (z.size() != M || n.size() != M || af.size() != M || A.nrow() != M)
    Rcpp::stop("z, n, af and A must have one row per kept SNP");
  if (!bin_file.empty() && bin_start.size() != nb) Rcpp::stop("bin_start needs one value per block");
  std::vector<double> bh(M), nn(n.begin(), n.end());
  for (int64_t j = 0; j < M; ++j) bh[j] = z[j] / std::sqrt(n[j] + z[j] * z[j]);
  std::nth_element(nn.begin(), nn.begin() + M / 2, nn.end());
  double N = nn[M / 2];
  if (M % 2 == 0) N = (N + *std::max_element(nn.begin(), nn.begin() + M / 2)) / 2;
  const int q = 1 + A.ncol();
  std::vector<double> F((size_t)M * q);
  for (int64_t j = 0; j < M; ++j) {
    F[(size_t)j * q] = 1.0;
    for (int a = 1; a < q; ++a) F[(size_t)j * q + a] = A(j, a - 1);
  }
  std::unique_ptr<Rng> rng;
  if (replay.isNotNull()) {
    Rcpp::List rp(replay);
    RngReplay* r = new RngReplay();
    r->nrm = Rcpp::as<std::vector<double>>(rp["normal"]);
    r->chi = Rcpp::as<std::vector<double>>(rp["chisq"]);
    for (const std::string& s : Rcpp::as<std::vector<std::string>>(rp["seed"])) r->sd.push_back(std::stoull(s));
    rng.reset(r);
  } else {
    rng.reset(new RngStd((unsigned long long)Rcpp::as<double>(control["pseudo_seed"]),
                         (unsigned long long)Rcpp::as<double>(control["seed"])));
  }
  try {
    // panel
    std::vector<Block16> P(nb);
    std::vector<std::string> err(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
#endif
    for (int b = 0; b < nb; ++b) {
      try { P[b] = plink4r::read_block16(files[b], kv[b]); }
      catch (const std::exception& e) { err[b] = e.what(); }
    }
    for (int b = 0; b < nb; ++b) if (!err[b].empty()) Rcpp::stop("block %d: %s", blocks[b], err[b].c_str());
    // chain: H of fitted blocks b, b + 1 where cross[b] names a file; runs between the missing links
    if ((int)cross.size() != nb) Rcpp::stop("cross needs one entry per block (the H file to the next block, or \"\")");
    Chain ch;
    ch.H.resize(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
#endif
    for (int b = 0; b < nb - 1; ++b) {
      if (cross[b].empty()) continue;
      try {
        ch.H[b] = read_cross(cross[b], blocks[b], blocks[b + 1]);
        if (ch.H[b].ka < P[b].ld || ch.H[b].kb < P[b + 1].ld) throw std::runtime_error("H smaller than the eigen blocks: " + cross[b]);
      } catch (const std::exception& e) { err[b] = e.what(); }
    }
    for (int b = 0; b < nb; ++b) if (!err[b].empty()) Rcpp::stop("block %d: %s", blocks[b], err[b].c_str());
    for (int b = 0; b < nb; ++b) {
      if (b == 0 || ch.H[b - 1].ka == 0) ch.runs.emplace_back();
      ch.runs.back().push_back(b);
    }
    // anchors: |z| >= anchor_z, greedy by |z|, at least anchor_sep SNPs from a chosen anchor of the same chromosome; window of
    // anchor_window SNPs around each (inside its chromosome)
    if (chr.size() != M) Rcpp::stop("chr needs one value per kept SNP");
    Anchors an;
    {
      const double zt = Rcpp::as<double>(control["anchor_z"]);
      const int64_t Wd = (int64_t)Rcpp::as<double>(control["anchor_window"]), sep = (int64_t)Rcpp::as<double>(control["anchor_sep"]);
      an.piL_a = Rcpp::as<double>(control["piL_a"]); an.piL_b = Rcpp::as<double>(control["piL_b"]);
      an.V_a = Rcpp::as<double>(control["V_a"]); an.V_b = Rcpp::as<double>(control["V_b"]);
      an.piL0 = Rcpp::as<double>(control["piL_start"]);
      const double V0 = Rcpp::as<double>(control["V_start"]);
      if (!(Wd >= 1) || !(sep >= 0) || !(an.piL0 > 0 && an.piL0 < 1) || !(an.piL_a > 0 && an.piL_b > 0) || !(an.V_a > 0) || !(an.V_b >= 0))
        Rcpp::stop("anchor settings: window >= 1, sep >= 0, piL_start in (0, 1), piL_a, piL_b, V_a > 0, V_b >= 0");
      an.blk.resize(M); an.row.resize(M);
      for (int b = 0; b < nb; ++b) for (int64_t j = off[b]; j < off[b + 1]; ++j) { an.blk[j] = b; an.row[j] = (int)(j - off[b]); }
      std::vector<int64_t> cs(M), ce(M);  // first and one-past-last SNP of each SNP's chromosome
      for (int64_t j = 0; j < M; ) {
        int64_t e = j;
        while (e < M && chr[e] == chr[j]) ++e;
        for (int64_t i = j; i < e; ++i) { cs[i] = j; ce[i] = e; }
        j = e;
      }
      std::vector<int64_t> cand;
      for (int64_t j = 0; j < M; ++j) if (std::fabs(z[j]) >= zt) cand.push_back(j);
      std::sort(cand.begin(), cand.end(), [&](int64_t x, int64_t y) { return std::fabs(z[x]) > std::fabs(z[y]); });
      std::vector<int64_t> chosen;  // kept sorted
      for (int64_t j : cand) {
        auto itp = std::lower_bound(chosen.begin(), chosen.end(), j);
        bool ok = true;
        if (itp != chosen.end() && chr[*itp] == chr[j] && *itp - j < sep) ok = false;
        if (itp != chosen.begin() && chr[*(itp - 1)] == chr[j] && j - *(itp - 1) < sep) ok = false;
        if (!ok) continue;
        chosen.insert(itp, j);
        int64_t lo = std::max(cs[j], j - Wd / 2), hi = std::min(ce[j], lo + Wd);
        lo = std::max(cs[j], hi - Wd);
        an.pos.push_back(j); an.lo.push_back(lo); an.hi.push_back(hi);
      }
      double vb = 0;
      for (int64_t j : an.pos) vb += bh[j] * bh[j];
      an.V0 = V0 > 0 ? V0 : (an.pos.empty() ? 1e-4 : vb / an.pos.size());  // default: mean squared marginal effect of the anchors
    }
    // LD-bin suppression: annotated = any nonzero binary (0/1) annotation column
    std::vector<char> sup;
    int64_t n_bins = 0;
    std::vector<int> bincol;
    for (int a = 0; a < A.ncol(); ++a) {
      bool bin01 = true;
      for (int64_t j = 0; j < M && bin01; ++j) bin01 = A(j, a) == 0 || A(j, a) == 1;
      if (bin01) bincol.push_back(a);
    }
    if (!bin_file.empty() && !bincol.empty()) {
      const std::vector<int> bid = plink4r::read_bins16(
          bin_file, (int64_t)n_panel, std::vector<int64_t>(bin_start.begin(), bin_start.end()), kv);
      std::vector<char> ann(M, 0);
      for (int64_t j = 0; j < M; ++j)
        for (int a : bincol) if (A(j, a) != 0) { ann[j] = 1; break; }
      sup.assign(M, 0);
      for (int b = 0; b < nb; ++b) {
        const int m = (int)(off[b + 1] - off[b]);
        plink4r::bin_suppress(m, bid.data() + off[b], ann.data() + off[b], sup.data() + off[b]);
        int mx = 0;
        for (int j = 0; j < m; ++j) mx = std::max(mx, bid[off[b] + j] + 1);
        n_bins += mx;
      }
    }
    // pseudo summaries (SBayesRC pseudoSuma): bt = X z per block, z ~ N(0, I_k) on the stored panel
    const double n_t = std::nearbyint(train_frac * N), n_v = N - n_t;
    std::vector<double> bt(M);
    for (int b = 0; b < nb; ++b) {
      const Block16& B = P[b];
      std::vector<float> v(B.ld);
      for (int t = 0; t < B.ld; ++t) v[t] = B.c[t] * (float)rng->normal();
      for (int j = 0; j < B.nk; ++j) {
        const int16_t* qj = B.Q.data() + (size_t)j * B.ld;
        float s = 0.f;
        for (int t = 0; t < B.ld; ++t) s += (float)qj[t] * v[t];
        bt[off[b] + j] = s;
      }
    }
    std::vector<double> bh_t(M), bh_v(M);
    const double sc = std::sqrt(1 / n_t - 1 / N);
    for (int64_t j = 0; j < M; ++j) { bh_t[j] = bh[j] + sc * bt[j]; bh_v[j] = (bh[j] * N - bh_t[j] * n_t) / n_v; }
    const std::vector<std::vector<double>> W_t = wfull(P, off, bh_t, c.lam_eps, T), W = wfull(P, off, bh, c.lam_eps, T);
    // warm-start chain over the cutoffs on the pseudo training data
    std::vector<double> ch_cut, ch_r, ch_r2, ch_sec;
    std::vector<int> ch_k;
    std::vector<FitState> states;
    states.reserve(cutoffs.size());
    const FitState* init = nullptr;
    for (double cut : cutoffs) {
      const auto t0 = std::chrono::steady_clock::now();
      const std::vector<int> ks = kcut(P, cut);
      FitOut r = fit(P, off, ks, ch, an, W_t, n_t, F, q, chain_iter, chain_burn, init, sup, c, *rng, T, 1,
                     std::vector<int64_t>(), nullptr);
      double bv = 0, bb = 0;
      for (int64_t j = 0; j < M; ++j) { bv += r.beta[j] * bh_v[j]; bb += r.beta[j] * r.beta[j]; }
      states.push_back(r.st);
      init = &states.back();
      int ktot = 0;
      for (int k : ks) ktot += k;
      ch_cut.push_back(cut); ch_k.push_back(ktot); ch_r.push_back(bv / std::sqrt(prs_var_chain(P, off, r.beta, ch, T)));
      ch_r2.push_back(bv / std::sqrt(bb));
      ch_sec.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      Rcpp::checkUserInterrupt();
    }
    // SBayesRC rule: base = the largest cutoff; take the best rel_r = |r / r_base| over r > 0 when it exceeds rel_r_min,
    // or when the base r is negative
    const int nc = (int)cutoffs.size();
    const int ib = (int)(std::max_element(cutoffs.begin(), cutoffs.end()) - cutoffs.begin());
    const double r0 = ch_r[ib];
    std::vector<double> rel(nc);
    int best = -1;
    for (int i = 0; i < nc; ++i) {
      rel[i] = std::fabs(ch_r[i] / r0);
      if (ch_r[i] > 0 && (best < 0 || rel[i] > rel[best])) best = i;
    }
    int ich = ib;
    if (best >= 0 && (rel[best] > rel_r_min || (best != ib && r0 < 0))) ich = best;
    Rcpp::DataFrame chain = Rcpp::DataFrame::create(Rcpp::_["cut"] = ch_cut, Rcpp::_["k_total"] = ch_k,
                                                    Rcpp::_["r"] = ch_r, Rcpp::_["r_sbrc_norm"] = ch_r2,
                                                    Rcpp::_["rel_r"] = rel, Rcpp::_["seconds"] = ch_sec);
    const double cmin = *std::min_element(cutoffs.begin(), cutoffs.end());
    if (best < 0) Rcpp::stop("all chain correlations are negative");
    if (cutoffs[ich] == cmin && nc > 1)
      Rcpp::stop("chosen cutoff = smallest step %g (SBayesRC rule): widen the cutoff grid", cmin);
    // main fit on the full data at the chosen cutoff, warm from that level
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int64_t> rec;
    for (int i : rec1) {
      if (i < 1 || i > M) Rcpp::stop("record: index outside the fitted SNPs");
      rec.push_back(i - 1);
    }
    FitOut r = fit(P, off, kcut(P, cutoffs[ich]), ch, an, W, N, F, q, main_iter, main_burn, &states[ich], sup, c, *rng, T,
                   main_thin, rec, &bh);
    const double main_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    Rcpp::NumericVector beta(M), bstd(M);
    for (int64_t j = 0; j < M; ++j) {
      const double p = af[j];
      bstd[j] = r.beta[j];
      beta[j] = r.beta[j] / std::sqrt(std::max(2 * p * (1 - p), c.het_floor));
    }
    double nnz = 0;
    for (int i = main_burn; i < (int)r.tr_nnz.size(); ++i) nnz += r.tr_nnz[i];
    nnz /= std::max(1, (int)r.tr_nnz.size() - main_burn);
    Rcpp::NumericMatrix theta(c.gam.size() - 1, q);
    for (int l = 0; l < theta.nrow(); ++l) for (int a = 0; a < q; ++a) theta(l, a) = r.st.theta[(size_t)l * q + a];
    return Rcpp::List::create(
        Rcpp::_["BETA"] = beta, Rcpp::_["BETA_STD"] = bstd, Rcpp::_["PIP"] = r.pip, Rcpp::_["chain"] = chain,
        Rcpp::_["cutoff"] = cutoffs[ich], Rcpp::_["theta"] = theta, Rcpp::_["sigma2"] = r.st.s2,
        Rcpp::_["sigma_eig"] = r.sigma_eig, Rcpp::_["comp_e"] = r.ce_mean, Rcpp::_["comp_tau2"] = r.ct_mean,
        Rcpp::_["comp_pi"] = r.pi_mean, Rcpp::_["block_e"] = r.eb_mean,
        Rcpp::_["BETA_LARGE"] = r.beta_large, Rcpp::_["PIP_LARGE"] = r.pip_large,
        Rcpp::_["anchors"] = Rcpp::DataFrame::create(Rcpp::_["anchor"] = Rcpp::NumericVector(an.pos.begin(), an.pos.end()) + 1,
                                                     Rcpp::_["lo"] = Rcpp::NumericVector(an.lo.begin(), an.lo.end()) + 1,
                                                     Rcpp::_["hi"] = Rcpp::NumericVector(an.hi.begin(), an.hi.end()),
                                                     Rcpp::_["p_none"] = r.anc_pnone, Rcpp::_["top"] = r.anc_top,
                                                     Rcpp::_["top_alpha"] = r.anc_toppip),
        Rcpp::_["trace_anchor"] = Rcpp::DataFrame::create(Rcpp::_["V"] = r.tr_V, Rcpp::_["piL"] = r.tr_piL, Rcpp::_["n_active"] = r.tr_nact), Rcpp::_["block_tau2"] = r.tb_mean, Rcpp::_["vg_beta"] = prs_var_chain(P, off, r.beta, ch, T),
        Rcpp::_["class_prob"] = r.class_prob.empty() ? Rcpp::NumericMatrix(0, 0) : rec_mat(r.class_prob, (int)M, (int)c.gam.size()),
        Rcpp::_["block_prob"] = rec_mat(r.zprob, nb, (int)r.ce_mean.size()),
        Rcpp::_["resid"] = [&]() {
          Rcpp::List L(c.resid_idx.size());
          for (std::size_t g = 0; g < c.resid_idx.size(); ++g)
            L[g] = Rcpp::DataFrame::create(Rcpp::_["block"] = blocks[c.resid_idx[g]], Rcpp::_["lambda"] = r.res_lam[g],
                                           Rcpp::_["std_resid2"] = r.res_std[g]);
          return L;
        }(),
        Rcpp::_["trace_pi"] = rec_mat(r.tr_pi, main_iter, (int)r.ce_mean.size()),
        Rcpp::_["nnz"] = nnz, Rcpp::_["main_seconds"] = main_sec, Rcpp::_["n_bins"] = (double)n_bins,
        Rcpp::_["suppressed"] = Rcpp::LogicalVector(sup.begin(), sup.end()),
        Rcpp::_["trace"] = Rcpp::DataFrame::create(Rcpp::_["vg"] = r.tr_vg, Rcpp::_["nnz"] = r.tr_nnz,
                                                   Rcpp::_["sigma2"] = r.tr_s2, Rcpp::_["beta_bhat"] = r.tr_bb),
        Rcpp::_["record"] = Rcpp::List::create(
            Rcpp::_["beta"] = rec_mat(r.rec_beta, main_iter, (int)rec.size()),
            Rcpp::_["rb"] = rec_mat(r.rec_rb, main_iter, (int)rec.size()),
            Rcpp::_["pip"] = rec_mat(r.rec_pip, main_iter, (int)rec.size()),
            Rcpp::_["theta"] = rec_mat(r.tr_theta, main_iter, (int)(theta.nrow() * q))));
  } catch (const std::exception& e) {
    Rcpp::stop(e.what());
  }
}
