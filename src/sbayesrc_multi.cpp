// SBayesRC on the eigen LD for several traits at once (top layer; a copy of sbayesrc.cpp): one panel load, and in the
// Gibbs sweep every int16 LD row q_j of a block is read once for all traits of a fit (gibbs_block16_multi), the traits
// otherwise independent. Each trait keeps its own random streams (RngStd(pseudo_seed, seed), as a single-trait run), its
// own pseudo summaries, cutoff chain, chosen cutoff and state, so a trait's result equals sbayesrc() on that trait alone
// (up to the order of floating-point sums in the threaded annotation M-step). The main fits are grouped by chosen cutoff.
// The single-trait description follows.
// Ported from fastSBayesRC (Yihe Yang; sbrc_mc.py, sbrc_vi.py, fast_chain.py, kernel.cpp, 2026-11-10/11).
//
// Model (SBayesRC, Zheng et al. 2024): per LD block w = X' beta + e, X = U Lambda^{1/2} = Q diag(c) (int16 rows),
// w = Lambda^{-1} X' bhat, e ~ N(0, I / n); beta_j ~ sum_k pi_jk N(0, gam_k sigma^2), gam_0 = 0. Annotations enter the
// prior weights through the nested logistic structure P(delta_j >= k | delta_j >= k-1) = logistic(f_j' theta_k),
// f_j = (1, A_j), with the adaptive spike-and-slab lasso on the slopes (lam0 = ratio lam1).
// Fit (sbrc_mc.fit): per iteration one Gibbs sweep per block (blocks in parallel; Rao-Blackwell means kept), the
// residual variance per block as SBayesRC's sSamVe = "allMixVe" (SBayesRC.cpp: a block with sum beta_j^2 / beta' R_b beta
// > resam_thresh draws vare_b ~ (n ||w_b - X_b' beta||^2 + nue scalee) / chi^2_{k_b + nue}, scalee = (nue - 2) / nue ve,
// kept when vare_b / ve > ve_keep, else ve; samve = "fixVe": ve everywhere), sigma^2
// from its scaled inverse chi^2, theta by stochastic-approximation EM on the soft counts (Newton / coordinate descent
// with soft thresholding on the q x q quadratic model; Hessian refreshed every hess_every iterations).
// Pipeline (fast_chain.py): SBayesRC pseudo training / validation summaries, warm-start chain over eigen cutoffs,
// SBayesRC rule for the cutoff, main fit on the full data warm from the chosen level.
// LD-bin suppression (ld_bins.h): bins from the panel's LD-bin list (ld_dir/ldbin<r2>.bin). Inside a bin with an
// annotated member (any nonzero binary 0/1 annotation column), SNPs without annotation get delta = 0 (no prior mass on
// the nonzero classes) in every fit and are left out of the theta regression.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "eigen_int16.h"
#include "ld_bins.h"
#include "resources.h"

using plink4r::Block16;

namespace {

// ---------------------------------------------------------------- random numbers
// Own streams (mt19937_64).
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

// One Gibbs sweep of one block for T traits: each SNP row q_j is read once; per trait t the update of the single-trait
// sweep (sample delta_j ~ phi_j and beta_j | delta_j, residual updated with the sampled beta, rc = c * r scaled), with
// the trait's own engine seeded by seeds[t], in the same order of random draws as a single-trait sweep; rb gets the
// Rao-Blackwell mean, phi the class probabilities, cnt the class counts, ssb += sum beta^2 / gam.
struct TraitBlock {  // per-trait pointers into one block
  float* rc; double* mb; const double* logpi; double s2, prec; double* rb; double* cnt; double* ssb; double* phi;
  unsigned long long seed;
};

void gibbs_block16_multi(int m, int ld, int k, int K, const int16_t* Q, const float* c2, const double* d,
                         std::vector<TraitBlock>& tb, const double* gam) {
  const int T = (int)tb.size();
  std::vector<std::mt19937_64> eng;
  eng.reserve(T);
  for (int t = 0; t < T; ++t) eng.emplace_back(tb[t].seed);
  // one normal distribution per trait: std::normal_distribution keeps the second value of each pair it generates, so a
  // shared one would hand one trait's draw to the next
  std::vector<std::normal_distribution<double>> N01(T);
  std::uniform_real_distribution<double> U01(0.0, 1.0);
  std::vector<double> lw(K), mu(K), v(K);
  for (int j = 0; j < m; j++) {
    const int16_t* q = Q + (size_t)j * ld;
    const double dj = d[j];
    for (int t = 0; t < T; ++t) {
      TraitBlock& x = tb[t];
      const double xr = (double)dot16(q, x.rc, k) + dj * x.mb[j];
      const double* lp = x.logpi + (size_t)j * K;
      double mx = -INFINITY;
      for (int c = 0; c < K; c++) {
        if (gam[c] == 0) { lw[c] = lp[c]; mu[c] = 0; v[c] = 0; }
        else {
          const double g = gam[c] * x.s2;
          v[c] = 1.0 / (x.prec * dj + 1.0 / g);
          mu[c] = v[c] * x.prec * xr;
          lw[c] = lp[c] + 0.5 * std::log(v[c] / g) + 0.5 * mu[c] * mu[c] / v[c];
        }
        mx = std::max(mx, lw[c]);
      }
      double sw = 0;
      for (int c = 0; c < K; c++) { lw[c] = std::exp(lw[c] - mx); sw += lw[c]; }
      double u = U01(eng[t]) * sw, acc = 0, rbm = 0;
      int cs = K - 1;
      for (int c = 0; c < K; c++) { rbm += lw[c] / sw * mu[c]; x.phi[(size_t)j * K + c] = lw[c] / sw; }
      for (int c = 0; c < K; c++) { acc += lw[c]; if (u <= acc) { cs = c; break; } }
      const double bnew = gam[cs] == 0 ? 0.0 : mu[cs] + std::sqrt(v[cs]) * N01[t](eng[t]);
      x.rb[j] = rbm;
      x.cnt[cs] += 1;
      if (gam[cs] > 0) x.ssb[0] += bnew * bnew / gam[cs];
      const double dm = bnew - x.mb[j];
      if (dm != 0) { axpy16(q, c2, x.rc, (float)dm, k); x.mb[j] = bnew; }
    }
  }
}

// ---------------------------------------------------------------- annotation prior (logistic nested structure)

struct Ctl {
  std::vector<double> gam, pi0;
  std::string samve;              // "allMixVe" (SBayesRC's default) or "fixVe"
  double resam_thresh, nue, ve_keep, ve_eps;  // allMixVe: ratio threshold, prior df, acceptance ratio, small-variance floor
  double ve, het_floor, lam_eps, vg_floor, ridge_prec, ssl_ratio, ssl_l1, nu, eta_clip, w_floor, h_floor, pen_intercept, cd_tol, irls_tol;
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
};

struct FitOut {
  std::vector<double> beta;  // Rao-Blackwell posterior mean after burn-in
  std::vector<double> pip;   // Rao-Blackwell posterior inclusion probability (1 - phi of the zero class) after burn-in
  // per-iteration record (main fit only): rec_* are niter x nrec (iteration-major) for the recorded SNPs: sampled beta,
  // Rao-Blackwell mean, 1 - phi of the zero class; tr_theta niter x (L q); tr_bb = beta' bhat of the sampled beta
  std::vector<double> rec_beta, rec_rb, rec_pip, tr_theta, tr_bb;
  FitState st;
  std::vector<double> tr_vg, tr_nnz, tr_s2;
  double sigma_eig = 0;  // n sum_b ||w_b - X_b' beta||^2 / vare_b / sum k at the last draw (about 1 when its noise holds)
  std::vector<double> tr_vare;  // mean vare_b per iteration
  double vare_mean = 0, vare_frac = 0;  // after burn-in: mean vare_b, share of blocks with a drawn vare_b
  // per block after burn-in: mean vare_b, share of iterations with a drawn vare_b (triggered and kept), share triggered
  // (sum beta^2 / beta' R_b beta > resam_thresh), mean of that ratio, mean beta' R_b beta, mean sum beta^2
  std::vector<double> b_vare, b_drawn, b_trig, b_ratio, b_vg, b_ssq;
};

// One trait of a multi-trait fit: the state and the steps of sbayesrc.cpp's fit() around the shared sweep (pre: the
// prior weights and the block seeds of this iteration; post: allMixVe, sigma^2, the SAEM M-step of theta, traces).
struct TraitFit {
  const std::vector<Block16>& P;
  const std::vector<int64_t>& off;
  const std::vector<int>& kact;
  const std::vector<std::vector<double>>& W;
  const double n;
  const std::vector<double>& F;
  const int q, niter, burn, thin;
  const FitState* init;
  const std::vector<char>& sup;
  const Ctl& c;
  Rng& rng;
  const int threads;
  const std::vector<int64_t>& rec;
  const std::vector<double>* bh;
  const std::vector<std::vector<float>>& cc;
  int nb; int64_t M; bool any_sup; int K, L;
  std::vector<bool> nz, slopes; bool use_ssl; std::vector<SSL> ssls; std::vector<double> th;
  double prec; std::vector<double> vare, precb; bool allmix; double scalee, vsum = 0, fsum = 0, s2;
  std::vector<double> bv, bd, bt, br, bg, bs;  // per-block sums after burn-in (see FitOut)
  bool has_init;
  std::vector<std::vector<float>> rc; std::vector<std::vector<double>> mb;
  std::vector<double> logpi, phi, rb, bsum, psum; int k0;
  std::vector<double> Sg, Fs, gA, GA; std::vector<std::vector<double>> Hc;
  int nsum = 0; bool first = true; FitOut out;
  std::vector<int> rec_b, rec_r; std::vector<double> cnts, ssbs; std::vector<unsigned long long> seeds;

  TraitFit(const std::vector<Block16>& P_, const std::vector<int64_t>& off_, const std::vector<int>& kact_,
           const std::vector<std::vector<double>>& W_, double n_, const std::vector<double>& F_, int q_, int niter_,
           int burn_, const FitState* init_, const std::vector<char>& sup_, const Ctl& c_, Rng& rng_, int threads_,
           int thin_, const std::vector<int64_t>& rec_, const std::vector<double>* bh_,
           const std::vector<std::vector<float>>& cc_, const std::vector<std::vector<float>>& c2,
           const std::vector<std::vector<double>>& d)
      : P(P_), off(off_), kact(kact_), W(W_), n(n_), F(F_), q(q_), niter(niter_), burn(burn_), thin(thin_), init(init_),
        sup(sup_), c(c_), rng(rng_), threads(threads_), rec(rec_), bh(bh_), cc(cc_) {
    (void)c2; (void)d;
    nb = (int)P.size();
    M = off[nb];
    any_sup = !sup.empty();
    K = (int)c.gam.size(); L = K - 1;
    nz.assign(K, false);
    for (int k = 0; k < K; ++k) nz[k] = c.gam[k] > 0;
    slopes.assign(q, false);
    for (int a = 1; a < q; ++a) slopes[a] = true;
    use_ssl = q > 1;
    if (use_ssl) for (int l = 0; l < L; ++l) ssls.emplace_back(c);
    th.assign((size_t)L * q, 0.0);
    const std::vector<double> th0 = theta_from_pi(c.pi0);
    for (int l = 0; l < L; ++l) th[(size_t)l * q] = th0[l];
    prec = n / c.ve;
    vare.assign(nb, c.ve); precb.assign(nb, prec);
    allmix = c.samve == "allMixVe";
    scalee = (c.nue - 2) / c.nue * c.ve;
    double vg0 = 0, pg = 0;
    for (int b = 0; b < nb; ++b) {
      double ww = 0;
      for (int t = 0; t < kact[b]; ++t) ww += W[b][t] * W[b][t];
      vg0 += std::max(ww - kact[b] / prec, 0.0);
    }
    for (int k = 0; k < K; ++k) pg += c.pi0[k] * c.gam[k];
    s2 = std::max(vg0, c.vg_floor) / M / pg;
    has_init = init != nullptr;
    if (has_init) {
      th = init->theta;
      s2 = init->s2;
      for (int l = 0; l < (int)ssls.size() && l < (int)init->ssl_l1.size(); ++l) { ssls[l].l1 = init->ssl_l1[l]; ssls[l].th = init->ssl_th[l]; }
    }
    rc.resize(nb); mb.resize(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
    for (int b = 0; b < nb; ++b) {
      const Block16& B = P[b];
      const int ka = kact[b];
      mb[b].assign(B.nk, 0.0);
      bool any = false;
      if (has_init)
        for (int j = 0; j < B.nk; ++j) { mb[b][j] = init->beta_last[off[b] + j]; any = any || mb[b][j] != 0; }
      std::vector<double> r(W[b].begin(), W[b].begin() + ka);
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
    logpi.assign((size_t)M * K, 0.0); phi.assign((size_t)M * K, 0.0); rb.assign(M, 0.0); bsum.assign(M, 0.0);
    psum.assign(M, 0.0);
    k0 = (int)(std::find(c.gam.begin(), c.gam.end(), 0.0) - c.gam.begin());  // zero class (K: none)
    Sg.assign((size_t)L * M, 0.0); Fs.assign((size_t)L * M, 0.0); gA.assign((size_t)L * q, 0.0);
    GA.assign((size_t)L * q * q, 0.0);
    rng.restart_fit();
    rec_b.resize(rec.size()); rec_r.resize(rec.size());
    for (std::size_t i = 0; i < rec.size(); ++i) {
      rec_b[i] = (int)(std::upper_bound(off.begin(), off.end(), rec[i]) - off.begin()) - 1;
      rec_r[i] = (int)(rec[i] - off[rec_b[i]]);
    }
    cnts.assign((size_t)nb * K, 0.0); ssbs.assign(nb, 0.0); seeds.assign(nb, 0);
  }

  void pre(int it) {
    (void)it;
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
  }

  TraitBlock block(int b) {
    const int64_t i0 = off[b];
    return TraitBlock{rc[b].data(), mb[b].data(), logpi.data() + (size_t)i0 * K, s2, precb[b], rb.data() + i0,
                      cnts.data() + (size_t)b * K, &ssbs[b], phi.data() + (size_t)i0 * K, seeds[b]};
  }

  void post(int it) {
    // residual variance per block (SBayesRC allMixVe): Vg_b = ||X_b' beta||^2, ssq_b = sum beta_j^2, residual w - X' beta
    if (allmix) {
      std::vector<double> vgb(nb, 0.0), ssqb(nb, 0.0), rrb(nb, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
      for (int b = 0; b < nb; ++b) {
        for (int t = 0; t < kact[b]; ++t) {
          const double r = cc[b][t] > 0 ? rc[b][t] / (double)cc[b][t] : 0.0, x = W[b][t] - r;
          vgb[b] += x * x; rrb[b] += r * r;
        }
        for (double v : mb[b]) ssqb[b] += v * v;
      }
      int ndraw = 0;
      if (bv.empty()) { bv.assign(nb, 0.0); bd.assign(nb, 0.0); bt.assign(nb, 0.0); br.assign(nb, 0.0); bg.assign(nb, 0.0); bs.assign(nb, 0.0); }
      for (int b = 0; b < nb; ++b) {
        vare[b] = c.ve;
        bool trig = false, drawn = false;
        if (vgb[b] >= c.ve_eps && ssqb[b] >= c.ve_eps && ssqb[b] / vgb[b] > c.resam_thresh) {
          trig = true;
          const double v = (n * rrb[b] + c.nue * scalee) / rng.chisq(kact[b] + c.nue);
          if (v / c.ve > c.ve_keep) { vare[b] = v; ++ndraw; drawn = true; }
        }
        precb[b] = n / vare[b];
        if (it > burn) {
          bv[b] += vare[b]; bd[b] += drawn; bt[b] += trig; bg[b] += vgb[b]; bs[b] += ssqb[b];
          br[b] += vgb[b] > 0 ? ssqb[b] / vgb[b] : 0.0;
        }
      }
      double vm = 0;
      for (double v : vare) vm += v;
      out.tr_vare.push_back(vm / nb);
      if (it > burn) { vsum += vm / nb; fsum += (double)ndraw / nb; }
    } else {
      out.tr_vare.push_back(c.ve);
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
    double vg = 0;
    for (int b = 0; b < nb; ++b)
      for (int t = 0; t < kact[b]; ++t) {
        const double x = W[b][t] - (cc[b][t] > 0 ? rc[b][t] / (double)cc[b][t] : 0.0);
        vg += x * x;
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
      }
      ++nsum;
    }
    }

  FitOut finish() {
  {
    double q2 = 0, kk = 0;
    for (int b = 0; b < nb; ++b)
      for (int t = 0; t < kact[b]; ++t) {
        kk += 1;
        if (cc[b][t] > 0) { const double x = rc[b][t] / (double)cc[b][t]; q2 += x * x / vare[b]; }
      }
    out.sigma_eig = n * q2 / std::max(kk, 1.0);
    const int npost = niter - burn;
    out.vare_mean = allmix && npost > 0 ? vsum / npost : c.ve;
    out.vare_frac = allmix && npost > 0 ? fsum / npost : 0.0;
    if (allmix && npost > 0 && !bv.empty()) {
      auto avg = [&](const std::vector<double>& x) { std::vector<double> y(x.size()); for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] / npost; return y; };
      out.b_vare = avg(bv); out.b_drawn = avg(bd); out.b_trig = avg(bt); out.b_ratio = avg(br); out.b_vg = avg(bg); out.b_ssq = avg(bs);
    }
  }
  out.beta.resize(M);
  out.pip.resize(M);
  for (int64_t j = 0; j < M; ++j) { out.beta[j] = bsum[j] / std::max(nsum, 1); out.pip[j] = psum[j] / std::max(nsum, 1); }
  out.st.beta_last.resize(M);
  for (int b = 0; b < nb; ++b) std::copy(mb[b].begin(), mb[b].end(), out.st.beta_last.begin() + off[b]);
  out.st.theta = th;
  out.st.s2 = s2;
  for (auto& x : ssls) { out.st.ssl_l1.push_back(x.l1); out.st.ssl_th.push_back(x.th); }
    return out;
  }
};

// T traits at the same cutoff (kact): the shared per-block terms cc, c2, d from the panel, then per iteration every
// trait's pre step, one sweep over the blocks with every LD row read once for all traits, every trait's post step.
std::vector<FitOut> fit_multi(const std::vector<Block16>& P, const std::vector<int64_t>& off, const std::vector<int>& kact,
                              const std::vector<const std::vector<std::vector<double>>*>& W, const std::vector<double>& n,
                              const std::vector<double>& F, int q, int niter, int burn,
                              const std::vector<const FitState*>& init, const std::vector<char>& sup, const Ctl& c,
                              const std::vector<Rng*>& rng, int threads, int thin,
                              const std::vector<int64_t>& rec, const std::vector<const std::vector<double>*>& bh) {
  const int nb = (int)P.size(), T = (int)W.size(), K = (int)c.gam.size();
  std::vector<std::vector<float>> cc(nb), c2(nb);
  std::vector<std::vector<double>> d(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
  for (int b = 0; b < nb; ++b) {
    const Block16& B = P[b];
    const int ka = kact[b];
    cc[b].assign(B.c.begin(), B.c.begin() + ka);
    c2[b].resize(ka);
    for (int t = 0; t < ka; ++t) c2[b][t] = cc[b][t] * cc[b][t];
    d[b].resize(B.nk);
    diag16(B.nk, B.ld, ka, B.Q.data(), c2[b].data(), d[b].data());
  }
  std::vector<std::unique_ptr<TraitFit>> tf;
  for (int t = 0; t < T; ++t)
    tf.emplace_back(new TraitFit(P, off, kact, *W[t], n[t], F, q, niter, burn, init[t], sup, c, *rng[t], threads, thin, rec,
                                 bh[t], cc, c2, d));
  for (int it = 1; it <= niter; ++it) {
    for (int t = 0; t < T; ++t) tf[t]->pre(it);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
    for (int b = 0; b < nb; ++b) {
      const Block16& B = P[b];
      std::vector<TraitBlock> tb;
      tb.reserve(T);
      for (int t = 0; t < T; ++t) tb.push_back(tf[t]->block(b));
      gibbs_block16_multi(B.nk, B.ld, kact[b], K, B.Q.data(), c2[b].data(), d[b].data(), tb, c.gam.data());
    }
    for (int t = 0; t < T; ++t) tf[t]->post(it);
  }
  std::vector<FitOut> out;
  for (int t = 0; t < T; ++t) out.push_back(tf[t]->finish());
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
  c.ve = Rcpp::as<double>(x["ve"]);
  c.samve = Rcpp::as<std::string>(x["samve"]);
  c.resam_thresh = Rcpp::as<double>(x["resam_thresh"]);
  c.nue = Rcpp::as<double>(x["nue"]);
  c.ve_keep = Rcpp::as<double>(x["ve_keep"]);
  c.ve_eps = Rcpp::as<double>(x["ve_eps"]);
  if (c.samve != "allMixVe" && c.samve != "fixVe") Rcpp::stop("samve must be \"allMixVe\" or \"fixVe\"");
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

// SBayesRC pipeline of fast_chain.py for T traits on one panel load. blocks / keep: panel blocks and their 0-based eigen
// rows with data (shared by the traits); Z, Nn: kept SNPs x T z-scores and sample sizes (blocks concatenated):
// bhat = z / sqrt(n + z^2), N = median n per trait; af: effect-allele frequency; A: kept SNPs x C annotation matrix
// (C may be 0); bin_file, bin_start, n_panel: LD-bin suppression as sbayesrc_cpp; control: sbayesrc_control(). Per trait:
// its own RngStd(pseudo_seed, seed) (pseudo summaries, chain, main fit as a single-trait run), cutoff chain and choice;
// the chain levels and the main fits run the traits together (main fits grouped by chosen cutoff). A trait whose rule
// picks the smallest cutoff or whose chain correlations are all negative returns its error message and no weights.
// [[Rcpp::export]]
Rcpp::List sbayesrc_multi_cpp(const std::vector<std::string>& files, Rcpp::IntegerVector blocks, Rcpp::List keep,
                              Rcpp::NumericMatrix Z, Rcpp::NumericMatrix Nn, Rcpp::NumericVector af, Rcpp::NumericMatrix A,
                              const std::string& bin_file, Rcpp::NumericVector bin_start, double n_panel,
                              Rcpp::List control, int threads) {
  const int T = plink4r::resolve_threads(threads);
  const Ctl c = read_ctl(control);
  const std::vector<double> cutoffs = Rcpp::as<std::vector<double>>(control["cutoffs"]);
  const int chain_iter = Rcpp::as<int>(control["chain_iter"]), chain_burn = Rcpp::as<int>(control["chain_burn"]);
  const int main_iter = Rcpp::as<int>(control["main_iter"]), main_burn = Rcpp::as<int>(control["main_burn"]);
  const int main_thin = Rcpp::as<int>(control["main_thin"]);
  const double train_frac = Rcpp::as<double>(control["train_frac"]), rel_r_min = Rcpp::as<double>(control["rel_r_min"]);
  const unsigned long long pseudo_seed = (unsigned long long)Rcpp::as<double>(control["pseudo_seed"]);
  const unsigned long long seed = (unsigned long long)Rcpp::as<double>(control["seed"]);
  const int nb = blocks.size(), NT = Z.ncol();
  if (keep.size() != nb) Rcpp::stop("blocks and keep differ in length");
  std::vector<std::vector<int>> kv(nb);
  std::vector<int64_t> off(nb + 1, 0);
  for (int b = 0; b < nb; ++b) { kv[b] = Rcpp::as<std::vector<int>>(keep[b]); off[b + 1] = off[b] + (int64_t)kv[b].size(); }
  const int64_t M = off[nb];
  if (Z.nrow() != M || Nn.nrow() != M || Nn.ncol() != NT || af.size() != M || A.nrow() != M)
    Rcpp::stop("Z, N (kept SNPs x traits), af and A must have one row per kept SNP");
  if (!bin_file.empty() && bin_start.size() != nb) Rcpp::stop("bin_start needs one value per block");
  std::vector<std::vector<double>> bh(NT, std::vector<double>(M));
  std::vector<double> N(NT);
  for (int t = 0; t < NT; ++t) {
    std::vector<double> nn(M);
    for (int64_t j = 0; j < M; ++j) { bh[t][j] = Z(j, t) / std::sqrt(Nn(j, t) + Z(j, t) * Z(j, t)); nn[j] = Nn(j, t); }
    std::nth_element(nn.begin(), nn.begin() + M / 2, nn.end());
    N[t] = nn[M / 2];
    if (M % 2 == 0) N[t] = (N[t] + *std::max_element(nn.begin(), nn.begin() + M / 2)) / 2;
  }
  const int q = 1 + A.ncol();
  std::vector<double> F((size_t)M * q);
  for (int64_t j = 0; j < M; ++j) {
    F[(size_t)j * q] = 1.0;
    for (int a = 1; a < q; ++a) F[(size_t)j * q + a] = A(j, a - 1);
  }
  std::vector<std::unique_ptr<RngStd>> rngs;
  std::vector<Rng*> rp(NT);
  for (int t = 0; t < NT; ++t) { rngs.emplace_back(new RngStd(pseudo_seed, seed)); rp[t] = rngs.back().get(); }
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
    // pseudo summaries per trait (SBayesRC pseudoSuma): bt = X z per block, z ~ N(0, I_k) from the trait's stream
    std::vector<std::vector<double>> bh_t(NT), bh_v(NT);
    std::vector<std::vector<std::vector<double>>> W_t(NT), W(NT);
    std::vector<double> n_t(NT);
    for (int t = 0; t < NT; ++t) {
      n_t[t] = std::nearbyint(train_frac * N[t]);
      const double n_v = N[t] - n_t[t];
      std::vector<double> bt(M);
      for (int b = 0; b < nb; ++b) {
        const Block16& B = P[b];
        std::vector<float> v(B.ld);
        for (int i = 0; i < B.ld; ++i) v[i] = B.c[i] * (float)rp[t]->normal();
        for (int j = 0; j < B.nk; ++j) {
          const int16_t* qj = B.Q.data() + (size_t)j * B.ld;
          float s = 0.f;
          for (int i = 0; i < B.ld; ++i) s += (float)qj[i] * v[i];
          bt[off[b] + j] = s;
        }
      }
      bh_t[t].resize(M); bh_v[t].resize(M);
      const double sc = std::sqrt(1 / n_t[t] - 1 / N[t]);
      for (int64_t j = 0; j < M; ++j) {
        bh_t[t][j] = bh[t][j] + sc * bt[j];
        bh_v[t][j] = (bh[t][j] * N[t] - bh_t[t][j] * n_t[t]) / n_v;
      }
      W_t[t] = wfull(P, off, bh_t[t], c.lam_eps, T);
      W[t] = wfull(P, off, bh[t], c.lam_eps, T);
    }
    // warm-start chain over the cutoffs on the pseudo training data, all traits at each level
    const int nc = (int)cutoffs.size();
    std::vector<std::vector<FitState>> states(NT);
    std::vector<std::vector<double>> ch_r(NT), ch_r2(NT);
    std::vector<double> ch_sec;
    std::vector<int> ch_k;
    for (int ic = 0; ic < nc; ++ic) {
      const auto t0 = std::chrono::steady_clock::now();
      const std::vector<int> ks = kcut(P, cutoffs[ic]);
      std::vector<const std::vector<std::vector<double>>*> Wp(NT);
      std::vector<const FitState*> ip(NT);
      std::vector<const std::vector<double>*> bp(NT, nullptr);
      for (int t = 0; t < NT; ++t) { Wp[t] = &W_t[t]; ip[t] = ic ? &states[t].back() : nullptr; }
      std::vector<FitOut> r = fit_multi(P, off, ks, Wp, n_t, F, q, chain_iter, chain_burn, ip, sup, c, rp, T, 1,
                                        std::vector<int64_t>(), bp);
      for (int t = 0; t < NT; ++t) {
        double bv = 0, bb = 0;
        for (int64_t j = 0; j < M; ++j) { bv += r[t].beta[j] * bh_v[t][j]; bb += r[t].beta[j] * r[t].beta[j]; }
        states[t].push_back(r[t].st);
        ch_r[t].push_back(bv / std::sqrt(prs_var(P, off, r[t].beta, T)));
        ch_r2[t].push_back(bv / std::sqrt(bb));
      }
      int ktot = 0;
      for (int k : ks) ktot += k;
      ch_k.push_back(ktot);
      ch_sec.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      Rcpp::checkUserInterrupt();
    }
    // SBayesRC rule per trait (as sbayesrc_cpp)
    const int ib = (int)(std::max_element(cutoffs.begin(), cutoffs.end()) - cutoffs.begin());
    const double cmin = *std::min_element(cutoffs.begin(), cutoffs.end());
    std::vector<int> ich(NT, -1);
    std::vector<std::string> terr(NT);
    std::vector<std::vector<double>> rel(NT, std::vector<double>(nc));
    for (int t = 0; t < NT; ++t) {
      const double r0 = ch_r[t][ib];
      int best = -1;
      for (int i = 0; i < nc; ++i) {
        rel[t][i] = std::fabs(ch_r[t][i] / r0);
        if (ch_r[t][i] > 0 && (best < 0 || rel[t][i] > rel[t][best])) best = i;
      }
      int ch = ib;
      if (best >= 0 && (rel[t][best] > rel_r_min || (best != ib && r0 < 0))) ch = best;
      if (best < 0) terr[t] = "all chain correlations are negative";
      else if (cutoffs[ch] == cmin && nc > 1) terr[t] = "chosen cutoff = smallest step (SBayesRC rule): widen the cutoff grid";
      else ich[t] = ch;
    }
    // main fits on the full data, grouped by chosen cutoff, each trait warm from its level
    std::vector<FitOut> res(NT);
    std::vector<double> main_sec(NT, 0.0);
    for (int ic = 0; ic < nc; ++ic) {
      std::vector<int> grp;
      for (int t = 0; t < NT; ++t) if (ich[t] == ic) grp.push_back(t);
      if (grp.empty()) continue;
      const auto t0 = std::chrono::steady_clock::now();
      std::vector<const std::vector<std::vector<double>>*> Wp;
      std::vector<const FitState*> ip;
      std::vector<const std::vector<double>*> bp;
      std::vector<double> ng;
      std::vector<Rng*> rg;
      for (int t : grp) { Wp.push_back(&W[t]); ip.push_back(&states[t][ic]); bp.push_back(&bh[t]); ng.push_back(N[t]); rg.push_back(rp[t]); }
      std::vector<FitOut> r = fit_multi(P, off, kcut(P, cutoffs[ic]), Wp, ng, F, q, main_iter, main_burn, ip, sup, c, rg, T,
                                        main_thin, std::vector<int64_t>(), bp);
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      for (std::size_t g = 0; g < grp.size(); ++g) { res[grp[g]] = r[g]; main_sec[grp[g]] = sec; }
    }
    Rcpp::List out(NT);
    for (int t = 0; t < NT; ++t) {
      Rcpp::DataFrame chain = Rcpp::DataFrame::create(Rcpp::_["cut"] = cutoffs, Rcpp::_["k_total"] = ch_k,
                                                      Rcpp::_["r"] = ch_r[t], Rcpp::_["r_sbrc_norm"] = ch_r2[t],
                                                      Rcpp::_["rel_r"] = rel[t], Rcpp::_["seconds"] = ch_sec);
      if (ich[t] < 0) { out[t] = Rcpp::List::create(Rcpp::_["error"] = terr[t], Rcpp::_["chain"] = chain); continue; }
      const FitOut& r = res[t];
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
      out[t] = Rcpp::List::create(
          Rcpp::_["BETA"] = beta, Rcpp::_["BETA_STD"] = bstd, Rcpp::_["PIP"] = r.pip, Rcpp::_["chain"] = chain,
          Rcpp::_["cutoff"] = cutoffs[ich[t]], Rcpp::_["theta"] = theta, Rcpp::_["sigma2"] = r.st.s2,
          Rcpp::_["sigma_eig"] = r.sigma_eig, Rcpp::_["vare_mean"] = r.vare_mean, Rcpp::_["vare_frac"] = r.vare_frac,
          Rcpp::_["vare_block"] = Rcpp::DataFrame::create(Rcpp::_["block"] = blocks, Rcpp::_["vare"] = r.b_vare,
                                                         Rcpp::_["drawn"] = r.b_drawn, Rcpp::_["triggered"] = r.b_trig,
                                                         Rcpp::_["ratio"] = r.b_ratio, Rcpp::_["vg"] = r.b_vg,
                                                         Rcpp::_["ssq"] = r.b_ssq),
          Rcpp::_["nnz"] = nnz, Rcpp::_["main_seconds"] = main_sec[t],
          Rcpp::_["trace"] = Rcpp::DataFrame::create(Rcpp::_["vg"] = r.tr_vg, Rcpp::_["nnz"] = r.tr_nnz,
                                                     Rcpp::_["sigma2"] = r.tr_s2, Rcpp::_["vare"] = r.tr_vare));
    }
    return Rcpp::List::create(Rcpp::_["traits"] = out, Rcpp::_["n_bins"] = (double)n_bins,
                              Rcpp::_["suppressed"] = Rcpp::LogicalVector(sup.begin(), sup.end()));
  } catch (const std::exception& e) {
    Rcpp::stop(e.what());
  }
}
