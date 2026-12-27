// SBayesRC with SuSiE outliers and a delta-mixture noise (top layer; a copy of sbayesrc_outlier.cpp, edited).
// [PI 2026-12-20 04:51] Noise of whitened direction t of block b: (e + tau2 / lambda_t * (lambda_1b / lambda_t)^delta_b) / n,
// one global e and one global tau2 (control noise_e, noise_tau2), lambda_1b the block's largest kept eigenvalue, and delta_b
// from the fixed grid delta_grid with prior weights delta_weights (the e x tau2 grid of sbayesrc_outlier replaced): every
// noise step draws delta_b from prior x likelihood. Internally the noise components are (e, delta_k) with e = noise_e.
// Original header of sbayesrc_outlier.cpp:
// SBayesRC with SuSiE-defined outliers removed as fixed effects (top layer; a copy of sbayesrc_noiseadapt.cpp, edited).
// [PI 17:13, 17:16] The prior shares are held at pi0; sigma2 starts at h2_start / (M sum pi0 gam) (h2_start: the gcorreml
// h2 net of the outliers) and is drawn; the SBayesRC cutoff chain is kept; only the e weights get the one-step adjustment.
// [PI 2026-12-19 04:45, 05:01] Before the chain: SuSiE (IBSS, susie_L single effects per window, prior variance of
// each by Brent / golden section on log V) on windows of susie_width SNPs around the top |z| SNPs (non-overlapping,
// inside the SNP's block), in the whitened coordinates w = Lambda^-1/2 U' bhat with noise susie_e / n per direction
// (z scaled by 1 / sqrt(susie_e), the gcorreml intercept). Credible sets (cs_cover of alpha) kept when their purity
// (smallest |r| between CS SNPs) is >= purity_min. Per block, the CS composites X w_l, w_l = alpha_l * sign(mu_l) on
// the CS SNPs, are regressed jointly on w (OLS in the whitened coordinates); a CS is an outlier when its Pratt index
// gamma_l * w_l' bhat > pratt_min (CS with a negative Pratt index in this joint fit are dropped once and the rest refitted) and |gamma_l| <= gamma_ratio_max * |w_l' bhat / w_l' R w_l|; at most outlier_max
// over the genome (largest Pratt first). The outliers' joint OLS fit G gamma is taken off w (and off the pseudo
// training / validation data); its weights W gamma are added to the chain's beta in the output and are not part of
// sigma2 (h2_start is reduced by gamma' G' G gamma). The other pure CS start the chain at sum_l alpha_l mu_l on their
// SNPs. Original header of sbayesrc_noiseadapt.cpp:
// SBayesRC with block-level noise, Markov-completed LD and a one-step adjustment of the prior weights (top layer; a copy
// of sbayesrc_noisechain.cpp, edited). [PI 2026-12-18 21:27-22:28] pi0 of the zero class is held fixed; the shares of the
// non-zero classes (gam fixed) start at pi0 and, in the main fit, are replaced once at the end of burn-in by their
// posterior weights rho_k' = sum_j phi_jk / sum_j sum_{k>0} phi_jk averaged over the iterations (adapt_from * burn, burn];
// the weights of the e levels likewise by the mean block posterior sum_{tau2} P(z_b = (e_k, tau2)) (tau2 weights stay).
// Both are held from then on. sigma2 starts at h2_start / (M sum_k pi_k gam_k) (h2_start <= 0: the vg-based start) and is
// drawn as usual. Original header of sbayesrc_noisechain.cpp:
// SBayesRC with block-level noise (e_b, tau2_b from fixed grids) and the LD between blocks by Markov completion (top
// layer; a copy of sbayesrc_noisegrid.cpp). In the whitened coordinates w_t of block t (w = Lambda^-1/2 U' bhat, the
// latent z_t of the panel) consecutive blocks of a chain share Cov(z_t, z_t+1) = H_t (the panel's H_<t>_<t+1>.bin,
// R_ab = F_a H F_b'), and the Markov completion gives Cov(z_s, z_t) = H_s ... H_t-1 for s < t. Then
// w_t = gamma_t + l_t + p_t + noise, gamma_t = F_t' beta_t, l_t = sum_{s<t} Cov(z_t, z_s) gamma_s, p_t likewise from the
// right, with the recursions l_t+1 = H_t' (gamma_t + l_t), p_t = H_t (gamma_t+1 + p_t+1). One sweep: p by a backward pass,
// then the blocks left to right, each with l_t + p_t taken off its data before its Gibbs step and l_t+1 formed from the
// new beta: the exact conditionals of the completed LD. Chains (runs of blocks joined by an H file) run in parallel.
// Each block takes one pair (e_k, tau2_m) of e_grid x tau2_grid, prior weight weights_k x tau2_weights_m (fixed); every
// noise_every iterations the pair | r with P proportional to prior x exp(l_b(e_k, tau2_m)) on the residual net of the
// other blocks; every block rescaled to 1 / sqrt(e_b + tau2_b / lambda_t). The prior of
// beta is estimated as in sbayesrc (pi0 its start). ve is not used.
// Everything else as sbayesrc.cpp:
//
// Model (SBayesRC, Zheng et al. 2024): per LD block w = X' beta + e, X = U Lambda^{1/2} = Q diag(c) (int16 rows),
// w = Lambda^{-1} X' bhat, e ~ N(0, I / n); beta_j ~ sum_k pi_jk N(0, gam_k sigma^2), gam_0 = 0. Annotations enter the
// prior weights through the nested logistic structure P(delta_j >= k | delta_j >= k-1) = logistic(f_j' theta_k),
// f_j = (1, A_j), with the adaptive spike-and-slab lasso on the slopes (lam0 = ratio lam1).
// Fit (sbrc_mc.fit): per iteration one Gibbs sweep per block (blocks in parallel; Rao-Blackwell means kept), sigma^2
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
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "block_restrict.h"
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

// [PI 12-20] noise variance (x n) of a direction with eigenvalue lam in a block with largest eigenvalue l1 at state delta
inline double dnoise(double lam, double l1, double e, double tau2, double delta) {
  const double l = std::max(lam, 1e-8);
  return e + tau2 / l * std::pow(std::max(l1, l) / l, delta);
}

// ---------------------------------------------------------------- annotation prior (logistic nested structure)

struct Ctl {
  std::vector<double> gam, pi0;
  std::vector<double> e_grid, weights;  // block noise scales and their fixed prior weights
  std::vector<double> tau2_grid, tau2_weights;  // block tau2 values and their fixed prior weights
  double noise_tau2 = 0;  // [PI 12-20] the global tau2 of the delta-mixture noise
  int susie_L = 5, susie_width = 3000, susie_maxit = 100, outlier_max = 10;
  double susie_e = 1, susie_z = 5.45, susie_tol = 1e-4, susie_vlo = 1e-8, susie_vhi = 1, cs_cover = 0.95, purity_min = 0.5,
         pratt_min = 0.005, gamma_ratio_max = 2;
  double h2_start = 0, vg_start_mult = 1;  // sigma2 starts at vg_start_mult * (h2_start - h2 of the outliers) / (M sum pi gam)   // heritability giving the start of sigma2 (<= 0: start from the data as sbayesrc_noisechain)
  double adapt_from = 0.5;  // the adjustment averages the posterior weights over iterations (adapt_from * burn, burn]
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
  std::vector<double> pi_adapt, ew_adapt;  // main fit: prior shares (K) and e-level weights after the one-step adjustment
  std::vector<double> class_mass;          // after burn-in: mean sum_j phi_jk per class (K)
  // recorded blocks (resid_idx): per kept direction the eigenvalue and the mean after burn-in of the standardised squared
  // residual n r_t^2 / v_t of the block's current component
  std::vector<std::vector<double>> res_lam, res_std;
};

FitOut fit(const std::vector<Block16>& P, const std::vector<int64_t>& off, const std::vector<int>& kact, const Chain& ch,
           const std::vector<std::vector<double>>& W, double n, const std::vector<double>& F, int q, int niter, int burn,
           const FitState* init, const std::vector<char>& sup, const Ctl& c, Rng& rng, int threads, int thin = 1,
           const std::vector<int64_t>& rec = std::vector<int64_t>(), const std::vector<double>* bh = nullptr,
           bool adapt = false) {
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
  std::vector<double> l1(nb, 0.0);  // largest kept eigenvalue of each block
  for (int b = 0; b < nb; ++b) for (int t = 0; t < kact[b]; ++t) l1[b] = std::max(l1[b], (double)P[b].lambda[t]);
  std::vector<std::vector<float>> sw(nb);
  std::vector<double> lamv, y2;
  std::vector<std::size_t> doff(nb + 1, 0);  // directions of block b in lamv / y2: [doff[b], doff[b + 1])
  for (int b = 0; b < nb; ++b) {
    sw[b].resize(kact[b]);
    for (int t = 0; t < kact[b]; ++t) {
      sw[b][t] = (float)(1.0 / std::sqrt(dnoise(P[b].lambda[t], l1[b], eb[b], c.noise_tau2, tb[b])));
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
  double s2 = c.h2_start > 0 ? c.h2_start / M / pg : std::max(vg0, c.vg_floor) / M / pg;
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
  if (q > 1) throw std::runtime_error("sbayesrc_noisedelta: no annotations");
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
  // one-step adjustment window (main fit): iterations (a0, burn]
  const int a0 = (int)std::floor(c.adapt_from * burn);
  std::vector<double> esum(NE, 0.0), kmass(K, 0.0);
  int nwin = 0;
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
    double nnz = 0, ssb = 0;
    for (int b = 0; b < nb; ++b) {
      for (int k = 0; k < K; ++k) if (nz[k]) nnz += cnts[(size_t)b * K + k];
      ssb += ssbs[b];
    }
    // sigma^2 and SAEM M-step for theta
    s2 = (ssb + c.nu * s2) / rng.chisq(nnz + c.nu);  // [PI 17:14] sigma2 drawn, started from h2_start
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
    // [PI 17:13, 17:16] the prior shares are held at pi0 (the prior is not updated; each SNP's class posterior is)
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
        for (int k = 0; k < NC; ++k) {
          double ll = 0;
          for (std::size_t i = doff[b]; i < doff[b + 1]; ++i) {
            const double v = dnoise(lamv[i], l1[b], ce[k], c.noise_tau2, ct[k]);
            ll -= 0.5 * (std::log(v) + y2[i] / v);
          }
          llb[(size_t)b * NC + k] = ll;
        }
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
          const float snew = (float)(1.0 / std::sqrt(dnoise(B.lambda[t], l1[b], eb[b], c.noise_tau2, tb[b]))), ratio = snew / sw[b][t];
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
    if (adapt && it > a0 && it <= burn) {
      for (int b = 0; b < nb; ++b)
        for (int k = 0; k < NC; ++k) esum[k / NT] += zp[(size_t)b * NC + k];
      ++nwin;
    }
    if (adapt && it == burn && nwin > 0) {  // the one step on the e weights, then held
      double se = 0, st = 0;
      for (double v : esum) se += v;
      for (double v : c.tau2_weights) st += v;
      for (int ke = 0; ke < NE; ++ke)
        for (int kt = 0; kt < NT; ++kt) pic[ke * NT + kt] = std::max(esum[ke] / se, 1e-12) * c.tau2_weights[kt] / st;
      out.ew_adapt.assign(NE, 0.0);
      for (int ke = 0; ke < NE; ++ke) out.ew_adapt[ke] = esum[ke] / se;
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
        for (int k = 0; k < K; ++k) kmass[k] += phi[(size_t)j * K + k];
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
          out.res_std[g][i - doff[b]] += y2[i] / dnoise(lamv[i], l1[b], eb[b], c.noise_tau2, tb[b]);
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
  {  // prior shares at the end of the fit (intercept-only theta)
    std::vector<double> one(q, 0.0), lp(K);
    one[0] = 1.0;
    logit_logpi(1, K, q, one.data(), th.data(), c.eta_clip, lp.data(), 1);
    out.pi_adapt.resize(K);
    for (int k = 0; k < K; ++k) out.pi_adapt[k] = std::exp(lp[k]);
  }
  out.class_mass.resize(K);
  for (int k = 0; k < K; ++k) out.class_mass[k] = kmass[k] / std::max(nsum, 1);
  out.class_prob.resize(csum.size());
  for (std::size_t i = 0; i < csum.size(); ++i) out.class_prob[i] = csum[i] / std::max(nsum, 1);
  out.st.beta_last.resize(M);
  for (int b = 0; b < nb; ++b) std::copy(mb[b].begin(), mb[b].end(), out.st.beta_last.begin() + off[b]);
  out.st.theta = th;
  out.st.s2 = s2;
  out.st.ce = ce; out.st.ct = ct; out.st.pi = pic; out.st.z = zb; out.st.eb = eb; out.st.tb = tb;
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
  c.h2_start = Rcpp::as<double>(x["h2_start"]);
  c.noise_tau2 = Rcpp::as<double>(x["noise_tau2"]);
  if (!(c.noise_tau2 >= 0)) Rcpp::stop("noise_tau2 must be >= 0");
  c.vg_start_mult = Rcpp::as<double>(x["vg_start_mult"]);
  if (!(c.vg_start_mult > 0)) Rcpp::stop("vg_start_mult must be > 0");
  c.susie_L = Rcpp::as<int>(x["susie_L"]); c.susie_width = Rcpp::as<int>(x["susie_width"]);
  c.susie_maxit = Rcpp::as<int>(x["susie_maxit"]); c.outlier_max = Rcpp::as<int>(x["outlier_max"]);
  c.susie_e = Rcpp::as<double>(x["susie_e"]); c.susie_z = Rcpp::as<double>(x["susie_z"]);
  c.susie_tol = Rcpp::as<double>(x["susie_tol"]); c.susie_vlo = Rcpp::as<double>(x["susie_V_lo"]);
  c.susie_vhi = Rcpp::as<double>(x["susie_V_hi"]); c.cs_cover = Rcpp::as<double>(x["cs_cover"]);
  c.purity_min = Rcpp::as<double>(x["purity_min"]); c.pratt_min = Rcpp::as<double>(x["pratt_min"]);
  c.gamma_ratio_max = Rcpp::as<double>(x["gamma_ratio_max"]);
  if (!(c.susie_e > 0) || c.susie_L < 1 || c.susie_width < 2 || !(c.susie_vlo > 0 && c.susie_vlo < c.susie_vhi))
    Rcpp::stop("need susie_e > 0, susie_L >= 1, susie_width >= 2 and 0 < susie_V_lo < susie_V_hi");
  c.adapt_from = Rcpp::as<double>(x["adapt_from"]);
  if (!(c.adapt_from >= 0 && c.adapt_from < 1)) Rcpp::stop("adapt_from must be in [0, 1)");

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

// ---------------------------------------------------------------- SuSiE outliers (before the chain)

struct CsRow {  // one SuSiE effect of a window
  int block, lo, hi, l;   // block index, window SNP rows [lo, hi) (global kept-row index), effect
  double V, purity, wb, wrw, gamma = 0, pratt = 0;
  bool pure = false, outlier = false, dropped = false;  // dropped: negative Pratt in the first joint fit
  std::vector<int> cs;              // global rows of the CS SNPs
  std::vector<double> alpha, mu;    // on the CS SNPs
};

struct SusieOut {
  std::vector<CsRow> rows;
  std::vector<double> fixed;   // M: weights W gamma of the outliers
  std::vector<double> init;    // M: sum alpha mu of the other pure CS
  double h2_out = 0;
};

// F_jt = q_jt c_t on the directions with lambda > lam_eps; w the whitened data; noise e / n per direction
SusieOut susie_outliers(const std::vector<Block16>& P, const std::vector<int64_t>& off, const std::vector<std::vector<double>>& W,
                        const std::vector<double>& bh, const Rcpp::NumericVector& z, double n, const Ctl& c, int threads) {
  const int nb = (int)P.size();
  const int64_t M = off[nb];
  // windows: top |z| SNPs, non-overlapping inside their block
  std::vector<int64_t> cand;
  for (int64_t j = 0; j < M; ++j) if (std::fabs(z[j]) >= c.susie_z) cand.push_back(j);
  std::sort(cand.begin(), cand.end(), [&](int64_t a, int64_t b) { return std::fabs(z[a]) > std::fabs(z[b]); });
  std::vector<std::vector<std::pair<int64_t, int64_t>>> win(nb);
  for (int64_t j : cand) {
    const int b = (int)(std::upper_bound(off.begin(), off.end(), j) - off.begin()) - 1;
    const int64_t lo = std::max(off[b], j - c.susie_width / 2), hi = std::min(off[b + 1], lo + c.susie_width);
    bool clash = false;
    for (auto& w : win[b]) if (lo < w.second && w.first < hi) { clash = true; break; }
    if (!clash) win[b].push_back({lo, hi});
  }
  SusieOut out;
  out.fixed.assign(M, 0.0); out.init.assign(M, 0.0);
  std::vector<std::vector<CsRow>> rowsb(nb);
  const double prec = n / c.susie_e;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
  for (int b = 0; b < nb; ++b) {
    if (win[b].empty()) continue;
    const Block16& B = P[b];
    std::vector<int> tt;
    for (int t = 0; t < B.ld; ++t) if (B.lambda[t] > c.lam_eps) tt.push_back(t);
    const int kt = (int)tt.size();
    auto Frow = [&](int64_t j, std::vector<double>& f) {
      const int16_t* qj = B.Q.data() + (size_t)(j - off[b]) * B.ld;
      f.resize(kt);
      for (int i = 0; i < kt; ++i) f[i] = (double)qj[tt[i]] * (double)B.c[tt[i]];
    };
    std::vector<double> r(kt);
    for (int i = 0; i < kt; ++i) r[i] = W[b][tt[i]];
    const int L = c.susie_L, nw = (int)win[b].size();
    struct Eff { std::vector<double> a, m, s2; double V = 0; };
    std::vector<std::vector<Eff>> E(nw, std::vector<Eff>(L));
    std::vector<std::vector<std::vector<double>>> Fw(nw);
    std::vector<std::vector<double>> dg(nw);
    for (int w = 0; w < nw; ++w) {
      const int m = (int)(win[b][w].second - win[b][w].first);
      Fw[w].resize(m); dg[w].resize(m);
      for (int k = 0; k < m; ++k) {
        Frow(win[b][w].first + k, Fw[w][k]);
        double d = 0; for (double x : Fw[w][k]) d += x * x;
        dg[w][k] = prec * d;
      }
      for (auto& e : E[w]) { e.a.assign(m, 0.0); e.m.assign(m, 0.0); e.s2.assign(m, 0.0); }
    }
    auto addfit = [&](int w, const Eff& e, double sgn) {  // r -= sgn * F (a m)
      for (std::size_t k = 0; k < e.a.size(); ++k) {
        const double v = e.a[k] * e.m[k];
        if (v == 0) continue;
        for (int i = 0; i < kt; ++i) r[i] -= sgn * Fw[w][k][i] * v;
      }
    };
    for (int it = 0; it < c.susie_maxit; ++it) {
      double change = 0, scale = 1e-12;
      for (int w = 0; w < nw; ++w) {
        const int m = (int)Fw[w].size();
        for (int l = 0; l < L; ++l) {
          Eff& e = E[w][l];
          addfit(w, e, -1.0);  // add back
          std::vector<double> sc(m);
          for (int k = 0; k < m; ++k) { double s = 0; for (int i = 0; i < kt; ++i) s += Fw[w][k][i] * r[i]; sc[k] = prec * s; }
          auto lml = [&](double lv) {
            const double V = std::exp(lv);
            double mx = -INFINITY; std::vector<double> lb(m);
            for (int k = 0; k < m; ++k) { const double v = V / (1 + dg[w][k] * V); lb[k] = (sc[k] * v * sc[k] - std::log1p(dg[w][k] * V)) / 2; mx = std::max(mx, lb[k]); }
            double sm = 0; for (int k = 0; k < m; ++k) sm += std::exp(lb[k] - mx);
            return mx + std::log(sm) - std::log((double)m);
          };
          double a = std::log(c.susie_vlo), bb = std::log(c.susie_vhi);
          const double gr = (std::sqrt(5.0) - 1) / 2;
          double c1 = bb - gr * (bb - a), c2 = a + gr * (bb - a), f1 = lml(c1), f2 = lml(c2);
          for (int g = 0; g < 80 && bb - a > 1e-5; ++g) {
            if (f1 > f2) { bb = c2; c2 = c1; f2 = f1; c1 = bb - gr * (bb - a); f1 = lml(c1); }
            else { a = c1; c1 = c2; f1 = f2; c2 = a + gr * (bb - a); f2 = lml(c2); }
          }
          const double lv = (a + bb) / 2, best = lml(lv);
          std::vector<double> old(m);
          for (int k = 0; k < m; ++k) old[k] = e.a[k] * e.m[k];
          if (best > 0) {
            e.V = std::exp(lv);
            double mx = -INFINITY; std::vector<double> lb(m);
            for (int k = 0; k < m; ++k) {
              const double v = e.V / (1 + dg[w][k] * e.V);
              e.s2[k] = v; e.m[k] = v * sc[k];
              lb[k] = (sc[k] * v * sc[k] - std::log1p(dg[w][k] * e.V)) / 2; mx = std::max(mx, lb[k]);
            }
            double sm = 0; for (int k = 0; k < m; ++k) { e.a[k] = std::exp(lb[k] - mx); sm += e.a[k]; }
            for (int k = 0; k < m; ++k) e.a[k] /= sm;
          } else { e.V = 0; std::fill(e.a.begin(), e.a.end(), 0.0); std::fill(e.m.begin(), e.m.end(), 0.0); }
          for (int k = 0; k < m; ++k) { change = std::max(change, std::fabs(e.a[k] * e.m[k] - old[k])); scale = std::max(scale, std::fabs(e.a[k] * e.m[k])); }
          addfit(w, e, 1.0);
        }
      }
      if (change < c.susie_tol * scale) break;
    }
    // credible sets, purity, CS composites
    std::vector<CsRow>& R = rowsb[b];
    for (int w = 0; w < nw; ++w)
      for (int l = 0; l < L; ++l) {
        const Eff& e = E[w][l];
        if (!(e.V > 0)) continue;
        const int m = (int)e.a.size();
        std::vector<int> o(m);
        for (int k = 0; k < m; ++k) o[k] = k;
        std::sort(o.begin(), o.end(), [&](int x, int y) { return e.a[x] > e.a[y]; });
        CsRow row; row.block = b; row.lo = (int)win[b][w].first; row.hi = (int)win[b][w].second; row.l = l; row.V = e.V;
        double cum = 0;
        for (int k : o) { row.cs.push_back(row.lo + k); row.alpha.push_back(e.a[k]); row.mu.push_back(e.m[k]); cum += e.a[k]; if (cum >= c.cs_cover) break; }
        double pur = 1;
        const int ncs = (int)row.cs.size(), np = std::min(ncs, 500);
        for (int x = 0; x < np && pur >= c.purity_min; ++x)
          for (int y = x + 1; y < np; ++y) {
            const auto& fx = Fw[w][row.cs[x] - row.lo]; const auto& fy = Fw[w][row.cs[y] - row.lo];
            double sxy = 0, sxx = 0, syy = 0;
            for (int i = 0; i < kt; ++i) { sxy += fx[i] * fy[i]; sxx += fx[i] * fx[i]; syy += fy[i] * fy[i]; }
            pur = std::min(pur, std::fabs(sxy) / std::sqrt(std::max(sxx * syy, 1e-300)));
          }
        if (ncs > 500) pur = 0;  // too wide to be a single signal
        row.purity = pur; row.pure = pur >= c.purity_min;
        R.push_back(row);
      }
    // joint OLS of w on the pure CS composites of the block; Pratt per CS
    std::vector<int> ip;
    for (int i = 0; i < (int)R.size(); ++i) if (R[i].pure) ip.push_back(i);
    const int np = (int)ip.size();
    if (!np) continue;
    Eigen::MatrixXd G0(kt, np);
    G0.setZero();
    for (int a = 0; a < np; ++a) {
      CsRow& row = R[ip[a]];
      std::vector<double> f;
      double wb = 0;
      for (std::size_t k = 0; k < row.cs.size(); ++k) {
        const double wt = row.alpha[k] * (row.mu[k] >= 0 ? 1.0 : -1.0);
        Frow(row.cs[k], f);
        for (int i = 0; i < kt; ++i) G0(i, a) += wt * f[i];
        wb += wt * bh[row.cs[k]];
      }
      row.wb = wb; row.wrw = G0.col(a).squaredNorm();
    }
    Eigen::VectorXd y(kt);
    for (int i = 0; i < kt; ++i) y[i] = W[b][tt[i]];
    const Eigen::VectorXd g0 = (G0.transpose() * G0).ldlt().solve(G0.transpose() * y);
    for (int a = 0; a < np; ++a) { CsRow& row = R[ip[a]]; row.gamma = g0[a]; row.pratt = g0[a] * row.wb; }
    // [PI 05:40] collinearity: the CS with a negative Pratt index are dropped once and the rest refitted
    std::vector<int> keep;
    for (int a = 0; a < np; ++a) { if (R[ip[a]].pratt < 0) R[ip[a]].dropped = true; else keep.push_back(a); }
    if ((int)keep.size() < np && !keep.empty()) {
      Eigen::MatrixXd G1(kt, (int)keep.size());
      for (std::size_t a = 0; a < keep.size(); ++a) G1.col(a) = G0.col(keep[a]);
      const Eigen::VectorXd g1 = (G1.transpose() * G1).ldlt().solve(G1.transpose() * y);
      for (std::size_t a = 0; a < keep.size(); ++a) { CsRow& row = R[ip[keep[a]]]; row.gamma = g1[a]; row.pratt = g1[a] * row.wb; }
    }
  }
  // outliers: largest Pratt first, at most outlier_max
  std::vector<std::pair<int, int>> pr;
  for (int b = 0; b < nb; ++b)
    for (int i = 0; i < (int)rowsb[b].size(); ++i) {
      const CsRow& row = rowsb[b][i];
      if (row.pure && !row.dropped && row.pratt > c.pratt_min && std::fabs(row.gamma) <= c.gamma_ratio_max * std::fabs(row.wb / std::max(row.wrw, 1e-300)))
        pr.push_back({b, i});
    }
  std::sort(pr.begin(), pr.end(), [&](const std::pair<int, int>& x, const std::pair<int, int>& y) { return rowsb[x.first][x.second].pratt > rowsb[y.first][y.second].pratt; });
  if ((int)pr.size() > c.outlier_max) pr.resize(c.outlier_max);
  for (auto& x : pr) rowsb[x.first][x.second].outlier = true;
  // per block: joint OLS of w on the outlier composites only (gamma of the outliers), fixed = W gamma; init from the others
  for (int b = 0; b < nb; ++b) {
    std::vector<CsRow>& R = rowsb[b];
    std::vector<int> io;
    for (int i = 0; i < (int)R.size(); ++i) {
      if (R[i].outlier) io.push_back(i);
      else if (R[i].pure) for (std::size_t k = 0; k < R[i].cs.size(); ++k) out.init[R[i].cs[k]] += R[i].alpha[k] * R[i].mu[k];
    }
    if (!io.empty()) {
      const Block16& B = P[b];
      std::vector<int> tt;
      for (int t = 0; t < B.ld; ++t) if (B.lambda[t] > c.lam_eps) tt.push_back(t);
      const int kt = (int)tt.size(), no = (int)io.size();
      Eigen::MatrixXd G = Eigen::MatrixXd::Zero(kt, no);
      for (int a = 0; a < no; ++a) {
        const CsRow& row = R[io[a]];
        for (std::size_t k = 0; k < row.cs.size(); ++k) {
          const double wt = row.alpha[k] * (row.mu[k] >= 0 ? 1.0 : -1.0);
          const int16_t* qj = B.Q.data() + (size_t)(row.cs[k] - off[b]) * B.ld;
          for (int i = 0; i < kt; ++i) G(i, a) += wt * (double)qj[tt[i]] * (double)B.c[tt[i]];
        }
      }
      Eigen::VectorXd y(kt);
      for (int i = 0; i < kt; ++i) y[i] = W[b][tt[i]];
      const Eigen::VectorXd g = (G.transpose() * G).ldlt().solve(G.transpose() * y);
      out.h2_out += (G * g).squaredNorm();
      for (int a = 0; a < no; ++a) {
        CsRow& row = R[io[a]];
        row.gamma = g[a];
        for (std::size_t k = 0; k < row.cs.size(); ++k) out.fixed[row.cs[k]] += g[a] * row.alpha[k] * (row.mu[k] >= 0 ? 1.0 : -1.0);
      }
    }
    for (auto& row : R) out.rows.push_back(row);
  }
  return out;
}

// v -= F' (F fixed) restricted to block b: the whitened fit of the fixed weights, taken off w
void take_off(const std::vector<Block16>& P, const std::vector<int64_t>& off, const std::vector<double>& fixed, double lam_eps,
              std::vector<std::vector<double>>& W) {
  for (std::size_t b = 0; b < P.size(); ++b) {
    const Block16& B = P[b];
    for (int j = 0; j < B.nk; ++j) {
      const double x = fixed[off[b] + j];
      if (x == 0) continue;
      const int16_t* qj = B.Q.data() + (size_t)j * B.ld;
      for (int t = 0; t < B.ld; ++t) if (B.lambda[t] > lam_eps) W[b][t] -= (double)qj[t] * (double)B.c[t] * x;
    }
  }
}

// (R x)_j on the stored panel: F_j' (F' x)
std::vector<double> r_times(const std::vector<Block16>& P, const std::vector<int64_t>& off, const std::vector<double>& x) {
  std::vector<double> y(x.size(), 0.0);
  for (std::size_t b = 0; b < P.size(); ++b) {
    const Block16& B = P[b];
    std::vector<double> u(B.ld, 0.0);
    bool any = false;
    for (int j = 0; j < B.nk; ++j) {
      const double v = x[off[b] + j];
      if (v == 0) continue;
      any = true;
      const int16_t* qj = B.Q.data() + (size_t)j * B.ld;
      for (int t = 0; t < B.ld; ++t) u[t] += (double)qj[t] * (double)B.c[t] * v;
    }
    if (!any) continue;
    for (int j = 0; j < B.nk; ++j) {
      const int16_t* qj = B.Q.data() + (size_t)j * B.ld;
      double s = 0;
      for (int t = 0; t < B.ld; ++t) s += (double)qj[t] * (double)B.c[t] * u[t];
      y[off[b] + j] = s;
    }
  }
  return y;
}

}  // namespace

// SBayesRC pipeline of fast_chain.py with the noise mixture over blocks (see the top of the file). blocks / keep: panel blocks and their 0-based eigen rows with data; z, n: z-score
// and sample size per kept SNP (blocks concatenated): bhat = z / sqrt(n + z^2) (summarystat_impute BETA), N = median n;
// af: effect-allele frequency; A: kept SNPs x C annotation matrix (C may be 0); bin_file: LD-bin list ("" = no
// suppression), bin_start: first panel row of each block in it, n_panel: panel SNPs; control: sbayesrc_control();
// replay: NULL, or list(normal, seed (character), chisq) of recorded draws (validation against the original only).
// [[Rcpp::export]]
Rcpp::List sbayesrc_noisedelta_cpp(const std::vector<std::string>& files, const std::vector<std::string>& cross, Rcpp::IntegerVector blocks, Rcpp::List keep, Rcpp::NumericVector z,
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
    std::vector<Eigen::MatrixXf> turn(nb);  // rotation of the blocks with SNPs without data (block_restrict.h)
    std::vector<int> ld0(nb);               // eigen dimension before the rotation
    const double miss_floor = Rcpp::as<double>(control["miss_floor"]);
    const double cut_max = *std::max_element(cutoffs.begin(), cutoffs.end());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
#endif
    for (int b = 0; b < nb; ++b) {
      try {
        P[b] = plink4r::read_block16(files[b], kv[b]);
        ld0[b] = P[b].ld;
        turn[b] = plink4r::restrict_block16(P[b], miss_floor, cut_max);
        if (turn[b].size() > 0) ld0[b] = (int)turn[b].rows();
      }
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
        if (ch.H[b].ka < ld0[b] || ch.H[b].kb < ld0[b + 1]) throw std::runtime_error("H smaller than the eigen blocks: " + cross[b]);
        plink4r::restrict_cross(ch.H[b], ld0[b], ld0[b + 1], turn[b], turn[b + 1]);
      } catch (const std::exception& e) { err[b] = e.what(); }
    }
    for (int b = 0; b < nb; ++b) if (!err[b].empty()) Rcpp::stop("block %d: %s", blocks[b], err[b].c_str());
    std::vector<Eigen::MatrixXf>().swap(turn);
    for (int b = 0; b < nb; ++b) {
      if (b == 0 || ch.H[b - 1].ka == 0) ch.runs.emplace_back();
      ch.runs.back().push_back(b);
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
    std::vector<std::vector<double>> W_t = wfull(P, off, bh_t, c.lam_eps, T), W = wfull(P, off, bh, c.lam_eps, T);
    // SuSiE outliers on the full data: taken off w (full and pseudo training) and off the pseudo validation bhat
    const SusieOut so = susie_outliers(P, off, W, bh, z, N, c, T);
    take_off(P, off, so.fixed, c.lam_eps, W);
    take_off(P, off, so.fixed, c.lam_eps, W_t);
    {
      const std::vector<double> rf = r_times(P, off, so.fixed);
      for (int64_t j = 0; j < M; ++j) bh_v[j] -= rf[j];
    }
    if (c.h2_start > 0) c.h2_start = c.vg_start_mult * std::max(c.h2_start - so.h2_out, 1e-6);  // [PI 17:14] start at Vg x 1.5
    // the chain starts at the other pure CS (sum alpha mu)
    FitState init0;
    {
      init0.beta_last = so.init;
      const std::vector<double> t0 = theta_from_pi(c.pi0);
      init0.theta.assign(t0.size() * q, 0.0);
      for (std::size_t l = 0; l < t0.size(); ++l) init0.theta[l * q] = t0[l];
      double pg = 0;
      for (std::size_t k = 0; k < c.gam.size(); ++k) pg += c.pi0[k] * c.gam[k];
      if (!(c.h2_start > 0)) Rcpp::stop("sbayesrc_noisedelta needs h2_start > 0 (the start of sigma2)");
      init0.s2 = c.h2_start / M / pg;
    }
    // warm-start chain over the cutoffs on the pseudo training data
    std::vector<double> ch_cut, ch_r, ch_r2, ch_sec;
    std::vector<int> ch_k;
    std::vector<FitState> states;
    states.reserve(cutoffs.size());
    const FitState* init = &init0;
    for (double cut : cutoffs) {
      const auto t0 = std::chrono::steady_clock::now();
      const std::vector<int> ks = kcut(P, cut);
      FitOut r = fit(P, off, ks, ch, W_t, n_t, F, q, chain_iter, chain_burn, init, sup, c, *rng, T, 1,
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
    FitOut r = fit(P, off, kcut(P, cutoffs[ich]), ch, W, N, F, q, main_iter, main_burn, &states[ich], sup, c, *rng, T,
                   main_thin, rec, &bh, true);
    if (r.ew_adapt.empty()) Rcpp::stop("main_burn too short for the one-step adjustment of the e weights");
    const double main_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    Rcpp::NumericVector beta(M), bstd(M);
    for (int64_t j = 0; j < M; ++j) {
      const double p = af[j];
      bstd[j] = r.beta[j] + so.fixed[j];
      beta[j] = bstd[j] / std::sqrt(std::max(2 * p * (1 - p), c.het_floor));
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
        Rcpp::_["comp_pi"] = r.pi_mean, Rcpp::_["block_e"] = r.eb_mean, Rcpp::_["block_tau2"] = r.tb_mean, Rcpp::_["vg_beta"] = prs_var_chain(P, off, std::vector<double>(bstd.begin(), bstd.end()), ch, T),  // the output beta: chain + outliers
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
        Rcpp::_["outliers"] = [&]() {
          std::vector<int> blk, lo, hi, l, nc, top, isout, drop;
          std::vector<double> V, pur, wb, wrw, gam, prt, atop, mtop;
          for (const auto& row : so.rows) {
            blk.push_back(blocks[row.block]); lo.push_back(row.lo + 1); hi.push_back(row.hi); l.push_back(row.l + 1);
            nc.push_back((int)row.cs.size()); top.push_back(row.cs[0] + 1); atop.push_back(row.alpha[0]); mtop.push_back(row.mu[0]);
            V.push_back(row.V); pur.push_back(row.purity); wb.push_back(row.wb); wrw.push_back(row.wrw); gam.push_back(row.gamma);
            prt.push_back(row.pratt); isout.push_back(row.outlier ? 1 : 0); drop.push_back(row.dropped ? 1 : 0);
          }
          return Rcpp::DataFrame::create(Rcpp::_["block"] = blk, Rcpp::_["lo"] = lo, Rcpp::_["hi"] = hi, Rcpp::_["effect"] = l,
                                         Rcpp::_["V"] = V, Rcpp::_["cs_size"] = nc, Rcpp::_["purity"] = pur, Rcpp::_["top"] = top,
                                         Rcpp::_["alpha_top"] = atop, Rcpp::_["mu_top"] = mtop, Rcpp::_["w_bhat"] = wb,
                                         Rcpp::_["w_R_w"] = wrw, Rcpp::_["gamma"] = gam, Rcpp::_["pratt"] = prt, Rcpp::_["dropped"] = drop, Rcpp::_["outlier"] = isout);
        }(),
        Rcpp::_["fixed"] = so.fixed, Rcpp::_["h2_outliers"] = so.h2_out,
        Rcpp::_["nnz"] = nnz, Rcpp::_["pi_adapt"] = r.pi_adapt, Rcpp::_["e_weights_adapt"] = r.ew_adapt,
        Rcpp::_["class_mass"] = r.class_mass, Rcpp::_["main_seconds"] = main_sec, Rcpp::_["n_bins"] = (double)n_bins,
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
