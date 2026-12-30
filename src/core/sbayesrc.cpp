// SBayesRC (Zheng et al. 2024) for several traits in one run.
//
// Model of a trait, as the SBayesRC package: per LD block the eigenvectors kept at the cutoff give
//   w = Q beta + e,  Q = Lambda^{1/2} U',  w = Lambda^{-1/2} U' bhat,  e ~ N(0, Ve_b I / n_b),
//   beta_j | class k ~ N(0, gamma_k vg_scale Vg),  gamma_0 = 0,  Vg = beta' R beta of the last iteration,
//   P(class_j) by the annotations through nested probit models (sbayesrc_anno.h), or common proportions without them.
// Residual variance: an iteration draws Ve_b of a block only when sum beta_j^2 / beta' R_b beta > resam_thresh, the sign of LD
// that does not fit the summary statistics (scaled inverse chi^2, nue df, scale (nue - 2) / nue); a draw at or below ve_keep,
// and every other block, takes 1. In the burn-in, SNPs whose mean effect departs from the marginal one are removed.
// The cutoff is chosen by pseudo training and validation statistics. Ported from SBayesRC 0.2.6 (Zhili Zheng and Jian Zeng,
// GPL) in its multi-trait form, with the same arithmetic and order of draws.
//
// The traits are separate chains: they share the LD, the annotations and the random numbers, not a model. A chain is a lane:
// all chains lie side by side in the residuals and are computed by the same instructions (sbayesrc_kernel.h), so the LD is read
// from memory once for all. A trait gives the same result alone and with any others.
#include "sbayesrc.h"

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "eigen_bin.h"
#include "host.h"
#include "la_dispatch.h"
#include "sbayesrc_anno.h"
#include "sbayesrc_math.h"

namespace plink4r {
namespace {

using Eigen::MatrixXd;
using Eigen::VectorXf;

constexpr int kMaxClass = 8;

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---------------------------------------------------------------- LD

struct LdBlock {
  int m = 0, k = 0, start = 0;       // SNPs, eigenvectors held, first SNP
  float sum_lambda = 0;
  std::vector<float> lambda, scale;  // k
  std::vector<float> c2, inv_c;      // Q_tj = c_t code_tj, c_t = scale_t sqrt(lambda_t)
  std::vector<std::int16_t> q;       // k x m, SNP by SNP
  const std::int16_t* snp(int j) const { return q.data() + static_cast<std::size_t>(j) * k; }
};

// eigenvectors that reach the share cut of the variance
int eigen_cut(const float* lambda, int k, float sum_lambda, float cut) {
  float s = 0;
  const float need = cut * sum_lambda;
  for (int t = 0; t < k; ++t) {
    s += lambda[t];
    if (s >= need) return t + 1;
  }
  return k;
}

// Reads a block, keeps the eigenvectors of the cutoff cut, and writes U Lambda^{1/2} z over every stored eigenvector to
// noise (m x traits), z ~ N(0, 1) (none when noise is null).
LdBlock read_block(const std::string& path, int m, int start, double cut, std::uint64_t seed, int block, float* noise,
                   std::size_t ld_noise, int traits) {
  std::ifstream in;
  EigenHeader h = read_eigen_header(in, path, 0);
  if (h.m != m) throw std::runtime_error("the number of SNPs differs from the panel table: " + path);
  if (cut > h.file_thresh + 1e-6) throw std::runtime_error("the panel is stored at a smaller eigen cutoff: " + path);
  LdBlock b;
  b.m = m; b.start = start; b.sum_lambda = static_cast<float>(h.sum_lambda);
  b.k = eigen_cut(h.lambda.data(), h.k, b.sum_lambda, static_cast<float>(cut));
  b.lambda.assign(h.lambda.data(), h.lambda.data() + b.k);
  b.scale.resize(b.k); b.c2.resize(b.k); b.inv_c.resize(b.k);
  b.q.resize(static_cast<std::size_t>(m) * b.k);
  std::vector<std::int16_t> code(m);
  std::vector<float> u(m);
  std::vector<sb::Stream> z;
  if (noise)
    for (int t = 0; t < traits; ++t) z.emplace_back(seed, t, sb::TAG_PSEUDO, block);
  for (int i = 0; i < (noise ? h.k : b.k); ++i) {
    float sc = 1;
    if (h.p4r) {
      read_n(in, code.data(), m, path);
      sc = h.scale[i];
    } else {
      read_n(in, u.data(), m, path);
      float mx = 0;
      for (float x : u) mx = std::max(mx, std::fabs(x));
      if (mx > 0) sc = mx / 32767.0f;
      for (int j = 0; j < m; ++j)
        code[j] = static_cast<std::int16_t>(std::min(32767L, std::max(-32767L, std::lround(u[j] / sc))));
    }
    if (i < b.k) {
      b.scale[i] = sc;
      const double c = static_cast<double>(sc) * std::sqrt(std::max(static_cast<double>(b.lambda[i]), 0.0));
      b.c2[i] = static_cast<float>(c * c);
      b.inv_c[i] = c > 0 ? static_cast<float>(1.0 / c) : 0.0f;
      for (int j = 0; j < m; ++j) b.q[static_cast<std::size_t>(j) * b.k + i] = code[j];
    }
    if (noise)
      for (int t = 0; t < traits; ++t) {
        const float f = sc * std::sqrt(std::max(h.lambda[i], 0.0f)) * static_cast<float>(z[t].norm());
        float* y = noise + t * ld_noise + start;
        for (int j = 0; j < m; ++j) y[j] += f * code[j];
      }
  }
  return b;
}

// ---------------------------------------------------------------- one run of the sampler

struct ChainSpec {
  const float* bhat = nullptr;  // marginal effects of standardised genotypes
  VectorXf n;                   // sample size by block
  double cutoff = 0;
};

struct RunSpec {
  int niter = 0, burn = 0;
  const sb::AnnoData* anno = nullptr;
};

class Sampler {
 public:
  Sampler(const std::vector<LdBlock>& ld, int m, const std::vector<ChainSpec>& chains, const RunSpec& run,
          const SbayesrcControl& control, int threads);
  void run(const std::string& label, const std::function<void(const std::string&)>& progress);
  SbayesrcFit fit(int chain) const;

 private:
  struct Chain {
    float vg = 0;
    double cutoff = 0;
    VectorXf pi, n, ve, ve_scale;  // ve_scale: scale of the draw of Ve by block, -1: no draw
    const float* bhat = nullptr;
    float beta_floor = 0;
    sb::AnnoState anno;
    SbayesrcFit out;
    int anno_samples = 0;
  };
  struct Block {
    std::vector<int> k_lane;                 // eigenvectors of each lane, 0 for padding lanes
    std::vector<int> k_group;                // largest of each lane group
    int k_used = 0;
    std::vector<int> k_set, slot;            // distinct k_lane, and that of each lane
    std::vector<float> d;                    // m x k_set.size(): ||Q_j||^2 at each distinct k
    std::vector<std::vector<float>> buffer;  // storage of W
    std::vector<float*> W;                   // per group: k x lanes, residual c_t (w - Q beta)_t, 64-byte aligned
    std::vector<std::vector<float>> W0;      // W at beta = 0
  };

  void sweep(int iter);
  void sweep_block(int iter, int b);
  void update(int iter, int l);
  void remove_snps(int iter, int l);
  void anno_record(Chain& c, int l, float ssq);

  const std::vector<LdBlock>& ld_;
  const LaFns& K = la();
  const LaFns& L;  // products and updates of the lanes
  const sb::PhiTable& PT = sb::phiTable();
  const SbayesrcControl& ctl_;
  const RunSpec run_;
  const int m_, nb_, T, threads_;
  int VW, G, Tp, nk, n_probit, nc, p = 0;
  bool anno_;
  std::vector<int> lane_of_, chain_of_;
  std::vector<Chain> ch_;  // by lane
  std::vector<Block> blk_;
  // SNP by SNP, Tp lanes per SNP
  std::vector<float> beta_, beta_sum_, mean_, M2_;
  std::vector<std::uint16_t> last_up_, count_;  // samples at the last update of mean_ / M2_; draws of classes 1 ..
  std::vector<std::int8_t> class_;
  std::vector<std::uint8_t> removed_;
  // sums of a sweep by block, added in block order afterwards
  std::vector<double> n_class_, vg_class_, pi_sum_;
  std::vector<float> vg_, ssq_, rr_;
  std::vector<std::vector<double>> xl0_, xl_;       // X'l of model 0 (p x Tp) and of the others (T x (n_probit - 1) x p)
  std::vector<std::vector<sb::AnnoGram>> gram_;     // thread, lane
  std::vector<float> coef_, inv_s_, log_pi_;
};

Sampler::Sampler(const std::vector<LdBlock>& ld, int m, const std::vector<ChainSpec>& chains, const RunSpec& run,
                 const SbayesrcControl& control, int threads)
    : ld_(ld), L(la_lanes(static_cast<int>(chains.size()))), ctl_(control), run_(run), m_(m), nb_(static_cast<int>(ld.size())), T(static_cast<int>(chains.size())),
      threads_(threads), anno_(run.anno != nullptr) {
  nk = static_cast<int>(control.gamma.size());
  n_probit = nk - 1;
  VW = L.sb_lanes;
  G = (T + VW - 1) / VW;
  Tp = G * VW;
  nc = n_probit * Tp;
  // lanes by decreasing cutoff, so that the lanes of a group have similar numbers of eigenvectors
  chain_of_.resize(T);
  std::iota(chain_of_.begin(), chain_of_.end(), 0);
  std::stable_sort(chain_of_.begin(), chain_of_.end(), [&](int a, int b) { return chains[a].cutoff > chains[b].cutoff; });
  lane_of_.resize(T);
  for (int l = 0; l < T; ++l) lane_of_[chain_of_[l]] = l;

  VectorXf pi(nk);
  for (int k = 0; k < nk; ++k) pi[k] = static_cast<float>(control.pi0[k]);
  ch_.resize(T);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
#endif
  for (int l = 0; l < T; ++l) {
    const ChainSpec& s = chains[chain_of_[l]];
    Chain& c = ch_[l];
    c.cutoff = s.cutoff; c.pi = pi; c.n = s.n; c.bhat = s.bhat;
    c.ve = VectorXf::Ones(nb_);
    c.ve_scale = VectorXf::Constant(nb_, -1.0f);
    c.vg = static_cast<float>(control.h2_start);
    std::vector<float> a(m_);
    for (int j = 0; j < m_; ++j) a[j] = std::fabs(s.bhat[j]);
    const int q = static_cast<int>(control.qc_quantile * (m_ - 1));
    std::nth_element(a.begin(), a.begin() + q, a.end());
    c.beta_floor = a[q];
    SbayesrcFit& o = c.out;
    o.hsq.assign(run.niter, 0.0); o.ssq = o.nnz = o.ve = o.hsq;
    o.pi.assign(static_cast<std::size_t>(run.niter) * nk, 0.0); o.n_class = o.vg_class = o.pi;
    o.b_ve.assign(nb_, 0.0); o.b_vg = o.b_ssq = o.b_drawn = o.b_ve;
    if (anno_) {
      p = run.anno->p;
      c.anno.init(run.anno, pi, control.anno_scale, control.anno_df, control.anno_empty);
      o.anno_enrich.assign(p, 0.0); o.anno_enrich_sd = o.anno_enrich;
      o.anno_effect.assign(static_cast<std::size_t>(p) * n_probit, 0.0); o.anno_effect_sd = o.anno_effect;
      o.anno_prob.assign(static_cast<std::size_t>(p) * nk, 0.0);
    }
  }
  if (anno_) p = run.anno->p;

  blk_.resize(nb_);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
#endif
  for (int b = 0; b < nb_; ++b) {
    const LdBlock& B = ld_[b];
    Block& x = blk_[b];
    x.k_lane.assign(Tp, 0);
    for (int l = 0; l < T; ++l) x.k_lane[l] = eigen_cut(B.lambda.data(), B.k, B.sum_lambda, static_cast<float>(ch_[l].cutoff));
    x.k_group.resize(G); x.W.resize(G); x.W0.resize(G); x.buffer.resize(G);
    for (int g = 0; g < G; ++g) {
      x.k_group[g] = *std::max_element(x.k_lane.begin() + g * VW, x.k_lane.begin() + (g + 1) * VW);
      x.k_used = std::max(x.k_used, x.k_group[g]);
      x.buffer[g].assign(static_cast<std::size_t>(x.k_group[g]) * VW + 16, 0.0f);
      const std::size_t off = ((64 - (reinterpret_cast<std::uintptr_t>(x.buffer[g].data()) & 63)) & 63) / sizeof(float);
      x.W[g] = x.buffer[g].data() + off;
    }
    // W = c w = scale^2 sum_j code_j bhat_j
    std::vector<double> acc(B.k);
    for (int l = 0; l < T; ++l) {
      std::fill(acc.begin(), acc.end(), 0.0);
      for (int j = 0; j < B.m; ++j) {
        const double y = ch_[l].bhat[B.start + j];
        if (y == 0.0) continue;
        const std::int16_t* q = B.snp(j);
        for (int t = 0; t < B.k; ++t) acc[t] += static_cast<double>(q[t]) * y;
      }
      float* W = x.W[l / VW];
      for (int t = 0; t < x.k_lane[l]; ++t)
        W[static_cast<std::size_t>(t) * VW + l % VW] =
            static_cast<float>(static_cast<double>(B.scale[t]) * static_cast<double>(B.scale[t]) * acc[t]);
    }
    for (int g = 0; g < G; ++g) x.W0[g].assign(x.W[g], x.W[g] + static_cast<std::size_t>(x.k_group[g]) * VW);
    x.slot.assign(Tp, 0);
    for (int l = 0; l < T; ++l) {
      auto it = std::find(x.k_set.begin(), x.k_set.end(), x.k_lane[l]);
      if (it == x.k_set.end()) { x.k_set.push_back(x.k_lane[l]); it = x.k_set.end() - 1; }
      x.slot[l] = static_cast<int>(it - x.k_set.begin());
    }
    const int ns = static_cast<int>(x.k_set.size());
    x.d.resize(static_cast<std::size_t>(B.m) * ns);
    for (int j = 0; j < B.m; ++j) {
      const std::int16_t* q = B.snp(j);
      double s = 0;
      int t = 0;
      for (int i = ns - 1; i >= 0; --i) {  // k_set decreases, as the lanes
        for (; t < x.k_set[i]; ++t) s += static_cast<double>(B.c2[t]) * static_cast<double>(q[t]) * static_cast<double>(q[t]);
        x.d[static_cast<std::size_t>(j) * ns + i] = static_cast<float>(s);
      }
    }
  }

  const std::size_t mt = static_cast<std::size_t>(m_) * Tp, bt = static_cast<std::size_t>(nb_) * Tp;
  beta_.assign(mt, 0.0f); beta_sum_.assign(mt, 0.0f); mean_.assign(mt, 0.0f); M2_.assign(mt, 0.0f);
  last_up_.assign(mt, 0); count_.assign(mt * n_probit, 0);
  class_.assign(mt, 0); removed_.assign(mt, 0);
  n_class_.assign(bt * nk, 0.0); vg_class_ = pi_sum_ = n_class_;
  vg_.assign(bt, 0.0f); ssq_ = rr_ = vg_;
  inv_s_.assign(static_cast<std::size_t>(kMaxClass) * Tp, 1.0f);
  log_pi_.assign(static_cast<std::size_t>(Tp) * nk, 0.0f);
  if (anno_) {
    xl0_.assign(nb_, std::vector<double>(static_cast<std::size_t>(p) * Tp));
    xl_.assign(nb_, std::vector<double>(static_cast<std::size_t>(T) * (n_probit - 1) * p + 1));
    gram_.resize(threads_);
    for (auto& g : gram_) { g.resize(T); for (auto& x : g) x.init(p, n_probit); }
    coef_.assign(static_cast<std::size_t>(p) * nc, 0.0f);
  }
}

// One pass over the SNPs of a block. Per SNP one LD column gives the products with the residuals of all lanes; then, lane by
// lane, the class, the effect and the latent normals are drawn; then one update of the residuals of all lanes that changed.
void Sampler::sweep_block(int iter, int b) {
  int tid = 0;
#ifdef _OPENMP
  tid = omp_get_thread_num();
#endif
  const LdBlock& B = ld_[b];
  Block& x = blk_[b];
  const bool post = iter >= run_.burn;
  const int sample = iter - run_.burn + 1;
  const std::uint64_t key_block = sb::keyBlock(sb::keyIter(ctl_.seed, iter), b);
  const std::size_t TK = static_cast<std::size_t>(Tp) * nk;
  std::vector<float> prec(Tp, 0.0f), vd(Tp, 0.0f), v_k(static_cast<std::size_t>(kMaxClass) * Tp, 0.0f), f_k = v_k;
  for (int l = 0; l < T; ++l) prec[l] = ch_[l].n[b] / ch_[l].ve[b];
  const int ns = static_cast<int>(x.k_set.size()), ku = x.k_used;
  std::vector<float> xr(Tp), D(Tp), eta(anno_ ? nc : 1), qf(ku + 16), cq(ku + 16);
  std::vector<double> l0(Tp, 0.0), n_cl(TK, 0.0), vg_cl(TK, 0.0), pi_cl(TK, 0.0), ssq(Tp, 0.0);
  double *xl0 = nullptr, *xl = nullptr;
  if (anno_) {
    std::fill(xl0_[b].begin(), xl0_[b].end(), 0.0);
    std::fill(xl_[b].begin(), xl_[b].end(), 0.0);
    xl0 = xl0_[b].data(); xl = xl_[b].data();
  }
  float Dm[16];
  for (int j = 0; j < B.m; ++j) {
    const int idx = B.start + j;
    const std::uint64_t key = sb::keySnp(key_block, idx);
    const float u_class = static_cast<float>(sb::u01(key, sb::SLOT_DELTA));  // shared by the lanes
    bool have_z = false;
    float z = 0;
    const std::int16_t* a = nullptr;
    double u_latent = 0;
    if (anno_) {
      a = run_.anno->row(idx);
      K.sb_anno_eta(a, coef_.data(), p, nc, eta.data());
      u_latent = sb::u01(key, sb::SLOT_LATENT);
    }
    K.sb_floats(B.snp(j), qf.data(), ku);
    for (int g = 0; g < G; ++g) L.sb_dot(qf.data(), x.W[g], x.k_group[g], xr.data() + g * VW);

    float* beta = beta_.data() + static_cast<std::size_t>(idx) * Tp;
    std::int8_t* cl = class_.data() + static_cast<std::size_t>(idx) * Tp;
    const std::uint8_t* gone = removed_.data() + static_cast<std::size_t>(idx) * Tp;
    bool changed = false;

    // posterior variance v = 1 / (prec d_j + 1 / s_k) and f = sqrt(v / s_k), over the lanes; d_j = ||Q_j||^2
    const float* dj = x.d.data() + static_cast<std::size_t>(j) * ns;
    for (int l = 0; l < T; ++l) vd[l] = prec[l] * dj[x.slot[l]];
    for (int k = 1; k < nk; ++k) {
      Eigen::Map<Eigen::ArrayXf> v(v_k.data() + static_cast<std::size_t>(k) * Tp, T), f(f_k.data() + static_cast<std::size_t>(k) * Tp, T);
      Eigen::Map<const Eigen::ArrayXf> is(inv_s_.data() + static_cast<std::size_t>(k) * Tp, T), pd(vd.data(), T);
      v = (pd + is).inverse();
      f = (v * is).sqrt();
    }

    for (int l = 0; l < T; ++l) {
      float log_pi[kMaxClass];
      double below[kMaxClass];  // P(class <= i | class >= i)
      const std::size_t lo = static_cast<std::size_t>(l) * nk;
      if (anno_) {
        double cum = 0.0, left = 1.0;
        for (int i = 0; i < n_probit; ++i) {
          const float e = eta[static_cast<std::size_t>(i) * Tp + l];
          double lp, P;
          sb::logPhiAndPhiTab(PT, e, lp, P);
          double q = cum + sb::logPhiTab(PT, -static_cast<double>(e));
          if (q < -18.0) q = std::log(std::exp(q) + 1e-16);
          log_pi[i] = static_cast<float>(q);
          pi_cl[lo + i] += left * (1.0 - P) + 1e-16;
          below[i] = 1.0 - P;
          cum += lp; left *= P;
        }
        if (cum < -18.0) cum = std::log(std::exp(cum) + 1e-16);
        log_pi[n_probit] = static_cast<float>(cum);
        pi_cl[lo + n_probit] += left + 1e-16;
      } else {
        for (int k = 0; k < nk; ++k) log_pi[k] = log_pi_[lo + k];
      }
      const float e0 = anno_ ? eta[l] : 0.0f;
      const auto latent0 = [&]() {  // latent normal of model 0 below 0
        return e0 > 5.0f ? e0 - sb::tail01(e0, key, sb::SLOT_LATENT) : e0 + sb::qnorm01(below[0] * u_latent);
      };
      if (gone[l]) {
        cl[l] = -1;
        D[l] = 0.0f;
        if (anno_) l0[l] = latent0();
        continue;
      }
      const float old = beta[l];
      const float rhs = (xr[l] + dj[x.slot[l]] * old) * prec[l];
      float e[kMaxClass], prob[kMaxClass];
      e[0] = log_pi[0];
      float mx = e[0];
      for (int k = 1; k < nk; ++k) {
        e[k] = 0.5f * (v_k[static_cast<std::size_t>(k) * Tp + l] * rhs * rhs) + log_pi[k];
        if (e[k] > mx) mx = e[k];
      }
      float sum = 0;
      for (int k = 0; k < nk; ++k) {
        prob[k] = std::exp(e[k] - mx);
        if (k > 0) prob[k] *= f_k[static_cast<std::size_t>(k) * Tp + l];
        if (!std::isnan(prob[k])) sum += prob[k];
      }
      const float draw = u_class * sum;
      int d = 0;
      float cum = 0;
      for (int k = 0; k < nk; ++k) {
        if (!std::isnan(prob[k])) cum += prob[k];
        if (draw < cum) { d = k; break; }
      }
      cl[l] = static_cast<std::int8_t>(d);
      n_cl[lo + d] += 1.0;

      float y = 0.0f;
      if (d != 0) {
        if (!have_z) { z = static_cast<float>(sb::qnorm01(sb::u01(key, sb::SLOT_BETA))); have_z = true; }
        const float v = v_k[static_cast<std::size_t>(d) * Tp + l];
        y = v * rhs + std::sqrt(v) * z;
        const double y2 = static_cast<double>(y) * y;
        vg_cl[lo + d] += y2;
        ssq[l] += y2;
        const std::size_t s = static_cast<std::size_t>(idx) * Tp + l;
        beta_sum_[s] += y;
        if (post) {
          // running mean and sum of squares, with the zeros since the last nonzero draw taken in one step
          float mean = mean_[s], M2 = M2_[s];
          const int last = last_up_[s], zeros = sample - 1 - last;
          if (zeros > 0 && last > 0) {
            M2 += mean * mean * (static_cast<float>(last) * static_cast<float>(zeros) / static_cast<float>(last + zeros));
            mean *= static_cast<float>(last) / static_cast<float>(last + zeros);
          }
          const float dl = y - mean;
          mean += dl / sample;
          M2 += dl * (y - mean);
          mean_[s] = mean; M2_[s] = M2; last_up_[s] = static_cast<std::uint16_t>(sample);
          ++count_[s * n_probit + (d - 1)];
        }
      }
      D[l] = old - y;
      beta[l] = y;
      if (D[l] != 0.0f) changed = true;

      if (anno_) {
        if (d > 0) l0[l] = -e0 > 5.0f ? e0 + sb::tail01(-e0, key, sb::SLOT_LATENT)
                                      : e0 + sb::qnorm01(below[0] + (1.0 - below[0]) * u_latent);
        else l0[l] = latent0();
        if (d >= 1) {
          for (int i = 1; i <= std::min(d, n_probit - 1); ++i) {
            const std::uint64_t slot = sb::SLOT_LATENT + static_cast<std::uint64_t>(i) * sb::SLOT_LATENT_STRIDE;
            const float ei = eta[static_cast<std::size_t>(i) * Tp + l];
            const double lv = d > i ? sb::rtnormLower0(ei, below[i], key, slot) : sb::rtnormUpper0(ei, below[i], key, slot);
            K.sb_anno_add(a, p, &lv, 1, xl + (static_cast<std::size_t>(l) * (n_probit - 1) + (i - 1)) * p);
          }
          gram_[tid][l].add(d - 1, a);
        }
      }
    }
    if (anno_) K.sb_anno_add(a, p, l0.data(), Tp, xl0);

    if (changed) {
      K.sb_scale(qf.data(), B.c2.data(), cq.data(), ku);
      for (int g = 0; g < G; ++g) {
        bool any = false;
        for (int t = 0; t < VW; ++t) { Dm[t] = D[g * VW + t]; any = any || Dm[t] != 0.0f; }
        if (!any) continue;
        const int* kl = x.k_lane.data() + g * VW;
        int from = 0;
        for (int t = VW - 1; t >= 0; --t) {  // the lanes are sorted by decreasing k
          if (kl[t] > from) { L.sb_update(cq.data(), x.W[g], from, kl[t], Dm); from = kl[t]; }
          Dm[t] = 0.0f;
        }
      }
    }
  }
  std::copy(n_cl.begin(), n_cl.end(), n_class_.begin() + b * TK);
  std::copy(vg_cl.begin(), vg_cl.end(), vg_class_.begin() + b * TK);
  std::copy(pi_cl.begin(), pi_cl.end(), pi_sum_.begin() + b * TK);
  for (int l = 0; l < T; ++l) {  // beta' R beta = ||W0 - W||^2 and ||w - Q beta||^2, unscaled
    const float *W = x.W[l / VW], *W0 = x.W0[l / VW].data();
    double vg = 0, rr = 0;
    for (int t = 0; t < x.k_lane[l]; ++t) {
      const std::size_t i = static_cast<std::size_t>(t) * VW + l % VW;
      const double ic = B.inv_c[t], r = static_cast<double>(W[i]) * ic;
      const double g = (static_cast<double>(W0[i]) - static_cast<double>(W[i])) * ic;
      vg += g * g; rr += r * r;
    }
    const std::size_t i = static_cast<std::size_t>(b) * Tp + l;
    vg_[i] = static_cast<float>(vg); rr_[i] = static_cast<float>(rr); ssq_[i] = static_cast<float>(ssq[l]);
  }
}

void Sampler::sweep(int iter) {
  for (int l = 0; l < T; ++l) {
    Chain& c = ch_[l];
    for (int k = 0; k < nk; ++k) {
      const float s = static_cast<float>(ctl_.gamma[k]) * static_cast<float>(ctl_.vg_scale) * c.vg;
      inv_s_[static_cast<std::size_t>(k) * Tp + l] = 1.0f / s;
      if (!anno_) log_pi_[static_cast<std::size_t>(l) * nk + k] = std::log(c.pi[k]);
    }
    if (anno_) c.anno.coef(coef_.data(), nc, l, Tp);
  }
  for (auto& g : gram_) for (auto& x : g) x.clear();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
#endif
  for (int b = 0; b < nb_; ++b) sweep_block(iter, b);
}

// The parameters of one chain after a sweep.
void Sampler::update(int iter, int l) {
  Chain& c = ch_[l];
  SbayesrcFit& o = c.out;
  const int niter = run_.niter;
  const bool post = iter >= run_.burn;
  const auto at = [&](int b) { return static_cast<std::size_t>(b) * Tp + l; };
  const auto class_sum = [&](const std::vector<double>& x, int k) {
    double s = 0;
    for (int b = 0; b < nb_; ++b) s += x[at(b) * nk + k];
    return s;
  };
  if (anno_) for (int k = 0; k < nk; ++k) c.pi[k] = static_cast<float>(class_sum(pi_sum_, k) / m_);
  VectorXf vg(nb_), ssq(nb_);
  for (int b = 0; b < nb_; ++b) { vg[b] = vg_[at(b)]; ssq[b] = ssq_[at(b)]; }
  c.vg = vg.sum();
  const float ssq_all = ssq.sum();

  // residual variance: drawn where sum beta^2 / beta' R beta > resam_thresh
  const float nue = static_cast<float>(ctl_.nue), scale = (nue - 2) / nue;
  for (int b = 0; b < nb_; ++b) {
    const bool draw = !(vg[b] < ctl_.ve_eps || ssq[b] < ctl_.ve_eps) && ssq[b] / vg[b] > ctl_.resam_thresh;
    c.ve[b] = 1.0f;
    if (draw) {
      const float s = c.n[b] * rr_[at(b)] + nue * scale;
      sb::Stream rs(ctl_.seed, iter, sb::TAG_VARE, b);
      const float v = static_cast<float>(rs.invChiSq(blk_[b].k_lane[l] + nue, s));
      if (v > ctl_.ve_keep) c.ve[b] = v;
    }
    if (post) {
      const double w = 1.0 / (niter - run_.burn);
      o.b_ve[b] += w * c.ve[b]; o.b_vg[b] += w * vg[b]; o.b_ssq[b] += w * ssq[b]; o.b_drawn[b] += w * (c.ve[b] != 1.0f);
    }
  }

  std::vector<double> n(nk);
  for (int k = 0; k < nk; ++k) {
    n[k] = class_sum(n_class_, k);
    o.n_class[iter + static_cast<std::size_t>(k) * niter] = n[k];
    o.vg_class[iter + static_cast<std::size_t>(k) * niter] = ssq_all > 0 ? class_sum(vg_class_, k) / ssq_all : 0.0;
  }
  const bool record = anno_ && post && (iter + 1) % ctl_.thin == 0;
  if (anno_) {
    MatrixXd Xtl = MatrixXd::Zero(p, n_probit);
    for (int b = 0; b < nb_; ++b) {
      const double* x0 = xl0_[b].data();
      for (int a = 0; a < p; ++a) Xtl(a, 0) += x0[static_cast<std::size_t>(a) * Tp + l];
      const double* xh = xl_[b].data() + static_cast<std::size_t>(l) * (n_probit - 1) * p;
      for (int i = 1; i < n_probit; ++i)
        for (int a = 0; a < p; ++a) Xtl(a, i) += xh[static_cast<std::size_t>(i - 1) * p + a];
    }
    Xtl *= 1.0 / sb::kAnnoOne;
    for (std::size_t t = 1; t < gram_.size(); ++t) gram_[0][l].merge(gram_[t][l]);
    std::vector<std::int64_t> size(n_probit);
    size[0] = m_;
    for (int i = 1; i < n_probit; ++i) size[i] = static_cast<std::int64_t>(std::accumulate(n.begin() + i, n.end(), 0.0));
    c.anno.sample(Xtl, gram_[0][l], size, ctl_.seed, iter);
    if (record) anno_record(c, l, ssq_all);
  } else {
    sb::Stream rs(ctl_.seed, iter, sb::TAG_PI, 0);
    double s = 0;
    VectorXf g(nk);
    for (int k = 0; k < nk; ++k) { g[k] = static_cast<float>(rs.gamma(static_cast<float>(n[k]) + 1.0)); s += g[k]; }
    c.pi = g / s;
  }
  for (int k = 0; k < nk; ++k) o.pi[iter + static_cast<std::size_t>(k) * niter] = c.pi[k];
  o.hsq[iter] = c.vg;
  o.ssq[iter] = ssq_all;
  o.nnz[iter] = std::accumulate(n.begin() + 1, n.end(), 0.0);
  o.ve[iter] = c.ve.mean();
  if (!post && (iter + 1) % ctl_.qc_every == 0) remove_snps(iter, l);
}

// Removes the SNPs whose mean effect so far is inconsistent with the marginal one.
void Sampler::remove_snps(int iter, int l) {
  Chain& c = ch_[l];
  std::size_t r = 0;
  while (r + 1 < ctl_.qc_until.size() && !(iter < ctl_.qc_until[r])) ++r;
  const float same = static_cast<float>(ctl_.qc_same[r]), opposite = static_cast<float>(ctl_.qc_opposite[r]);
  for (int b = 0; b < nb_; ++b) {
    const LdBlock& B = ld_[b];
    for (int j = 0; j < B.m; ++j) {
      const std::size_t s = static_cast<std::size_t>(B.start + j) * Tp + l;
      if (removed_[s]) continue;
      const float mean = beta_sum_[s] / (iter + 1), bh = c.bhat[B.start + j];
      const float rate = std::abs((mean - bh) / bh);
      const bool same_sign = (bh >= 0.0f) == (mean >= 0.0f);
      if (!(std::abs(mean) > c.beta_floor && rate > (same_sign ? same : opposite))) continue;
      if (beta_[s] != 0) {
        const std::int16_t* q = B.snp(j);
        float* W = blk_[b].W[l / VW];
        for (int t = 0; t < blk_[b].k_lane[l]; ++t)
          W[static_cast<std::size_t>(t) * VW + l % VW] += beta_[s] * (B.c2[t] * static_cast<float>(q[t]));
      }
      beta_[s] = 0; beta_sum_[s] = 0; removed_[s] = 1;
      c.out.removed.push_back(B.start + j);
    }
  }
}

// Running means and sums of squares of the annotation results.
void Sampler::anno_record(Chain& c, int l, float ssq) {
  SbayesrcFit& o = c.out;
  const int n = ++c.anno_samples;
  const auto add = [n](double y, double& mean, double& M2) { const double d = y - mean; mean += d / n; M2 += d * (y - mean); };
  const std::vector<double> e = c.anno.enrichment(beta_.data() + l, Tp, ssq);
  const MatrixXd E = c.anno.effects(), P = c.anno.class_prob(E);
  for (int a = 0; a < p; ++a) add(e[a], o.anno_enrich[a], o.anno_enrich_sd[a]);
  for (std::size_t i = 0; i < o.anno_effect.size(); ++i) add(E.data()[i], o.anno_effect[i], o.anno_effect_sd[i]);
  for (std::size_t i = 0; i < o.anno_prob.size(); ++i) o.anno_prob[i] += (P.data()[i] - o.anno_prob[i]) / n;
}

void Sampler::run(const std::string& label, const std::function<void(const std::string&)>& progress) {
  const double t0 = now();
  for (int iter = 0; iter < run_.niter; ++iter) {
    sweep(iter);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
#endif
    for (int l = 0; l < T; ++l) update(iter, l);
    check_interrupt();
    if ((iter + 1) % ctl_.qc_every == 0 || iter + 1 == run_.niter)
      progress(format_text("%s: iteration %d of %d, %.1f s", label, iter + 1, run_.niter, now() - t0));
  }
}

SbayesrcFit Sampler::fit(int chain) const {
  const int l = lane_of_[chain], n = run_.niter - run_.burn;
  SbayesrcFit o = ch_[l].out;
  o.beta.resize(m_); o.sd.resize(m_); o.last.resize(m_); o.pip.resize(m_);
  for (int j = 0; j < m_; ++j) {
    const std::size_t s = static_cast<std::size_t>(j) * Tp + l;
    float mean = mean_[s], M2 = M2_[s];
    const int last = last_up_[s], zeros = n - last;
    if (zeros > 0 && last > 0) {
      M2 += mean * mean * (static_cast<float>(last) * static_cast<float>(zeros) / static_cast<float>(last + zeros));
      mean *= static_cast<float>(last) / static_cast<float>(last + zeros);
    }
    int in = 0;
    for (int k = 0; k < n_probit; ++k) in += count_[s * n_probit + k];
    o.beta[j] = mean;
    o.sd[j] = n > 1 ? std::sqrt(M2 / (n - 1)) : 0.0;
    o.last[j] = beta_[s];
    o.pip[j] = static_cast<double>(in) / n;
  }
  std::sort(o.removed.begin(), o.removed.end());
  const auto sd = [&](std::vector<double>& x) {
    for (double& v : x) v = ch_[l].anno_samples > 1 ? std::sqrt(v / (ch_[l].anno_samples - 1)) : 0.0;
  };
  sd(o.anno_enrich_sd); sd(o.anno_effect_sd);
  return o;
}

// beta' R beta of the LD held
double quad_ld(const std::vector<LdBlock>& ld, const std::vector<double>& beta, int threads) {
  std::vector<double> part(ld.size(), 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(threads)
#endif
  for (int b = 0; b < static_cast<int>(ld.size()); ++b) {
    const LdBlock& B = ld[b];
    std::vector<double> acc(B.k, 0.0);
    for (int j = 0; j < B.m; ++j) {
      const double y = beta[B.start + j];
      if (y == 0.0) continue;
      const std::int16_t* q = B.snp(j);
      for (int t = 0; t < B.k; ++t) acc[t] += static_cast<double>(q[t]) * y;
    }
    for (int t = 0; t < B.k; ++t) part[b] += static_cast<double>(B.c2[t]) * acc[t] * acc[t];
  }
  return std::accumulate(part.begin(), part.end(), 0.0);
}

// The rule of SBayesRC: the largest cutoff, unless another one predicts better by rel_r_min or the largest one is negative.
void choose_cutoff(SbayesrcTune& x, const std::vector<double>& cutoffs, double rel_r_min) {
  const int nc = static_cast<int>(cutoffs.size());
  const int base = static_cast<int>(std::max_element(cutoffs.begin(), cutoffs.end()) - cutoffs.begin());
  const int low = static_cast<int>(std::min_element(cutoffs.begin(), cutoffs.end()) - cutoffs.begin());
  int best = -1;
  x.rel_r.resize(nc);
  for (int i = 0; i < nc; ++i) {
    x.rel_r[i] = std::fabs(x.r[i] / x.r[base]);
    if (std::isfinite(x.r[i]) && std::isfinite(x.rel_r[i]) && x.r[i] > 0 && (best < 0 || x.rel_r[i] > x.rel_r[best])) best = i;
  }
  x.chosen = base;
  if (best < 0) { x.error = "no cutoff has a positive correlation: check the summary statistics"; return; }
  if (x.rel_r[best] > rel_r_min || x.r[base] < 0) x.chosen = best;
  if (x.chosen == low) x.error = "the smallest cutoff is the best one: add smaller cutoffs";
}

void check_control(const SbayesrcControl& c) {
  const std::size_t K = c.gamma.size();
  if (K < 2 || K > kMaxClass || c.pi0.size() != K) stop("gamma and pi0 must have the same length, 2 to 8");
  if (c.gamma[0] != 0) stop("the first value of gamma must be 0");
  if (c.cutoffs.empty()) stop("cutoffs is empty");
  if (c.burn < 0 || c.burn >= c.niter || c.tune_burn < 0 || c.tune_burn >= c.tune_iter) stop("the burn-in must be shorter than the run");
  if (c.niter - c.burn > 65535 || c.tune_iter - c.tune_burn > 65535) stop("at most 65535 iterations after the burn-in");
  if (c.thin < 1 || c.qc_every < 1) stop("thin and qc_every must be at least 1");
  if (c.qc_until.empty() || c.qc_until.size() != c.qc_same.size() || c.qc_until.size() != c.qc_opposite.size())
    stop("qc_rate needs three values per row");
}

}  // namespace

SbayesrcOut sbayesrc(const std::vector<std::string>& files, const std::vector<int>& m, MatrixView<double> Z,
                     MatrixView<double> N, int n_anno, const std::function<void(int, float*)>& anno,
                     const SbayesrcControl& control, int threads,
                     const std::function<void(const std::string&)>& progress) {
  check_control(control);
  const int nb = static_cast<int>(files.size()), M = Z.nrow(), T = Z.ncol(), nc = static_cast<int>(control.cutoffs.size());
  std::vector<int> start(nb + 1, 0);
  for (int b = 0; b < nb; ++b) start[b + 1] = start[b] + m[b];
  if (static_cast<int>(m.size()) != nb || start[nb] != M || N.nrow() != M || N.ncol() != T || T < 1)
    stop("Z and N must have one row per SNP of the blocks and one column per trait");
  const bool tune = nc > 1;
  SbayesrcOut out;

  // LD, read once at the largest cutoff, and the noise of the pseudo statistics
  double t0 = now();
  const double cut_max = *std::max_element(control.cutoffs.begin(), control.cutoffs.end());
  std::vector<float> noise(tune ? static_cast<std::size_t>(M) * T : 0, 0.0f);
  std::vector<LdBlock> ld(nb);
  std::vector<std::string> error(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(threads)
#endif
  for (int b = 0; b < nb; ++b) {
    try {
      ld[b] = read_block(files[b], m[b], start[b], cut_max, control.seed, b, tune ? noise.data() : nullptr, M, T);
    } catch (const std::exception& e) { error[b] = e.what(); }
  }
  for (const std::string& e : error) if (!e.empty()) stop(e);
  out.read_seconds = now() - t0;
  progress(format_text("read %d SNPs in %d blocks, %.1f s", M, nb, out.read_seconds));

  // bhat of standardised genotypes, the sample size of a block being the mean over its SNPs
  std::vector<float> bhat(static_cast<std::size_t>(M) * T), train(noise.size());
  std::vector<double> valid(noise.size());
  std::vector<ChainSpec> full(T), pseudo(T);
  for (int t = 0; t < T; ++t) {
    const std::size_t o = static_cast<std::size_t>(t) * M;
    full[t].bhat = bhat.data() + o; full[t].cutoff = cut_max; full[t].n.resize(nb);
    pseudo[t].bhat = train.data() + o; pseudo[t].n.resize(nb);
    for (int b = 0; b < nb; ++b) {
      double s = 0, st = 0;
      for (int j = start[b]; j < start[b + 1]; ++j) {
        const double n = N(j, t), z = Z(j, t), y = z / std::sqrt(n + z * z);
        s += n;
        bhat[o + j] = static_cast<float>(y);
        if (tune) {
          const double nt = std::nearbyint(n * control.train_frac), yt = y + std::sqrt(1 / nt - 1 / n) * noise[o + j];
          st += nt;
          train[o + j] = static_cast<float>(yt);
          valid[o + j] = (y * n - yt * nt) / (n - nt);
        }
      }
      full[t].n[b] = static_cast<float>(s / m[b]);
      pseudo[t].n[b] = static_cast<float>(st / m[b]);
    }
  }
  std::vector<float>().swap(noise);

  std::vector<int> run(0);
  if (tune) {
    t0 = now();
    std::vector<ChainSpec> chains;
    for (int t = 0; t < T; ++t)
      for (double cut : control.cutoffs) { chains.push_back(pseudo[t]); chains.back().cutoff = cut; }
    RunSpec spec;
    spec.niter = control.tune_iter; spec.burn = control.tune_burn;
    Sampler s(ld, M, chains, spec, control, threads);
    s.run("tuning", progress);
    out.tune.resize(T);
    for (int t = 0; t < T; ++t) {
      SbayesrcTune& x = out.tune[t];
      for (int i = 0; i < nc; ++i) {
        const SbayesrcFit f = s.fit(t * nc + i);
        double bv = 0;
        for (int j = 0; j < M; ++j) bv += f.beta[j] * valid[static_cast<std::size_t>(t) * M + j];
        x.r.push_back(bv / std::sqrt(quad_ld(ld, f.beta, threads)));
      }
      choose_cutoff(x, control.cutoffs, control.rel_r_min);
      full[t].cutoff = control.cutoffs[x.chosen];
    }
    out.tune_seconds = now() - t0;
  }
  std::vector<float>().swap(train);
  std::vector<double>().swap(valid);
  std::vector<ChainSpec> chains;
  for (int t = 0; t < T; ++t)
    if (!tune || out.tune[t].error.empty()) { run.push_back(t); chains.push_back(full[t]); }
  out.fit.resize(T);
  if (chains.empty()) return out;

  t0 = now();
  sb::AnnoData A;
  RunSpec spec;
  spec.niter = control.niter; spec.burn = control.burn;
  if (n_anno > 0) { A.load(M, n_anno, anno, threads); spec.anno = &A; }
  Sampler s(ld, M, chains, spec, control, threads);
  s.run("main run", progress);
  for (std::size_t i = 0; i < run.size(); ++i) out.fit[run[i]] = s.fit(static_cast<int>(i));
  out.fit_seconds = now() - t0;
  return out;
}

}  // namespace plink4r
