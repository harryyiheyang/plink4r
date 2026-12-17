// Int16 eigen panels, consecutive cross factors and projected summaries.
#ifndef PLINK4R_PRS_CHAIN_PANEL_H
#define PLINK4R_PRS_CHAIN_PANEL_H
#include <RcppEigen.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
#include "eigen_int16.h"
#include "resources.h"
#include "prs_discrete.h"

namespace plink4r { namespace chain {
using Vec = std::vector<double>;
using Mat = std::vector<Vec>;
using Ids = std::vector<int>;
using Index = std::vector<int64_t>;
using Panel = std::vector<Block16>;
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

// cross-block factor H of blocks a, a + 1 (panel H_<a>_<a+1>.bin, int16 column-major ka x kb, h = q * scale[col])
struct Cross {
  int ka = 0, kb = 0;  // stored sizes (0: no link)
  std::vector<int16_t> q;
  std::vector<float> sc;
};

inline Cross read_cross(const std::string& path, int a, int b) {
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
inline void cross_mul(const Cross& X, const double* x, int na, int nb, double* out) {
  std::fill(out, out + na, 0.0);
  for (int j = 0; j < nb; ++j) {
    const double v = x[j] * X.sc[j];
    if (v == 0) continue;
    const int16_t* col = X.q.data() + (size_t)j * X.ka;
#pragma omp simd
    for (int i = 0; i < na; ++i) out[i] += col[i] * v;
  }
}

// out (nb) = H[0:na, 0:nb]' y (na)
inline void cross_tmul(const Cross& X, const double* y, int na, int nb, double* out) {
  for (int j = 0; j < nb; ++j) {
    const int16_t* col = X.q.data() + (size_t)j * X.ka;
    double s = 0;
#pragma omp simd reduction(+ : s)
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

// Correlate the pseudo split once on the stored panel, outside MCMC.
void correlate_split(Mat& z, const Chain& ch, int threads);

// beta' R beta of the completed LD on the stored panel: sum_t g_t' g_t + 2 g_t' l_t, g_t = F_t' beta_t
inline double prs_var_chain(const std::vector<Block16>& P, const std::vector<int64_t>& off, const std::vector<double>& beta,
                     const Chain& ch, int threads) {
  const int nb = (int)P.size();
  std::vector<std::vector<double>> g(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
  for (int b = 0; b < nb; ++b) {
    const Block16& B = P[b];
    Vec acc(B.ld);
    for (int j = 0; j < B.nk; ++j) {
      const double x = beta[off[b] + j];
      if (x == 0.f) continue;
      const int16_t* qj = B.Q.data() + (size_t)j * B.ld;
      for (int t = 0; t < B.ld; ++t) acc[t] += qj[t] * x;
    }
    g[b].resize(B.ld);
    for (int t = 0; t < B.ld; ++t) g[b][t] = (double)B.c[t] * acc[t];
  }
  Vec sums(ch.runs.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
  for (int r = 0; r < (int)ch.runs.size(); ++r) {
    const std::vector<int>& run = ch.runs[r];
    std::vector<double> l, nxt;
    for (std::size_t i = 0; i < run.size(); ++i) {
      const int b = run[i], k = P[b].ld;
      double s = 0;
      for (int t = 0; t < k; ++t) s += g[b][t] * g[b][t] + (l.empty() ? 0.0 : 2 * g[b][t] * l[t]);
      sums[r] += s;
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
  return std::accumulate(sums.begin(),sums.end(),0.);
}

// w_b = c * (Q' b_b) / lambda (lambda <= lam_eps -> 0)
inline std::vector<std::vector<double>> wfull(const std::vector<Block16>& P, const std::vector<int64_t>& off,
                                       const std::vector<double>& bh, double lam_eps, int threads) {
  const int nb = (int)P.size();
  std::vector<std::vector<double>> W(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
  for (int b = 0; b < nb; ++b) {
    const Block16& B = P[b];
    Vec acc(B.ld);
    for (int j = 0; j < B.nk; ++j) {
      const double x = bh[off[b] + j];
      const int16_t* qj = B.Q.data() + (size_t)j * B.ld;
      for (int t = 0; t < B.ld; ++t) acc[t] += qj[t] * x;
    }
    W[b].resize(B.ld);
    for (int t = 0; t < B.ld; ++t) W[b][t] = B.lambda[t] > lam_eps ? (double)B.c[t] * acc[t] / B.lambda[t] : 0.0;
  }
  return W;
}

// eigen components kept at cutoff cut: all stored when cut >= file cutoff, else the fewest leading ones with
// cumsum(lambda) >= cut * sumLambda
inline std::vector<int> kcut(const std::vector<Block16>& P, double cut) {
  std::vector<int> k(P.size());
  for (std::size_t b = 0; b < P.size(); ++b) {
    const Block16& B = P[b];
    if ((float)cut >= B.file_cut) { k[b] = B.ld; continue; }
    double cum = 0;
    int i = 0;
    for (; i < B.ld; ++i) { cum += B.lambda[i]; if (cum >= cut * B.sum_lambda) break; }
    k[b] = std::min(B.ld, i + 1);
  }
  return k;
}

// niter x ncol matrix from an iteration-major vector
inline Rcpp::NumericMatrix rec_mat(const std::vector<double>& v, int niter, int ncol) {
  Rcpp::NumericMatrix m(niter, ncol);
  if ((int64_t)v.size() != (int64_t)niter * ncol) return Rcpp::NumericMatrix(0, ncol);
  for (int i = 0; i < niter; ++i)
    for (int j = 0; j < ncol; ++j) m(i, j) = v[(size_t)i * ncol + j];
  return m;
}

inline void require(bool ok, const char* msg) {
  if (!ok) Rcpp::stop("%s", msg);
}

template<class T> inline T get(const Rcpp::List& x, const char* name) {
  return Rcpp::as<T>(x[name]);
}

inline double positive(const Rcpp::List& x, const char* name, bool zero = false) {
  if (Rf_xlength(x[name])!=1) Rcpp::stop("expected scalar %s",name);
  double y = get<double>(x, name);
  if (!std::isfinite(y) || (zero ? y < 0 : y <= 0)) Rcpp::stop("invalid %s", name);
  return y;
}

inline int count(const Rcpp::List& x, const char* name, bool zero = false) {
  const double y = positive(x, name, zero);
  if (y != std::floor(y) || y > std::numeric_limits<int>::max()) Rcpp::stop("invalid integer %s", name);
  return static_cast<int>(y);
}

inline uint64_t seed_value(const Rcpp::List& x, const char* name) {
  const double y=positive(x,name,true);
  if (y!=std::floor(y) || y>=std::ldexp(1.,std::numeric_limits<uint64_t>::digits))
    Rcpp::stop("invalid seed %s",name);
  return static_cast<uint64_t>(y);
}

struct Grid {
  Vec e, tau, p;
  static double total(const Vec& w) {
    double sum = 0;
    for (double x : w) {
      require(x > 0 && std::isfinite(x), "prior weights must be finite and positive");
      sum += x;
    }
    require(sum > 0 && std::isfinite(sum), "invalid prior total");
    return sum;
  }
  explicit Grid(const Rcpp::List& c) {
    const auto eg = get<Vec>(c,"e_grid"), tg = get<Vec>(c,"tau2_grid");
    const auto ew = get<Vec>(c,"weights"), tw = get<Vec>(c,"tau2_weights");
    require(eg.size()==ew.size() && tg.size()==tw.size(), "one weight per grid value required");
    const double floor = positive(c,"e_floor"), a = total(ew), b = total(tw);
    for (size_t i=0; i<eg.size(); ++i) for (size_t j=0; j<tg.size(); ++j) {
      require(std::isfinite(eg[i]) && eg[i]>=floor && std::isfinite(tg[j]) && tg[j]>=0, "invalid noise grid");
      e.push_back(eg[i]); tau.push_back(tg[j]); p.push_back((ew[i]/a)*(tw[j]/b));
    }
  }
};

struct Settings {
  Grid grid;
  Vec gam, logpi, theta, cuts;
  int K, threads, every, thin, main_n, main_burn, warm_n, warm_burn;
  double eps, het, nu, scale, start, vg_floor, train, relative, pseudo_e, pseudo_tau;
  bool class_prob;
  uint64_t noise_seed;
  Ids resid, record;
  explicit Settings(const Rcpp::List& c, int t) : grid(c), threads(resolve_threads(t)) {
    gam = get<Vec>(c,"gam"); logpi = get<Vec>(c,"pi0"); cuts = get<Vec>(c,"cutoffs");
    K = gam.size();
    if (logpi.empty() && K>=2) {
      const double spike=positive(c,"spike_share");
      logpi.assign(K,(1-spike)/(K-1)); logpi[0]=spike;
    }
    require(K>=2 && logpi.size()==gam.size() && gam[0]==0, "gam and pi0 must match, with the spike first");
    const double sum = Grid::total(logpi);
    double tail = 0;
    theta.resize(K-1);
    for (int k=K-1; k>=0; --k) {
      require(k==0 || (std::isfinite(gam[k]) && gam[k]>0), "the nonzero gam entries must be finite and positive");
      if (k<K-1) theta[k]=std::log(tail/logpi[k]);
      tail+=logpi[k]; logpi[k]=std::log(logpi[k]/sum);
    }
    require(!cuts.empty(), "empty cutoffs");
    for (double x : cuts) require(x>0 && x<=1, "cutoffs must be in (0,1]");
    every=count(c,"noise_every",true); thin=count(c,"main_thin");
    main_n=count(c,"main_iter"); main_burn=count(c,"main_burn",true);
    require(positive(c,"warm_burn_fraction",true)<1,"warm_burn_fraction must be below 1");
    warm_n=count(c,"chain_iter"); warm_burn=Rf_isNull(c["chain_burn"])
      ? static_cast<int>(warm_n*positive(c,"warm_burn_fraction",true)) : count(c,"chain_burn",true);
    require(main_n>main_burn && warm_n>warm_burn, "need 0 <= burn < iter for both fits");
    train=positive(c,"train_frac"); relative=positive(c,"rel_r_min",true);
    eps=positive(c,"lam_eps",true); het=positive(c,"het_floor"); vg_floor=positive(c,"vg_floor");
    nu=positive(c,"nu"); scale=Rf_isNull(c["sigma2_scale"]) ? 0. : positive(c,"sigma2_scale"); start=positive(c,"sigma2_start",true);
    pseudo_e=positive(c,"pseudo_e"); pseudo_tau=positive(c,"pseudo_tau2",true);
    class_prob=get<bool>(c,"class_prob"); noise_seed=seed_value(c,"noise_seed");
    record=get<Ids>(c,"record");
  }
};

struct Data {
  Settings c;
  Panel P;
  Chain ch;
  Index off;
  Ids block, id;
  Vec bh, train_bh, valid_bh, af, train_z;
  Mat W, W_train;
  double N, n_train;
  int M, nb;
  std::unique_ptr<Rng> rng;

  void read_panel(const std::vector<std::string>& files, const std::vector<std::string>& links,
                  const Rcpp::List& keep) {
    require(nb>0 && (int)files.size()==nb && (int)links.size()==nb && keep.size()==nb, "invalid panel file lists");
    P.resize(nb); ch.H.resize(nb); off.resize(nb+1);
    std::vector<Ids> kv(nb);
    for (int b=0; b<nb; ++b) {
      kv[b]=Rcpp::as<Ids>(keep[b]);
      require(!kv[b].empty(), "empty panel block");
      off[b+1]=off[b]+kv[b].size();
    }
    require(off.back()<=std::numeric_limits<int>::max(),"panel too large");
    M=off.back(); block.resize(M);
    std::vector<std::string> err(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(c.threads)
#endif
    for (int b=0; b<nb; ++b) try {
      P[b]=read_block16(files[b],kv[b]);
      std::fill(block.begin()+off[b],block.begin()+off[b+1],b);
      if (b+1<nb && !links[b].empty()) ch.H[b]=read_cross(links[b],id[b],id[b+1]);
    } catch (const std::exception& e) { err[b]=e.what(); }
    for (const auto& s:err) if (!s.empty()) Rcpp::stop("%s",s.c_str());
    int partial=0;
    for (int b=0; b<nb; ++b) {
      partial += P[b].nk!=P[b].m;
      if (ch.H[b].ka) require(ch.H[b].ka>=P[b].ld && ch.H[b].kb>=P[b+1].ld, "H smaller than eigen blocks");
      if (!b || !ch.H[b-1].ka) ch.runs.emplace_back();
      ch.runs.back().push_back(b);
    }
    if (partial) Rcpp::warning("%d partial LD blocks: projection uses full-panel eigenvalues; verify coverage",partial);
  }

  void split(const Rcpp::NumericVector& z, const Rcpp::NumericVector& n) {
    require(z.size()==M && n.size()==M && (int)af.size()==M,"summary lengths do not match panel");
    Vec nn(n.begin(),n.end());
    bh.resize(M);
    for (int j=0; j<M; ++j) {
      require(std::isfinite(af[j]) && af[j]>=0 && af[j]<=1,"invalid allele frequency");
      require(std::isfinite(z[j]) && std::isfinite(nn[j]) && nn[j]>1,"invalid summary");
      bh[j]=z[j]/std::hypot(std::sqrt(nn[j]),z[j]);
    }
    std::nth_element(nn.begin(),nn.begin()+M/2,nn.end());
    N=nn[M/2];
    if (!(M%2)) N=(N+*std::max_element(nn.begin(),nn.begin()+M/2))/2;
    n_train=std::nearbyint(c.train*N);
    require(n_train>0 && n_train<N,"empty pseudo-training or validation set");
    const double factor=std::sqrt(1/n_train-1/N);
    W=wfull(P,off,bh,c.eps,c.threads);
    W_train=W; train_bh.resize(M); train_z.resize(M); valid_bh.resize(M);
    // The marginal innovation on each block is standard normal. Across
    // blocks it follows the same Markov completion as the sampling noise.
    Mat innovation(nb);
    for (int b=0; b<nb; ++b) {
      innovation[b].resize(P[b].ld);
      for (double& u:innovation[b]) u=rng->normal();
    }
    correlate_split(innovation,ch,c.threads);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(c.threads)
#endif
    for (int b=0; b<nb; ++b) {
      const auto& B=P[b];
      Vec delta(B.ld), projected(B.ld);
      for (int t=0; t<B.ld; ++t) {
        double x=innovation[b][t];
        if (!(B.lambda[t]>c.eps)) continue;
        x*=factor*std::sqrt(c.pseudo_e+c.pseudo_tau/B.lambda[t]);
        W_train[b][t]+=x; delta[t]=B.c[t]*x; projected[t]=B.c[t]*W[b][t];
      }
      for (int j=off[b]; j<off[b+1]; ++j) {
        const auto* q=B.Q.data()+(size_t)(j-off[b])*B.ld;
        double x=0, full=0;
        for (int t=0; t<B.ld; ++t) { x+=q[t]*delta[t]; full+=q[t]*projected[t]; }
        train_bh[j]=full+x; valid_bh[j]=full-n_train*x/(N-n_train);
        const double m=std::abs(train_bh[j]);
        train_z[j]=m<1 ? m*std::sqrt(n_train/(1-m*m)) : INFINITY;
      }
    }
  }

  Data(const std::vector<std::string>& files, const std::vector<std::string>& links,
       Rcpp::IntegerVector ids, Rcpp::List keep, Rcpp::NumericVector z, Rcpp::NumericVector n,
       Rcpp::NumericVector freq, Rcpp::List control, Rcpp::Nullable<Rcpp::List> replay, int threads)
      : c(control,threads), id(ids.begin(),ids.end()), af(freq.begin(),freq.end()), nb(ids.size()) {
    read_panel(files,links,keep);
    for (int& j:c.record) { require(j>0 && j<=M,"record index outside fitted rows"); --j; }
    for (int x:get<Ids>(control,"resid_blocks")) {
      auto it=std::find(id.begin(),id.end(),x);
      if (it!=id.end()) c.resid.push_back(it-id.begin());
    }
    if (replay.isNotNull()) {
      Rcpp::List r(replay);
      auto p=std::make_unique<RngReplay>();
      p->nrm=get<Vec>(r,"normal"); p->chi=get<Vec>(r,"chisq");
      for (const auto& s:get<std::vector<std::string>>(r,"seed")) p->sd.push_back(std::stoull(s));
      rng=std::move(p);
    } else rng=std::make_unique<RngStd>(seed_value(control,"pseudo_seed"),seed_value(control,"seed"));
    split(z,n);
  }
};
} }
#endif
