// The LD score equation is w - C g. For sampling covariance C/n this
// gives information n*C (C enters exactly once). Keep the original local
// D weighting as a working update when neighbouring noise levels differ.
#ifndef PLINK4R_PRS_CHAIN_TRANSITION_H
#define PLINK4R_PRS_CHAIN_TRANSITION_H
#include "prs_chain_panel.h"

namespace plink4r { namespace chain {
using Engine = std::mt19937_64;
inline double uniform(Engine& rng) { return std::uniform_real_distribution<double>()(rng); }

struct Draw {
  Vec beta;        // diffuse, excluding all additional effects
  Ids cls, noise;
  double s2;
};
struct Squares {
  int count=0;
  long double sum=0;
  void add(double x, double gam, int sign=1) {
    if (gam>0) { count+=sign; sum+=sign*(long double)x*x/gam; }
  }
};
inline Squares diffuse_squares(const Draw& d, const Settings& c) {
  Squares s;
  for (size_t j=0; j<d.cls.size(); ++j) if (d.cls[j]) s.add(d.beta[j],c.gam[d.cls[j]]);
  return s;
}

struct NormalUpdate {
  double mean, var, log_bf;
  NormalUpdate(double score, double info, double prior) {
    var=prior/(1+info*prior);
    mean=var*score;
    log_bf=(score*mean-std::log1p(info*prior))/2;
  }
};

struct Workspace {
  const Data& data;
  const Settings& c;
  const Mat& w;
  double n;
  Ids k;
  Draw state;
  Mat g, r, inv, left, right;
  Vec diag, rb, pip, phi, noise_p;
  Index edge_ops;
  Engine noise_rng;
  Index block_seed;
  Workspace(const Data& input, const Mat& W, double N, double cut, const Draw* init)
    : data(input), c(data.c), w(W), n(N), k(kcut(data.P,cut)), g(data.nb), r(data.nb),
      inv(data.nb), left(data.nb), right(data.nb), diag(data.M), rb(data.M), pip(data.M), phi(c.class_prob ? (size_t)data.M*c.K:0),
      noise_p(data.nb*c.grid.p.size()), edge_ops(data.nb), noise_rng(c.noise_seed), block_seed(data.nb) {
    double vg=0, pg=0;
    for (int b=0; b<data.nb; ++b) {
      while (k[b] && !(data.P[b].lambda[k[b]-1]>c.eps)) --k[b];
      require(k[b]>0,"block has no usable eigenvalue");
      g[b].assign(k[b],0); r[b].assign(w[b].begin(),w[b].begin()+k[b]); inv[b].resize(k[b]);
      left[b].resize(k[b]); right[b].resize(k[b]);
      double ss=0;
      for (int t=0; t<k[b]; ++t) {
        require(data.P[b].lambda[t]>c.eps && std::isfinite(data.P[b].lambda[t]),"invalid eigenvalues");
        ss+=w[b][t]*w[b][t]/(c.grid.e.front()+c.grid.tau.front()/data.P[b].lambda[t]);
      }
      vg+=std::max(ss-k[b]/n,0.);
    }
    if (init) state=*init;
    else {
      for (int l=1; l<c.K; ++l) pg+=std::exp(c.logpi[l])*c.gam[l];
      state.s2=c.start>0 ? c.start : std::max(c.vg_floor,vg)/(data.M*pg);
      state.cls.assign(data.M,0); state.beta.assign(data.M,0); state.noise.assign(data.nb,0);
    }
    data.rng->restart_fit();
  }

  double variance_scale() const { return c.scale>0 ? c.scale : state.s2; }

  void row_add(int b, int j, Vec& y, double x) const {
    const Block16& B=data.P[b];
    const auto* row=B.Q.data()+(size_t)(j-data.off[b])*B.ld;
#pragma omp simd
    for (int t=0; t<k[b]; ++t) y[t]+=row[t]*(double)B.c[t]*x;
  }
  double score(int b, int j, const Vec& y) const {
    const Block16& B=data.P[b];
    const auto* row=B.Q.data()+(size_t)(j-data.off[b])*B.ld;
    double value=0;
#pragma omp simd reduction(+ : value)
    for (int t=0; t<k[b]; ++t) value+=row[t]*(double)B.c[t]*inv[b][t]*y[t];
    return value;
  }
  void precision(int b) {
    const Block16& B=data.P[b];
    const int z=state.noise[b];
    for (int t=0; t<k[b]; ++t) inv[b][t]=n/(c.grid.e[z]+c.grid.tau[z]/B.lambda[t]);
    for (int j=data.off[b]; j<data.off[b+1]; ++j) {
      const auto* q=B.Q.data()+(size_t)(j-data.off[b])*B.ld;
      double d=0;
#pragma omp simd reduction(+ : d)
      for (int t=0; t<k[b]; ++t) {
        double f=q[t]*(double)B.c[t]; d+=f*f*inv[b][t];
      }
      diag[j]=d;
    }
  }
  // Messages exclude the receiving block. A missing edge resets the
  // message to zero. Each call only visits the immediate neighbour.
  void from_left(int b, Vec& buf) {
    if (!b || !data.ch.H[b-1].ka) return; // always zero at the run boundary
    buf.resize(k[b-1]);
    for (int t=0; t<k[b-1]; ++t) buf[t]=g[b-1][t]+left[b-1][t];
    cross_tmul(data.ch.H[b-1],buf.data(),k[b-1],k[b],left[b].data());
    ++edge_ops[b];
  }
  void from_right(int b, Vec& buf) {
    if (!data.ch.H[b].ka) return;
    buf.resize(k[b+1]);
    for (int t=0; t<k[b+1]; ++t) buf[t]=g[b+1][t]+right[b+1][t];
    cross_mul(data.ch.H[b],buf.data(),k[b],k[b+1],right[b].data());
    ++edge_ops[b];
  }
  void residual(int b) {
    for (int t=0; t<k[b]; ++t) r[b][t]=w[b][t]-g[b][t]-left[b][t]-right[b][t];
  }

  // Update the sampled local signal. All cross terms are supplied by
  // messages, never by sweeping the entire chain once per change.
  void change(int j, double delta) {
    if (delta==0) return;
    int b=data.block[j];
    const Block16& B=data.P[b];
    const auto* row=B.Q.data()+(size_t)(j-data.off[b])*B.ld;
#pragma omp simd
    for (int t=0; t<k[b]; ++t) {
      const double v=row[t]*(double)B.c[t]*delta;
      g[b][t]+=v;
      r[b][t]-=v;
    }
  }

  void initialise() {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(c.threads)
#endif
    for (int b=0; b<data.nb; ++b) {
      precision(b);
      for (int j=data.off[b]; j<data.off[b+1]; ++j)
        if (state.beta[j]!=0) row_add(b,j,g[b],state.beta[j]);
    }
    // Seed the first forward pass. Subsequent passes use the refreshed
    // suffix from the preceding iteration, including its last anchor.
    refresh_right();
  }
  void refresh_right() {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(c.threads)
#endif
    for (int i=0; i<(int)data.ch.runs.size(); ++i) {
      const auto& run=data.ch.runs[i];
      Vec buf;
      for (auto it=run.rbegin(); it!=run.rend(); ++it) {
        from_right(*it,buf);
        residual(*it);
      }
    }
  }

  struct Mixture {
    Vec p, mu, var;
    explicit Mixture(int k) : p(k), mu(k), var(k) {}
  };
  void conditional(Mixture& m, double u, double d) const {
    for (int l=0; l<c.K; ++l) {
      NormalUpdate law(u,d,state.s2*c.gam[l]);
      m.mu[l]=law.mean; m.var[l]=law.var; m.p[l]=c.logpi[l]+law.log_bf;
    }
    normalise_log_mass(m.p.data(),c.K);
  }
  void average(int j, const Mixture& m) {
    rb[j]=std::inner_product(m.p.begin(),m.p.end(),m.mu.begin(),0.);
    pip[j]=1-m.p[0];
    if (c.class_prob) std::copy(m.p.begin(),m.p.end(),phi.begin()+(size_t)j*c.K);
  }
  // For F_j in block b, the score under C/n is n*F_j' r_b and
  // curvature is n*F_j' F_j. Average over every class AND amplitude.
  void diffuse_block(int b) {
    Engine rng(block_seed[b]);
    std::normal_distribution<double> normal;
    Mixture mix(c.K);
    for (int j=data.off[b]; j<data.off[b+1]; ++j) {
      conditional(mix,score(b,j,r[b])+diag[j]*state.beta[j],diag[j]);
      average(j,mix);
      const int z=categorical(mix.p.data(),c.K,uniform(rng));
      const double value=z ? mix.mu[z]+std::sqrt(mix.var[z])*normal(rng) : 0.;
      change(j,value-state.beta[j]);
      state.beta[j]=value;
      state.cls[j]=z;
    }
  }
  void diffuse() {
    std::fill(edge_ops.begin(),edge_ops.end(),0);
    for (auto& seed:block_seed) seed=data.rng->block_seed();
    std::vector<std::string> errors(data.ch.runs.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(c.threads)
#endif
    for (int i=0; i<(int)data.ch.runs.size(); ++i) try {
      Vec buf;
      for (int b:data.ch.runs[i]) {
        from_left(b,buf);
        residual(b);
        diffuse_block(b);
      }
    } catch (const std::exception& ex) { errors[i]=ex.what(); }
    for (const auto& e:errors) if (!e.empty()) Rcpp::stop("%s",e.c_str());
    refresh_right();
  }
  void variance(const Squares& ss) {
    state.s2=(std::max(0.,(double)ss.sum)+c.nu*variance_scale())/data.rng->chisq(ss.count+c.nu);
    require(state.s2>0 && std::isfinite(state.s2),"invalid diffuse variance");
  }
  void noise(int it) {
    const int K=c.grid.p.size();
    const bool update=c.every && it%c.every==0;
    if (!update) {
      std::fill(noise_p.begin(),noise_p.end(),0.);
      for (int b=0; b<data.nb; ++b) noise_p[(size_t)b*K+state.noise[b]]=1.;
      return;
    }
    Vec ll(noise_p.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(c.threads)
#endif
    for (int b=0; b<data.nb; ++b) {
      for (int l=0; l<K; ++l) {
        double x=0;
        for (int t=0; t<k[b]; ++t) {
          double v=c.grid.e[l]+c.grid.tau[l]/data.P[b].lambda[t];
          x-= (std::log(v)+n*r[b][t]*r[b][t]/v)/2;
        }
        ll[(size_t)b*K+l]=x;
      }
    }
    Ids old=state.noise;
    for (int b=0; b<data.nb; ++b) {
      size_t i=(size_t)b*K;
      state.noise[b]=draw_noise_row(c.grid.p.data(),ll.data()+i,noise_p.data()+i,K,uniform(noise_rng));
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(c.threads)
#endif
    for (int b=0; b<data.nb; ++b) if (old[b]!=state.noise[b]) precision(b);
  }
};
} }
#endif
