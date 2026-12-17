// MCMC primitives for w | beta,z ~ N(C F' beta, D_z / n). All residuals
// are in unscaled eigen coordinates. No stale forward/backward messages.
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

struct Shift {
  int first;
  Mat z;
  Shift(int first_, Mat z_) : first(first_), z(std::move(z_)) {}
};

struct Workspace {
  const Data& data;
  const Settings& c;
  const Mat& w;
  double n;
  Ids k;
  Draw state;
  Mat g, r, inv;
  Vec diag, rb, pip, phi, noise_p, accept;
  std::vector<unsigned char> direct;
  Index block_seed;
  Workspace(const Data& input, const Mat& W, double N, double cut, const Draw* init)
    : data(input), c(data.c), w(W), n(N), k(kcut(data.P,cut)), g(data.nb), r(data.nb),
      inv(data.nb), diag(data.M), rb(data.M), pip(data.M), phi(c.class_prob ? (size_t)data.M*c.K:0),
      noise_p(data.nb*c.grid.p.size()), accept(data.nb), direct(data.M), block_seed(data.nb) {
    double vg=0, pg=0;
    for (int b=0; b<data.nb; ++b) {
      while (k[b] && !(data.P[b].lambda[k[b]-1]>c.eps)) --k[b];
      require(k[b]>0,"block has no usable eigenvalue");
      g[b].assign(k[b],0); r[b].assign(w[b].begin(),w[b].begin()+k[b]); inv[b].resize(k[b]);
      double ss=0;
      for (int t=0; t<k[b]; ++t) {
        require(data.P[b].lambda[t]>c.eps && std::isfinite(data.P[b].lambda[t]),"invalid eigenvalues");
        ss+=w[b][t]*w[b][t];
      }
      vg+=std::max(ss-k[b]/n,0.);
    }
    if (init) state=*init;
    else {
      for (int l=1; l<c.K; ++l) pg+=std::exp(c.logpi[l])*c.gam[l];
      state.s2=c.start>0 ? c.start : std::max(c.vg_floor,vg)/(data.M*pg);
      state.cls.assign(data.M,0); state.beta.assign(data.M,0); state.noise.assign(data.nb,0);
    }
    // Choose sites from this fit's observed summaries only. The schedule
    // stays fixed throughout the chain, independently of the current draw.
    const Vec& marginal=(&w==&data.W_train) ? data.train_bh : data.bh;
    for (int b=0; b<data.nb; ++b) if (linked(b) && c.exact) {
      Ids order(data.P[b].nk);
      std::iota(order.begin(),order.end(),data.off[b]);
      int m=std::min(c.exact,data.P[b].nk);
      std::partial_sort(order.begin(),order.begin()+m,order.end(),[&](int i, int j) {
        double x=std::abs(marginal[i]), y=std::abs(marginal[j]);
        return x==y ? i<j : x>y;
      });
      for (int i=0; i<m; ++i) direct[order[i]]=1;
    }
  }

  bool linked(int b) const { return (b && data.ch.H[b-1].ka) || data.ch.H[b].ka; }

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
  // Apply C to a vector supported on just one block. Keep this buffer until
  // accept/reject so a rejected proposal never needs a floating-point undo.
  Shift spread(int b, const Vec& x) const {
    int lo=b, hi=b;
    while (lo>0 && data.ch.H[lo-1].ka) --lo;
    while (data.ch.H[hi].ka) ++hi;
    Shift h(lo,Mat(hi-lo+1));
    h.z[b-lo]=x;
    for (int l=b-1; l>=lo; --l) {
      h.z[l-lo].resize(k[l]);
      cross_mul(data.ch.H[l],h.z[l-lo+1].data(),k[l],k[l+1],h.z[l-lo].data());
    }
    for (int l=b+1; l<=hi; ++l) {
      h.z[l-lo].resize(k[l]);
      cross_tmul(data.ch.H[l-1],h.z[l-lo-1].data(),k[l-1],k[l],h.z[l-lo].data());
    }
    return h;
  }
  double outside(int b, const Shift& h) const {
    double s=0;
    for (size_t i=0; i<h.z.size(); ++i) {
      const int l=h.first+i;
      if (l==b) continue;
      for (int t=0; t<k[l]; ++t) {
        const double v=h.z[i][t];
        s+=inv[l][t]*v*(r[l][t]-v/2);
      }
    }
    return s;
  }
  void apply(int b, const Shift& h, double sign) {
    for (size_t i=0; i<h.z.size(); ++i) {
      int l=h.first+i;
      for (int t=0; t<k[l]; ++t) r[l][t]-=sign*h.z[i][t];
    }
    for (int t=0; t<k[b]; ++t) g[b][t]+=sign*h.z[b-h.first][t];
  }

  // Linear-time two-pass reconstruction. g may already contain offsets.
  void initialise() {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(c.threads)
#endif
    for (int b=0; b<data.nb; ++b) {
      precision(b);
      for (int j=data.off[b]; j<data.off[b+1]; ++j)
        if (state.beta[j]!=0) row_add(b,j,g[b],state.beta[j]);
    }
    Mat cross=g;
    add_cross(g,cross);
    for (int b=0; b<data.nb; ++b)
      for (int t=0; t<k[b]; ++t) r[b][t]-=cross[b][t];
  }

  void add_cross(const Mat& local, Mat& out) const {
    for (const auto& run:data.ch.runs) {
      Vec prev;
      for (int b:run) {
        Vec l(k[b]);
        if (!prev.empty()) cross_tmul(data.ch.H[b-1],prev.data(),k[b-1],k[b],l.data());
        for (int t=0; t<k[b]; ++t) { out[b][t]+=l[t]; l[t]+=local[b][t]; }
        prev.swap(l);
      }
      prev.clear();
      for (auto i=run.rbegin(); i!=run.rend(); ++i) {
        const int b=*i;
        Vec h(k[b]);
        if (!prev.empty()) cross_mul(data.ch.H[b],prev.data(),k[b],k[b+1],h.data());
        for (int t=0; t<k[b]; ++t) { out[b][t]+=h[t]; h[t]+=local[b][t]; }
        prev.swap(h);
      }
    }
  }

  Shift column(int b, int j) const {
    Vec h(k[b]);
    row_add(b,j,h,1.);
    return spread(b,h);
  }

  // Score at the current residual and curvature for the completed column.
  std::pair<double,double> moments(const Shift& h) const {
    double u=0, d=0;
    for (size_t i=0; i<h.z.size(); ++i) {
      int b=h.first+i;
      for (int t=0; t<k[b]; ++t) {
        const double f=h.z[i][t];
        u+=inv[b][t]*r[b][t]*f;
        d+=inv[b][t]*f*f;
      }
    }
    return {u,d};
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
  void direct_site(int b, int j, Mixture& mix, Engine& rng, std::normal_distribution<double>& normal) {
    auto h=column(b,j);
    auto [u,d]=moments(h);
    conditional(mix,u+d*state.beta[j],d);
    average(j,mix);
    const int z=categorical(mix.p.data(),c.K,uniform(rng));
    const double x=z ? mix.mu[z]+std::sqrt(mix.var[z])*normal(rng) : 0.;
    if (x!=state.beta[j]) apply(b,h,x-state.beta[j]);
    state.cls[j]=z; state.beta[j]=x;
  }

  // A forward sweep and its reverse are adjoints under the single-block
  // likelihood. Mixing them 1:1 makes the proposal reversible. Only the
  // likelihood change in OTHER blocks enters the MH correction.
  void diffuse_block(int b) {
    Engine rng(block_seed[b]);
    std::normal_distribution<double> normal;
    const int lo=data.off[b], m=data.P[b].nk;
    const bool joint=linked(b);
    const bool reverse=joint && std::bernoulli_distribution()(rng);
    Mixture mix(c.K);
    if (joint) for (int j=lo; j<lo+m; ++j)
      if (direct[j]) direct_site(b,j,mix,rng,normal);
    Vec y=r[b], candidate(m);
    Ids cls(m);
    for (int h=0; h<m; ++h) {
      const int i=reverse ? m-1-h : h, j=lo+i;
      if (direct[j]) continue;
      conditional(mix,score(b,j,y)+diag[j]*state.beta[j],diag[j]);
      int z=cls[i]=categorical(mix.p.data(),c.K,uniform(rng));
      candidate[i]=z ? mix.mu[z]+std::sqrt(mix.var[z])*normal(rng) : 0;
      if (!joint) average(j,mix);
      double dx=state.beta[j]-candidate[i];
      if (dx!=0) row_add(b,j,y,dx);
    }
    Vec delta(k[b]);
    bool moved=false;
    for (int t=0; t<k[b]; ++t) { delta[t]=r[b][t]-y[t]; moved|=delta[t]!=0; }
    double a=1;
    bool take=true;
    if (moved) {
      auto h=spread(b,delta);
      a=std::exp(std::min(0.,outside(b,h)));
      take=a==1 || uniform(rng)<a;
      if (take) apply(b,h,1.);
    }
    accept[b]=a;
    for (int i=0; i<m; ++i) {
      int j=lo+i;
      if (direct[j]) continue;
      if (joint) {
        // Average over the MH uniform, including the old state on rejection.
        rb[j]=(1-a)*state.beta[j]+a*candidate[i];
        pip[j]=(1-a)*(state.cls[j]!=0)+a*(cls[i]!=0);
        if (c.class_prob) for (int l=0; l<c.K; ++l)
          phi[(size_t)j*c.K+l]=(1-a)*(state.cls[j]==l)+a*(cls[i]==l);
      }
      if (take) { state.beta[j]=candidate[i]; state.cls[j]=cls[i]; }
    }
  }
  void diffuse() {
    for (auto& seed:block_seed) seed=data.rng->block_seed();
    std::vector<std::string> errors(data.ch.runs.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(c.threads)
#endif
    for (int i=0; i<(int)data.ch.runs.size(); ++i) try {
      for (int b:data.ch.runs[i]) diffuse_block(b);
    } catch (const std::exception& ex) { errors[i]=ex.what(); }
    for (const auto& e:errors) if (!e.empty()) Rcpp::stop("%s",e.c_str());
  }
  void variance(const Squares& ss) {
    state.s2=(std::max(0.,(double)ss.sum)+c.nu*c.scale)/data.rng->chisq(ss.count+c.nu);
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
      state.noise[b]=draw_noise_row(c.grid.p.data(),ll.data()+i,noise_p.data()+i,K,uniform(data.noise_rng));
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(c.threads)
#endif
    for (int b=0; b<data.nb; ++b) if (old[b]!=state.noise[b]) precision(b);
  }
};
} }
#endif
