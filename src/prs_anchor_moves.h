// Single-effect proposals and collapsed transfers at fixed total effect.
#ifndef PLINK4R_PRS_ANCHOR_MOVES_H
#define PLINK4R_PRS_ANCHOR_MOVES_H
#include "prs_chain_transition.h"
#include <set>

namespace plink4r { namespace chain {
struct AnchorPrior {
  double z, pi, pa, pb, start, va, vb, initial;
  int width, sep, rescale;
  explicit AnchorPrior(const Rcpp::List& c) {
    z=get<double>(c,"anchor_z");
    pi=positive(c,"piL_start",true); pa=positive(c,"piL_a"); pb=positive(c,"piL_b");
    start=positive(c,"V_start",true); va=positive(c,"V_a"); vb=positive(c,"V_b");
    initial=positive(c,"anchor_init",true);
    rescale=count(c,"rescale_moves",true);
    width=count(c,"anchor_window"); sep=count(c,"anchor_sep",true);
    require(z>=0 && pi<1 && initial<=1,"need anchor_z >= 0, 0 <= piL_start < 1 and 0 <= anchor_init <= 1");
  }
};
struct Window {
  int lead, lo, hi;
  bool linked;
};
using Windows=std::vector<Window>;

inline Windows select_windows(const Data& d, const AnchorPrior& p, const Ids& chr, const Vec& z) {
  Windows windows;
  if (p.pi==0) return windows;
  Ids candidates;
  for (int j=0; j<d.M; ++j) if (std::abs(z[j])>=p.z) candidates.push_back(j);
  std::stable_sort(candidates.begin(),candidates.end(),[&](int i,int j){return std::abs(z[i])>std::abs(z[j]);});
  std::set<int> chosen;
  for (int j:candidates) {
    auto next=chosen.lower_bound(j);
    if (next!=chosen.end() && chr[*next]==chr[j] && *next-j<p.sep) continue;
    if (next!=chosen.begin()) {
      int left=*std::prev(next);
      if (chr[left]==chr[j] && j-left<p.sep) continue;
    }
    chosen.insert(next,j);
    int lo=j, hi=j+1;
    while (lo>0 && j-lo<p.width/2 && chr[lo-1]==chr[j]) --lo;
    while (hi<d.M && hi-lo<p.width && chr[hi]==chr[j]) ++hi;
    while (lo>0 && hi-lo<p.width && chr[lo-1]==chr[j]) --lo;
    bool linked=false;
    for (int b=d.block[lo]; b<=d.block[hi-1]; ++b)
      linked|=d.ch.H[b].ka || (b>0 && d.ch.H[b-1].ka);
    windows.push_back({j,lo,hi,linked});
  }
  return windows;
}

struct Effect { int j=-1; double b=0; };
struct Large {
  std::vector<Effect> effects;
  double pi, V;
  Large(const Windows& a, const AnchorPrior& p, const Vec& marginal) : effects(a.size()), pi(p.pi), V(p.start) {
    double sum=0;
    for (size_t i=0; i<a.size(); ++i) {
      const int j=a[i].lead;
      const double x=marginal[j];
      if (p.initial>0 && x!=0) effects[i]={j,p.initial*x};
      sum+=x*x;
    }
    if (V==0) V=sum>0 ? sum/a.size() : p.vb/p.va;
  }
  void initialise(Workspace& x) const {
    for (auto e:effects) if (e.j>=0) {
      int b=x.data.block[e.j];
      x.row_add(b,e.j,x.g[b],e.b);
    }
  }
};

// At the common residual with this anchor removed, the independence
// proposal uses the full likelihood on direct sites and the local block elsewhere. The target/proposal ratio is
// exactly the likelihood ratio in the other blocks, also for a null move.
struct Candidate {
  int block=-1;
  bool exact=true;
  Shift h{0,{}};
  explicit Candidate(const Workspace& x, Effect e) {
    if (e.j<0) return;
    block=x.data.block[e.j];
    exact=x.direct[e.j];
    Vec delta(x.k[block]);
    x.row_add(block,e.j,delta,e.b);
    h=x.spread(block,delta);
  }
  double correction(const Workspace& x) const { return exact ? 0. : x.outside(block,h); }
  void apply(Workspace& x, double sign) const { if (block>=0) x.apply(block,h,sign); }
};

struct AnchorSummary {
  Vec sum, hits, any, multiplicity, none, accept, tr_v, tr_pi;
  Ids active, switches;
  Mat alpha;
  AnchorSummary(const Windows& a, int m) : sum(m), hits(m), any(m), multiplicity(m), none(a.size()), accept(a.size()),
                                           alpha(a.size()) {
    for (size_t i=0; i<a.size(); ++i) {
      alpha[i].resize(a[i].hi-a[i].lo);
    }
  }
};

inline void update_anchor(Workspace& x, const Window& window, int i, Large& l, Engine& rng,
                          Vec& total_rb, AnchorSummary& stats, bool save) {
  Effect& old=l.effects[i];
  Candidate before(x,old);
  before.apply(x,-1.);
  const int lo=window.lo, m=window.hi-lo;
  Vec p(m+1), mu(m), var(m);
  p[0]=std::log1p(-l.pi);
  const double base=std::log(l.pi)-std::log(m);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(x.c.threads)
#endif
  for (int k=0; k<m; ++k) {
    const int j=lo+k, b=x.data.block[j];
    auto ud=x.direct[j] ? x.moments(x.column(b,j)) : std::make_pair(x.score(b,j,x.r[b]),x.diag[j]);
    NormalUpdate law(ud.first,ud.second,l.V);
    mu[k]=law.mean; var[k]=law.var; p[k+1]=base+law.log_bf;
  }
  normalise_log_mass(p.data(),m+1);
  int k=categorical(p.data(),m+1,uniform(rng))-1;
  Effect proposed;
  if (k>=0) proposed={lo+k,mu[k]+std::sqrt(var[k])*std::normal_distribution<double>()(rng)};
  Candidate after(x,proposed);
  const double a=std::exp(std::min(0.,after.correction(x)-before.correction(x)));
  if (save) stats.accept[i]+=a;
  auto add=[&](Effect e, double weight) {
    if (e.j<0) { if (save) stats.none[i]+=weight; return; }
    total_rb[e.j]+=weight*e.b;
    if (save) {
      stats.alpha[i][e.j-lo]+=weight;
      stats.sum[e.j]+=weight*e.b;
    }
  };
  if (window.linked) {
    add(old,1-a); add(proposed,a);
  } else {
    add(Effect{},p[0]);
    for (int h=0; h<m; ++h) add({lo+h,mu[h]},p[h+1]);
  }
  if (a==1 || uniform(rng)<a) { after.apply(x,1.); old=proposed; }
  else before.apply(x,1.);
}

// Log predictive density up to the common -log(pi)/2. Variance is
// multiplier * S, S ~ IG(df/2, scale_sum/2).
inline double predictive(double value, double multiplier, double df, double scale_sum) {
  double u=multiplier*scale_sum;
  return std::lgamma((df+1)/2)-std::lgamma(df/2)-std::log(u)/2
         -(df+1)/2*std::log1p(value*value/u);
}

// Gibbs on restricted two-way sets: (g=none,S_j=t) vs (g=j,S_j=0).
// Both have the very same total beta. Integrate piL, V and sigma2 before
// the whole scan. Leave double occupancy to the ordinary SER/Gibbs moves.
// Do not use the old hyperparameters again until all three have been redrawn.
inline int transfer(Workspace& x, const Windows& windows, const AnchorPrior& p,
                    Large& l, Squares& small, Squares& large, Engine& rng) {
  int changed=0;
  Vec mass(x.c.K);
  auto& d=x.state;
  for (size_t i=0; i<windows.size(); ++i) {
    Effect& e=l.effects[i];
    const auto& w=windows[i];
    for (int j=w.lo; j<w.hi; ++j) {
      const bool held=e.j==j;
      if (e.j>=0 && !held) continue;
      const int old=d.cls[j];
      if (held ? old!=0 : old==0) continue;
      const double t=held ? e.b : d.beta[j];
      if (held) large.add(t,1,-1);
      else small.add(t,x.c.gam[old],-1);
      const double df=x.c.nu+small.count, ss=x.c.nu*x.c.scale+std::max(0.,(double)small.sum);
      const double odds=std::log(p.pa+large.count)-std::log(p.pb+(windows.size()-1-large.count))
                        -std::log(w.hi-w.lo);
      mass[0]=odds+x.c.logpi[0]+predictive(t,1,2*p.va+large.count,2*p.vb+std::max(0.,(double)large.sum));
      for (int k=1; k<x.c.K; ++k) mass[k]=x.c.logpi[k]+predictive(t,x.c.gam[k],df,ss);
      normalise_log_mass(mass.data(),x.c.K);
      int k=categorical(mass.data(),x.c.K,uniform(rng));
      d.cls[j]=k;
      d.beta[j]=k ? t : 0.;
      e=k ? Effect{} : Effect{j,t};
      if (k) small.add(t,x.c.gam[k]); else large.add(t,1);
      changed+=(held!=(k==0));
    }
  }
  return changed;
}

// A second collapsed Gibbs move in non-centred coordinates, at a lead
// selected independently of the chain. For a fixed lead total t, write the
// remaining diffuse amplitudes as sqrt(B_k)*u. After integrating sigma2,
// the conditional prior of u is identical for every allocation k (including
// k=0, the anchor). Its Jacobian is essential for this cancellation.
inline int rescale_lead(Workspace& x, const Windows& windows, const AnchorPrior& p,
                        Large& l, Squares& small, Squares& large, Engine& rng, size_t i) {
  Effect& e=l.effects[i];
  const int j=windows[i].lead, old=x.state.cls[j];
  const bool held=e.j==j;
  if (held ? old!=0 : (e.j>=0 || old==0)) return 0;
  const double t=held ? e.b : x.state.beta[j];
  if (held) large.add(t,1,-1);

  // Direction in observation space from scaling all non-pivot diffuse effects.
  // Reconstruct from the sampled coefficients. Subtracting anchors from
  // the running g here would repeatedly amplify its roundoff by B ratios.
  Mat other(x.data.nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(x.c.threads)
#endif
  for (int m=0; m<x.data.nb; ++m) {
    other[m].resize(x.k[m]);
    for (int q=x.data.off[m]; q<x.data.off[m+1]; ++q)
      if (q!=j && x.state.cls[q]) x.row_add(m,q,other[m],x.state.beta[q]);
  }
  Mat h=other;
  x.add_cross(other,h);
  double u=0, d=0;
  for (int m=0; m<x.data.nb; ++m) for (int v=0; v<x.k[m]; ++v) {
    const double a=h[m][v]*x.inv[m][v];
    u+=a*x.r[m][v]; d+=a*h[m][v];
  }
  const auto& c=x.c;
  const double s=c.nu*c.scale;
  auto B=[&](int k) { return k ? s+t*t/c.gam[k] : s; };
  Vec mass(c.K);
  mass[0]=std::log(p.pa+large.count)-std::log(p.pb+(windows.size()-1-large.count))
          -std::log(windows[i].hi-windows[i].lo)+c.logpi[0]
          +predictive(t,1,2*p.va+large.count,2*p.vb+std::max(0.,(double)large.sum));
  for (int k=1; k<c.K; ++k) mass[k]=c.logpi[k]+predictive(t,c.gam[k],c.nu,s);
  for (int k=0; k<c.K; ++k) {
    double delta=std::sqrt(B(k)/B(old))-1.;
    mass[k]+=delta*(u-delta*d/2);
  }
  normalise_log_mass(mass.data(),c.K);
  const int k=categorical(mass.data(),c.K,uniform(rng));
  if (k!=old) {
    const double factor=std::sqrt(B(k)/B(old));
    for (int m=0; m<x.data.nb; ++m) for (int v=0; v<x.k[m]; ++v) {
      x.g[m][v]+=(factor-1)*other[m][v];
      x.r[m][v]-=(factor-1)*h[m][v];
    }
    for (double& a:x.state.beta) a*=factor;
    x.state.cls[j]=k;
    x.state.beta[j]=k ? t : 0.;
    e=k ? Effect{} : Effect{j,t};
    small=diffuse_squares(x.state,c);
  }
  if (!k) large.add(t,1);
  return held!=(k==0);
}

inline void redraw_large(Large& l, const AnchorPrior& p, const Squares& ss, Engine& rng) {
  double den=std::gamma_distribution<double>(p.va+ss.count/2.,1.)(rng);
  l.V=(p.vb+std::max(0.,(double)ss.sum)/2)/den;
  double a=std::gamma_distribution<double>(p.pa+ss.count,1.)(rng);
  double b=std::gamma_distribution<double>(p.pb+l.effects.size()-ss.count,1.)(rng);
  l.pi=a/(a+b);
  require(l.V>0 && std::isfinite(l.V) && l.pi>0 && l.pi<1,"invalid variance or inclusion draw; check hyperparameters");
}
} }
#endif
