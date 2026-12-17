// Single-effect regressions and collapsed transfers at fixed total effect.
#ifndef PLINK4R_PRS_ANCHOR_MOVES_H
#define PLINK4R_PRS_ANCHOR_MOVES_H
#include "prs_chain_transition.h"
#include <map>
#include <set>

namespace plink4r { namespace chain {
struct AnchorPrior {
  double z, pi, pa, pb, start, va, vb, initial;
  int width, sep;
  explicit AnchorPrior(const Rcpp::List& c) {
    z=get<double>(c,"anchor_z");
    pi=positive(c,"piL_start",true); pa=positive(c,"piL_a"); pb=positive(c,"piL_b");
    start=positive(c,"V_start",true); va=positive(c,"V_a"); vb=positive(c,"V_b");
    initial=positive(c,"anchor_init",true);
    width=count(c,"anchor_window"); sep=count(c,"anchor_sep",true);
    require(z>=0 && pi<1 && initial<=1,"need anchor_z >= 0, 0 <= piL_start < 1 and 0 <= anchor_init <= 1");
  }
};
struct Window {
  int lead, lo, hi;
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
    windows.push_back({j,lo,hi});
  }
  // Ranking selects the leads. Physical order makes both boundaries
  // monotone, so no anchor update needs to revisit the entire chain.
  std::sort(windows.begin(),windows.end(),[](const Window& x,const Window& y){return x.lead<y.lead;});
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

// Training and full scans have identical fitted-row numbering. Match
// unchanged leads first. Remap a displaced signal only to a still-empty
// new window that actually contains the sampled position.
inline int align_windows(const Windows& train, const Windows& full, const Large& prev, Large& next) {
  if (train.empty() || full.empty()) return 0;
  Ids matched(full.size());
  std::multimap<int,Effect> pending;
  size_t j=0;
  int retained=0;
  for (size_t i=0; i<train.size(); ++i) {
    const Effect e=prev.effects[i];
    while (j<full.size() && full[j].lead<train[i].lead) ++j;
    if (j<full.size() && full[j].lead==train[i].lead &&
        (e.j<0 || (e.j>=full[j].lo && e.j<full[j].hi))) {
      next.effects[j]=e;
      matched[j]=1;
      ++retained;
    } else if (e.j>=0) pending.emplace(e.j,e);
  }
  for (size_t i=0; i<full.size(); ++i) if (!matched[i]) {
    auto it=pending.lower_bound(full[i].lo);
    if (it!=pending.end() && it->first<full[i].hi) {
      next.effects[i]=it->second;
      pending.erase(it);
      ++retained;
    }
  }
  if (retained) { next.pi=prev.pi; next.V=prev.V; }
  return retained;
}

// At the start, left and right are current after the diffuse scan.
// A previous window changed only blocks at or before the new right
// boundary. Its incoming suffix is therefore still valid. Rebuild the
// interior only and advance the finalised prefix up to the new left edge.
struct WindowScan {
  Workspace& x;
  Vec buf;
  int prefix=0, last=0;
  explicit WindowScan(Workspace& state) : x(state) {}
  void advance(int to) {
    while (prefix<to) x.from_left(++prefix,buf);
  }
  void prepare(const Window& w) {
    const int lo=x.data.block[w.lo], hi=x.data.block[w.hi-1];
    require(lo>=prefix && hi>=last,"windows must be in panel order");
    advance(lo);
    last=hi;
    for (int b=hi-1; b>=lo; --b) x.from_right(b,buf);
    for (int b=lo; b<=hi; ++b) {
      if (b>lo) x.from_left(b,buf);
      x.residual(b);
    }
  }
  void finish() {
    advance(x.data.nb-1);
    x.refresh_right();
  }
};

struct AnchorSummary {
  Vec sum, hits, any, multiplicity, none, tr_v, tr_pi;
  Ids active, switches, coverage;
  Mat alpha;
  AnchorSummary(const Windows& a, int m) : sum(m), hits(m), any(m), multiplicity(m), none(a.size()),
                                           coverage(m), alpha(a.size()) {
    for (size_t i=0; i<a.size(); ++i) {
      alpha[i].resize(a[i].hi-a[i].lo);
      for (int j=a[i].lo; j<a[i].hi; ++j) ++coverage[j];
    }
  }
};

inline void update_anchor(WindowScan& scan, const Window& window, int i, Large& l, Engine& rng,
                          Vec& total_rb, AnchorSummary& stats, Ids& occupied, bool save) {
  Workspace& x=scan.x;
  Effect& old=l.effects[i];
  if (old.j>=0) {
    x.change(old.j,-old.b);
    --occupied[old.j];
  }
  scan.prepare(window);
  const int lo=window.lo, m=window.hi-lo;
  Vec p(m+1), mu(m), var(m);
  p[0]=std::log1p(-l.pi);
  const double base=std::log(l.pi)-std::log(m);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(x.c.threads)
#endif
  for (int k=0; k<m; ++k) {
    const int j=lo+k, b=x.data.block[j];
    NormalUpdate law(x.score(b,j,x.r[b]),x.diag[j],l.V);
    mu[k]=law.mean; var[k]=law.var; p[k+1]=base+law.log_bf;
  }
  normalise_log_mass(p.data(),m+1);
  if (save) stats.none[i]+=p[0];
  for (int k=0; k<m; ++k) {
    const int j=lo+k;
    const double a=p[k+1];
    total_rb[j]+=a*mu[k];
    if (!save) continue;
    stats.alpha[i][k]+=a;
    stats.sum[j]+=a*mu[k];
    // Average conditional event probabilities across covering windows.
    // With a sole window this gives precisely its SER alpha.
    double hit=occupied[j] ? 1. : a;
    stats.hits[j]+=hit/stats.coverage[j];
    stats.multiplicity[j]+=(occupied[j]+a)/stats.coverage[j];
    stats.any[j]+=(x.state.cls[j] ? 1. : hit)/stats.coverage[j];
  }
  const int k=categorical(p.data(),m+1,uniform(rng))-1;
  old=Effect{};
  if (k>=0) {
    old={lo+k,mu[k]+std::sqrt(var[k])*std::normal_distribution<double>()(rng)};
    x.change(old.j,old.b);
    ++occupied[old.j];
  }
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
  // Collapsing over sigma2 requires a fixed prior. The original rolling
  // update does not define one, so it keeps the original Gibbs/SER scan.
  if (!(x.c.scale>0)) return 0;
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
