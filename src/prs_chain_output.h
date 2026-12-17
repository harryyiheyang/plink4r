#ifndef PLINK4R_PRS_CHAIN_OUTPUT_H
#define PLINK4R_PRS_CHAIN_OUTPUT_H
#include "prs_chain_transition.h"

namespace plink4r { namespace chain {
inline void divide(Vec& x, int n) { for (double& v:x) v/=n; }

struct Summary {
  Vec beta, pip, classes, prob, e, tau, edge_ops;
  Vec vg, nnz, s2, bb, rec_beta, rec_rb, rec_pip, rec_s, rec_srb, theta;
  Mat resid;
  Vec initial;
  double initial_s2;
  int saved=0;
  double sigma_eig=0;
  explicit Summary(const Workspace& x)
    : beta(x.data.M), pip(x.data.M), classes(x.phi.size()), prob(x.noise_p.size()),
      e(x.data.nb), tau(x.data.nb), resid(x.c.resid.size()) {
    initial_s2=x.state.s2;
    for (int j:x.c.record) initial.push_back(x.state.beta[j]);
    for (size_t i=0; i<resid.size(); ++i) resid[i].resize(x.k[x.c.resid[i]]);
  }
  void collect(const Workspace& x, const Vec& sampled, const Vec& mean, const Squares& ss,
               bool main, bool keep) {
    const auto& c=x.c;
    if (main) {
      double v=0, sq=0, cross=0, rank=0;
      for (int b=0; b<x.data.nb; ++b) {
        rank+=x.k[b];
        for (int t=0; t<x.k[b]; ++t) {
          // w - r is the full current C g, after the final reverse pass.
          v+=x.g[b][t]*(x.w[b][t]-x.r[b][t]);
          sq+=x.inv[b][t]*x.r[b][t]*x.r[b][t];
        }
      }
      edge_ops.push_back(std::accumulate(x.edge_ops.begin(),x.edge_ops.end(),0.));
      sigma_eig=sq/rank;
      for (int j=0; j<x.data.M; ++j) cross+=sampled[j]*x.data.bh[j];
      vg.push_back(v); nnz.push_back(ss.count); s2.push_back(x.state.s2); bb.push_back(cross);
      for (int j:c.record) {
        rec_beta.push_back(sampled[j]); rec_rb.push_back(mean[j]); rec_pip.push_back(x.pip[j]);
        rec_s.push_back(x.state.beta[j]); rec_srb.push_back(x.rb[j]);
      }
      theta.insert(theta.end(),c.theta.begin(),c.theta.end());
    }
    if (!keep) return;
    ++saved;
    for (int j=0; j<x.data.M; ++j) beta[j]+=mean[j];
    if (!main) return;
    for (int j=0; j<x.data.M; ++j) pip[j]+=x.pip[j];
    for (size_t i=0; i<classes.size(); ++i) classes[i]+=x.phi[i];
    for (size_t i=0; i<prob.size(); ++i) prob[i]+=x.noise_p[i];
    for (int b=0; b<x.data.nb; ++b) {
      int z=x.state.noise[b];
      e[b]+=c.grid.e[z]; tau[b]+=c.grid.tau[z];
    }
    for (size_t i=0; i<resid.size(); ++i) {
      const int b=c.resid[i];
      for (int t=0; t<x.k[b]; ++t) resid[i][t]+=x.inv[b][t]*x.r[b][t]*x.r[b][t];
    }
  }
  void finish() {
    require(saved>0,"no saved iterations");
    for (Vec* p:{&beta,&pip,&classes,&prob,&e,&tau}) divide(*p,saved);
    for (auto& row:resid) divide(row,saved);
  }
};

struct Selection {
  Vec r, norm, sec, relative;
  Ids dims;
  std::chrono::steady_clock::time_point begin;
  void start() { begin=std::chrono::steady_clock::now(); }
  void add(const Data& d, const Ids& k, const Vec& beta) {
    double bv=0, bb=0;
    for (int j=0; j<d.M; ++j) { bv+=beta[j]*d.valid_bh[j]; bb+=beta[j]*beta[j]; }
    double var=prs_var_chain(d.P,d.off,beta,d.ch,d.c.threads);
    r.push_back(var>0 ? bv/std::sqrt(var) : NA_REAL);
    norm.push_back(bb>0 ? bv/std::sqrt(bb) : NA_REAL);
    int rank=0;
    for (auto n:k) rank+=n;
    dims.push_back(rank);
    sec.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count());
  }
  int choose(const Settings& c) {
    const auto& cuts=c.cuts;
    int base=std::max_element(cuts.begin(),cuts.end())-cuts.begin(), best=-1;
    for (int i=0; i<(int)cuts.size(); ++i) {
      relative.push_back(std::isfinite(r[base]) && r[base]!=0 ? std::abs(r[i]/r[base]) : NA_REAL);
      if (r[i]>0 && (best<0 || r[i]>r[best])) best=i;
    }
    if (cuts.size()==1) return 0;
    require(best>=0,"no positive pseudo-validation correlation");
    int selected=(!(r[base]>0) || relative[best]>c.relative) ? best : base;
    require(cuts[selected]!=*std::min_element(cuts.begin(),cuts.end()),"chosen cutoff is the smallest step; widen the grid");
    return selected;
  }
};

inline Rcpp::List output(const Data& d, const Summary& a, const Selection& sel, int chosen) {
  using namespace Rcpp;
  const auto& c=d.c;
  Vec raw(d.M);
  for (int j=0; j<d.M; ++j) raw[j]=a.beta[j]/std::sqrt(std::max(2*d.af[j]*(1-d.af[j]),c.het));
  List res(c.resid.size());
  for (size_t i=0; i<c.resid.size(); ++i) {
    int b=c.resid[i];
    auto first=d.P[b].lambda.begin();
    res[i]=DataFrame::create(_["block"]=d.id[b],_["lambda"]=Vec(first,first+a.resid[i].size()),
                             _["std_resid2"]=a.resid[i]);
  }
  double mean_count=0;
  for (int it=c.main_burn; it<c.main_n; it+=c.thin) mean_count+=a.nnz[it];
  const int m=c.record.size();
  List ans=List::create(
    _["BETA"]=raw, _["BETA_STD"]=a.beta, _["PIP"]=a.pip, _["cutoff"]=c.cuts[chosen],
    _["theta"]=rec_mat(c.theta,c.K-1,1), _["sigma2"]=a.s2.back(), _["sigma_eig"]=a.sigma_eig,
    _["comp_e"]=c.grid.e, _["comp_tau2"]=c.grid.tau, _["comp_pi"]=c.grid.p,
    _["block_e"]=a.e, _["block_tau2"]=a.tau, _["block_prob"]=rec_mat(a.prob,d.nb,c.grid.p.size()),
    _["resid"]=res, _["nnz"]=mean_count/a.saved,
    _["vg_beta"]=prs_var_chain(d.P,d.off,a.beta,d.ch,c.threads),
    _["class_prob"]=a.classes.empty() ? NumericMatrix(0,0) : rec_mat(a.classes,d.M,c.K));
  ans["chain"]=DataFrame::create(_["cut"]=c.cuts,_["k_total"]=sel.dims,_["r"]=sel.r,
                                _["r_sbrc_norm"]=sel.norm,_["rel_r"]=sel.relative,_["seconds"]=sel.sec);
  ans["trace"]=DataFrame::create(_["vg"]=a.vg,_["nnz"]=a.nnz,_["sigma2"]=a.s2,_["beta_bhat"]=a.bb,_["edge_ops"]=a.edge_ops);
  ans["record"]=List::create(_["initial_diffuse"]=a.initial,_["initial_sigma2"]=a.initial_s2,
    _["beta"]=rec_mat(a.rec_beta,c.main_n,m),_["rb"]=rec_mat(a.rec_rb,c.main_n,m),
    _["pip"]=rec_mat(a.rec_pip,c.main_n,m), _["beta_diffuse"]=rec_mat(a.rec_s,c.main_n,m),
    _["rb_diffuse"]=rec_mat(a.rec_srb,c.main_n,m),_["theta"]=rec_mat(a.theta,c.main_n,c.K-1));
  return ans;
}
} }
#endif
