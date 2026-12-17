// Anchored single effects plus a fixed diffuse mixture on a completed LD panel.
// [[Rcpp::depends(RcppEigen)]]
#include "prs_anchor_moves.h"
#include "prs_chain_output.h"
using namespace plink4r::chain;

namespace {
struct Result {
  Summary fit;
  AnchorSummary anchors;
  Result(const Workspace& x,const Windows& windows) : fit(x),anchors(windows,x.data.M) {}
};

Result fit_anchor(Workspace& x, const Windows& windows, const AnchorPrior& prior, Large& l, bool main) {
  const auto& c=x.c;
  const int n=main ? c.main_n : c.warm_n, burn=main ? c.main_burn : c.warm_burn;
  l.initialise(x);
  x.initialise();
  Result out(x,windows);
  auto& a=out.anchors;
  Vec total(x.data.M), mean(x.data.M);
  Ids occupied(x.data.M);
  size_t pivot=0;
  for (int it=1; it<=n; ++it) {
    Rcpp::checkUserInterrupt();
    const bool keep=it>burn && (!main || (it-burn-1)%c.thin==0);
    x.diffuse();
    // All event probabilities use the same point in the sweep. Anchors
    // are held throughout the diffuse update, so the same conditional
    // diffuse PIP can be reused in the union without independence assumptions.
    if (main && keep) {
      std::fill(occupied.begin(),occupied.end(),0);
      for (auto e:l.effects) if (e.j>=0) ++occupied[e.j];
      for (int j=0; j<x.data.M; ++j) {
        a.hits[j]+=occupied[j]!=0;
        a.multiplicity[j]+=occupied[j];
        a.any[j]+=occupied[j] ? 1. : x.pip[j];
      }
    }
    mean=x.rb;
    Squares small=diffuse_squares(x.state,c), large;
    if (!windows.empty()) {
      Engine rng(x.data.rng->block_seed());
      for (size_t i=0; i<windows.size(); ++i) {
        update_anchor(x,windows[i],i,l,rng,mean,a,main && keep);
        if (l.effects[i].j>=0) large.add(l.effects[i].b,1);
      }
      int changes=transfer(x,windows,prior,l,small,large,rng);
      for (int m=0; m<prior.rescale; ++m) {
        changes+=rescale_lead(x,windows,prior,l,small,large,rng,pivot);
        pivot=(pivot+1)%windows.size();
      }
      redraw_large(l,prior,large,rng);
      if (main) {
        a.tr_v.push_back(l.V); a.tr_pi.push_back(l.pi);
        a.active.push_back(large.count); a.switches.push_back(changes);
      }
    }
    x.variance(small);
    x.noise(it);
    if (main) {
      total=x.state.beta;
      for (auto e:l.effects) if (e.j>=0) total[e.j]+=e.b;
    }
    out.fit.collect(x,total,mean,small,main,keep);
  }
  out.fit.finish();
  return out;
}

void add_anchors(Rcpp::List& ans, const Windows& w, Result& result) {
  using namespace Rcpp;
  auto& a=result.anchors;
  int n=result.fit.saved;
  Vec count(a.hits.size()), none=a.none, max_p, prob=a.hits;
  Ids pos, lo, hi, top;
  divide(none,n); divide(a.accept,n); divide(a.sum,n); divide(prob,n); divide(a.any,n);
  for (size_t i=0; i<w.size(); ++i) {
    Vec& p=a.alpha[i];
    divide(p,n);
    int j=std::max_element(p.begin(),p.end())-p.begin();
    pos.push_back(w[i].lead+1); lo.push_back(w[i].lo+1); hi.push_back(w[i].hi);
    top.push_back(p[j]>0 ? w[i].lo+j+1 : NA_INTEGER);
    max_p.push_back(p[j]);
    for (int k=w[i].lo; k<w[i].hi; ++k) count[k]+=p[k-w[i].lo];
  }
  divide(a.multiplicity,n);
  ans["BETA_LARGE"]=a.sum; ans["PIP_LARGE"]=prob; ans["PIP_ANY"]=a.any;
  ans["E_N_LARGE"]=a.multiplicity; ans["E_N_LARGE_RB"]=count;
  ans["anchors"]=DataFrame::create(_["anchor"]=pos,_["lo"]=lo,_["hi"]=hi,_["p_none"]=none,
    _["top"]=top,_["top_alpha"]=max_p,_["accept"]=a.accept);
  ans["trace_anchor"]=DataFrame::create(_["V"]=a.tr_v,_["piL"]=a.tr_pi,
    _["n_active"]=a.active,_["transfers"]=a.switches);
}
} // namespace

// [[Rcpp::export]]
Rcpp::List sbayesrc_anchor_cpp(const std::vector<std::string>& files, const std::vector<std::string>& cross, Rcpp::IntegerVector blocks, Rcpp::List keep, Rcpp::NumericVector z,
                        Rcpp::IntegerVector chr,
                        Rcpp::NumericVector n, Rcpp::NumericVector af, Rcpp::NumericMatrix A, const std::string& bin_file,
                        Rcpp::NumericVector bin_start, double n_panel, Rcpp::List control,
                        Rcpp::Nullable<Rcpp::List> replay, int threads) {
  require(!A.ncol() && bin_file.empty(),"anchor has a fixed prior and does not support annotations");
  require(chr.size()==z.size(),"chr must match the fitted rows");
  AnchorPrior prior(control);
  Data d(files,cross,blocks,keep,z,n,af,control,replay,threads);
  Ids chromosome(chr.begin(),chr.end());
  Windows train=select_windows(d,prior,chromosome,d.train_z);
  Selection selection;
  std::vector<Draw> warm;
  std::vector<Large> previous;
  for (double cut:d.c.cuts) {
    selection.start();
    Workspace x(d,d.W_train,d.n_train,cut,warm.empty() ? nullptr : &warm.back());
    Large l=previous.empty() ? Large(train,prior,d.train_bh) : previous.back();
    auto result=fit_anchor(x,train,prior,l,false);
    selection.add(d,x.k,result.fit.beta);
    warm.push_back(std::move(x.state));
    previous.push_back(std::move(l));
  }
  int chosen=selection.choose(d.c);
  // Different windows cannot inherit positions, amplitudes or their scale.
  Windows windows=select_windows(d,prior,chromosome,Vec(z.begin(),z.end()));
  bool same=train.size()==windows.size();
  for (size_t i=0; same && i<windows.size(); ++i) same=train[i].lead==windows[i].lead;
  Workspace x(d,d.W,d.N,d.c.cuts[chosen],same ? &warm[chosen] : nullptr);
  Large l=same ? previous[chosen] : Large(windows,prior,d.bh);
  warm.clear(); previous.clear();
  auto result=fit_anchor(x,windows,prior,l,true);
  Rcpp::List ans=output(d,result.fit,selection,chosen);
  add_anchors(ans,windows,result);
  ans["train_anchors"]=static_cast<int>(train.size());
  return ans;
}
