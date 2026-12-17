// Fixed diffuse mixture with Markov-completed LD and block noise.
// [[Rcpp::depends(RcppEigen)]]
#include "prs_chain_output.h"

using namespace plink4r::chain;


namespace {
Summary fit_chain(Workspace& x, bool main) {
  const auto& c=x.c;
  const int n=main ? c.main_n : c.warm_n, burn=main ? c.main_burn : c.warm_burn;
  x.initialise();
  Summary result(x);
  for (int it=1; it<=n; ++it) {
    Rcpp::checkUserInterrupt();
    x.diffuse();
    auto ss=diffuse_squares(x.state,c);
    x.variance(ss);
    x.noise(it);
    result.collect(x,x.state.beta,x.rb,ss,main,it>burn && (!main || (it-burn-1)%c.thin==0));
  }
  result.finish();
  return result;
}
}

// [[Rcpp::export]]
Rcpp::List sbayesrc_noisechain_cpp(const std::vector<std::string>& files, const std::vector<std::string>& cross, Rcpp::IntegerVector blocks, Rcpp::List keep, Rcpp::NumericVector z,
                        Rcpp::NumericVector n, Rcpp::NumericVector af, Rcpp::NumericMatrix A, const std::string& bin_file,
                        Rcpp::NumericVector bin_start, double n_panel, Rcpp::List control,
                        Rcpp::Nullable<Rcpp::List> replay, int threads) {
  require(!A.ncol() && bin_file.empty(),"noisechain has a fixed prior and does not support annotations");
  Data d(files,cross,blocks,keep,z,n,af,control,replay,threads);
  Selection selection;
  std::vector<Draw> warm;
  for (double cut:d.c.cuts) {
    selection.start();
    Workspace x(d,d.W_train,d.n_train,cut,warm.empty() ? nullptr : &warm.back());
    auto fit=fit_chain(x,false);
    selection.add(d,x.k,fit.beta);
    warm.push_back(std::move(x.state));
  }
  int chosen=selection.choose(d.c);
  Workspace x(d,d.W,d.N,d.c.cuts[chosen],&warm[chosen]);
  warm.clear();
  return output(d,fit_chain(x,true),selection,chosen);
}
