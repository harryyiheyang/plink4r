#include "susie_anchors.h"
#include "ldsc_cache.h"
// [[Rcpp::interfaces(r, cpp)]]

// [[Rcpp::export]]
Rcpp::List ldsc_prepare_susie_cpp(Rcpp::NumericVector z,Rcpp::NumericVector N,
    Rcpp::List L,Rcpp::List A,Rcpp::IntegerVector rb_in,Rcpp::IntegerVector index,
    Rcpp::IntegerVector panel_index,Rcpp::CharacterVector files,double thresh,
    double h2_init,int n_reweight,Rcpp::List control) {
  return scs::prepare<scs::SusieAnchors>(z,N,L,A,rb_in,index,panel_index,files,thresh,h2_init,n_reweight,control);
}
