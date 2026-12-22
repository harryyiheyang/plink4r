#include "ldsc_moments.h"

// [[Rcpp::export]]
Rcpp::List ldsc_prepare_cpp(Rcpp::NumericVector z,Rcpp::NumericVector N,
    Rcpp::List L,Rcpp::List A,Rcpp::IntegerVector rb,Rcpp::IntegerVector index,
    Rcpp::IntegerVector panel_index,Rcpp::CharacterVector files,double thresh,
    double z_max,double h2_init,int n_reweight,Rcpp::List control) {
  using namespace scs;
  Control ctl(control);
  int p=A.size(),n=z.size(),m=rb.size(),B=files.size();
  ensure(p>0 && L.size()==p+1 && N.size()==n && index.size()==n && n>p+2 && panel_index.size()==m &&
         B>1 && B<=m && n<=m && z_max>0 && h2_init>=0 && n_reweight>=0 && std::isfinite(thresh),
         "Invalid input dimensions or settings.");
  for(int j=0;j<n;j++)
    ensure(index[j]>=1 && index[j]<=m && std::isfinite(z[j]) && std::isfinite(N[j]) && N[j]>0,
           "Invalid regression row.");
  Panel ref(A,rb,B,ctl);
  std::vector<Col> l,ann;
  for(int j=0;j<L.size();j++) l.emplace_back(L[j],m);
  for(int j=0;j<p;j++) ann.emplace_back(A[j],m);
  V weights=pilot(ref,rb,index,l,z,N,z_max,h2_init,n_reweight,ctl);
  BlockCache cache(B,p,panel_index,files,thresh);
  Moments s=accumulate(ref,rb,index,l,z,N,z_max,weights[n_reweight],ctl,true,&cache,&ann);
  ensure(s.active>1 && cache.packed.allFinite(),"Invalid moments or fewer than two represented blocks.");
  Rcpp::List out;
  out["m"]=m; out["p"]=p;out["B"]=B;out["Q"]=ref.q;out["ata"]=ref.ata;out["refn"]=ref.refn;
  out["mean"]=ref.mean;out["var"]=ref.var;out["total"]=ref.total;out["binary"]=ref.binary;
  out["gram"]=cache.packed;out["lead"]=cache.lead;out["absZ"]=cache.absz;out["load"]=cache.load;
  out["n"]=s.n;out["logw"]=s.logw;out["truncated"]=s.truncated;out["pilot_h2"]=weights;
  return out;
}
