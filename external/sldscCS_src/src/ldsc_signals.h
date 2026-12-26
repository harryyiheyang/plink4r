#ifndef SLDSC_SIGNALS_H
#define SLDSC_SIGNALS_H
#include "block_signals.h"

// Signals and LD shape of one block from its LD matrix; pos is the 1-based row of R of every z.
namespace scs {
template<class Anchors>
Rcpp::List signals(const std::vector<double>& z,const std::vector<double>& N,const Eigen::VectorXd& expected,
    const Eigen::Map<Eigen::MatrixXd> R,std::vector<int> pos,Rcpp::List control) {
  Control ctl(control);
  const int n=z.size();
  ensure(n>0 && int(N.size())==n && expected.size()==n && int(pos.size())==n && R.rows()==R.cols() && R.allFinite(),
         "Invalid input dimensions or LD matrix.");
  int first=0;
  for(int j=0;j<n;j++) {
    ensure(std::isfinite(z[j]) && std::isfinite(N[j]) && N[j]>0 && std::isfinite(expected[j]) && expected[j]>0,"Invalid regression row.");
    ensure(pos[j]>=1 && pos[j]<=R.rows() && (!j || pos[j]-1>pos[j-1]),"pos must be increasing rows of R.");
    --pos[j];
    if(std::abs(z[j])>std::abs(z[first])) first=j;
  }
  const Signals s=Anchors::pick(z,N,expected,pos,DenseLd{R},first,ctl);
  Rcpp::IntegerVector at(s.at.size());
  for(size_t t=0;t<s.at.size();t++) at[t]=pos[s.at[t]]+1;
  return Rcpp::List::create(Rcpp::Named("signals")=at,Rcpp::Named("share")=s.share,
                            Rcpp::Named("r")=s.r,Rcpp::Named("d")=V(s.r.array().square()));
}
} // namespace scs
#endif
