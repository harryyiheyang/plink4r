#include "susie_anchors.h"
#include "ldsc_signals.h"
// [[Rcpp::interfaces(r, cpp)]]

// [[Rcpp::export]]
Rcpp::List ldsc_signals_susie_cpp(const std::vector<double>& z,const std::vector<double>& N,const Eigen::VectorXd& expected,
    const Eigen::Map<Eigen::MatrixXd> R,std::vector<int> pos,Rcpp::List control) {
  return scs::signals<scs::SusieAnchors>(z,N,expected,R,pos,control);
}
