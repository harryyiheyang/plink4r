#include "block_signals.h"
#include "block_state.h"
#include "ldsc_background.h"
// [[Rcpp::interfaces(r, cpp)]]

// Single steps of the pipeline as functions of their own. Each one calls the code
// that ldsc_prepare_cpp and ldsc_refit_cpp use, so the results are the same.

// Part 1 alone: the initial S-LDSC. No LD file is read.
// [[Rcpp::export]]
Rcpp::List ldsc_initial_cpp(Rcpp::NumericVector z,Rcpp::NumericVector N,Rcpp::List L,Rcpp::List A,
    Rcpp::IntegerVector rb_in,Rcpp::IntegerVector index,int blocks,double h2_init,int n_reweight,Rcpp::List control) {
  using namespace scs;
  Control ctl(control);
  const int m=rb_in.size(),n=z.size();
  ensure(A.size()>0 && L.size()==A.size()+1 && N.size()==n && index.size()==n && n>A.size()+2 && n<=m &&
         blocks>1 && h2_init>=0 && n_reweight>=0,"Invalid input dimensions or settings.");
  int threads=1;
#ifdef _OPENMP
  threads=ctl.threads>0?ctl.threads:omp_get_max_threads();
#endif
  const std::vector<int> rb(rb_in.begin(),rb_in.end());
  Panel ref(A,rb,blocks,ctl.chunk);
  std::vector<Col> l;
  for(int j=0;j<L.size();j++) l.emplace_back(L[j],m);
  Rows rows(z,N,index,rb,blocks,l,threads);
  const Background g=background(ref,rows,h2_init,n_reweight,threads,ctl);
  V expected(n),coef=g.beta;
  for(int b=0;b<blocks;b++) if(rows.count(b)) expected.segment(rows.start[b],rows.count(b))=g.expected(rows,b);
  coef.tail(coef.size()-1)/=m;
  return Rcpp::List::create(Rcpp::Named("coef")=coef,Rcpp::Named("h2")=g.path,Rcpp::Named("expected")=expected);
}

// Signals and LD shape of one block from its LD matrix; pos is the 1-based row of R of every z.
// [[Rcpp::export]]
Rcpp::List ldsc_signals_cpp(const std::vector<double>& z,const std::vector<double>& N,const Eigen::VectorXd& expected,
    const Eigen::Map<Eigen::MatrixXd> R,std::vector<int> pos,Rcpp::List control) {
  using namespace scs;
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
  const Signals s=block_signals(z,N,expected,pos,R.rows(),first,[&](const V& v)->V { return R*v; },ctl);
  Rcpp::IntegerVector at(s.at.size());
  for(size_t t=0;t<s.at.size();t++) at[t]=pos[s.at[t]]+1;
  return Rcpp::List::create(Rcpp::Named("signals")=at,Rcpp::Named("share")=s.share,
                            Rcpp::Named("r")=s.r,Rcpp::Named("d")=V(s.r.array().square()));
}

// Residual scale of every block, from its mean weighted squared residual.
// [[Rcpp::export]]
Eigen::VectorXd ldsc_residual_scale_cpp(const Eigen::VectorXd& rss,const Eigen::VectorXd& count,double sigma2,Rcpp::List control) {
  using namespace scs;
  ensure(rss.size()==count.size() && rss.allFinite() && count.allFinite() && rss.size()>0 && rss.minCoeff()>=0 &&
         std::isfinite(sigma2) && sigma2>0,"Invalid residual statistics.");
  return ResidualScale(int((count.array()>0).count()),Control(control))(rss,count,sigma2);
}
