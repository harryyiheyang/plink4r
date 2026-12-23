// [[Rcpp::depends(RcppEigen)]]
// [[Rcpp::plugins(openmp)]]
// w_bl ~ N(0, v h_b lambda_l + e f_b + tau_b / lambda_l), y = w^2. h_b, f_b: prior spike at 1 (IG-CS);
// tau_b: prior spike at 0 (scaled beta), global scale chosen by marginal likelihood; e >= 1.
#include <RcppEigen.h>
#include <omp.h>
using namespace Eigen; typedef ArrayXd A; typedef ArrayXXd AA;
// pH, pE: log priors on the grids; pZ: nt x nz prior weights of tau. A grid of length 1 switches that part off.
// [[Rcpp::export]]
Rcpp::List block_mix(const Rcpp::IntegerVector& start,const Map<ArrayXd> l,const Map<ArrayXd> y,const ArrayXd& H,const ArrayXd& E,const ArrayXd& T,
    const ArrayXd& pH,const ArrayXd& pE,const ArrayXXd& pZ,double v,double e,int rounds,double tol,int threads) {
  int B=start.size()-1,nh=H.size(),ne=E.size(),nt=T.size(),nz=pZ.cols(),zb=0,r=0; A h=A::Ones(B),f=A::Ones(B),t=A::Zero(B); Array2d se; double dmax=0;
  auto newton=[&](){ for(int it=0;it<100;it++){ double s1=0,s2=0,a=0,b=0,c=0,j1=0,j2=0,j3=0,ll=0;
      for(int g=0;g<B;g++){ double u1=0,u2=0; for(int i=start[g];i<start[g+1];i++){ double x=h[g]*l[i],s=v*x+e*f[g]+t[g]/l[i],q=.5*(y[i]-s)/(s*s); u1+=q*x;u2+=q*f[g]; a+=.5*x*x/(s*s);b+=.5*x*f[g]/(s*s);c+=.5*f[g]*f[g]/(s*s); ll-=.5*(std::log(s)+y[i]/s);} s1+=u1;s2+=u2;j1+=u1*u1;j2+=u1*u2;j3+=u2*u2; }
      bool fix=e<=1&&(a*s2-b*s1)<=0; double D=a*c-b*b,d1=fix?s1/a:(c*s1-b*s2)/D,d2=fix?0:(a*s2-b*s1)/D;
      if(fix) se<<std::sqrt(j1)/a,NA_REAL; else { Matrix2d I,J; I<<a,b,b,c; J<<j1,j2,j2,j3; Matrix2d V=I.inverse()*J*I.inverse(); se<<std::sqrt(V(0,0)),std::sqrt(V(1,1)); }
      if(d1*s1+d2*s2<1e-6) return; double st=1; for(int k=0;k<40;k++,st/=2){ double v2=std::max(v+st*d1,1e-12),e2=std::max(e+st*d2,1.0),l2=0; for(int g=0;g<B;g++)for(int i=start[g];i<start[g+1];i++){double s=v2*h[g]*l[i]+e2*f[g]+t[g]/l[i];l2-=.5*(std::log(s)+y[i]/s);} if(l2>=ll-1e-7){v=v2;e=e2;break;} } } };
  newton(); double lik=0;
  for(r=0;r<rounds;r++){ std::vector<AA> W(B); AA lt(B,nt); A mx(B);
#pragma omp parallel for schedule(dynamic,4) num_threads(threads)
    for(int g=0;g<B;g++){ int n=start[g+1]-start[g]; A lg=l.segment(start[g],n),yg=y.segment(start[g],n),il=lg.inverse(),s(n); W[g].resize(nh*ne,nt);
      for(int k=0;k<nt;k++)for(int a=0,q=0;a<nh;a++)for(int c=0;c<ne;c++,q++){ s=v*H[a]*lg+e*E[c]+T[k]*il; W[g](q,k)=-.5*(s.log()+yg/s).sum()+pH[a]+pE[c]; }
      mx[g]=W[g].maxCoeff(); W[g]=(W[g]-mx[g]).exp(); lt.row(g)=W[g].colwise().sum(); }
    double best=-INFINITY; for(int z=0;z<nz;z++){ double x=(lt.matrix()*pZ.col(z).matrix()).array().log().sum(); if(x>best){best=x;zb=z;} } lik=best+mx.sum();
    A h0=h,f0=f,t0=t; for(int g=0;g<B;g++){ AA P=W[g].rowwise()*pZ.col(zb).transpose(); double z=P.sum(); A rr=P.rowwise().sum(); double x=0,w=0; for(int a=0,q=0;a<nh;a++)for(int c=0;c<ne;c++,q++){x+=rr[q]*std::log(H[a]);w+=rr[q]*std::log(E[c]);} h[g]=std::exp(x/z);f[g]=std::exp(w/z);t[g]=(P.colwise().sum().transpose()*T).sum()/z; }
    double v0=v,e0=e; newton(); dmax=std::max(std::abs(std::log(v/v0)),std::abs(std::log(e/e0))); if(dmax<tol){r++;break;} Rcpp::checkUserInterrupt(); }
  return Rcpp::List::create(Rcpp::Named("v")=v,Rcpp::Named("e")=e,Rcpp::Named("v_se")=se[0],Rcpp::Named("e_se")=se[1],Rcpp::Named("h")=h,Rcpp::Named("f")=f,Rcpp::Named("tau")=t,Rcpp::Named("zeta")=zb+1,Rcpp::Named("rounds")=r,Rcpp::Named("change")=dmax,Rcpp::Named("loglik")=lik);
}
