// [[Rcpp::depends(RcppEigen)]]
// [[Rcpp::plugins(openmp)]]
// Version B. y_l = w_l^2, Var(w_l) = v h_b a(l,k) + e r_b c(l,k); k = level of delta in block b, weights pi by EM.
// h_b (excess heritability) and r_b (excess noise): IG-CS priors with a spike at 1, integrated jointly on the grid H x E. e >= emin.
#include <RcppEigen.h>
#include <omp.h>
using namespace Eigen; typedef ArrayXd A; typedef ArrayXXd AA;
// [[Rcpp::export]]
Rcpp::List delta_mix_e(const Rcpp::IntegerVector& start,const Map<ArrayXd> y,const Map<ArrayXXd> a,const Map<ArrayXXd> c,
    const ArrayXd& H,const ArrayXd& E,const ArrayXd& pH,const ArrayXd& pE,ArrayXd pi,const ArrayXd& alpha,double v,double e,double emin,int rounds,double tol,int threads) {
  const int B=start.size()-1,K=a.cols(),nh=H.size(),ne=E.size(); AA h=AA::Ones(B,K),f=AA::Ones(B,K),R(B,K); for(int k=0;k<K;k++) R.col(k)=pi[k];
  Array2d se(NA_REAL,NA_REAL); double lik=0,ch=0; int r=0; const A lH=H.log(),lE=E.log();
  auto eval=[&](double v1,double e1,Vector2d& s,Matrix2d& I,Matrix2d& J){ double ll=0,s1=0,s2=0,i1=0,i2=0,i3=0,j1=0,j2=0,j3=0;
#pragma omp parallel for num_threads(threads) schedule(dynamic,8) reduction(+:ll,s1,s2,i1,i2,i3,j1,j2,j3)
    for(int b=0;b<B;b++){ int o=start[b],n=start[b+1]-o; A yb=y.segment(o,n); double u1=0,u2=0;
      for(int k=0;k<K;k++) if(R(b,k)>1e-8){ A x=h(b,k)*a.col(k).segment(o,n),q=f(b,k)*c.col(k).segment(o,n),i=(v1*x+e1*q).inverse(),z=(yb*i-1)*i,w=i*i; double p=.5*R(b,k);
        ll+=p*(i.log()-yb*i).sum(); u1+=p*(z*x).sum(); u2+=p*(z*q).sum(); i1+=p*(w*x*x).sum(); i2+=p*(w*x*q).sum(); i3+=p*(w*q*q).sum(); }
      s1+=u1; s2+=u2; j1+=u1*u1; j2+=u1*u2; j3+=u2*u2; }
    s<<s1,s2; I<<i1,i2,i2,i3; J<<j1,j2,j2,j3; return ll; };
  auto newton=[&](){ Vector2d s,s2,d; Matrix2d I,J,I2,J2; double ll=eval(v,e,s,I,J);
    for(int it=0;it<60;it++){ if(e<=emin&&I(0,0)*s[1]-I(0,1)*s[0]<=0){ d<<s[0]/I(0,0),0; se<<std::sqrt(J(0,0))/I(0,0),NA_REAL; }
      else { Matrix2d V=I.inverse(),C=V*J*V; d=V*s; se<<std::sqrt(C(0,0)),std::sqrt(C(1,1)); }
      if(d.dot(s)<1e-5) return; bool ok=false; double st=1; for(int q=0;q<30;q++,st/=2){ double v2=std::max(v+st*d[0],1e-12),e2=std::max(e+st*d[1],emin),l2=eval(v2,e2,s2,I2,J2); if(l2>=ll-1e-7){v=v2;e=e2;ll=l2;s=s2;I=I2;J=J2;ok=true;break;} } if(!ok) return; } };
  newton();
  for(r=0;r<rounds;r++){ AA L(B,K);
#pragma omp parallel for num_threads(threads) schedule(dynamic,8)
    for(int b=0;b<B;b++){ int o=start[b],n=start[b+1]-o; A yb=y.segment(o,n); AA W(nh,ne); for(int k=0;k<K;k++){ A x=v*a.col(k).segment(o,n),q=e*c.col(k).segment(o,n);
        for(int j=0;j<ne;j++) for(int g=0;g<nh;g++){ A i=(H[g]*x+E[j]*q).inverse(); W(g,j)=.5*(i.log()-yb*i).sum()+pH[g]+pE[j]; }
        double m=W.maxCoeff(); W=(W-m).exp(); double z=W.sum(); h(b,k)=std::exp((W.rowwise().sum()*lH).sum()/z); f(b,k)=std::exp((W.colwise().sum().transpose()*lE).sum()/z); L(b,k)=m+std::log(z); } }
    lik=0; for(int b=0;b<B;b++){ A x=L.row(b).transpose()+pi.log(); double m=x.maxCoeff(); x=(x-m).exp(); lik+=m+std::log(x.sum()); R.row(b)=(x/x.sum()).transpose(); }
    pi=R.colwise().sum().transpose()+alpha-1; pi=pi.max(1e-6); pi/=pi.sum(); double v0=v,e0=e; newton(); ch=std::max(std::abs(std::log(v/v0)),std::abs(std::log(e/e0))); if(ch<tol){r++;break;} Rcpp::checkUserInterrupt(); }
  return Rcpp::List::create(Rcpp::Named("v")=v,Rcpp::Named("e")=e,Rcpp::Named("v_se")=se[0],Rcpp::Named("e_se")=se[1],Rcpp::Named("pi")=pi,Rcpp::Named("h")=(h*R).rowwise().sum().eval(),Rcpp::Named("r")=(f*R).rowwise().sum().eval(),Rcpp::Named("R")=R,Rcpp::Named("rounds")=r,Rcpp::Named("change")=ch,Rcpp::Named("loglik")=lik);
}
