// [[Rcpp::depends(RcppEigen)]]
// [[Rcpp::plugins(openmp)]]
// y_l = w_l^2,  Var(w_l) = v h_b a(l,k) + e c(l,k) + tau g(l,k); k = level of delta in block b, mixture weights by EM.
// h_b: excess heritability, prior spike at 1. v >= 0, e >= emin (fixed there if fixe), tau >= 0 (0 if g is all zero).
#include <RcppEigen.h>
#include <omp.h>
using namespace Eigen; typedef ArrayXd A; typedef ArrayXXd AA;
// [[Rcpp::export]]
Rcpp::List delta_mix(const Rcpp::IntegerVector& start,const Map<ArrayXd> y,const Map<ArrayXXd> a,const Map<ArrayXXd> c,const Map<ArrayXXd> g,
    const ArrayXd& H,const ArrayXd& pH,ArrayXd pi,const ArrayXd& r0,const ArrayXd& alpha,double v,double emin,bool fixe,int rounds,double tol,int threads) {
  const int B=start.size()-1,K=a.cols(),nh=H.size(); AA h=AA::Ones(B,K),R(B,K); for(int k=0;k<K;k++) R.col(k)=r0[k]; Vector3d th(v,std::max(emin,1.05),g.abs().maxCoeff()>0?1e-3:0); bool tfix=th[2]==0; if(fixe) th[1]=emin;
  Matrix3d cov=Matrix3d::Zero(); double lik=0,ch=0; int r=0;
  auto eval=[&](const Vector3d& t,Vector3d& s,Matrix3d& I,Matrix3d& J){ double ll=0; double S[3]={0,0,0},Q[6]={0,0,0,0,0,0},P[6]={0,0,0,0,0,0};
#pragma omp parallel for num_threads(threads) schedule(dynamic,8) reduction(+:ll,S[:3],Q[:6],P[:6])
    for(int b=0;b<B;b++){ int f=start[b],n=start[b+1]-f; Vector3d sb(0,0,0); A yb=y.segment(f,n);
      for(int k=0;k<K;k++) if(R(b,k)>1e-8){ A x1=h(b,k)*a.col(k).segment(f,n),x2=c.col(k).segment(f,n),x3=g.col(k).segment(f,n),i=(t[0]*x1+t[1]*x2+t[2]*x3).inverse(); double w=.5*R(b,k); A z=(yb*i-1)*i,i2=i*i;
        ll+=w*(i.log()-yb*i).sum(); sb+=w*Vector3d((z*x1).sum(),(z*x2).sum(),(z*x3).sum()); Q[0]+=w*(i2*x1*x1).sum();Q[1]+=w*(i2*x1*x2).sum();Q[2]+=w*(i2*x2*x2).sum();Q[3]+=w*(i2*x1*x3).sum();Q[4]+=w*(i2*x2*x3).sum();Q[5]+=w*(i2*x3*x3).sum(); }
      for(int q=0;q<3;q++) S[q]+=sb[q]; P[0]+=sb[0]*sb[0];P[1]+=sb[0]*sb[1];P[2]+=sb[1]*sb[1];P[3]+=sb[0]*sb[2];P[4]+=sb[1]*sb[2];P[5]+=sb[2]*sb[2]; }
    s<<S[0],S[1],S[2]; I<<Q[0],Q[1],Q[3],Q[1],Q[2],Q[4],Q[3],Q[4],Q[5]; J<<P[0],P[1],P[3],P[1],P[2],P[4],P[3],P[4],P[5]; return ll; };
  auto newton=[&](){ Vector3d s,s2; Matrix3d I,J,I2,J2; double ll=eval(th,s,I,J); Vector3d lo(1e-10,emin,0);
    for(int it=0;it<60;it++){ std::vector<int> f; for(int q=0;q<3;q++) if(!((q==1&&fixe)||(q==2&&tfix)||(th[q]<=lo[q]&&s[q]<=0))) f.push_back(q); int m=f.size(); MatrixXd If(m,m),Jf(m,m); VectorXd sf(m); for(int i=0;i<m;i++){sf[i]=s[f[i]];for(int j=0;j<m;j++){If(i,j)=I(f[i],f[j]);Jf(i,j)=J(f[i],f[j]);}}
      VectorXd dg=If.diagonal().array().sqrt().inverse(); MatrixXd inv=dg.asDiagonal()*(dg.asDiagonal()*If*dg.asDiagonal()).inverse()*dg.asDiagonal(); VectorXd d=inv*sf; MatrixXd C=inv*Jf*inv; cov.setZero(); for(int i=0;i<m;i++)for(int j=0;j<m;j++)cov(f[i],f[j])=C(i,j);
      if(d.dot(sf)<1e-5) return; double st=1; bool ok=false; for(int q=0;q<30;q++,st/=2){ Vector3d t=th; for(int i=0;i<m;i++) t[f[i]]=std::max(lo[f[i]],t[f[i]]+st*d[i]); double l2=eval(t,s2,I2,J2); if(l2>=ll-1e-7){th=t;ll=l2;s=s2;I=I2;J=J2;ok=true;break;} } if(!ok) return; } };
  newton();
  for(r=0;r<rounds;r++){ AA L(B,K);
#pragma omp parallel for num_threads(threads) schedule(dynamic,8)
    for(int b=0;b<B;b++){ int f=start[b],n=start[b+1]-f; A yb=y.segment(f,n); for(int k=0;k<K;k++){ A x=th[0]*a.col(k).segment(f,n),o=th[1]*c.col(k).segment(f,n)+th[2]*g.col(k).segment(f,n),W(nh); for(int q=0;q<nh;q++){ A i=(H[q]*x+o).inverse(); W[q]=.5*(i.log()-yb*i).sum()+pH[q]; } double m=W.maxCoeff(); W=(W-m).exp(); double z=W.sum(); h(b,k)=std::exp((W*H.log()).sum()/z); L(b,k)=m+std::log(z); } }
    lik=0; for(int b=0;b<B;b++){ A x=L.row(b).transpose()+pi.log(); double m=x.maxCoeff(); x=(x-m).exp(); lik+=m+std::log(x.sum()); R.row(b)=(x/x.sum()).transpose(); }
    pi=R.colwise().sum().transpose()+alpha-1; pi=pi.max(1e-6); pi/=pi.sum(); Vector3d t0=th; newton(); ch=std::max(std::abs(std::log(th[0]/t0[0])),std::abs(std::log(th[1]/t0[1]))); if(ch<tol){r++;break;} Rcpp::checkUserInterrupt(); }
  return Rcpp::List::create(Rcpp::Named("v")=th[0],Rcpp::Named("e")=th[1],Rcpp::Named("tau")=th[2],Rcpp::Named("se")=cov.diagonal().cwiseMax(0.).cwiseSqrt().eval(),Rcpp::Named("pi")=pi,Rcpp::Named("h")=(h*R).rowwise().sum().eval(),Rcpp::Named("R")=R,Rcpp::Named("rounds")=r,Rcpp::Named("change")=ch,Rcpp::Named("loglik")=lik);
}
