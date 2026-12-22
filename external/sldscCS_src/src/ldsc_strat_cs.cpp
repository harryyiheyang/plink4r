#include "ldsc_moments.h"
namespace scs {
struct Fit {
  Solution opt;
  V e,d,psi;
  M trace;
  std::string status;
  int it=0;
  double error=NA_REAL;
};
Fit iterate(const M& gram,const Reduced& z,const V& var,const Control& ctl) {
  Fit f;
  int p=var.size();
  f.e=V::Ones(p); f.d=V::Ones(p); f.psi=V::Ones(p);
  f.trace=M::Zero(ctl.maxit,8);
  f.status="max_iter";
  for(int j=0;j<ctl.maxit;j++) {
    Rcpp::checkUserInterrupt();
    V pen=var.cwiseProduct(f.e);
    f.opt=optimize(z,pen,ctl);
    Gaussian g(gram,pen,f.opt,z,ctl);
    V enew(p),dnew(p);
    for(int c=0;c<p;c++) {
      int k=c+2;
      double chi=var[c]*(g.beta[k]*g.beta[k]+g.sigma2*g.inv(k,k))/g.vg;
      gig(ctl.a-0.5,chi,2*f.d[c],f.psi[c],enew[c]);
      dnew[c]=(ctl.a+ctl.b)/(1+f.psi[c]);
    }
    f.it=j+1;
    f.error=std::max(maxlogdiff(enew,f.e),maxlogdiff(dnew,f.d));
    double hc=j ? ctl.hyper_change(f.trace(j-1,0),f.opt.lambda,f.trace(j-1,5),f.opt.angle,
                  f.trace(j-1,2),g.sigma2,f.trace(j-1,3),g.vg,f.error) : R_PosInf;
    f.trace.row(j)<<f.opt.lambda,f.opt.gamma,g.sigma2,g.vg,f.opt.delta,f.opt.angle,f.error,hc;
    if(hc<ctl.tol || f.opt.delta>=-ctl.opt || j+1==ctl.maxit) {
      if(hc<ctl.tol) f.status="converged";
      if(std::abs(f.opt.loga)>=ctl.logrange-2*ctl.opt) f.status="lambda_boundary";
      if(!ctl.fixed() && std::abs(f.opt.angle)>=std::atan(ctl.gmax)-2*ctl.opt) f.status="gamma_boundary";
      if(f.opt.delta>=-ctl.opt) f.status="zero_variance";
      break;
    }
    f.e=blend(f.e,enew,ctl.relax);
    f.d=blend(f.d,dnew,ctl.relax);
  }
  f.trace.conservativeResize(f.it,Eigen::NoChange);
  return f;
}

inline double sdlin(const M& Vc,const V& q) { return std::sqrt(std::max(0.,q.dot(Vc*q))); }
Rcpp::List report(const Panel& ref,const Moments& s,const Reduced& z,const Fit& fit,const Control& ctl) {
  const int p=ref.p,k=p+2;
  V pen=ref.var.cwiseProduct(fit.e);
  Gaussian g(s.all,pen,fit.opt,z,ctl);
  bool zero=fit.status=="zero_variance";
  double gamma=fit.opt.gamma,lambda=fit.opt.lambda;
  // At the zero-variance limit the coupling is undefined. Return the
  // estimable fixed effects and suppress boundary-dependent inference.
  if(zero) {
    g.inv.setZero();
    g.inv.topLeftCorner(2,2)=invpd(s.all.topLeftCorner(2,2),ctl.rank);
    g.beta=g.inv*s.all.col(2*p+2).head(k);
    g.map.block(k,2,p,p).setZero();
    gamma=0; lambda=R_PosInf;
    g.sigma2=z.rss/z.df; g.vg=0; g.delta=0;
  }
  M meat=M::Zero(k,k);
  for(int b=0;b<ref.B;b++) if(s.n[b]>0) {
    M a=g.map.transpose()*s.by[b]*g.map;
    V score=a.col(k).head(k)-a.topLeftCorner(k,k)*g.beta;
    meat.noalias()+=score*score.transpose();
  }
  M vc=sym(g.inv*meat*g.inv);
  M post=g.sigma2*g.inv;
  V se=vc.diagonal().cwiseMax(0).cwiseSqrt();
  V sd=post.diagonal().cwiseMax(0).cwiseSqrt();
  if(zero) { se.tail(p).setConstant(NA_REAL); sd.tail(p).setConstant(NA_REAL); }
  V total(k); total<<0.,double(ref.m),ref.total;
  const double h2=total.dot(g.beta);
  M cat=M::Constant(p,8,NA_REAL);
  for(int j=0;j<p;j++) {
    cat(j,0)=ref.mean[j]; cat(j,1)=ref.var[j];
    cat(j,2)=ref.total[j]*g.beta[j+2]; cat(j,3)=std::abs(ref.total[j])*se[j+2];
    if(!ref.binary[j]) continue;
    V l(k); l<<0.,ref.total[j],ref.ata.col(j);
    double hc=l.dot(g.beta);
    cat(j,4)=hc; cat(j,5)=sdlin(vc,l);
    if(h2>0 && !zero) {
      cat(j,6)=hc/(h2*ref.mean[j]);
      V grad=(l-total*(hc/h2))/(h2*ref.mean[j]);
      cat(j,7)=sdlin(vc,grad);
    }
  }
  V local=V::Constant(ref.B,g.beta[0])+gamma*ref.q*g.beta.tail(p);
  const double base=z.ldF-s.logw+z.df*(1+std::log(2*std::acos(-1.)*z.rss/z.df));
  V lp=fit.e, mp=fit.psi, ed=fit.d;
  if(zero) { lp.setConstant(NA_REAL);mp.setConstant(NA_REAL);ed.setConstant(NA_REAL); }
  using namespace Rcpp;
  List out;
  out["coef"]=g.beta; out["se"]=se; out["post_sd"]=sd; out["vcov"]=vc;
  out["post_cov"]=post; out["gamma"]=zero?NA_REAL:gamma; out["lambda"]=lambda;
  out["sigma2"]=g.sigma2; out["Vg"]=g.vg; out["h2"]=h2; out["h2_se"]=sdlin(vc,total);
  out["local_intercept"]=local; out["cat"]=cat;
  out["E_inv_psi"]=lp; out["E_psi"]=mp; out["E_delta"]=ed;
  out["status"]=fit.status; out["iter"]=fit.it; out["change"]=fit.error;
  out["history"]=fit.trace; out["working_logREML"]=-0.5*(base+g.delta);
  out["gamma_scale"]=z.sx/z.sq; out["lambda_scale"]=z.sx*z.sx;
  out["n_ref"]=ref.refn; out["n_reg"]=s.n; out["n_truncated"]=s.truncated;
  out["Q"]=ref.q;
  out["joint_min_eigen"]=z.joint_min;
  return out;
}
// Delete a block from the regression only. Keep the original annotation
// population and working weights; refit both hyperparameters and all local
// factors. Never silently replace an unsuccessful deletion by a fixed fit.
Rcpp::List jackknife(const Panel& ref,const Moments& s,const Control& ctl) {
  int p=ref.p,k=p+2,total=k+5+2*p,n=static_cast<int>(s.n.sum()),j=0;
  M est=M::Constant(s.active,total,NA_REAL);
  Rcpp::IntegerVector id(s.active);
  Rcpp::CharacterVector status(s.active);
  for(int b=0;b<ref.B;b++) if(s.n[b]>0) {
    Rcpp::checkUserInterrupt();
    id[j]=b+1;
    try {
      M gram=s.all-s.by[b];
      Reduced red(gram,ref.var,n-static_cast<int>(s.n[b]),ctl);
      Fit f=iterate(gram,red,ref.var,ctl);
      status[j]=f.status;
      if(f.status=="converged") {
        Gaussian g(gram,ref.var.cwiseProduct(f.e),f.opt,red,ctl);
        double h=ref.m*g.beta[1]+ref.total.dot(g.beta.tail(p));
        est.row(j).head(k)=g.beta.transpose();
        est.block(j,k,1,5)<<h,f.opt.gamma,f.opt.lambda,g.vg,g.sigma2;
        V hc=g.beta[1]*ref.total+ref.ata*g.beta.tail(p);
        for(int c=0;c<p;c++) if(ref.binary[c]) {
          est(j,k+5+c)=hc[c];
          if(h>0) est(j,k+5+p+c)=hc[c]/(ref.mean[c]*h);
        }
      }
    } catch(const std::runtime_error& ex) { status[j]=ex.what(); }
    j++;
  }
  V se=V::Constant(total,NA_REAL);
  for(int i=0;i<total;i++) if(est.col(i).allFinite())
    se[i]=std::sqrt((j-1.)/j*(est.col(i).array()-est.col(i).mean()).square().sum());
  return Rcpp::List::create(Rcpp::Named("block_row")=id,Rcpp::Named("status")=status,
                            Rcpp::Named("estimates")=est,Rcpp::Named("se")=se);
}
} // namespace scs

// [[Rcpp::export]]
Rcpp::List ldsc_strat_cs_fit_cpp(Rcpp::NumericVector z,Rcpp::NumericVector N,
    Rcpp::List L,Rcpp::List A,Rcpp::IntegerVector rb,Rcpp::IntegerVector index,
    int blocks,double z_max,double h2_init,int n_reweight,Rcpp::List control,bool do_jackknife,
    double gamma_fixed) {
  using namespace scs;
  Control ctl(control,gamma_fixed);
  int p=A.size(),n=z.size(),m=rb.size();
  ensure(p>0 && L.size()==p+1 && N.size()==n && index.size()==n && n>p+2 &&
         blocks>1 && blocks<=m && n<=m,"Invalid dimensions, or too few blocks or observations.");
  ensure(z_max>0 && h2_init>=0 && n_reweight>=0,"Invalid weight settings.");
  for(int j=0;j<n;j++)
    ensure(index[j]>=1 && index[j]<=m && std::isfinite(z[j]) && std::isfinite(N[j]) && N[j]>0,
           "Invalid regression row.");
  Panel ref(A,rb,blocks,ctl);
  std::vector<Col> l;
  for(int j=0;j<L.size();j++) l.emplace_back(L[j],m);
  // Legacy WLS pilot updates the working weights only. Use the full
  // reference counts in h2 even if some regression SNPs are unavailable.
  V weights=pilot(ref,rb,index,l,z,N,z_max,h2_init,n_reweight,ctl);
  double h=weights[n_reweight];
  Moments s=accumulate(ref,rb,index,l,z,N,z_max,h,ctl,true);
  ensure(s.active>1,"At least two represented blocks are required.");
  Reduced red(s.all,ref.var,n,ctl);
  Fit f=iterate(s.all,red,ref.var,ctl);
  Rcpp::List out=report(ref,s,red,f,ctl);
  out["pilot_h2"]=weights;
  out["local_change"]=f.error;
  if(do_jackknife && f.status=="converged") out["jackknife"]=jackknife(ref,s,ctl);
  return out;
}
