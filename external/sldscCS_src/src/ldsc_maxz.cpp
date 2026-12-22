#include "ldsc_moments.h"

namespace scs {
namespace maxz {
struct Data {
  Panel panel;
  int n=0,active=0;
  M G,C,load;
  V count,sc;
  std::vector<M> by;
  double logw;
  explicit Data(Rcpp::List cache):panel(cache),load(Rcpp::as<M>(cache["load"])),
    count(Rcpp::as<V>(cache["n"])),logw(cache["logw"]) {
    const int p=panel.p,B=panel.B,k=p+3,h=2*p+3;
    M raw=Rcpp::as<M>(cache["gram"]);
    ensure(raw.rows()==B && raw.cols()==(k+1)*(k+2)/2 && raw.allFinite() &&
       load.rows()==B && load.cols()==p && load.allFinite() && count.size()==B &&
       count.allFinite() && std::isfinite(logw),"Malformed block cache.");
    G=M::Zero(h,h);C=M::Zero(B,h);sc=V::Zero(B);by.resize(B);
    M expand=M::Zero(k,h);
    expand.topLeftCorner(k-1,k-1).setIdentity();expand(k-1,h-1)=1;
    for(int b=0;b<B;++b) {
      ensure(count[b]>=0 && count[b]<=panel.refn[b] && std::floor(count[b])==count[b],"Invalid block counts.");
      if(!count[b])continue;
      n+=int(count[b]);++active;
      M gram(k+1,k+1);
      int t=0;
      for(int j=0;j<=k;++j)for(int i=0;i<=j;++i)gram(i,j)=gram(j,i)=raw(b,t++);
      ensure(gram(k,k)>0,"No local LD information.");
      sc[b]=1/std::sqrt(gram(k,k));
      expand.block(0,k-1,1,p)=panel.q.row(b);
      by[b]=sym(expand.transpose()*gram.topLeftCorner(k,k)*expand);
      G+=by[b];
      C.row(b)=sc[b]*(gram.row(k).head(k)*expand);
    }
    ensure(active>1 && n>p+2,"Not enough data for block regression.");
  }
};

struct Fit {
  M gram,trace;
  V e,d,psi,prec,frac,u,sd;
  Solution opt;
  std::string status="max_iter";
  double error=R_PosInf,ld=0;
  int it=0;
};

// C has unit-information local columns. A zero row contributes nothing
// for a missing or deleted block. Hold the sparsity prior fixed on deletion.
Fit iterate(const Data& data,const Control& ctl,double r,int omit=-1) {
  const int p=data.panel.p,k=p+2,B=data.panel.B;
  const V& var=data.panel.var;
  int n=data.n;
  M G=data.G,C=data.C;
  V sc=data.sc;
  if(omit>=0) {G-=data.by[omit];n-=int(data.count[omit]);C.row(omit).setZero();sc[omit]=0;}
  Fit f;
  f.e=V::Ones(p); f.d=V::Ones(p);f.psi=V::Ones(p);
  f.prec=V::Ones(B);
  V rate=V::Constant(B,(ctl.a+ctl.b)/2);
  f.trace=M::Zero(ctl.maxit,8);
  for(int step=0;step<ctl.maxit;++step) {
    Rcpp::checkUserInterrupt();
    V pen=var.cwiseProduct(f.e);
    f.frac=(1.0+f.prec.array()/r).inverse().matrix();
    for(int i=0;i<B;i++)if(!sc[i])f.frac[i]=0;
    f.gram=sym(G-C.transpose()*(f.frac.asDiagonal()*C));
    Reduced z(f.gram,var,n,ctl);
    f.opt=optimize(z,pen,ctl);
    Gaussian g(f.gram,pen,f.opt,z,ctl);
    M R=C*g.map,U=R.leftCols(k);
    V mu=f.frac.cwiseProduct(R.col(k)-U*g.beta);
    V ss=(f.frac.array()+f.frac.array().square()*((U*g.inv).cwiseProduct(U)).rowwise().sum().array())*g.sigma2;
    V en(p),dn(p),fn=f.prec,vn=rate;
    for(int i=0;i<p;i++){
      double chi=var[i]*(g.beta[i+2]*g.beta[i+2]+g.sigma2*g.inv(i+2,i+2))/g.vg;
      gig(ctl.a-.5,chi,2*f.d[i],f.psi[i],en[i]);dn[i]=(ctl.a+ctl.b)/(1+f.psi[i]);
    }
    for(int i=0;i<B;i++)if(sc[i]){
      double m,chi=(mu[i]*mu[i]+ss[i])/(r*g.sigma2);
      gig(ctl.a-.5,chi,2*rate[i],m,fn[i]);vn[i]=(ctl.a+ctl.b)/(1+m);
    }
    f.error=std::max({maxlogdiff(f.e,en),maxlogdiff(f.d,dn),maxlogdiff(f.prec,fn),maxlogdiff(rate,vn)});
    double hc=step? ctl.hyper_change(f.trace(step-1,0),f.opt.lambda,f.trace(step-1,5),f.opt.angle,
      f.trace(step-1,2),g.sigma2,f.trace(step-1,3),g.vg,f.error): R_PosInf;
    f.trace.row(step)<<f.opt.lambda,f.opt.gamma,g.sigma2,g.vg,f.opt.delta,f.opt.angle,f.error,hc;
    f.it=step+1;
    // Stop on the hyper-parameter rule, at the zero-variance boundary, or at max_iter.
    if(hc<ctl.tol || f.opt.delta>=-ctl.opt || f.it==ctl.maxit) {
      if(hc<ctl.tol)f.status="converged";
      if(std::abs(f.opt.loga)>=ctl.logrange-2*ctl.opt)f.status="lambda_boundary";
      if(!ctl.fixed() && std::abs(f.opt.angle)>=std::atan(ctl.gmax)-2*ctl.opt)f.status="gamma_boundary";
      if(f.opt.delta>=-ctl.opt)f.status="zero_variance";
      f.u=sc.cwiseProduct(mu);f.sd=sc.cwiseProduct(ss.cwiseSqrt());
      for(int i=0;i<B;i++)if(sc[i])f.ld+=std::log1p(r/f.prec[i]);
      break;
    }
    f.e=blend(f.e,en,ctl.relax);f.d=blend(f.d,dn,ctl.relax);
    f.prec=blend(f.prec,fn,ctl.relax);rate=blend(rate,vn,ctl.relax);
  }
  f.trace.conservativeResize(f.it,Eigen::NoChange);
  return f;
}

// The predictor depends on both global coefficients and the lead amplitudes.
// Use the linear influence of each marginal block residual with scales fixed.
Rcpp::List report(const Data& x,Fit& f,const Control& ctl) {
  const Panel& ref=x.panel;
  int p=ref.p,k=p+2,B=ref.B;
  Reduced z(f.gram,ref.var,x.n,ctl);
  Gaussian g(f.gram,ref.var.cwiseProduct(f.e),f.opt,z,ctl);
  bool zero=f.status=="zero_variance";
  double gamma=f.opt.gamma;
  if(zero){
    gamma=0;
    g.map.block(k,2,p,p).setZero();
    g.inv.setZero();
    g.inv.topLeftCorner(2,2)=invpd(f.gram.topLeftCorner(2,2),ctl.rank);
    g.beta=g.inv*f.gram.col(2*p+2).head(k);
    g.sigma2=z.rss/z.df;g.vg=0;g.delta=0;
    M R=x.C*g.map,U=R.leftCols(k);
    f.u=x.sc.cwiseProduct(f.frac.cwiseProduct(R.col(k)-U*g.beta));
    f.sd=x.sc.array()*(g.sigma2*(f.frac.array()+f.frac.array().square()*((U*g.inv).cwiseProduct(U)).rowwise().sum().array())).sqrt();
  }
  M R=x.C*g.map;
  M scores=M::Zero(B,k);
  for(int b=0;b<B;b++)if(x.count[b]>0) {
    M S=g.map.transpose()*x.by[b]*g.map;
    S-=f.frac[b]*(R.row(b).transpose()*R.row(b));
    scores.row(b)=(S.col(k).head(k)-S.topLeftCorner(k,k)*g.beta).transpose();
  }
  M influence=scores*g.inv;
  M vc=sym(influence.transpose()*influence),post=g.sigma2*g.inv;
  V se=vc.diagonal().cwiseMax(0).cwiseSqrt(),sd=post.diagonal().cwiseMax(0).cwiseSqrt();
  if(zero){se.tail(p).setConstant(NA_REAL);sd.tail(p).setConstant(NA_REAL);}
  V total(k);total<<0.,double(ref.m),ref.total;
  V weights=x.sc.cwiseProduct(f.frac);
  M U=R.leftCols(k);
  // Total-h2 influence per block: background part through beta-hat, local
  // part through u. 0.2.1 reports the exact decomposition of ||it||^2 so the
  // source of the SE can be located; the formula itself is unchanged.
  V icorr=influence*(U.transpose()*weights);
  V il=f.u-icorr;
  V ibg=influence*total;
  V it=ibg+il;
  double bg=total.dot(g.beta),h=bg+f.u.sum();
  Rcpp::List decomp=Rcpp::List::create(
    Rcpp::Named("var_total")=it.squaredNorm(),
    Rcpp::Named("var_background")=ibg.squaredNorm(),
    Rcpp::Named("var_local")=il.squaredNorm(),
    Rcpp::Named("cov_background_local")=ibg.dot(il),
    Rcpp::Named("var_u_self")=f.u.squaredNorm(),
    Rcpp::Named("var_u_correction")=icorr.squaredNorm(),
    Rcpp::Named("cov_u_correction")=f.u.dot(icorr),
    // Model-based conditional variance of sum(u) at fixed u*: sum_b frac_b^2 sc_b^2 sigma2.
    Rcpp::Named("var_u_conditional_model")=g.sigma2*(f.frac.array().square()*x.sc.array().square()).sum(),
    // CR0 local score with the full residual (y - X beta - d u): (1 - frac_b) u_b. Diagnostic only.
    Rcpp::Named("var_u_centered")=((1.0-f.frac.array())*f.u.array()).square().sum(),
    Rcpp::Named("influence_background")=ibg,
    Rcpp::Named("influence_local")=il,
    Rcpp::Named("influence_total")=it);
  M cat=M::Constant(p,11,NA_REAL);
  for(int j=0;j<p;j++){
    cat(j,0)=ref.mean[j];cat(j,1)=ref.var[j];
    cat(j,2)=ref.total[j]*g.beta[j+2];cat(j,3)=std::abs(ref.total[j])*se[j+2];
    if(!ref.binary[j])continue;
    V l(k);l<<0.,ref.total[j],ref.ata.col(j);
    V w=x.load.col(j);
    double hb=l.dot(g.beta),hot=w.dot(f.u),hc=hb+hot;
    V ic=influence*(l-U.transpose()*weights.cwiseProduct(w))+w.cwiseProduct(f.u);
    cat(j,4)=hc;cat(j,5)=ic.norm();cat(j,8)=hb;cat(j,9)=hot;
    if(bg>0 && !zero)cat(j,10)=hb/(bg*ref.mean[j]);
    if(h>0){
       cat(j,6)=hc/(h*ref.mean[j]);
       cat(j,7)=(ic-it*(hc/h)).norm()/(h*ref.mean[j]);
    }
  }
  V local=V::Constant(B,g.beta[0])+gamma*ref.q*g.beta.tail(p);
  const double base=z.ldF+f.ld-x.logw+z.df*(1+std::log(2*std::acos(-1.)*z.rss/z.df));
  if(zero){f.e.setConstant(NA_REAL);f.psi.setConstant(NA_REAL);f.d.setConstant(NA_REAL);}
  Rcpp::List out;
  out["coef"]=g.beta;out["se"]=se;out["post_sd"]=sd;out["vcov"]=vc;out["post_cov"]=post;
  out["gamma"]=zero?NA_REAL:gamma;out["lambda"]=zero?R_PosInf:f.opt.lambda;
  out["sigma2"]=g.sigma2;out["Vg"]=g.vg;out["h2"]=h;out["h2_se"]=it.norm();
  out["background_h2"]=bg;out["local_h2"]=f.u.sum();out["local_se"]=il.norm();
  out["local_intercept"]=local;out["cat"]=cat;
  out["E_inv_psi"]=f.e;out["E_psi"]=f.psi;out["E_delta"]=f.d;
  out["status"]=f.status;out["iter"]=f.it;out["change"]=f.error;out["history"]=f.trace;
  out["working_logREML"]=-.5*(base+g.delta);
  out["gamma_scale"]=z.sx/z.sq;out["lambda_scale"]=z.sx*z.sx;
  out["n_ref"]=ref.refn;out["n_reg"]=x.count;out["Q"]=ref.q;
  out["joint_min_eigen"]=z.joint_min;
  out["u"]=f.u;out["u_sd"]=f.sd;out["se_decomposition"]=decomp;out["local_change"]=f.error;out["fraction"]=f.frac;out["u_prec"]=f.prec;
  return out;
}
Rcpp::List deletions(const Data& x,const Control& ctl,double r) {
  const Panel& a=x.panel;
  int p=a.p,k=p+2,t=k+5+2*p,j=0;
  M est=M::Constant(x.active,t,NA_REAL);
  Rcpp::IntegerVector id(x.active);
  Rcpp::CharacterVector status(x.active);
  for(int b=0;b<a.B;b++)if(x.count[b]>0) {
    Rcpp::checkUserInterrupt();
    id[j]=b+1;
    try{
      Fit f=iterate(x,ctl,r,b);
      status[j]=f.status;
      if(f.status=="converged"){
        Reduced z(f.gram,a.var,x.n-int(x.count[b]),ctl);
        Gaussian g(f.gram,a.var.cwiseProduct(f.e),f.opt,z,ctl);
        double h=a.m*g.beta[1]+a.total.dot(g.beta.tail(p))+f.u.sum();
        est.row(j).head(k)=g.beta.transpose();
        est.block(j,k,1,5)<<h,f.opt.gamma,f.opt.lambda,g.vg,g.sigma2;
        V hc=g.beta[1]*a.total+a.ata*g.beta.tail(p)+x.load.transpose()*f.u;
        for(int c=0;c<p;c++)if(a.binary[c]){
          est(j,k+5+c)=hc[c];
          if(h>0)est(j,k+5+p+c)=hc[c]/(a.mean[c]*h);
        }
      }
    }catch(const std::runtime_error& ex){status[j]=ex.what();}
    ++j;
  }
  V se=V::Constant(t,NA_REAL);
  for(int i=0;i<t;i++)if(est.col(i).allFinite())
    se[i]=std::sqrt((j-1.)/j*(est.col(i).array()-est.col(i).mean()).square().sum());
  return Rcpp::List::create(Rcpp::Named("block_row")=id,Rcpp::Named("status")=status,
                            Rcpp::Named("estimates")=est,Rcpp::Named("se")=se);
}
} // namespace maxz
} // namespace scs

// [[Rcpp::export]]
Rcpp::List ldsc_refit_cpp(Rcpp::List stats,double sparsity,Rcpp::List control,bool do_jackknife,double gamma_fixed) {
  scs::Control ctl(control,gamma_fixed);
  scs::maxz::Data x(stats);
  scs::ensure(sparsity>0 && sparsity<x.active,"sparsity must be positive and smaller than the number of represented blocks.");
  double kappa=sparsity/(x.active-sparsity), r=kappa*kappa;
  scs::ensure(std::isfinite(r) && r>0,"Invalid block shrinkage scale.");
  auto f=scs::maxz::iterate(x,ctl,r);
  Rcpp::List out=scs::maxz::report(x,f,ctl);
  out["kappa"]=kappa;out["pilot_h2"]=stats["pilot_h2"];out["n_truncated"]=stats["truncated"];
  if(do_jackknife && f.status=="converged")out["jackknife"]=scs::maxz::deletions(x,ctl,r);
  return out;
}
