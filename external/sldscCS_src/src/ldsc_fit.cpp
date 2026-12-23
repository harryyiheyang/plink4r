#include "block_state.h"
// [[Rcpp::interfaces(r, cpp)]]

// Part 2, the S-LDSC-LMM, from the cache alone: CS-REML for the global coefficients,
// the slopes of the open blocks and the block residual scales, then heritabilities,
// enrichments and standard errors. No LD file is read here.
namespace scs {
struct Data {
  Panel panel;
  int k,n=0,active=0;
  M G,C,load,nc;
  std::vector<M> pg;
  V count,sc,ct,absz,lead_expected;
  std::vector<M> by;
  double logw;
  explicit Data(Rcpp::List cache):panel(cache),k(panel.p+2),
    load(Rcpp::as<M>(cache["load"])),nc(Rcpp::as<M>(cache["nc"])),count(Rcpp::as<V>(cache["n"])),
    ct(Rcpp::as<V>(cache["ct"])),absz(Rcpp::as<V>(cache["absZ"])),lead_expected(Rcpp::as<V>(cache["lead_expected"])),logw(cache["logw"]) {
    const int p=panel.p,B=panel.B,w=k+2,h=k+1;
    M raw=Rcpp::as<M>(cache["gram"]);
    Rcpp::List pgl=cache["pg"];
    ensure(raw.rows()==B && raw.cols()==pack_size(w) && raw.allFinite() && load.rows()==B && load.cols()==p &&
           nc.rows()==B && nc.cols()==pack_size(h) && count.size()==B && ct.size()==B && absz.size()==B && lead_expected.size()==B && std::isfinite(logw) &&
           pgl.size()==p+1,"Malformed block cache.");
    for(int c=0;c<=p;c++) { pg.push_back(Rcpp::as<M>(pgl[c])); ensure(pg[c].rows()==B && pg[c].cols()==pack_size(h),"Malformed polygenic cache."); }
    G=M::Zero(h,h);C=M::Zero(B,h);sc=V::Zero(B);by.resize(B);
    std::vector<int> keep; for(int i=0;i<k;i++) keep.push_back(i); keep.push_back(k+1);
    for(int b=0;b<B;++b) {
      ensure(count[b]>=0 && count[b]<=panel.refn[b] && std::floor(count[b])==count[b],"Invalid block counts.");
      if(!count[b]) continue;
      n+=int(count[b]);++active;
      V rowb=raw.row(b).transpose();
      M full=unpack_upper(rowb.data(),w);
      M g(h,h);
      for(int i=0;i<h;i++) for(int j=0;j<h;j++) g(i,j)=full(keep[i],keep[j]);
      by[b]=sym(g); G+=by[b];
      if(full(k,k)>0) {
        sc[b]=1/std::sqrt(full(k,k));
        for(int i=0;i<h;i++) C(b,i)=sc[b]*full(k,keep[i]);
      }
    }
    ensure(active>1 && n>panel.p+2,"Not enough data for block regression.");
  }
  // Residual variance sigma2 phi_b in block b: working weights W / phi_b. The
  // regression part is all the sweeps need; the SE statistics follow at the end.
  void rescale(const Data& x,const V& phi) {
    G.setZero();
    for(int b=0;b<panel.B;b++) if(count[b]>0) {
      const double c=1/phi[b],rt=std::sqrt(c);
      by[b]=c*x.by[b]; G+=by[b]; C.row(b)=rt*x.C.row(b); sc[b]=x.sc[b]/rt;
    }
  }
  void rescale_se(const Data& x,const V& phi) {
    logw=x.logw;
    for(int b=0;b<panel.B;b++) if(count[b]>0) {
      const double c=1/(phi[b]*phi[b]);
      nc.row(b)=c*x.nc.row(b); ct[b]=c*x.ct[b]; for(size_t q=0;q<pg.size();q++) pg[q].row(b)=c*x.pg[q].row(b);
      logw-=count[b]*std::log(phi[b]);
    }
  }
  // Mean weighted squared residual of every block at coefficients beta and slopes u.
  V mean_rss(const V& beta,const V& u) const {
    V out=V::Zero(panel.B),v(k+1); v<<-beta,1.;
    for(int b=0;b<panel.B;b++) if(count[b]>0) {
      double q=v.dot(by[b]*v);
      if(sc[b]>0) q+=u[b]/sc[b]*(u[b]/sc[b]-2*C.row(b).dot(v));
      out[b]=std::max(0.,q)/count[b];
    }
    return out;
  }
  // Open blocks: lead Z^2 above the p_signal line times the mean over blocks of the
  // expected lead Z^2 of the initial S-LDSC; at most max_open of the blocks, largest |Z| first.
  // Fixed before the fit, so the fit has no starting state for the blocks.
  V open(const Control& ctl) const {
    std::vector<int> id; double e=0; int ne=0;
    for(int b=0;b<panel.B;b++) if(sc[b]>0) { e+=lead_expected[b]; ne++; }
    const double cut=ne?e/ne*R::qchisq(ctl.p_signal,1,0,0):0;
    for(int b=0;b<panel.B;b++) if(sc[b]>0 && absz[b]*absz[b]>cut) id.push_back(b);
    std::sort(id.begin(),id.end(),[&](int i,int j){ return absz[i]!=absz[j]?absz[i]>absz[j]:i<j; });
    const size_t most=std::floor(ctl.max_open*active);
    if(id.size()>most) id.resize(most);
    V out=V::Zero(panel.B); for(int b:id) out[b]=1;
    return out;
  }
  M ncmat(int b) const { V r=nc.row(b).transpose(); return unpack_upper(r.data(),k+1); }
  // a NC_b + sum_c tau~_c PG_bc / M : the non-central kernel of block b at the fitted coefficients.
  M kernel(int b,double a,const V& beta) const {
    M out=a*ncmat(b);
    M poly=M::Zero(k+1,k+1);
    for(int c=0;c<=panel.p;c++) { V r=pg[c].row(b).transpose(); poly+=beta[c+1]*unpack_upper(r.data(),k+1); }
    poly/=double(panel.m);
    // the polygenic variance is nonnegative by construction; a negative fitted
    // combination of coefficients can only come from estimation noise.
    Eigen::SelfAdjointEigenSolver<M> es(sym(poly));
    if(es.info()==Eigen::Success && es.eigenvalues().minCoeff()<0)
      poly=es.eigenvectors()*es.eigenvalues().cwiseMax(0.).asDiagonal()*es.eigenvectors().transpose();
    return out+poly;
  }
};

struct Fit {
  M gram,trace;
  V e,d,psi,frac,u,beta,phi;     // frac[b] = 1 in open blocks, 0 otherwise
  Solution opt;
  std::string status="max_iter";
  double error=R_PosInf,ld=0;
  int it=0,df=0;
};

// Mean-field CS-REML. Every sweep updates the global coefficients and open slopes,
// the annotation CS scales and the block residual scales. y returns the data at the
// final residual scales.
Fit iterate(const Data& x,Data& y,const Control& ctl,const V& open,const ResidualScale& scale) {
  const int p=x.panel.p,k=x.k,B=x.panel.B;
  const V& var=x.panel.var;
  Fit f;
  f.e=V::Ones(p); f.d=V::Ones(p); f.psi=V::Ones(p); f.phi=V::Ones(B); f.frac=open;
  f.df=x.n-2-int(open.sum());
  f.trace=M::Zero(ctl.maxit,6);
  for(int step=0;step<ctl.maxit;++step) {
    Rcpp::checkUserInterrupt();
    y.rescale(x,f.phi);
    V pen=var.cwiseProduct(f.e);
    f.gram=sym(y.G-y.C.transpose()*(f.frac.asDiagonal()*y.C));
    Reduced z(f.gram,var,f.df,ctl);
    f.opt=optimize(z,pen,ctl);
    Gaussian g(f.gram,pen,f.opt.lambda,z,ctl);
    f.beta=g.beta;
    f.u=y.sc.cwiseProduct(f.frac.cwiseProduct(y.C.col(k)-y.C.leftCols(k)*g.beta));
    V en(p),dn(p),phi=scale(x.mean_rss(f.beta,f.u),x.count,g.sigma2);
    for(int i=0;i<p;i++) {
      double chi=var[i]*(g.beta[i+2]*g.beta[i+2]+g.sigma2*g.inv(i+2,i+2))/g.vg;
      gig(ctl.a-.5,chi,2*f.d[i],f.psi[i],en[i]); dn[i]=(ctl.a+ctl.b)/(1+f.psi[i]);
    }
    f.error=std::max({maxlogdiff(f.e,en),maxlogdiff(f.d,dn),maxlogdiff(f.phi,phi)});
    double outer=step? Control::outer_change(f.trace(step-1,1),g.sigma2,f.trace(step-1,2),g.vg): R_PosInf;
    f.trace.row(step)<<f.opt.lambda,g.sigma2,g.vg,f.opt.delta,f.error,outer;
    f.it=step+1;
    // The zero-variance boundary of the annotation block (lambda at the top of its
    // range) does not stop the sweeps; it is reported as status afterwards.
    const bool done=ctl.stop(f.it,outer,f.error);
    if(done || f.it==ctl.maxit) {
      if(done)f.status="converged";
      if(std::abs(f.opt.loga)>=ctl.logrange-2*ctl.opt)f.status="lambda_boundary";
      if(f.opt.delta>=-ctl.opt)f.status="zero_variance";
      for(int b=0;b<B;b++) if(open[b]>0) f.ld-=2*std::log(y.sc[b]);
      break;
    }
    f.e=en; f.d=dn; f.phi=phi;
  }
  f.trace.conservativeResize(f.it,Eigen::NoChange);
  y.rescale_se(x,f.phi);
  return f;
}

// Sampling covariance of linear functionals  t'beta + sum_b w_b u_b.
// The beta-dependent part uses the LD-block CR0 sandwich with full residuals.
// The direct u part uses the Gaussian second-moment identity with the
// cached non-central (NC) and central (CT) statistics; see inst/SE_NOTE.md.
struct Functional { V t; V w; };
struct Variance {
  const Data& x; const Fit& f; const Gaussian& g;
  M influence,U; V ubplus; double a;
  Variance(const Data& xx,const Fit& ff,const Gaussian& gg):x(xx),f(ff),g(gg) {
    const int k=x.k,B=x.panel.B;
    U=x.C.leftCols(k);
    M scores=M::Zero(B,k);
    for(int b=0;b<B;b++)if(x.count[b]>0) {
      M S=x.by[b]-f.frac[b]*(x.C.row(b).transpose()*x.C.row(b));
      scores.row(b)=(S.col(k).head(k)-S.topLeftCorner(k,k)*g.beta).transpose();
    }
    influence=scores*g.inv;
    ubplus=f.u.cwiseMax(0.);
    a=std::max(g.beta[0],0.);
  }
  struct Parts { double cr0=0,nc=0,ct=0; double total() const { return cr0+nc+ct; } };
  Parts cov(const Functional& f1,const Functional& f2) const {
    const int k=x.k,B=x.panel.B;
    V c1=f1.t-U.transpose()*(f1.w.cwiseProduct(x.sc).cwiseProduct(f.frac));
    V c2=f2.t-U.transpose()*(f2.w.cwiseProduct(x.sc).cwiseProduct(f.frac));
    V i1=influence*c1,i2=influence*c2,ic1=g.inv*c1,ic2=g.inv*c2;
    Parts out; out.cr0=i1.dot(i2);
    V th1(k+1),th2(k+1),tu1=V::Zero(k+1),tu2=V::Zero(k+1);
    // Only blocks with a direct u weight contribute; skipping the rest is exact.
    for(int b=0;b<B;b++)if(x.sc[b]>0 && f.frac[b]>0 && (f1.w[b]!=0 || f2.w[b]!=0)) {
      double fs=f.frac[b]*x.sc[b];
      th1<<ic1,-fs*U.row(b).dot(ic1); th2<<ic2,-fs*U.row(b).dot(ic2);
      tu1[k]=f1.w[b]*fs*x.sc[b]; tu2[k]=f2.w[b]*fs*x.sc[b];
      if(ubplus[b]>0) {
        M NC=x.kernel(b,a,g.beta);
        out.nc+=4*ubplus[b]*(tu1.dot(NC*tu2)+th1.dot(NC*tu2)+th2.dot(NC*tu1));
      }
      out.ct+=2*a*a*tu1[k]*tu2[k]*x.ct[b];
    }
    return out;
  }
};

Rcpp::List report(const Data& x,Fit& f,const Control& ctl) {
  const Panel& ref=x.panel;
  const int p=ref.p,k=x.k,B=ref.B;
  const double Ms=ref.m;
  Reduced z(f.gram,ref.var,f.df,ctl);
  Gaussian g(f.gram,ref.var.cwiseProduct(f.e),f.opt.lambda,z,ctl);
  const bool zero=f.status=="zero_variance";
  if(zero){
    // Zero annotation variance: the penalised block is undefined; keep the
    // estimable fixed effects and suppress boundary-dependent inference.
    g.inv.setZero();
    g.inv.topLeftCorner(2,2)=invpd(f.gram.topLeftCorner(2,2),ctl.rank);
    g.beta=g.inv*f.gram.col(k).head(k);
    g.sigma2=z.rss/z.df;g.vg=0;g.delta=0;
    M U=x.C.leftCols(k);
    f.u=x.sc.cwiseProduct(f.frac.cwiseProduct(x.C.col(k)-U*g.beta));
  }
  Variance var(x,f,g);
  M vc=sym(var.influence.transpose()*var.influence);
  V se=vc.diagonal().cwiseMax(0).cwiseSqrt();
  if(zero) se.tail(p).setConstant(NA_REAL);
  // Scale back: tau = tau~ / M for the baseline and annotation coefficients.
  V scale=V::Ones(k); scale.tail(k-1).setConstant(1/Ms);
  V coef_out=g.beta.cwiseProduct(scale),se_out=se.cwiseProduct(scale);
  M vc_out=scale.asDiagonal()*vc*scale.asDiagonal();
  V tot(k); tot<<0.,1.,ref.mean;
  Functional Ftot{tot,V::Ones(B)},Fbg{tot,V::Zero(B)},Floc{V::Zero(k),V::Ones(B)};
  const double bg=tot.dot(g.beta),loc=f.u.sum(),h=bg+loc;
  Variance::Parts vt=var.cov(Ftot,Ftot),vb=var.cov(Fbg,Fbg),vl=var.cov(Floc,Floc),cbl=var.cov(Fbg,Floc);
  // Per-block SE of u_b: direct part only (the beta part is shared and reported in the totals).
  V use=V::Constant(B,NA_REAL);
  for(int b=0;b<B;b++)if(x.count[b]>0 && x.sc[b]>0) {
    V w=V::Zero(B); w[b]=1;
    Functional Fb{V::Zero(k),w};
    Variance::Parts pb=var.cov(Fb,Fb);
    use[b]=std::sqrt(std::max(0.,pb.total()));
  }
  M cat=M::Constant(p,11,NA_REAL);
  for(int j=0;j<p;j++){
    cat(j,0)=ref.mean[j];cat(j,1)=ref.var[j];
    cat(j,2)=ref.mean[j]*g.beta[j+2];cat(j,3)=ref.mean[j]*se[j+2];
    if(!ref.binary[j])continue;
    V l(k);l<<0.,ref.mean[j],ref.ata.col(j)/Ms;
    Functional Fc{l,x.load.col(j)};
    double hb=l.dot(g.beta),hot=x.load.col(j).dot(f.u),hc=hb+hot;
    Variance::Parts vcc=var.cov(Fc,Fc),vct=var.cov(Fc,Ftot);
    cat(j,4)=hc;cat(j,5)=std::sqrt(std::max(0.,vcc.total()));cat(j,8)=hb;cat(j,9)=hot;
    if(bg>0 && !zero)cat(j,10)=hb/(bg*ref.mean[j]);
    if(h>0){
      cat(j,6)=hc/(h*ref.mean[j]);
      double v=vcc.total()/(h*h)+hc*hc*vt.total()/(h*h*h*h)-2*hc*vct.total()/(h*h*h);
      cat(j,7)=std::sqrt(std::max(0.,v))/ref.mean[j];
    }
  }
  const double base=z.ldF+f.ld-x.logw+z.df*(1+std::log(2*std::acos(-1.)*z.rss/z.df));
  if(zero){f.e.setConstant(NA_REAL);f.psi.setConstant(NA_REAL);f.d.setConstant(NA_REAL);}
  Rcpp::List out;
  out["coef"]=coef_out;out["se"]=se_out;out["vcov"]=vc_out;
  out["lambda"]=zero?R_PosInf:f.opt.lambda;out["sigma2"]=g.sigma2;out["Vg"]=g.vg;
  out["h2"]=h;out["h2_se"]=std::sqrt(std::max(0.,vt.total()));
  out["background_h2"]=bg;out["background_se"]=std::sqrt(std::max(0.,vb.total()));
  out["local_h2"]=loc;out["local_se"]=std::sqrt(std::max(0.,vl.total()));
  out["cat"]=cat;out["E_inv_psi"]=f.e;out["E_psi"]=f.psi;out["E_delta"]=f.d;
  out["status"]=f.status;out["iter"]=f.it;out["change"]=f.error;out["history"]=f.trace;
  out["working_logREML"]=-.5*(base+g.delta);
  out["n_ref"]=ref.refn;out["n_reg"]=x.count;
  out["u"]=f.u;out["u_se"]=use;out["open"]=f.frac;
  out["se_decomposition"]=Rcpp::List::create(
    Rcpp::Named("var_total")=vt.total(),Rcpp::Named("var_background")=vb.total(),
    Rcpp::Named("var_local")=vl.total(),Rcpp::Named("cov_background_local")=cbl.total(),
    Rcpp::Named("total_cr0")=vt.cr0,Rcpp::Named("total_noncentral")=vt.nc,Rcpp::Named("total_central")=vt.ct,
    Rcpp::Named("local_cr0")=vl.cr0,Rcpp::Named("local_noncentral")=vl.nc,Rcpp::Named("local_central")=vl.ct,
    Rcpp::Named("cov_cr0")=cbl.cr0,Rcpp::Named("cov_noncentral")=cbl.nc);
  return out;
}

} // namespace scs

// [[Rcpp::export]]
Rcpp::List ldsc_refit_cpp(Rcpp::List stats,Rcpp::List control) {
  using namespace scs;
  Control ctl(control);
  Data x(stats),y=x;
  ResidualScale scale(x.active,ctl);
  Fit f=iterate(x,y,ctl,x.open(ctl),scale);
  Rcpp::List out=report(y,f,ctl);
  out["residual_scale"]=f.phi;
  return out;
}

// [[Rcpp::export]]
Rcpp::LogicalVector ldsc_open_cpp(Rcpp::List stats,Rcpp::List control) {
  using namespace scs;
  const V open=Data(stats).open(Control(control));
  Rcpp::LogicalVector out(open.size());
  for(int b=0;b<open.size();b++) out[b]=open[b]>0;
  return out;
}
