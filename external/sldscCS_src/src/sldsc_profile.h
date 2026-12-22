#ifndef SLDSC_CS_PROFILE_H
#define SLDSC_CS_PROFILE_H
#include <RcppEigen.h>
#include <cmath>
#include <algorithm>
#include <limits>
#include <vector>
#include <stdexcept>

namespace scs {
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
inline void ensure(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
inline M sym(const M& a) { return (a+a.transpose())*0.5; }
inline M invpd(const M& a, double tol, double* logdet=nullptr) {
  ensure(a.allFinite() && a.diagonal().minCoeff()>0, "Nonpositive system diagonal. Check fixed effects and LD scores.");
  V d=a.diagonal().array().sqrt().inverse();
  M b=d.asDiagonal()*sym(a)*d.asDiagonal();
  Eigen::LLT<M> ch(b);
  ensure(ch.info()==Eigen::Success, "Singular regression system. Check fixed effects and annotation rank.");
  V dg=ch.matrixLLT().diagonal();
  ensure(dg.minCoeff()>std::sqrt(tol), "Ill-conditioned regression system after scaling.");
  if(logdet) *logdet=2.0*(dg.array().log().sum()-d.array().log().sum());
  M id=M::Identity(a.rows(),a.cols());
  return d.asDiagonal()*ch.solve(id)*d.asDiagonal();
}
struct Control {
  double tol, opt, rank, logrange, gmax, a, b, weight_a, relax;
  int maxit, ng, nl, chunk;
  // Convergence (0.2.1): by default the stopping rule monitors only the REML
  // variance components, max(|dlog Vg|, |dlog sigma2|) < tol. The change of the
  // local CS scales is still recorded in the trace as a diagnostic.
  // local_convergence=TRUE restores the 0.2.0 rule that also waits for every
  // annotation and block scale, lambda and the gamma angle.
  bool local_conv;
  // gamma_fixed: NaN means gamma is profiled jointly with lambda; a finite
  // value pins gamma (0 removes the intercept coupling) and the REML search
  // is one-dimensional in lambda. Same kernel, prior, weights and cache.
  double gamma_fixed;
  explicit Control(const Rcpp::List& s, double gfix=NA_REAL) :
    tol(s["tol"]),opt(s["opt_tol"]),rank(s["rank_tol"]),logrange(s["log_range"]),
    gmax(s["gamma_limit"]),a(s["a_cs"]),b(s["b_cs"]),weight_a(s["weight_intercept"]),
    relax(s["relax"]),maxit(s["max_iter"]),ng(s["angle_grid"]),nl(s["log_grid"]),chunk(s["chunk"]),
    local_conv(s.containsElementNamed("local_convergence") ? Rcpp::as<bool>(s["local_convergence"]) : false),
    gamma_fixed(gfix) {
    ensure(tol>0 && opt>0 && opt<0.1 && rank>0 && rank<1 &&
           logrange>0 && logrange<300 && gmax>0 && a>0 && b>0 && weight_a>0 &&
           relax>0 && relax<=1 && maxit>0 && ng>=5 && nl>=5 && chunk>0,"Invalid control value.");
    ensure(ISNAN(gamma_fixed) || std::isfinite(gamma_fixed),"gamma_fixed must be NULL or a finite number.");
  }
  bool fixed() const { return !ISNAN(gamma_fixed); }
  // Hyper-parameter change between two sweeps, on the chosen rule.
  double hyper_change(double la0,double la1,double an0,double an1,double s0,double s1,double v0,double v1,double local) const {
    double h=std::max(std::abs(std::log(s1/s0)),std::abs(std::log(v1/v0)));
    if(local_conv) h=std::max({h,std::abs(std::log(la1/la0)),std::abs(an1-an0),local});
    return h;
  }
};

// Bounded 1D minimization. A coarse scan first brackets every visible local
// minimum. Endpoints remain candidates, including the zero-variance limit.
struct Point { double x, y; };
template<class Fun>
Point minimize(Fun& fn,double lo,double hi,int n,double tol) {
  std::vector<Point> tab(n);
  for(int i=0;i<n;i++) {
    double x=lo+(hi-lo)*i/(n-1.0);
    tab[i]={x,fn(x)};
  }
  Point best=tab[0];
  for(const Point& v:tab) if(v.y<best.y) best=v;
  const double r=(std::sqrt(5.0)-1)*0.5;
  for(int i=0;i<n;i++) {
    if((i && tab[i-1].y<tab[i].y) || (i+1<n && tab[i+1].y<tab[i].y)) continue;
    if(i && tab[i-1].y==tab[i].y) continue;
    double l=tab[std::max(i-1,0)].x,h=tab[std::min(i+1,n-1)].x;
    double s=h-r*(h-l),t=l+r*(h-l),fs=fn(s),ft=fn(t);
    for(int k=0;k<100 && h-l>tol;k++) {
      if(fs<ft) { h=t;t=s;ft=fs;s=h-r*(h-l);fs=fn(s); }
      else { l=s;s=t;fs=ft;t=l+r*(h-l);ft=fn(t); }
    }
    if(fs<best.y) best={s,fs};
    if(ft<best.y) best={t,ft};
  }
  return best;
}

// Order of the reduced sufficient statistic is [F | X | Q/N | y].
// P_F removes only the two unpenalized columns. The Gaussian update works
// entirely on the restricted subspace, including in the posterior variance.
struct Reduced {
  int p, df;
  double sx,sq,rss,ldF,joint_min;
  M a,b,c;
  V h,k;
  Reduced(const M& gram, const V& var, int n,const Control& ctl) :
    p(var.size()),df(n-2) {
    const int m=2*p+1;
    M fi=invpd(gram.topLeftCorner(2,2),ctl.rank,&ldF);
    M res=sym(gram.bottomRightCorner(m,m)-gram.bottomLeftCorner(m,2)*fi*gram.topRightCorner(2,m));
    rss=res(m-1,m-1);
    ensure(df>p && rss>0 && std::isfinite(rss),"Insufficient residual degrees of freedom or zero residual variation.");
    a=res.topLeftCorner(p,p);
    b=sym(res.block(0,p,p,p));
    c=res.block(p,p,p,p);
    h=res.block(0,2*p,p,1);
    k=res.block(p,2*p,p,1);
    sx=std::sqrt((a.diagonal().array()/var.array()).mean());
    sq=std::sqrt((c.diagonal().array()/var.array()).mean());
    ensure(sx>0 && sq>0 && std::isfinite(sx/sq),"No usable variation in X or block annotations Q.");
    // One shared vector needs no separate inverse for Q. A deficient
    // joint design is a diagnostic, not a reason to reject the ridge fit.
    M joint=res.topLeftCorner(2*p,2*p);
    joint_min=0;
    if(joint.diagonal().minCoeff()>0) {
      V sc=joint.diagonal().array().sqrt().inverse();
      Eigen::SelfAdjointEigenSolver<M> decomp(sc.asDiagonal()*joint*sc.asDiagonal(),Eigen::EigenvaluesOnly);
      if(decomp.info()==Eigen::Success) joint_min=decomp.eigenvalues().minCoeff();
    }
    a/=sx*sx; b/=sx*sq; c/=sq*sq; h/=sx; k/=sq;
    double corr=(b.diagonal().array()/var.array()).mean();
    ensure(1-std::abs(corr)>ctl.rank,"Q/N proportional to X after projection. Coupling is unidentified.");
  }
};
struct Solution {
  double angle,loga,delta,gamma,lambda;
};
inline Solution optimize(const Reduced& z, const V& penalty, const Control& ctl) {
  V ds=penalty.array().sqrt().inverse();
  double last=0;
  auto at_angle=[&](double theta) {
    double co=std::cos(theta),si=std::sin(theta);
    M mat=ds.asDiagonal()*(co*co*z.a+2*co*si*z.b+si*si*z.c)*ds.asDiagonal();
    Eigen::SelfAdjointEigenSolver<M> es(sym(mat));
    ensure(es.info()==Eigen::Success,"Unstable restricted Gram eigensystem.");
    V d=es.eigenvalues().cwiseMax(0.);
    V score=es.eigenvectors().transpose()*ds.asDiagonal()*(co*z.h+si*z.k);
    V q=score.array().square()/z.rss;
    auto obj=[&](double la) {
      double al=std::exp(la),gain=0,ld=0;
      for(int i=0;i<d.size();i++) { gain+=q[i]/(d[i]+al); ld+=std::log1p(d[i]/al); }
      ensure(gain>=0 && gain<1, "Degenerate residual sum of squares. Check for an exact fit.");
      return ld+z.df*std::log1p(-gain);
    };
    Point ans=minimize(obj,-ctl.logrange,ctl.logrange,ctl.nl,ctl.opt);
    last=ans.x;
    return ans.y;
  };
  double amax=std::atan(ctl.gmax);
  Point win;
  if(ctl.fixed()) {
    // gamma pinned: the angle is known, only lambda is profiled.
    double theta=std::atan(ctl.gamma_fixed*z.sq/z.sx);
    ensure(std::abs(theta)<amax,"gamma_fixed lies outside gamma_limit.");
    win={theta,at_angle(theta)};
  } else win=minimize(at_angle,-amax,amax,ctl.ng,ctl.opt);
  double val=at_angle(win.x);
  double co=std::cos(win.x);
  double gamma=ctl.fixed()?ctl.gamma_fixed:std::tan(win.x)*z.sx/z.sq;
  return {win.x,last,val,gamma,std::exp(last)*z.sx*z.sx/(co*co)};
}

// Joint posterior at the current local precisions. The inverse includes F.
// The rightmost transform column picks out the response.
struct Gaussian {
  V beta;
  M inv,map;
  double sigma2,vg,delta;
  Gaussian(const M& gram,const V& pen,const Solution& sol,const Reduced& z,const Control& ctl) {
    int p=z.p, m=p+2;
    map=M::Zero(2*p+3,m+1);
    map.topLeftCorner(m,m).setIdentity();
    map.block(m,2,p,p).diagonal().setConstant(sol.gamma);
    map(2*p+2,m)=1;
    M aug=sym(map.transpose()*gram*map);
    M sys=aug.topLeftCorner(m,m);
    sys.diagonal().tail(p)+=sol.lambda*pen;
    double ldet;
    inv=invpd(sys,ctl.rank,&ldet);
    V g=aug.col(m).head(m);
    beta=inv*g;
    double rss=aug(m,m)-g.dot(beta);
    ensure(rss>0 && beta.allFinite(),"Numerical failure in the joint Gaussian update.");
    sigma2=rss/z.df;
    vg=sigma2/sol.lambda;
    delta=ldet-z.ldF-(sol.lambda*pen.array()).log().sum()+z.df*std::log(rss/z.rss);
    ensure(std::isfinite(vg) && vg>0 && std::isfinite(delta),"Nonfinite variance estimate.");
  }
};

// Gamma(shape, rate). GIG(p,chi,omega) at p=a-1/2. Scaled Bessel K
// ratios avoid overflow, and the default a=1 has a closed form.
inline void gig(double p,double chi,double omega,double& mean,double& prec) {
  ensure(chi>0 && omega>0 && std::isfinite(chi) && std::isfinite(omega),"Invalid GIG update.");
  double x=std::sqrt(chi)*std::sqrt(omega);
  if(p==0.5) { mean=(x+1)/omega; prec=omega/x; }
  else {
    double den=R::bessel_k(x,std::abs(p),2.0);
    mean=(x/omega)*(R::bessel_k(x,std::abs(p+1),2.0)/den);
    prec=(omega/x)*(R::bessel_k(x,std::abs(p-1),2.0)/den);
  }
  ensure(mean>0 && prec>0 && std::isfinite(mean) && std::isfinite(prec),"Nonfinite GIG moment.");
}
inline double maxlogdiff(const V& a,const V& b) { return (a.array().log()-b.array().log()).abs().maxCoeff(); }
inline V blend(const V& prev,const V& next,double t) {
  return ((1-t)*prev.array().log()+t*next.array().log()).exp().matrix();
}
} // namespace scs
#endif
