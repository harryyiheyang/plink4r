#ifndef SLDSC_CS_PROFILE_H
#define SLDSC_CS_PROFILE_H
#include <RcppEigen.h>
#include <cmath>
#include <algorithm>
#include <limits>
#include <vector>
#include <stdexcept>

// Numerical core shared by preparation and fitting.
//
// Model, one row per regression SNP j in LD block b, y_j = Z_j^2 / N_j:
//   y_j = a / N_j + tau0~ L2_j / M + (X_j / M)' tau~ + d_bj u_b + eps_j,  Var(eps_j) = sigma2 phi_b / W_j.
// a, tau0~ and the slopes u_b of the open blocks are unpenalised; tau~ = M tau carries
// one gamma-gamma continuous-shrinkage (CS) scale per annotation. A closed block has u_b = 0.
// REML profiles the residual scale and optimises the single ratio
// lambda~ = sigma2 / Vg~ on the log scale.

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

// Every tunable number lives in ldsc_cs_control() on the R side and here.
struct Control {
  double tol, tol_local, opt, rank, logrange, a, b, ld_floor, p_signal, min_cond_var, susie_tol, susie_vmax, susie_coverage, susie_min_r, max_open, phi_sparsity, quadrange, init_lambda, init_cap;
  int maxit, minit, nl, chunk, threads, quad, max_signals, susie_effects, susie_iter, susie_grid;
  explicit Control(const Rcpp::List& s) :
    tol(s["tol"]),tol_local(s["tol_local"]),opt(s["opt_tol"]),rank(s["rank_tol"]),logrange(s["log_range"]),
    a(s["a_cs"]),b(s["b_cs"]),ld_floor(s["ld_floor"]),p_signal(s["p_signal"]),min_cond_var(s["min_cond_var"]),
    susie_tol(s["susie_tol"]),susie_vmax(s["susie_vmax"]),susie_coverage(s["susie_coverage"]),susie_min_r(s["susie_min_r"]),
    max_open(s["max_open"]),phi_sparsity(s["phi_sparsity"]),quadrange(s["quad_range"]),init_lambda(s["init_lambda"]),init_cap(s["init_cap"]),
    maxit(s["max_iter"]),minit(s["min_iter"]),nl(s["log_grid"]),chunk(s["chunk"]),threads(s["threads"]),
    quad(s["quad_grid"]),max_signals(s["max_signals"]),susie_effects(s["susie_effects"]),susie_iter(s["susie_iter"]),susie_grid(s["susie_grid"]) {
    ensure(tol>0 && tol_local>0 && opt>0 && opt<0.1 && rank>0 && rank<1 && logrange>0 && logrange<300 &&
           a>0 && b>0 && ld_floor>=0 && ld_floor<1 && minit>0 && maxit>=minit && nl>=5 && chunk>0 && threads>=0 &&
           quad>=50 && p_signal>0 && p_signal<1 && min_cond_var>0 && min_cond_var<1 && max_signals>0 &&
           susie_tol>0 && susie_vmax>1 && susie_iter>0 && susie_grid>1 && susie_effects>0 &&
           susie_coverage>0 && susie_coverage<1 && susie_min_r>=0 && susie_min_r<1 &&
           max_open>=0 && max_open<=1 && phi_sparsity>=0 && quadrange>0 && init_lambda>=0 && init_cap>0,"Invalid control value.");
  }
  // Convergence between sweeps, after at least minit of them:
  //   outer  max(|dlog sigma2|, |dlog Vg|) < tol,
  //   inner  max |dlog| over the annotation CS scales and the block residual scales phi_b < tol_local.
  static double outer_change(double s0,double s1,double v0,double v1) {
    return std::max(std::abs(std::log(s1/s0)),std::abs(std::log(v1/v0)));
  }
  bool stop(int it,double outer,double inner) const { return it>=minit && outer<tol && inner<tol_local; }
};

// Bounded 1D minimisation on [lo,hi]: a coarse scan brackets every visible
// local minimum, golden-section refines each. Endpoints stay candidates.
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

// Sufficient statistic of the working Gaussian model after the block slopes
// have been absorbed: the (k+1) x (k+1) weighted Gram of [F | X | y], where
// F = [1/N, L2/M] are the two unpenalised columns and X the p scaled annotation
// LD-score columns. Reduced projects F out once; the REML profile then only
// needs a p x p eigensystem per lambda.
struct Reduced {
  int p, df;
  double sx,rss,ldF;
  M a;
  V h;
  Reduced(const M& gram, const V& var, int df_,const Control& ctl) : p(var.size()),df(df_) {
    const int m=p+1;
    M fi=invpd(gram.topLeftCorner(2,2),ctl.rank,&ldF);
    M res=sym(gram.bottomRightCorner(m,m)-gram.bottomLeftCorner(m,2)*fi*gram.topRightCorner(2,m));
    rss=res(p,p);
    ensure(df>p && rss>0 && std::isfinite(rss),"Insufficient residual degrees of freedom or zero residual variation.");
    a=res.topLeftCorner(p,p);
    h=res.block(0,p,p,1);
    sx=std::sqrt((a.diagonal().array()/var.array()).mean());
    ensure(sx>0 && std::isfinite(sx),"No usable variation in the annotation LD scores.");
    a/=sx*sx; h/=sx;
  }
};
struct Solution { double loga, delta, lambda; };
// Profile REML over log(lambda~) at fixed CS penalties pen_c = v_c E[1/psi_c].
inline Solution optimize(const Reduced& z, const V& penalty, const Control& ctl) {
  V ds=penalty.array().sqrt().inverse();
  M mat=ds.asDiagonal()*z.a*ds.asDiagonal();
  Eigen::SelfAdjointEigenSolver<M> es(sym(mat));
  ensure(es.info()==Eigen::Success,"Unstable restricted Gram eigensystem.");
  V d=es.eigenvalues().cwiseMax(0.);
  V score=es.eigenvectors().transpose()*ds.asDiagonal()*z.h;
  V q=score.array().square()/z.rss;
  auto obj=[&](double la) {
    double al=std::exp(la),gain=0,ld=0;
    for(int i=0;i<d.size();i++) { gain+=q[i]/(d[i]+al); ld+=std::log1p(d[i]/al); }
    ensure(gain>=0 && gain<1, "Degenerate residual sum of squares. Check for an exact fit.");
    return ld+z.df*std::log1p(-gain);
  };
  Point ans=minimize(obj,-ctl.logrange,ctl.logrange,ctl.nl,ctl.opt);
  return {ans.x,ans.y,std::exp(ans.x)*z.sx*z.sx};
}

// Joint Gaussian posterior of [a, tau0~, tau~] at fixed lambda and penalties.
struct Gaussian {
  V beta;
  M inv;
  double sigma2,vg,delta;
  Gaussian(const M& gram,const V& pen,double lambda,const Reduced& z,const Control& ctl) {
    int p=z.p, m=p+2;
    M sys=gram.topLeftCorner(m,m);
    sys.diagonal().tail(p)+=lambda*pen;
    double ldet;
    inv=invpd(sys,ctl.rank,&ldet);
    V g=gram.col(m).head(m);
    beta=inv*g;
    double rss=gram(m,m)-g.dot(beta);
    ensure(rss>0 && beta.allFinite(),"Numerical failure in the joint Gaussian update.");
    sigma2=rss/z.df;
    vg=sigma2/lambda;
    delta=ldet-z.ldF-(lambda*pen.array()).log().sum()+z.df*std::log(rss/z.rss);
    ensure(std::isfinite(vg) && vg>0 && std::isfinite(delta),"Nonfinite variance estimate.");
  }
};

// Gamma(shape, rate) and GIG(p,chi,omega) moments at p = a - 1/2. Scaled
// Bessel ratios avoid overflow; a = 1 has a closed form.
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
inline double median(std::vector<double> x) {
  const size_t h=x.size()/2;
  std::nth_element(x.begin(),x.begin()+h,x.end());
  double hi=x[h];
  if(x.size()%2) return hi;
  return 0.5*(hi+*std::max_element(x.begin(),x.begin()+h));
}
} // namespace scs
#endif
