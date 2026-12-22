#ifndef SLDSC_BLOCK_STATE_H
#define SLDSC_BLOCK_STATE_H
#include "ldsc_moments.h"

// Two block-level quantities updated between fits:
//   scale  phi_b >= 1, the residual variance of block b relative to sigma2;
//   start  blocks whose local slope starts unshrunk.
namespace scs {
inline double median(std::vector<double> x) {
  const size_t h=x.size()/2;
  std::nth_element(x.begin(),x.begin()+h,x.end());
  double hi=x[h];
  if(x.size()%2) return hi;
  return 0.5*(hi+*std::max_element(x.begin(),x.begin()+h));
}

// Continuous-shrinkage estimate of log phi_b. rbar_b is the mean weighted
// squared residual of block b, x_b = log rbar_b - median, s = MAD(x), and
//   x_b ~ N(delta_b, s^2),  delta_b ~ N(0, s^2 kappa2 psi_b),  psi_b gamma-gamma(a,b).
// delta_b is its posterior mean by quadrature over log psi_b. Only positive
// deviations matter: a block is never given more weight than the others.
inline V residual_scale(const V& rbar,const V& count,double kappa2,const Control& ctl) {
  const int B=rbar.size();
  std::vector<double> lx; for(int b=0;b<B;b++) if(count[b]>0 && rbar[b]>0) lx.push_back(std::log(rbar[b]));
  V phi=V::Ones(B);
  if(lx.size()<3) return phi;
  const double mid=median(lx);
  std::vector<double> ad; for(double v:lx) ad.push_back(std::abs(v-mid));
  const double s=1.4826022185056018*median(ad);
  if(!(s>0)) return phi;
  const int nq=ctl.quad;
  const double lo=-10,hi=15-std::log(kappa2),step=(hi-lo)/(nq-1);
  for(int b=0;b<B;b++) if(count[b]>0 && rbar[b]>0) {
    const double x=std::log(rbar[b])-mid,z=x/s;
    if(x<=0) continue;
    V lw(nq),fr(nq);
    for(int q=0;q<nq;q++) {
      const double lp=lo+step*q,psi=std::exp(lp),v=1+kappa2*psi;
      fr[q]=kappa2*psi/v;
      lw[q]=ctl.a*lp-(ctl.a+ctl.b)*std::log1p(psi)-0.5*std::log(v)-0.5*z*z/v;
    }
    V w=(lw.array()-lw.maxCoeff()).exp().matrix();
    phi[b]=std::exp(x*w.dot(fr)/w.sum());
  }
  return phi;
}
} // namespace scs
#endif
