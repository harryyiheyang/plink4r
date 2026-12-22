#ifndef SLDSC_BLOCK_STATE_H
#define SLDSC_BLOCK_STATE_H
#include "ldsc_moments.h"

// Continuous-shrinkage estimate of log phi_b >= 0. rbar_b is the mean weighted
// squared residual of block b, x_b = log rbar_b - median, s = MAD(x), and
//   x_b ~ N(delta_b, s^2),  delta_b ~ N(0, s^2 kappa2 psi_b),  psi_b gamma-gamma(a,b),
// kappa = phi_sparsity / (B - phi_sparsity). delta_b is its posterior mean by
// quadrature over log psi_b. Only positive deviations matter: a block is never
// given more weight than the others.
namespace scs {
class ResidualScale {
  V base,inv,fr;
public:
  double kappa;
  ResidualScale(int blocks,const Control& ctl) : base(ctl.quad),inv(ctl.quad),fr(ctl.quad) {
    ensure(ctl.phi_sparsity<blocks,"phi_sparsity must be smaller than the number of represented blocks.");
    kappa=ctl.phi_sparsity/(blocks-ctl.phi_sparsity);
    const double k2=kappa*kappa,lo=-10,hi=15-std::log(k2),step=(hi-lo)/(ctl.quad-1);
    for(int q=0;q<ctl.quad;q++) {
      const double lp=lo+step*q,psi=std::exp(lp),v=1+k2*psi;
      fr[q]=k2*psi/v; inv[q]=0.5/v;
      base[q]=ctl.a*lp-(ctl.a+ctl.b)*std::log1p(psi)-0.5*std::log(v);
    }
  }
  V operator()(const V& rbar,const V& count) const {
    const int B=rbar.size();
    V phi=V::Ones(B);
    std::vector<double> lx,ad;
    for(int b=0;b<B;b++) if(count[b]>0 && rbar[b]>0) lx.push_back(std::log(rbar[b]));
    if(lx.size()<3) return phi;
    const double mid=median(lx);
    for(double v:lx) ad.push_back(std::abs(v-mid));
    const double s=1.4826022185056018*median(ad);
    if(!(s>0)) return phi;
    for(int b=0;b<B;b++) if(count[b]>0 && rbar[b]>0) {
      const double x=std::log(rbar[b])-mid,z=x/s;
      if(x<=0) continue;
      Eigen::ArrayXd lw=base.array()-z*z*inv.array();
      Eigen::ArrayXd w=(lw-lw.maxCoeff()).exp();
      phi[b]=std::exp(x*(w*fr.array()).sum()/w.sum());
    }
    return phi;
  }
};
} // namespace scs
#endif
