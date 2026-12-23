#ifndef SLDSC_BLOCK_STATE_H
#define SLDSC_BLOCK_STATE_H
#include "ldsc_moments.h"

// Down-weighting of blocks that fit badly. The residual variance of block b is
// sigma2 lambda_b / W with an inverse-gamma continuous-shrinkage prior,
//   lambda_b | u_b ~ IG(1 + k u_b, k u_b),   u_b ~ scaled-beta(a, b),
// the shape-scale mixture of Hamura et al. (arXiv 2203.08440): a spike at
// lambda = 1 for b <= 1/2 and a heavy upper tail. k = ((B - phi_sparsity) / phi_sparsity)^2.
// With t_b the mean weighted squared residual of the block over sigma2 and
// nu t_b / lambda_b ~ chi^2_nu, h = nu/2,
//   E[1/lambda_b | u] = (1 + k u + h) / (k u + h t_b)
// is closed form and u_b is integrated by quadrature over log u.
// The rows of a block are correlated, so nu is not their number: it is the degrees of
// freedom at which log t_b has the spread observed across blocks,
// trigamma(nu/2) = MAD(log t)^2. phi_sparsity = 0 is the limit k = infinity: every
// lambda_b = 1 and no block is down-weighted.
namespace scs {
// Solves trigamma(y) = x by Newton steps on 1/trigamma.
inline double trigamma_inverse(double x,double tol) {
  double y=0.5+1/x;
  for(;;) {
    const double tri=R::trigamma(y),step=tri*(1-tri/x)/R::tetragamma(y);
    y+=step;
    if(std::abs(step)<=tol*y) return y;
  }
}
class ResidualScale {
  const double a,b,tol;
  double k;
  Eigen::ArrayXd ku,prior;       // k u and the log prior on the grid of log u
public:
  ResidualScale(int blocks,const Control& ctl) : a(ctl.a),b(ctl.b),tol(ctl.opt),ku(ctl.quad),prior(ctl.quad) {
    ensure(ctl.phi_sparsity<blocks,"phi_sparsity must be smaller than the number of represented blocks.");
    if(ctl.phi_sparsity==0) { k=R_PosInf; return; }
    k=std::pow((blocks-ctl.phi_sparsity)/ctl.phi_sparsity,2);
    const double lo=-std::log(k)-ctl.quadrange,hi=ctl.quadrange,step=(hi-lo)/(ctl.quad-1);
    for(int q=0;q<ctl.quad;q++) {
      const double lu=lo+step*q;
      ku[q]=std::exp(std::log(k)+lu); prior[q]=a*lu-(a+b)*std::log1p(std::exp(lu));
    }
  }
  // 1 / E[1/lambda_b] for every block; rss is the mean weighted squared residual.
  V operator()(const V& rss,const V& count,double sigma2) const {
    const int B=rss.size();
    V phi=V::Ones(B);
    if(!std::isfinite(k)) return phi;
    std::vector<double> x;
    for(int g=0;g<B;g++) if(count[g]>0 && rss[g]>0) x.push_back(std::log(rss[g]));
    if(x.size()<3) return phi;
    const double mid=median(x);
    for(double& v:x) v=std::abs(v-mid);
    const double s=1.4826022185056018*median(x);
    if(!(s>0)) return phi;
    const double h=trigamma_inverse(s*s,tol);
    // log Gamma(1 + ku + h) - log Gamma(1 + ku) through the beta function, stable for large ku.
    Eigen::ArrayXd base=prior;
    for(int q=0;q<ku.size();q++) base[q]+=R::lgammafn(h)-R::lbeta(1+ku[q],h);
    for(int g=0;g<B;g++) if(count[g]>0) {
      const double ht=h*rss[g]/sigma2;
      Eigen::ArrayXd lw=base-(1+ku)*(ht/ku).log1p()-h*(ku+ht).log();
      Eigen::ArrayXd w=(lw-lw.maxCoeff()).exp();
      phi[g]=w.sum()/(w*(1+ku+h)/(ku+ht)).sum();
    }
    return phi;
  }
};
} // namespace scs
#endif
