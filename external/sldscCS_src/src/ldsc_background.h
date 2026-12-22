#ifndef SLDSC_BACKGROUND_H
#define SLDSC_BACKGROUND_H
#include "ldsc_moments.h"

// Quick S-LDSC fit whose only use is the expected Z^2 of each SNP from noise and
// polygenic background when the signals of a block are chosen:
//   E_j = max(1, a + (N_j/M) (tau0~ L2_j + sum_c tau_c~ L_cj)).
// Z^2 is capped at init_cap, so that large loci do not enter the background; ridge
// penalty init_lambda * unit * sum_c var_c tau_c~^2, unit = median_c G_cc / var_c,
// a and tau0~ unpenalised; no cross-validation. Weights are updated n_reweight times.
namespace scs {
struct Background {
  V beta;                // a, tau0~, tau~
  int Mref;
  double expected(const std::vector<Col>& L,int i,double N) const {
    double s=0;
    for(size_t c=0;c<L.size();c++) s+=beta[c+1]*L[c].get(i);
    return std::max(1.0,beta[0]+N*s/Mref);
  }
};
inline Background background(const Panel& ref,const Rows& rows,const std::vector<Col>& L,double h2_init,int n_reweight,const Control& ctl) {
  const int p=ref.p,k=p+2;
  V tot(k); tot<<0.,1.,ref.mean;
  Background g; g.Mref=ref.m;
  double h=h2_init;
  for(int step=0;;step++) {
    M all=M::Zero(k+2,k+2);
    for(int b=0;b<ref.B;b++) if(rows.count(b)) {
      Rcpp::checkUserInterrupt();
      all+=block_gram(rows,b,L,ref.m,h,ctl,nullptr,nullptr,ctl.init_cap);
    }
    M lhs=all.topLeftCorner(k,k);
    std::vector<double> ratio(p);
    for(int c=0;c<p;c++) ratio[c]=lhs(c+2,c+2)/ref.var[c];
    std::sort(ratio.begin(),ratio.end());
    const double unit=p%2?ratio[p/2]:0.5*(ratio[p/2-1]+ratio[p/2]);
    lhs.diagonal().tail(p)+=ctl.init_lambda*unit*ref.var;
    g.beta=invpd(lhs,ctl.rank)*all.col(k+1).head(k);
    ensure(g.beta.allFinite(),"Nonfinite background fit.");
    if(step>=n_reweight) return g;
    h=std::max(0.,tot.dot(g.beta));
  }
}
} // namespace scs
#endif
