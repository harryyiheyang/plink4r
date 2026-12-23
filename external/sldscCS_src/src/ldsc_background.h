#ifndef SLDSC_BACKGROUND_H
#define SLDSC_BACKGROUND_H
#include "ldsc_moments.h"

// Part 1, the initial S-LDSC. It supplies the weights of the main model and the
// expected Z^2 of each SNP from noise and polygenic background,
//   E_j = max(1, a + N_j (tau0~ L2_j + sum_c tau_c~ L_cj) / M),
// and is not used in the main model otherwise.
// Z^2 is capped at init_cap so that large loci do not enter the background. Ridge
// penalty init_lambda * unit * sum_c var_c tau_c~^2 with unit = median_c G_cc / var_c;
// a and tau0~ are not penalised. The first step uses h2_init in the weights;
// n_reweight steps with the h2 of the step before follow.
namespace scs {
struct Background {
  V beta;                // a, tau0~, tau~
  double h2;
  V path;                // h2 used for the weights of every step, then the final h2
  V expected(const Rows& rows,int b) const {
    V e=rows.x[b]*beta.tail(beta.size()-1);
    for(int t=0;t<e.size();t++) e[t]=std::max(1.0,beta[0]+rows.N[rows.start[b]+t]*e[t]);
    return e;
  }
};
inline Background background(const Panel& ref,const Rows& rows,double h2_init,int n_reweight,int threads,const Control& ctl) {
  const int p=ref.p,k=p+2,B=ref.B;
  V tot(k); tot<<0.,1.,ref.mean;
  Background g; g.h2=h2_init; g.path.resize(n_reweight+2); g.path[0]=h2_init;
  for(int step=0;step<=n_reweight;step++) {
    Rcpp::checkUserInterrupt();
    std::vector<M> part(B);
#pragma omp parallel for schedule(dynamic,8) num_threads(threads)
    for(int b=0;b<B;b++) if(rows.count(b)) {
      const auto z=Eigen::Map<const V>(rows.z.data()+rows.start[b],rows.count(b)).array();
      const V y=z.square().min(ctl.init_cap).matrix();
      part[b]=block_gram(rows,b,ref.m,g.h2,y,nullptr);
    }
    M all=M::Zero(k+2,k+2);
    for(const M& q:part) if(q.size()) all+=q;
    M lhs=all.topLeftCorner(k,k);
    std::vector<double> ratio(p);
    for(int c=0;c<p;c++) ratio[c]=lhs(c+2,c+2)/ref.var[c];
    lhs.diagonal().tail(p)+=ctl.init_lambda*median(ratio)*ref.var;
    g.beta=invpd(lhs,ctl.rank)*all.col(k+1).head(k);
    ensure(g.beta.allFinite(),"Nonfinite initial S-LDSC fit.");
    g.h2=std::max(0.,tot.dot(g.beta));
    g.path[step+1]=g.h2;
  }
  return g;
}
} // namespace scs
#endif
