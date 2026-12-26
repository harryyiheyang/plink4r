#ifndef SLDSC_COJO_ANCHORS_H
#define SLDSC_COJO_ANCHORS_H
#include "block_signals.h"

// Anchors by stepwise conditional search (CoJo), up to max_signals: the largest |Z|, then repeatedly the
// largest conditional |Z|
//     (z_j - sqrt(N_j) R_jS b) / sqrt(1 - R_jS R_SS^-1 R_Sj),  b = R_SS^-1 (z_S / sqrt(N_S)),
//   while the conditional and the marginal Z^2, relative to expected (noise and polygenic background),
//   both pass p_signal and conditional variance stays above min_cond_var. The marginal test stops an LD
//   mismatch from turning a null SNP correlated with a chosen one into a signal. For the same reason a
//   SNP is skipped if the joint effect of any signal, itself included, would oppose its marginal Z.
namespace scs {
struct CojoAnchors {
  static int width(const Control& ctl) { return ctl.max_signals; }
  template<class Ld>
  static Signals pick(const std::vector<double>& z,const std::vector<double>& N,const V& expected,
                      const std::vector<int>& pos,const Ld& ld,int first,const Control& ctl) {
    const int n=z.size();
    const double cut=R::qchisq(ctl.p_signal,1,0,0);
    Signals s; s.at.push_back(first);
    M R=ld.column(pos[first]);
    for(;;) {
      const int q=s.at.size();
      M A(q,q); V y(q);
      for(int i=0;i<q;i++) { y[i]=z[s.at[i]]/std::sqrt(N[s.at[i]]); A.row(i)=R.row(pos[s.at[i]]); }
      A=sym(A);
      if(q==1) { s.r=R.col(0); s.share=V::Ones(1); }   // independent of the sign and size of z
      M inv=invpd(A,ctl.rank);
      V b=inv*y,fit=R*b;
      const double h=b.dot(A*b);
      if(q>1) { s.r=fit/std::sqrt(h); s.share=(b.array()*(A*b).array()/h).matrix(); }
      if(q>=ctl.max_signals) break;
      int pick=-1; double best=cut;
      for(int j=0;j<n;j++) {
        if(z[j]*z[j]<=cut*expected[j]) continue;
        V rj=R.row(pos[j]).transpose();
        const double v=1-rj.dot(inv*rj);
        if(v<ctl.min_cond_var) continue;
        const double e=z[j]-std::sqrt(N[j])*fit[pos[j]],t=e*e/(v*expected[j]);
        if(t<=best) continue;
        const double bj=e/(std::sqrt(N[j])*v);          // joint effects once j is added
        const V bs=b-inv*rj*bj;
        if(bj*z[j]<=0 || (bs.array()*y.array()<=0).any()) continue;
        best=t; pick=j;
      }
      if(pick<0) break;
      s.at.push_back(pick);
      R.conservativeResize(Eigen::NoChange,q+1);
      R.col(q)=ld.column(pos[pick]);
    }
    return s;
  }
};
} // namespace scs
#endif
