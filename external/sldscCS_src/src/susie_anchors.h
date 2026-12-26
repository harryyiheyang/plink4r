#ifndef SLDSC_SUSIE_ANCHORS_H
#define SLDSC_SUSIE_ANCHORS_H
#include "block_signals.h"

// Anchors by SuSiE with susie_effects single effects on z ~ N(R b, E R), E_j the expected Z^2 of SNP j (noise and
// polygenic background). A single effect of prior variance V E_j has log BF_j = -log(1+V)/2 + V/(1+V) t_j/2,
// t_j = res_j^2/E_j, res = z - R b(other effects); V is chosen on a grid and an effect without positive evidence
// is empty. An effect counts if its credible set of coverage susie_coverage has no two SNPs with |r| below
// susie_min_r; its SNP of largest posterior weight is a candidate. Candidates enter from the largest marginal
// Z^2/E_j down if their marginal Z^2/E_j passes p_signal, their variance given the anchors is at least
// min_cond_var and the joint effect of no anchor, itself included, opposes its marginal Z.
// The lead SNP is the anchor if the block has no SNP past p_signal or no candidate enters.
namespace scs {
// Lead SNPs of the pure effects.
template<class Ld>
std::vector<int> susie_leads(const V& z,const V& expected,
                             const std::vector<int>& pos,const Ld& ld,const Control& ctl) {
  const int n=z.size(),panel=ld.size(),L=ctl.susie_effects,nv=ctl.susie_grid;
  V shrink(nv),half(nv);
  for(int v=0;v<nv;v++) { const double x=std::exp(std::log(ctl.susie_vmax)*v/(nv-1)); shrink[v]=x/(1+x); half[v]=-.5*std::log1p(x); }
  M effect=M::Zero(n,L),fit=M::Zero(n,L),weight=M::Zero(n,L);
  V res=z;
  std::vector<int> lead(L,-1);
  for(int it=0;it<ctl.susie_iter;it++) {
    double change=0;
    for(int l=0;l<L;l++) {
      res+=fit.col(l);
      const Eigen::ArrayXd t=res.array().square()/expected.array();
      int at; const double top=t.maxCoeff(&at);
      double best=0; int bv=-1;
      for(int v=0;v<nv;v++) {
        const double lbf=half[v]+.5*shrink[v]*top+std::log((.5*shrink[v]*(t-top)).exp().mean());
        if(lbf>best) { best=lbf; bv=v; }
      }
      V now=V::Zero(n);
      lead[l]=bv<0?-1:at;
      if(bv<0) fit.col(l).setZero();
      else {
        const Eigen::ArrayXd w=(.5*shrink[bv]*(t-top)).exp();
        weight.col(l)=(w/w.sum()).matrix();
        now=(shrink[bv]*w/w.sum()*res.array()).matrix();
        V x=V::Zero(panel); for(int j=0;j<n;j++) x[pos[j]]=now[j];
        const V f=ld.times(x); for(int j=0;j<n;j++) fit(j,l)=f[pos[j]];
      }
      change=std::max(change,(now-effect.col(l)).cwiseAbs().maxCoeff());
      effect.col(l)=now;
      res-=fit.col(l);
    }
    if(change<ctl.susie_tol) break;
  }
  // Purity: smallest |r| between two SNPs of the credible set.
  for(int l=0;l<L;l++) if(lead[l]>=0) {
    std::vector<int> set(n); for(int j=0;j<n;j++) set[j]=j;
    std::stable_sort(set.begin(),set.end(),[&](int i,int j) { return weight(i,l)>weight(j,l); });
    double mass=0; int m=0; while(m<n && mass<ctl.susie_coverage) mass+=weight(set[m++],l);
    double low=1;
    for(int i=0;i<m && low>=ctl.susie_min_r;i++) {
      V x=V::Zero(panel); x[pos[set[i]]]=1;
      const V f=ld.times(x); for(int j=0;j<m;j++) low=std::min(low,std::abs(f[pos[set[j]]]));
    }
    if(low<ctl.susie_min_r) lead[l]=-1;
  }
  std::vector<int> out;
  for(int j:lead) if(j>=0 && std::find(out.begin(),out.end(),j)==out.end()) out.push_back(j);
  return out;
}

struct SusieAnchors {
  static int width(const Control& ctl) { return ctl.susie_effects; }
  template<class Ld>
  static Signals pick(const std::vector<double>& z,const std::vector<double>& N,const V& expected,
                      const std::vector<int>& pos,const Ld& ld,int first,const Control& ctl) {
    const int n=z.size(),panel=ld.size();
    const double cut=R::qchisq(ctl.p_signal,1,0,0);
    const V zv=Eigen::Map<const V>(z.data(),n);
    const V ratio=(zv.array().square()/expected.array()).matrix();
    auto column=[&](int j)->V { V x=V::Zero(panel); x[pos[j]]=1; return ld.times(x); };
    Signals s; M R(panel,0);
    std::vector<int> found;
    if(ratio.maxCoeff()>cut) found=susie_leads(zv,expected,pos,ld,ctl);
    std::sort(found.begin(),found.end(),[&](int i,int j) { return ratio[i]!=ratio[j]?ratio[i]>ratio[j]:i<j; });
    auto system=[&](const std::vector<int>& at,const M& C,M& A,V& y) {
      const int q=at.size(); A.resize(q,q); y.resize(q);
      for(int i=0;i<q;i++) { y[i]=z[at[i]]/std::sqrt(N[at[i]]); A.row(i)=C.row(pos[at[i]]); }
      A=sym(A);
    };
    M A; V y;
    for(int j:found) {
      if(ratio[j]<=cut) continue;
      const int q=s.at.size();
      std::vector<int> at=s.at; at.push_back(j);
      M C(panel,q+1); C.leftCols(q)=R; C.col(q)=column(j);
      M A1; V y1; system(at,C,A1,y1);
      if(q) {
        const V a=A1.block(0,q,q,1);
        if(A1(q,q)-a.dot(invpd(A,ctl.rank)*a)<ctl.min_cond_var) continue;
        const V b=invpd(A1,ctl.rank)*y1;
        if((b.array()*y1.array()<=0).any()) continue;
      }
      s.at=at; R=C; A=A1; y=y1;
    }
    if(s.at.empty()) { s.at.push_back(first); R=column(first); }
    if(s.at.size()==1) { s.r=R.col(0); s.share=V::Ones(1); return s; }   // independent of the sign and size of z
    const V b=invpd(A,ctl.rank)*y;
    const double h=b.dot(A*b);
    s.r=R*b/std::sqrt(h); s.share=(b.array()*(A*b).array()/h).matrix();
    return s;
  }
};
} // namespace scs
#endif
