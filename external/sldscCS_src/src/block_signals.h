#ifndef SLDSC_BLOCK_SIGNALS_H
#define SLDSC_BLOCK_SIGNALS_H
#include "ldsc_moments.h"
#include "eigen_bin.h"

// What an anchor search returns and the LD it reads. The searches are cojo_anchors.h and susie_anchors.h;
// each has width(ctl), the largest number of anchors, and pick(z,N,expected,pos,ld,first,ctl).
// LD shape of the anchors S: r = R_.S b / sqrt(b' R_SS b), b = R_SS^-1 (z_S / sqrt(N_S)), so that d = r^2
// carries slope u = b' R_SS b, the joint h2 of the anchors, cross terms included. One SNP gives r = R_.s.
namespace scs {
struct Signals {
  std::vector<int> at;   // positions among the block's regression rows
  V r;                   // signed shape, every panel SNP of the block
  V share;               // b_k (R_SS b)_k / (b' R_SS b), sums to one
};
// R = U diag(lambda) U' from the eigen file.
template<class Block>
struct EigenLd {
  const Block& e;
  int size() const { return e.m; }
  M column(int t) const { Eigen::VectorXf a=e.lambda.cwiseProduct(e.U.row(t).transpose()); return (e.U*a).template cast<double>(); }
  V times(const V& v) const { return (e.U*e.lambda.cwiseProduct(e.U.transpose()*v.cast<float>())).template cast<double>(); }
};
struct DenseLd {
  const Eigen::Map<Eigen::MatrixXd>& R;
  int size() const { return R.rows(); }
  M column(int t) const { return R.col(t); }
  V times(const V& v) const { return R*v; }
};
} // namespace scs
#endif
