// The flip check of one LD block (flip_block of la_kernel.cpp) and its result, for the walk of sumstat_blocks.h.
#ifndef PLINK4R_SUMSTAT_FLIP_STEP_H
#define PLINK4R_SUMSTAT_FLIP_STEP_H

#include <cmath>
#include "host.h"
#include "la_dispatch.h"
#include "sumstat_blocks.h"

namespace plink4r {

// The rule: a typed SNP is a candidate when z zhat < 0, |t| > t_min and |z| > z_min (zhat: its prediction from the
// other typed SNPs of the block with ridge delta, t: z - zhat over its standard error); candidates are dropped one
// at a time, the largest |t| first, at most ceil(max_frac * typed SNPs of the block).
struct FlipRule {
  double delta, t_min, z_min, max_frac;
  void check() const {
    if (!(delta > 0) || !(t_min > 0) || !(z_min >= 0) || !(max_frac >= 0 && max_frac <= 1))
      plink4r::stop("flip check: delta and t_min must be > 0, z_min >= 0 and max_frac in [0, 1]");
  }
};

// Per block: the eigen rows dropped, in the order of the typed rows, with their own z, zhat and t when dropped and
// their rank among the dropped (1 = first); whether max_frac stopped the block.
struct FlipOut {
  std::vector<std::vector<int>> index, order;
  std::vector<std::vector<float>> z, zhat, t;
  std::vector<int> capped;
  explicit FlipOut(int nb) : index(nb), order(nb), z(nb), zhat(nb), t(nb), capped(nb, 0) {}
};

// Flops of the first factorization of flip_block (the cheaper of its two spaces).
inline double flip_cost(int m, int k, int nt) {
  const double M = std::max(0, m - nt), K = k, T = nt;
  return std::min(M * M * K / 2 + M * M * M / 3, T * K * K + K * K * K / 3) + 3.0 * m * K;
}

// The flip check of block i on its typed rows `typed` with z-scores `z`: the dropped SNPs go to out and are taken
// out of typed and z, which are then the typed SNPs kept.
inline void flip_step(const LaFns& LA, const EigenBlock& ld, std::vector<int>& typed, std::vector<float>& z,
                      const FlipRule& rule, int i, FlipOut& out) {
  const int nt = static_cast<int>(typed.size());
  std::vector<int> ord(nt);
  std::vector<float> zh(nt), tt(nt);
  const int cap = static_cast<int>(std::ceil(rule.max_frac * nt));
  char e[256] = {0};
  const int nd = LA.flip_block(ld.U.data(), ld.m, ld.k, ld.lambda.data(), typed.data(), nt, z.data(),
                               static_cast<float>(rule.delta), static_cast<float>(rule.t_min),
                               static_cast<float>(rule.z_min), cap, ord.data(), zh.data(), tt.data(), e);
  if (nd < 0) throw std::runtime_error(e);
  out.capped[i] = nd > 0 && nd >= cap;  // more candidates may be left
  if (nd == 0) return;
  std::vector<int> keep_t;
  std::vector<float> keep_z;
  keep_t.reserve(nt - nd); keep_z.reserve(nt - nd);
  for (int j = 0; j < nt; ++j) {
    if (ord[j]) {
      out.index[i].push_back(typed[j]); out.order[i].push_back(ord[j]);
      out.z[i].push_back(z[j]); out.zhat[i].push_back(zh[j]); out.t[i].push_back(tt[j]);
    } else {
      keep_t.push_back(typed[j]); keep_z.push_back(z[j]);
    }
  }
  typed.swap(keep_t);
  z.swap(keep_z);
}

// Block i's dropped SNPs as a list: index (0-based eigen rows), z, zhat, t, order.
inline Rcpp::List flip_rows(const FlipOut& out, int i) {
  return Rcpp::List::create(Rcpp::_["index"] = Rcpp::wrap(out.index[i]), Rcpp::_["z"] = Rcpp::wrap(out.z[i]),
                            Rcpp::_["zhat"] = Rcpp::wrap(out.zhat[i]), Rcpp::_["t"] = Rcpp::wrap(out.t[i]),
                            Rcpp::_["order"] = Rcpp::wrap(out.order[i]));
}

}  // namespace plink4r
#endif
