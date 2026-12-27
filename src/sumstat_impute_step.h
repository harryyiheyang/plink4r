// The imputation step of one LD block (sumstat_block of la_kernel.cpp) and its result by eigen row, for the walk of
// sumstat_blocks.h.
#ifndef PLINK4R_SUMSTAT_IMPUTE_STEP_H
#define PLINK4R_SUMSTAT_IMPUTE_STEP_H

#include "la_dispatch.h"
#include "sumstat_blocks.h"

namespace plink4r {

// Per block: the imputed z and INFO of its rows outside the typed ones, and the solver taken.
struct ImputeOut {
  std::vector<std::vector<float>> z, info;
  std::vector<std::string> method;
  explicit ImputeOut(int nb) : z(nb), info(nb), method(nb) {}
};

// Flops of the chosen solver (smallest of missing / eigen / typed space).
inline double impute_cost(int m, int k, int nt) {
  const double nm = std::max(0, m - nt), K = k, T = nt;
  if (nm == 0) return 0;
  if (nm <= T && nm <= K) return nm * K * K + nm * nm * K + nm * nm * nm + m * K;
  if (K < T) return T * K * K + K * K * K + nm * K * K;
  return T * T * K + T * T * T + T * T * nm;
}

inline const char* impute_method_name(int code) {
  switch (code) { case 1: return "missing"; case 2: return "eigen"; case 3: return "typed"; default: return "none"; }
}

// z_M = R_MO (R_OO + delta I)^{-1} z_O of block i from its typed rows `typed` with z-scores `z`, into out.
inline void impute_step(const LaFns& LA, const EigenBlock& ld, const std::vector<int>& typed, const std::vector<float>& z,
                        double delta, int i, ImputeOut& out) {
  const std::vector<int> miss = missing_indices(ld.m, typed);
  out.z[i].assign(miss.size(), 0.0f);
  out.info[i].assign(miss.size(), 0.0f);
  char e[256] = {0};
  const int code = LA.sumstat_block(ld.U.data(), ld.m, ld.k, ld.lambda.data(), typed.data(), static_cast<int>(typed.size()),
                                    z.data(), miss.data(), static_cast<int>(miss.size()), static_cast<float>(delta),
                                    out.z[i].data(), out.info[i].data(), e);
  if (code < 0) throw std::runtime_error(e);
  out.method[i] = impute_method_name(code);
}

// Block i by eigen row (length m): the typed rows keep their z with INFO = 1, the others get the imputed z and INFO.
inline Rcpp::List impute_rows(int m, const std::vector<int>& typed, const std::vector<float>& z, const ImputeOut& out, int i) {
  Rcpp::NumericVector zf(m), qf(m);
  for (std::size_t j = 0; j < typed.size(); ++j) { zf[typed[j]] = z[j]; qf[typed[j]] = 1; }
  const std::vector<int> miss = missing_indices(m, typed);
  for (std::size_t j = 0; j < miss.size(); ++j) { zf[miss[j]] = out.z[i][j]; qf[miss[j]] = out.info[i][j]; }
  return Rcpp::List::create(Rcpp::_["z"] = zf, Rcpp::_["INFO"] = qf);
}

}  // namespace plink4r
#endif
