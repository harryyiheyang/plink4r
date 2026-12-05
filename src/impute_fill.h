// The fill of a window once its LD operator L is built: the genotypes of the working rows, stage 1, stage 2 and the final
// fills of the kept rows written into the geno object. One mechanism for every LD route (genotype_fill_ld.cpp: one block;
// genotype_fill_chainL.cpp / genotype_fill_chainD.cpp: >= 2 blocks of one run); each route builds L and calls fill_window.
#ifndef PLINK4R_IMPUTE_FILL_H
#define PLINK4R_IMPUTE_FILL_H

#include <Rcpp.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>
#include "impute_kernel.h"
#include "geno_access.h"

namespace plink4r {

// L: the LD operator of the m working rows; vi = 0-based column of the object per working row, afv = frequency of its
// counted allele, kr = 1 when the missing cells of the row are filled (0: the row only conditions). The final fills of the
// kept rows are written into ptr itself (in place).
inline void fill_window(SEXP ptr, const ImputeLD& L, const std::vector<int>& vi, const std::vector<double>& afv,
                        const std::vector<char>& kr, double delta, double anchor_min_miss, int nb_people, double mem_gb,
                        double dosage_step, int T) {
  const int m = static_cast<int>(vi.size());
  BlockGenotypes B;
  int ns = 0;
  B.step = dosage_step;
  geno_genovec(ptr, vi, dosage_step, B.GS, B.sum_obs, B.dptr, B.di, B.dd, ns, T);
  B.m = m;
  B.ns = ns;
  B.sb = (ns + 3) / 4;
  PersonPlanes P = build_planes(L, B, T);
  // People whose missing cells all sit in rows that are not kept (flank rows) need no solve: drop their lists. Every person
  // with a missing kept cell keeps the full M_i, so the kept fills are unchanged.
  if (std::find(kr.begin(), kr.end(), 0) != kr.end()) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256) num_threads(T)
#endif
    for (int i = 0; i < ns; ++i) {
      std::vector<int>& M = P.Mi[i];
      bool any = false;
      for (int l : M) if (kr[l]) { any = true; break; }
      if (!any) std::vector<int>().swap(M);
    }
  }
  Stage1Result R = impute_stage1(L, P, delta, nb_people, mem_gb, T);
  const Stage2Result A = impute_stage2(R, B.sum_obs, afv, ns, anchor_min_miss);
  // CSR over the kept working rows, rows ascending within a column
  std::vector<int> slot(m, -1), cols;
  for (int j = 0; j < m; ++j) if (kr[j] && A.cnt1[j] > 0) { slot[j] = static_cast<int>(cols.size()); cols.push_back(vi[j]); }
  const std::size_t nc = cols.size();
  std::vector<std::size_t> off(nc + 1, 0);
  for (int j = 0; j < m; ++j) if (slot[j] >= 0) off[slot[j] + 1] = static_cast<std::size_t>(A.cnt1[j]);
  for (std::size_t c = 0; c < nc; ++c) off[c + 1] += off[c];
  std::vector<std::uint32_t> ci(off[nc]);
  std::vector<double> cg(off[nc]);
  {
    std::vector<std::size_t> pos(off.begin(), off.end() - 1);
    const int nt = static_cast<int>(R.oj.size());
    for (int t = 0; t < nt; ++t) {
      std::vector<int>& oi = R.oi[t];
      std::vector<int>& oj = R.oj[t];
      std::vector<float>& og = R.og[t];
      for (std::size_t r = 0; r < oj.size(); ++r) {
        const int s = slot[oj[r]];
        if (s < 0) continue;
        const std::size_t e = pos[s]++;
        ci[e] = static_cast<std::uint32_t>(oi[r]);
        cg[e] = final_fill(og[r], A.shift[oj[r]]);
      }
      std::vector<int>().swap(oi); std::vector<int>().swap(oj); std::vector<float>().swap(og);  // release as we go
    }
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(T)
#endif
  for (std::ptrdiff_t cc = 0; cc < static_cast<std::ptrdiff_t>(nc); ++cc) {  // each thread list is in person order; merge-sort by row
    const std::size_t a = off[cc], b = off[cc + 1];
    bool sorted = true;
    for (std::size_t e = a + 1; e < b && sorted; ++e) sorted = ci[e - 1] < ci[e];
    if (sorted) continue;
    std::vector<std::pair<std::uint32_t, double>> v(b - a);
    for (std::size_t e = a; e < b; ++e) v[e - a] = {ci[e], cg[e]};
    std::sort(v.begin(), v.end());
    for (std::size_t e = a; e < b; ++e) { ci[e] = v[e - a].first; cg[e] = v[e - a].second; }
  }
  geno_write_cells(ptr, cols, off, ci, cg, T);
}

}  // namespace plink4r

#endif
