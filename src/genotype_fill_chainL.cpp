// The LD fill of genotype_fill() over a window of >= 2 consecutive panel blocks of one run (consecutive blocks joined by
// their cross-block LD H_<t>_<t+1>.bin; R: .ld_runs), route L: C in the K = sum k_t latents of every block first .. last
// (also one without working rows) with the H of each consecutive pair, block by block (impute_ld_chainL.h, la_kernel.cpp
// build_C_chainL). R (.genotype_fill_ld) takes it for a window over >= 2 blocks with K <= m working rows and the int16
// layout in every block; route D (genotype_fill_chainD.cpp) otherwise. M not positive definite is an error naming the
// blocks. Copy of genotype_fill_ld.cpp, edited: the blocks (read_eigen_block_q16: U as its stored int16), the H and
// build_impute_ld_chainL; the rest (genotypes, stage 1, stage 2, the fills written into the object) as there.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <algorithm>
#include <cstdint>
#include <exception>
#include <string>
#include <utility>
#include <vector>
#include "impute_kernel.h"
#include "impute_ld_chainL.h"
#include "geno_access.h"
#include "ld_cross_bin.h"

// Arguments as genotype_fill_chainD_cpp: working rows sorted by (block, rows), eigen_files one per block first .. last
// (first < last), h_files H_<t>_<t+1> for t = first .. last - 1; the final fills of the kept rows are written into ptr.
// [[Rcpp::export]]
void genotype_fill_chainL_cpp(SEXP ptr, Rcpp::IntegerVector var_idx, Rcpp::CharacterVector eigen_files,
                              Rcpp::CharacterVector h_files, Rcpp::NumericVector af, Rcpp::IntegerVector sign, double thresh,
                              double delta, double anchor_min_miss, Rcpp::LogicalVector keep_row, int threads, int nb_people,
                              double mem_gb, Rcpp::IntegerVector block, Rcpp::IntegerVector rows, double dosage_step) {
  const int T = plink4r::resolve_threads(threads);
  const std::vector<int> rw(rows.begin(), rows.end());
  const int m = static_cast<int>(rw.size());
  if (block.size() != m || var_idx.size() != m || af.size() != m || sign.size() != m || keep_row.size() != m)
    Rcpp::stop("block / rows / var_idx / af / sign / keep_row differ in length");
  if (m == 0) Rcpp::stop("no working rows (no panel SNP of the window is a column of the geno object)");
  for (int j = 1; j < m; ++j)
    if (block[j] < block[j - 1] || (block[j] == block[j - 1] && rw[j] <= rw[j - 1]))
      Rcpp::stop("working rows must be sorted by (block, rows) without repeats");
  const int first = block[0], last = block[m - 1], nb = last - first + 1;
  if (nb < 2) Rcpp::stop("route L fills a window over >= 2 blocks (here block %d only)", first);
  if (eigen_files.size() != nb) Rcpp::stop("eigen_files needs one file per block %d..%d", first, last);
  if (h_files.size() != nb - 1) Rcpp::stop("h_files needs %d files for blocks %d..%d", nb - 1, first, last);
  const std::vector<int> sg(sign.begin(), sign.end()), vi(var_idx.begin(), var_idx.end());
  const std::vector<double> afv(af.begin(), af.end());
  std::vector<char> kr(m, 0);
  for (int j = 0; j < m; ++j) kr[j] = keep_row[j] ? 1 : 0;
  plink4r::ImputeLD L;
  {
    std::vector<std::vector<int>> rb(nb);  // working rows per block
    for (int j = 0; j < m; ++j) rb[block[j] - first].push_back(rw[j]);
    std::vector<plink4r::EigenBlockQ16> eb(nb);
    for (int t = 0; t < nb; ++t) {
      const std::string f = Rcpp::as<std::string>(eigen_files[t]);
      eb[t] = plink4r::read_eigen_block_q16(f, thresh);
      for (int r : rb[t]) if (r < 0 || r >= eb[t].m) Rcpp::stop("rows out of range of %s", f);
    }
    std::vector<Eigen::MatrixXd> H(nb - 1);  // H_<t>_<t+1>, cut to the eigenpairs kept
    for (int t = 0; t + 1 < nb; ++t) {
      const std::string f = Rcpp::as<std::string>(h_files[t]);
      const std::string base = f.substr(f.find_last_of("/\\") == std::string::npos ? 0 : f.find_last_of("/\\") + 1);
      try {
        H[t] = plink4r::read_cross_H(f, first + t, first + t + 1, eb[t].k, eb[t + 1].k);
      } catch (const std::exception& e) {
        Rcpp::stop("the LD fill of blocks %d and %d needs %s (%s)", first + t, first + t + 1, base, e.what());
      }
    }
    try {
      L = plink4r::build_impute_ld_chainL(eb, H, rb, vi, afv, sg, delta, T);
    } catch (const std::exception& e) {
      Rcpp::stop("route L of blocks %d..%d: %s", first, last, e.what());
    }
  }
  plink4r::BlockGenotypes B;
  int ns = 0;
  B.step = dosage_step;
  plink4r::geno_genovec(ptr, vi, dosage_step, B.GS, B.sum_obs, B.dptr, B.di, B.dd, ns, T);
  B.m = m;
  B.ns = ns;
  B.sb = (ns + 3) / 4;
  plink4r::PersonPlanes P = plink4r::build_planes(L, B, T);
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
  plink4r::Stage1Result R = plink4r::impute_stage1(L, P, delta, nb_people, mem_gb, T);
  const plink4r::Stage2Result A = plink4r::impute_stage2(R, B.sum_obs, afv, ns, anchor_min_miss);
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
        cg[e] = plink4r::final_fill(og[r], A.shift[oj[r]]);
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
  plink4r::geno_write_cells(ptr, cols, off, ci, cg, T);
}
