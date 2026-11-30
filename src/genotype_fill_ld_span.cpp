// The LD fill of genotype_fill() over a working window that may span up to three panel blocks of one chromosome. One
// dispatch at the start, on the distinct blocks that hold working rows:
//   1 block                    -> genotype_fill_ld_cpp (genotype_fill_ld.cpp), the one-block fill, unchanged
//   2 blocks a < b             -> fill2 (impute_ld_joint2.h) with H_ab: b = a + 1, or a + 2 with no working row in a + 1
//   3 blocks a, a + 1, a + 2   -> fill3 (impute_ld_joint3.h) with H_ab, H_ac, H_bc
//   last - first >= 3          -> error (the panel holds no cross-block LD for blocks 3 or more apart)
// fill2 and fill3 build one factor of the joint R_SS and hand it to the one-block pipeline (build_impute_ld, then
// fill_from_ld below: genotypes, stage 1, stage 2, the fills written into the object). A missing or unreadable H file
// or a joint factor that cannot be built is an error whose message starts "joint fill of blocks" / "joint LD of
// blocks", thrown before anything is written; the R caller (.genotype_fill_ld) then fills the block alone.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <algorithm>
#include <cstdint>
#include <exception>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
#include "impute_kernel.h"
#include "geno_access.h"
#include "ld_cross_bin.h"
#include "impute_ld_joint2.h"
#include "impute_ld_joint3.h"

// The one-block fill (genotype_fill_ld.cpp).
void genotype_fill_ld_cpp(SEXP ptr, Rcpp::IntegerVector var_idx, const std::string& eigen_file, Rcpp::NumericVector af,
                          Rcpp::IntegerVector sign, double thresh, double delta, double anchor_min_miss,
                          Rcpp::LogicalVector keep_row, int threads, int nb_people, double mem_gb, Rcpp::IntegerVector rows,
                          double dosage_step);

namespace {

// The tail of the one-block fill after build_impute_ld (genotype_fill_ld.cpp), copied: the genotypes of the working
// columns, the planes, stage 1, stage 2 and the fills of the kept rows written into ptr.
void fill_from_ld(SEXP ptr, const plink4r::ImputeLD& L, const std::vector<int>& vi, const std::vector<double>& afv,
                  const std::vector<char>& kr, double delta, double anchor_min_miss, int nb_people, double mem_gb,
                  double dosage_step, int T) {
  const int m = L.m;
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

}  // namespace

// Working rows of the window, sorted by (block, rows): block = panel block, rows = 0-based eigen row inside it, var_idx =
// 0-based column of the object, af = frequency of the object's counted allele, sign = +1 (counted allele = panel A1) or
// -1, keep_row = whether the missing cells of the row are filled (the other rows only condition). eigen_files: one per
// distinct block, ascending; h_files: none for one block, H_ab for two blocks a < b, H_ab, H_ac, H_bc for three
// a < b < c. The other arguments are those of genotype_fill_ld_cpp; the final fills of the kept rows are written into
// ptr itself (in place: give a fresh copy nobody else references).
// [[Rcpp::export]]
void genotype_fill_ld_span_cpp(SEXP ptr, Rcpp::IntegerVector var_idx, Rcpp::IntegerVector block, Rcpp::IntegerVector rows,
                               Rcpp::CharacterVector eigen_files, Rcpp::CharacterVector h_files, Rcpp::NumericVector af,
                               Rcpp::IntegerVector sign, double thresh, double delta, double anchor_min_miss,
                               Rcpp::LogicalVector keep_row, int threads, int nb_people, double mem_gb,
                               double dosage_step) {
  const int m = static_cast<int>(rows.size());
  if (m == 0) Rcpp::stop("no working rows (no panel SNP of the window is a column of the geno object)");
  if (block.size() != m || var_idx.size() != m || af.size() != m || sign.size() != m || keep_row.size() != m)
    Rcpp::stop("block / rows / var_idx / af / sign / keep_row differ in length");
  std::vector<int> bl{block[0]};  // distinct blocks, ascending
  for (int j = 1; j < m; ++j) {
    if (block[j] < block[j - 1] || (block[j] == block[j - 1] && rows[j] <= rows[j - 1]))
      Rcpp::stop("working rows must be sorted by (block, rows) without repeats");
    if (block[j] != block[j - 1]) bl.push_back(block[j]);
  }
  const int nbl = static_cast<int>(bl.size()), first = bl.front(), last = bl.back();
  if (last - first >= 3)
    Rcpp::stop("the LD fill window spans 4 or more panel blocks (%d..%d); at most 3 are supported", first, last);
  if (eigen_files.size() != nbl) Rcpp::stop("eigen_files needs one file per block of the window (%d)", nbl);
  if (nbl == 1) {  // fill1: today's one-block fill, same arguments
    genotype_fill_ld_cpp(ptr, var_idx, Rcpp::as<std::string>(eigen_files[0]), af, sign, thresh, delta, anchor_min_miss,
                         keep_row, threads, nb_people, mem_gb, rows, dosage_step);
    return;
  }
  if (h_files.size() != (nbl == 2 ? 1 : 3)) Rcpp::stop("h_files needs %d file(s) for %d blocks", nbl == 2 ? 1 : 3, nbl);
  const int T = plink4r::resolve_threads(threads);
  std::vector<std::vector<int>> rb(nbl);  // working rows per block
  for (int j = 0, t = 0; j < m; ++j) {
    if (block[j] != bl[t]) ++t;
    rb[t].push_back(rows[j]);
  }
  const std::vector<int> sg(sign.begin(), sign.end()), vi(var_idx.begin(), var_idx.end());
  const std::vector<double> afv(af.begin(), af.end());
  std::vector<char> kr(m, 0);
  for (int j = 0; j < m; ++j) kr[j] = keep_row[j] ? 1 : 0;
  plink4r::ImputeLD L;
  {
    std::vector<plink4r::EigenBlock> eb(nbl);
    for (int t = 0; t < nbl; ++t) {
      const std::string f = Rcpp::as<std::string>(eigen_files[t]);
      eb[t] = plink4r::read_eigen_block(f, thresh);
      for (int r : rb[t]) if (r < 0 || r >= eb[t].m) Rcpp::stop("rows out of range of %s", f);
    }
    // H of blocks bl[x] < bl[y] from h_files[h], cut to the eigenpairs kept
    auto cross = [&](int h, int x, int y) -> Eigen::MatrixXd {
      const std::string f = Rcpp::as<std::string>(h_files[h]);
      const std::string base = f.substr(f.find_last_of("/\\") == std::string::npos ? 0 : f.find_last_of("/\\") + 1);
      try {
        return plink4r::read_cross_H(f, bl[x], bl[y], eb[x].k, eb[y].k);
      } catch (const std::exception& e) {
        Rcpp::stop("joint fill of blocks %d and %d needs %s (%s)", bl[x], bl[y], base, e.what());
      }
    };
    plink4r::EigenBlock J;
    try {
      if (nbl == 2) {
        J = plink4r::joint_factor2(eb[0], eb[1], cross(0, 0, 1), rb[0], rb[1], T);
      } else {
        const Eigen::MatrixXd Hab = cross(0, 0, 1), Hac = cross(1, 0, 2), Hbc = cross(2, 1, 2);
        J = plink4r::joint_factor3(eb[0], eb[1], eb[2], Hab, Hac, Hbc, rb[0], rb[1], rb[2], T);
      }
    } catch (const Rcpp::exception&) {
      throw;
    } catch (const std::exception& e) {
      Rcpp::stop("joint LD of blocks %d..%d: %s", first, last, e.what());
    }
    std::vector<plink4r::EigenBlock>().swap(eb);
    std::vector<int> rj(m);  // rows of J: 0 .. m - 1 (its last row, the zero guard, is never a working row)
    std::iota(rj.begin(), rj.end(), 0);
    L = plink4r::build_impute_ld(J, rj, vi, afv, sg, delta, T);
  }
  fill_from_ld(ptr, L, vi, afv, kr, delta, anchor_min_miss, nb_people, mem_gb, dosage_step, T);
}
