// The LD fill of genotype_fill() over a window of >= 2 consecutive panel blocks of one run (consecutive blocks joined by
// their cross-block LD H_<t>_<t+1>.bin; R: .ld_runs), route L: C in the K = sum k_t latents of every block first .. last
// (also one without working rows) with the H of each consecutive pair, block by block (impute_ld_chainL.h, la_kernel.cpp
// build_C_chainL). R (.genotype_fill_ld) takes it for a window over >= 2 blocks with K <= m working rows and the int16
// layout in every block; route D (genotype_fill_chainD.cpp) otherwise. M not positive definite is an error naming the
// blocks. Builds L from the blocks (read_eigen_block_q16: U as its stored int16), the H and build_impute_ld_chainL;
// the fill itself (genotypes, stage 1, stage 2, the fills written into the object) is fill_window (impute_fill.h).
#include <Eigen/Dense>
#include <exception>
#include <string>
#include <vector>
#include "host.h"
#include "genotype_fill.h"
#include "impute_kernel.h"
#include "impute_ld_chainL.h"
#include "impute_fill.h"
#include "ld_cross_bin.h"

namespace plink4r {

void genotype_fill_chainL(geno_store::Geno& g, const FillRows& rows, const std::vector<std::string>& eigen_files,
                          const std::vector<std::string>& h_files, const FillSettings& set) {
  const int T = resolve_threads(set.threads);
  const std::vector<int>&rw = rows.row, &vi = rows.var, &sg = rows.sign, &block = rows.block;
  const std::vector<double>& afv = rows.af;
  const std::vector<char>& kr = rows.keep;
  const int m = rows.size();
  if (block.size() != rw.size() || vi.size() != rw.size() || afv.size() != rw.size() || sg.size() != rw.size() || kr.size() != rw.size())
    stop("block / rows / var_idx / af / sign / keep_row differ in length");
  if (m == 0) stop("no working rows (no panel SNP of the window is a column of the geno object)");
  for (int j = 1; j < m; ++j)
    if (block[j] < block[j - 1] || (block[j] == block[j - 1] && rw[j] <= rw[j - 1]))
      stop("working rows must be sorted by (block, rows) without repeats");
  const int first = block[0], last = block[m - 1], nb = last - first + 1;
  if (nb < 2) stop("route L fills a window over >= 2 blocks (here block %d only)", first);
  if (static_cast<int>(eigen_files.size()) != nb) stop("eigen_files needs one file per block %d..%d", first, last);
  if (static_cast<int>(h_files.size()) != nb - 1) stop("h_files needs %d files for blocks %d..%d", nb - 1, first, last);
  ImputeLD L;
  {
    std::vector<std::vector<int>> rb(nb);  // working rows per block
    for (int j = 0; j < m; ++j) rb[block[j] - first].push_back(rw[j]);
    std::vector<EigenBlockQ16> eb(nb);
    for (int t = 0; t < nb; ++t) {
      const std::string& f = eigen_files[t];
      eb[t] = read_eigen_block_q16(f, set.thresh);
      for (int r : rb[t]) if (r < 0 || r >= eb[t].m) stop("rows out of range of %s", f);
    }
    std::vector<Eigen::MatrixXd> H(nb - 1);  // H_<t>_<t+1>, cut to the eigenpairs kept
    for (int t = 0; t + 1 < nb; ++t) {
      const std::string& f = h_files[t];
      const std::string base = f.substr(f.find_last_of("/\\") == std::string::npos ? 0 : f.find_last_of("/\\") + 1);
      try {
        H[t] = read_cross_H(f, first + t, first + t + 1, eb[t].k, eb[t + 1].k);
      } catch (const std::exception& e) {
        stop("the LD fill of blocks %d and %d needs %s (%s)", first + t, first + t + 1, base, e.what());
      }
    }
    try {
      L = build_impute_ld_chainL(eb, H, rb, vi, afv, sg, set.delta, T);
    } catch (const std::exception& e) {
      stop("route L of blocks %d..%d: %s", first, last, e.what());
    }
  }
  fill_window(g, L, vi, afv, kr, set.delta, set.anchor_min_miss, set.nb_people, set.mem_gb, set.dosage_step, T);
}

}  // namespace plink4r
