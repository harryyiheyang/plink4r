// The LD fill of genotype_fill(): the missing cells of a geno object (hard calls or dosages) filled from an eigen.bin LD block
// and written into the object. The algorithm (stage 1 conditional mean, stage 2 anchor) lives in impute_kernel.h;
// the fill once L is built is fill_window (impute_fill.h).
#include <Eigen/Dense>
#include <vector>
#include "host.h"
#include "genotype_fill.h"
#include "impute_kernel.h"
#include "impute_fill.h"

namespace plink4r {

void genotype_fill_ld(geno_store::Geno& g, const FillRows& rows, const std::string& eigen_file, const FillSettings& set) {
  const int T = resolve_threads(set.threads);
  const EigenBlock eb = read_eigen_block(eigen_file, set.thresh);
  const std::vector<int>&rw = rows.row, &vi = rows.var, &sg = rows.sign;
  const std::vector<double>& afv = rows.af;
  const std::vector<char>& kr = rows.keep;
  if (vi.size() != rw.size() || afv.size() != rw.size() || sg.size() != rw.size() || kr.size() != rw.size())
    stop("rows / var_idx / af / sign / keep_row differ in length");
  for (int r : rw) if (r < 0 || r >= eb.m) stop("rows out of range of %s", eigen_file);
  const ImputeLD L = build_impute_ld(eb, rw, vi, afv, sg, set.delta, T);
  fill_window(g, L, vi, afv, kr, set.delta, set.anchor_min_miss, set.nb_people, set.mem_gb, set.dosage_step, T);
}

}  // namespace plink4r
