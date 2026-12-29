// Conditional weights: the score weights of panel SNPs that the target lacks predicted onto the target SNPs that have no weight
// (weight_condition.cpp).
#ifndef PLINK4R_WEIGHT_CONDITION_H
#define PLINK4R_WEIGHT_CONDITION_H

#include <string>
#include <vector>
#include "view.h"

namespace plink4r {

// Variants by chromosome code, position and alleles.
struct VariantColumns {
  std::vector<int> chr, bp;
  std::vector<std::string> a1, a2;
};
// The panel: bp of both builds (kMissingInt where absent), A1Freq, block and 0-based eigen row of every SNP; the blocks and
// their eigen.bin.
struct PanelColumns {
  std::vector<int> chr, bp37, bp38;
  std::vector<std::string> a1, a2;
  std::vector<double> freq;
  std::vector<int> block, index, blocks;
  std::vector<std::string> files;
};

struct ConditionedWeights {
  // n_target x q, column-major: beta = the weights on the target rows in target orientation (0 where none), delta = the moved
  // part (0 on rows with a weight), w = beta + delta.
  std::vector<double> w, beta, delta;
  std::vector<char> target_panel, target_weight, target_dup;
  // Per weight row: "target" = on a target row, "moved" = moved through the LD, "no_target_in_block" = in a block without
  // target rows that lack a weight, "no_freq" = to move but the panel A1Freq is not in (0, 1), "duplicate" = left out as a
  // repeated variant, "lost" = neither in the panel nor in the target.
  std::vector<std::string> weight_status;
  int build_target = 0, build_weight = 0;  // 0 = BP37, 1 = BP38
  int n_target_panel = 0, n_weight_panel = 0;
  std::vector<int> block, m, k, n_obs, n_miss, n_miss_weighted;  // per block with weights to move
  std::vector<std::string> method;
  std::vector<double> seconds;
  std::vector<double> kept, kept_drop;  // blocks x q: 1 - lost / total with and without the move, missing when total = 0
};

// W: one row per weight, one column per score. thresh: the eigenpairs of a block kept; delta: the ridge; slice: columns solved
// at a time (la_kernel.cpp); dup: a variant repeated within the target or the weights is an error (0) or left out (1). No target
// or no weight row in the panel is an error (wrong build or chromosome coding).
ConditionedWeights weight_condition(const PanelColumns& panel, const VariantColumns& target, const VariantColumns& weight,
                                    const MatrixView<double>& W, double thresh, double delta, int slice, int dup, int threads);

}  // namespace plink4r
#endif
