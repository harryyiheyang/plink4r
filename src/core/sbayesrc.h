// SBayesRC for one or several traits (sbayesrc.cpp): what goes in and what comes out.
#ifndef PLINK4R_SBAYESRC_H
#define PLINK4R_SBAYESRC_H

#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include "view.h"

namespace plink4r {

struct SbayesrcControl {
  std::vector<double> cutoffs;                      // eigen variance cutoffs tried; one value: no tuning
  int tune_iter = 150, tune_burn = 100, niter = 3000, burn = 1000, thin = 10;
  std::vector<double> gamma, pi0;                   // variance classes (0 first) and starting proportions
  double vg_scale = 0.01, h2_start = 0.5;           // Var(beta | class k) = gamma_k vg_scale Vg
  double resam_thresh = 1.1, nue = 4, ve_keep = 0.7, ve_eps = 1e-8;  // residual variance of a block
  double train_frac = 0.9, rel_r_min = 1.25;        // pseudo training share, rule of the cutoff
  int qc_every = 100;                               // removal of SNPs in the burn-in
  double qc_quantile = 0.8;
  std::vector<double> qc_until, qc_same, qc_opposite;
  double anno_scale = 1, anno_df = 4, anno_empty = -10;
  std::uint64_t seed = 22;
};

struct SbayesrcTune {
  std::vector<double> r, rel_r;  // by cutoff
  int chosen = 0;
  std::string error;             // not empty: no cutoff can be chosen, the trait has no fit
};

// Matrices are column-major.
struct SbayesrcFit {
  std::vector<double> beta, sd, last, pip;              // per SNP, of standardised genotypes
  std::vector<int> removed;                             // SNPs removed in the burn-in, 0-based
  std::vector<double> hsq, ssq, nnz, ve;                // per iteration: beta'R beta, sum beta^2, nonzero effects, mean Ve
  std::vector<double> pi, n_class, vg_class;            // iteration x class
  std::vector<double> b_ve, b_vg, b_ssq, b_drawn;       // per block, means after the burn-in; drawn: share with Ve drawn
  std::vector<double> anno_enrich, anno_enrich_sd;      // per annotation (intercept first)
  std::vector<double> anno_effect, anno_effect_sd;      // annotation x (class - 1)
  std::vector<double> anno_prob;                        // annotation x class
};

struct SbayesrcOut {
  std::vector<SbayesrcTune> tune;  // empty without tuning
  std::vector<SbayesrcFit> fit;    // per trait
  double read_seconds = 0, tune_seconds = 0, fit_seconds = 0;
};

// files, m: the eigen.bin and the number of SNPs of every block; Z, N: all SNPs of the blocks in their order x traits.
// anno(a, x) writes annotation a (from 0) of every SNP to x. progress is called from the main thread.
SbayesrcOut sbayesrc(const std::vector<std::string>& files, const std::vector<int>& m, MatrixView<double> Z,
                     MatrixView<double> N, int n_anno, const std::function<void(int, float*)>& anno,
                     const SbayesrcControl& control, int threads,
                     const std::function<void(const std::string&)>& progress);

}  // namespace plink4r
#endif
