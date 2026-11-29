// Bottom layer of the single-trait entry: read the panel, the summary statistics and the eigen
// blocks, project to whitened scores, center the annotations.
#ifndef GCORREML_SINGLE_DATA_HPP
#define GCORREML_SINGLE_DATA_HPP

#include <iostream>
#include "eigen_bin.hpp"
#include "fit_strat_single.hpp"
#include "io.hpp"

namespace gcorreml {

struct SingleData {
  std::vector<SingleBlock> blocks;
  std::vector<VectorXd> lam;   // per block eigenvalues (flat fit)
  std::vector<MatrixXd> W;     // per block whitened scores as k x 1 (flat fit)
  VectorXd abar;               // global annotation means
  double m_tot = 0, n = 0;
};

inline SingleData load_single(const std::string& eigen_dir, const std::string& snps, const std::string& sumstats,
                              const std::vector<std::string>& annot_cols, double thresh, double chi2_min,
                              double n_div, int threads) {
  SingleData D;
  Panel panel = read_panel(snps, annot_cols);
  const int B = static_cast<int>(panel.blocks.size());
  const int C = static_cast<int>(annot_cols.size());
  Sumstats ss = read_sumstats(sumstats, panel, chi2_min, n_div);
  D.n = ss.n_median;
  std::cerr << sumstats << ": matched " << ss.matched << ", missing " << ss.missing << " (z=0), median N " << D.n
            << "\n";
  double m_tot = 0;
  D.blocks.resize(B); D.lam.resize(B); D.W.resize(B);
#pragma omp parallel for schedule(dynamic) num_threads(threads) reduction(+ : m_tot)
  for (int b = 0; b < B; ++b) {
    EigenBlock eb = read_eigen_block(eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", thresh);
    if (eb.m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": eigen.bin rows " +
                               std::to_string(eb.m) + " != snp table rows " + std::to_string(panel.snp[b].size()));
    m_tot += eb.m;
    VectorXd z(eb.m);
    for (int i = 0; i < eb.m; ++i) z[i] = ss.z[b][i];
    VectorXd w = eb.U.transpose() * z;
    w.array() /= eb.lam.array().sqrt();
    D.lam[b] = eb.lam;
    D.W[b] = w;
    D.blocks[b].w = w;
    D.blocks[b].Yf = (eb.lam.cwiseSqrt().asDiagonal() * eb.U.transpose()).cast<float>();
    D.blocks[b].Ac.resize(eb.m, C);
    for (int i = 0; i < eb.m; ++i)
      for (int c = 0; c < C; ++c) D.blocks[b].Ac(i, c) = static_cast<float>(panel.annot[b][i][c]);
  }
  D.m_tot = m_tot;
  D.abar = VectorXd::Zero(C);  // center annotations at the global means
  for (int b = 0; b < B; ++b) D.abar += D.blocks[b].Ac.cast<double>().colwise().sum().transpose();
  D.abar /= m_tot;
  for (int b = 0; b < B; ++b) D.blocks[b].Ac.rowwise() -= D.abar.cast<float>().transpose();
  return D;
}

}  // namespace gcorreml
#endif
