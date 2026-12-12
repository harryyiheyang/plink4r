// Read-only check of the n_eff structure [coordinator relay 2026-12-11 01:57]: per LD block, the whitened data w = Lam^{-1/2} U'z
// have Var(w_t) = a lam_t + e + tau lam_t^{-1} (signal, intercept, noise not passing through LD). Per block, OLS of w_t^2 on
// (1, lam_t, 1 / lam_t) gives (e_b, a_b, tau_b); the n_eff structure predicts tau_b / e_b proportional to the block size p_b
// (tau_b ~ e p_b / n_eff). Blocks are pooled into size groups (quintiles of p_b) by summing the normal equations.
// usage: neff_block_check <snp_table> <eigen_dir> <thresh> <out_prefix> <trait1.tsv> [trait2.tsv ...]
// writes <out_prefix>_<stem>_blocks.tsv and <out_prefix>_<stem>_groups.tsv per trait
#include <Eigen/Dense>
#include <algorithm>
#include <fstream>
#include <iostream>
#include "../src/omp_err.hpp"
#include "../src/eigen_bin.hpp"
#include "../src/io.hpp"

using namespace gcorreml;

static std::string stem(const std::string& p) {
  std::string f = p.substr(p.find_last_of('/') + 1);
  const std::size_t d = f.find('.');
  return d == std::string::npos ? f : f.substr(0, d);
}

int main(int argc, char** argv) try {
  if (argc < 6) throw std::runtime_error("usage: neff_block_check <snp_table> <eigen_dir> <thresh> <out_prefix> <trait.tsv> ...");
  const std::string snps = argv[1], edir = argv[2], out = argv[4];
  const double thresh = std::stod(argv[3]);
  std::vector<std::string> traits(argv + 5, argv + argc);
  const int T = static_cast<int>(traits.size());
  Panel panel = read_panel(snps, {});
  const int B = static_cast<int>(panel.blocks.size());
  std::vector<Sumstats> ss;
  for (const auto& t : traits) {
    ss.push_back(read_sumstats(t, panel));
    std::cerr << t << ": matched " << ss.back().matched << ", missing " << ss.back().missing << "\n";
  }
  // per block and trait: normal equations X'X (3 x 3) and X'y (3) of w^2 on (1, lam, 1/lam)
  std::vector<int> m(B), k(B);
  std::vector<std::vector<Eigen::Matrix3d>> XX(T, std::vector<Eigen::Matrix3d>(B));
  std::vector<std::vector<Eigen::Vector3d>> Xy(T, std::vector<Eigen::Vector3d>(B));
  OmpErr oe;
#pragma omp parallel for schedule(dynamic)
  for (int b = 0; b < B; ++b) oe.run([&] {
    EigenBlock16 eb = read_eigen_block16(edir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", thresh);
    Eigen::MatrixXd z(eb.m, T);
    for (int tr = 0; tr < T; ++tr) for (int i = 0; i < eb.m; ++i) z(i, tr) = ss[tr].z[b][i];
    const Eigen::MatrixXd w = project16(eb, z);
    m[b] = eb.m; k[b] = eb.k;
    for (int tr = 0; tr < T; ++tr) {
      Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
      Eigen::Vector3d v = Eigen::Vector3d::Zero();
      for (int t = 0; t < eb.k; ++t) {
        const Eigen::Vector3d x(1.0, eb.lam[t], 1.0 / eb.lam[t]);
        A += x * x.transpose();
        v += x * (w(t, tr) * w(t, tr));
      }
      XX[tr][b] = A; Xy[tr][b] = v;
    }
  });
  oe.rethrow();
  // size groups: quintiles of p_b
  std::vector<int> ord(B);
  for (int b = 0; b < B; ++b) ord[b] = b;
  std::sort(ord.begin(), ord.end(), [&](int x, int y) { return m[x] < m[y]; });
  const int G = 5;
  std::vector<int> grp(B);
  for (int i = 0; i < B; ++i) grp[ord[i]] = std::min(G - 1, i * G / B);
  for (int tr = 0; tr < T; ++tr) {
    const std::string pre = out + "_" + stem(traits[tr]);
    std::ofstream fb(pre + "_blocks.tsv");
    fb << "block\tp\tk\tgroup\te\ta\ttau\ttau_over_e\n";
    for (int b = 0; b < B; ++b) {
      const Eigen::Vector3d c = XX[tr][b].ldlt().solve(Xy[tr][b]);
      fb << panel.blocks[b] << "\t" << m[b] << "\t" << k[b] << "\t" << grp[b] << "\t" << c[0] << "\t" << c[1] << "\t" << c[2] << "\t"
         << c[2] / c[0] << "\n";
    }
    std::ofstream fg(pre + "_groups.tsv");
    fg << "group\tn_blocks\tp_min\tp_max\tp_mean\tn_dirs\te\ta\ttau\ttau_over_e\ttau_over_e_per_p\n";
    for (int g = 0; g < G; ++g) {
      Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
      Eigen::Vector3d v = Eigen::Vector3d::Zero();
      int nb = 0, pmin = 1 << 30, pmax = 0;
      double psum = 0, nd = 0;
      for (int b = 0; b < B; ++b) {
        if (grp[b] != g) continue;
        A += XX[tr][b]; v += Xy[tr][b];
        ++nb; psum += m[b]; nd += k[b]; pmin = std::min(pmin, m[b]); pmax = std::max(pmax, m[b]);
      }
      const Eigen::Vector3d c = A.ldlt().solve(v);
      const double pm = psum / nb;
      fg << g << "\t" << nb << "\t" << pmin << "\t" << pmax << "\t" << pm << "\t" << nd << "\t" << c[0] << "\t" << c[1] << "\t" << c[2]
         << "\t" << c[2] / c[0] << "\t" << c[2] / c[0] / pm << "\n";
    }
    std::cerr << "wrote " << pre << "_blocks.tsv, _groups.tsv\n";
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "neff_block_check error: " << e.what() << "\n";
  return 1;
}
