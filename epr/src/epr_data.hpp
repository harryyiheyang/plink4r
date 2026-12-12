// EPR, bottom layer: one trait's summary statistics with the imputation INFO, and the whitened scores of a block
// corrected for it.
#ifndef EPR_DATA_HPP
#define EPR_DATA_HPP

#include <Eigen/Dense>
#include "eigen_bin.hpp"
#include "io.hpp"

namespace gcorreml {

// gcorreml's read_sumstats (../../gcorreml/src/io.hpp) with one more column: INFO (optional; 1 for every SNP when the
// file has none). A panel SNP not in the file keeps z = 0 and gets INFO 0 (it carries no information).
struct SumstatsInfo {
  std::vector<std::vector<double>> z, info;  // per block: by eigen row
  double n_median = 0;
  int matched = 0, missing = 0;
  bool has_info = false;
};

inline SumstatsInfo read_sumstats_info(const std::string& path, const Panel& p) {
  Tsv t = read_tsv(path);
  const int cs = t.col("SNP"), c1 = t.col("A1"), c2 = t.col("A2"), cn = t.col("N");
  const int cz = t.col("Z", false), cbeta = t.col("b", false), cse = t.col("se", false), ci = t.col("INFO", false);
  if (cz < 0 && (cbeta < 0 || cse < 0)) throw std::runtime_error(path + ": needs Z, or b and se");
  SumstatsInfo s;
  s.has_info = ci >= 0;
  s.z.resize(p.blocks.size());
  s.info.resize(p.blocks.size());
  for (std::size_t b = 0; b < p.blocks.size(); ++b) {
    s.z[b].assign(p.snp[b].size(), 0.0);
    s.info[b].assign(p.snp[b].size(), 0.0);
  }
  std::vector<double> ns;
  ns.reserve(t.rows.size());
  for (const auto& r : t.rows) {
    auto it = p.at.find(r[cs]);
    if (it == p.at.end()) continue;
    const int bi = it->second.first, row = it->second.second;
    const double z = cz >= 0 ? std::stod(r[cz]) : std::stod(r[cbeta]) / std::stod(r[cse]);
    if (r[c1] == p.a1[bi][row] && r[c2] == p.a2[bi][row]) s.z[bi][row] = z;
    else if (r[c1] == p.a2[bi][row] && r[c2] == p.a1[bi][row]) s.z[bi][row] = -z;
    else continue;
    s.info[bi][row] = ci >= 0 ? std::stod(r[ci]) : 1.0;
    ns.push_back(std::stod(r[cn]));
    ++s.matched;
  }
  if (ns.empty()) throw std::runtime_error(path + ": no SNP matches the panel");
  std::nth_element(ns.begin(), ns.begin() + ns.size() / 2, ns.end());
  s.n_median = ns[ns.size() / 2];
  int total = 0;
  for (const auto& v : s.z) total += static_cast<int>(v.size());
  s.missing = total - s.matched;
  return s;
}

// Whitened scores of a block with the INFO correction: w = Lambda^{-1/2} T^{-1} U' z, T = U' S U, S = diag(sqrt(INFO))
// (an imputed z is shrunk by sqrt(INFO); T undoes it within the kept eigenspace). When every INFO of the block is 1,
// T = I and w is gcorreml's project16.
inline Eigen::VectorXd project_info(const EigenBlock16& eb, const std::vector<double>& z, const std::vector<double>& info) {
  const int m = eb.m, k = eb.k;
  Eigen::MatrixXd zc(m, 1);
  for (int i = 0; i < m; ++i) zc(i, 0) = z[i];
  bool unit = true;
  for (int i = 0; i < m; ++i) unit = unit && info[i] == 1.0;
  if (unit) return project16(eb, zc).col(0);
  Eigen::VectorXd u = mul16(eb, zc).col(0);            // Lambda^{1/2} U' z
  for (int c = 0; c < k; ++c) u[c] /= std::sqrt(eb.lam[c]);  // U' z
  Eigen::MatrixXd Bm(m, k);                            // S^{1/2} U
  Eigen::VectorXd s4(m);
  for (int i = 0; i < m; ++i) s4[i] = std::sqrt(std::sqrt(std::max(info[i], 0.0)));
  for (int c = 0; c < k; ++c) {
    const std::int16_t* qc = eb.Y.q.data() + static_cast<std::size_t>(c) * m;
    const double f = static_cast<double>(eb.Y.f[c]) / std::sqrt(eb.lam[c]);
    for (int i = 0; i < m; ++i) Bm(i, c) = s4[i] * f * qc[i];
  }
  Eigen::MatrixXd T = Eigen::MatrixXd::Zero(k, k);
  T.selfadjointView<Eigen::Lower>().rankUpdate(Bm.transpose());
  Eigen::LLT<Eigen::MatrixXd> llt(T.selfadjointView<Eigen::Lower>());
  if (llt.info() != Eigen::Success) throw std::runtime_error("project_info: U' S U is not positive definite");
  u = llt.solve(u);
  for (int c = 0; c < k; ++c) u[c] /= std::sqrt(eb.lam[c]);
  return u;
}

}  // namespace gcorreml
#endif
