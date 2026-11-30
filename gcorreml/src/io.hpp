// Bottom layer: TSV inputs — the panel SNP table, summary statistics, annotations.
#ifndef GCORREML_IO_HPP
#define GCORREML_IO_HPP

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace gcorreml {

struct Tsv {
  std::vector<std::string> names;
  std::vector<std::vector<std::string>> rows;
  int col(const std::string& n, bool required = true) const {
    auto it = std::find(names.begin(), names.end(), n);
    if (it == names.end()) {
      if (required) throw std::runtime_error("column '" + n + "' not found");
      return -1;
    }
    return static_cast<int>(it - names.begin());
  }
};

inline Tsv read_tsv(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  Tsv t;
  std::string line;
  if (!std::getline(in, line)) throw std::runtime_error("empty file: " + path);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  std::stringstream hs(line);
  for (std::string f; std::getline(hs, f, '\t');) t.names.push_back(f);
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    if (line.back() == '\r') line.pop_back();
    std::vector<std::string> r;
    r.reserve(t.names.size());
    std::stringstream ls(line);
    for (std::string f; std::getline(ls, f, '\t');) r.push_back(f);
    r.resize(t.names.size());
    t.rows.push_back(std::move(r));
  }
  return t;
}

// The panel: SNP order within each block is the eigen row order (Index 0..m-1).
struct Panel {
  std::vector<int> blocks;                              // block numbers, in file order of first appearance
  std::vector<std::vector<std::string>> snp;            // per block: SNP names by eigen row
  std::vector<std::vector<std::string>> a1, a2;         // per block: alleles by eigen row
  std::unordered_map<std::string, std::pair<int, int>> at;  // SNP -> (block idx, row)
  std::vector<std::string> annot_names;
  std::vector<std::vector<std::vector<double>>> annot;  // per block: row x annotation
};

inline Panel read_panel(const std::string& path, const std::vector<std::string>& annot_cols) {
  Tsv t = read_tsv(path);
  const int cs = t.col("SNP"), cb = t.col("Block"), c1 = t.col("A1"), c2 = t.col("A2");
  std::vector<int> ca;
  for (const auto& n : annot_cols) ca.push_back(t.col(n));
  Panel p;
  p.annot_names = annot_cols;
  std::map<int, int> seen;
  for (const auto& r : t.rows) {
    const int b = std::stoi(r[cb]);
    auto it = seen.find(b);
    int bi;
    if (it == seen.end()) {
      bi = static_cast<int>(p.blocks.size());
      seen.emplace(b, bi);
      p.blocks.push_back(b);
      p.snp.emplace_back(); p.a1.emplace_back(); p.a2.emplace_back(); p.annot.emplace_back();
    } else {
      bi = it->second;
    }
    p.at.emplace(r[cs], std::make_pair(bi, static_cast<int>(p.snp[bi].size())));
    p.snp[bi].push_back(r[cs]); p.a1[bi].push_back(r[c1]); p.a2[bi].push_back(r[c2]);
    std::vector<double> av(ca.size());
    for (std::size_t j = 0; j < ca.size(); ++j) av[j] = std::stod(r[ca[j]]);
    p.annot[bi].push_back(std::move(av));
  }
  return p;
}

// One trait's summary statistics: SNP, A1, A2, N and Z (or b and se). Z is matched to the panel
// alleles (flipped when A1/A2 are swapped); unmatched panel SNPs keep z = 0. By default z is NOT
// clipped [PI's call after the chr22 clipping bias: clipping truncates exactly the strongest
// signals and pushes their variance into the intercept]; extreme |z| above the legacy threshold
// sqrt(max(80, N/1000)) are only counted for QC. --clip-chi2-min restores a hard clip.
struct Sumstats {
  std::vector<std::vector<double>> z;  // per block: by eigen row
  double n_median = 0;
  int matched = 0, missing = 0, extreme = 0;
};

inline Sumstats read_sumstats(const std::string& path, const Panel& p, double chi2_min, double n_div) {
  Tsv t = read_tsv(path);
  const int cs = t.col("SNP"), c1 = t.col("A1"), c2 = t.col("A2"), cn = t.col("N");
  const int cz = t.col("Z", false), cbeta = t.col("b", false), cse = t.col("se", false);
  if (cz < 0 && (cbeta < 0 || cse < 0)) throw std::runtime_error(path + ": needs Z, or b and se");
  Sumstats s;
  s.z.resize(p.blocks.size());
  for (std::size_t b = 0; b < p.blocks.size(); ++b) s.z[b].assign(p.snp[b].size(), 0.0);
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
    ns.push_back(std::stod(r[cn]));
    ++s.matched;
  }
  if (ns.empty()) throw std::runtime_error(path + ": no SNP matches the panel");
  std::nth_element(ns.begin(), ns.begin() + ns.size() / 2, ns.end());
  s.n_median = ns[ns.size() / 2];
  int total = 0;
  for (const auto& v : s.z) total += static_cast<int>(v.size());
  s.missing = total - s.matched;
  const double qc = std::sqrt(std::max(80.0, s.n_median / 1000.0));
  for (auto& v : s.z)
    for (double z : v) if (std::abs(z) > qc) ++s.extreme;
  if (chi2_min > 0) {  // explicit clip requested
    const double clip = std::sqrt(std::max(chi2_min, s.n_median / n_div));
    for (auto& v : s.z)
      for (double& z : v) z = std::max(-clip, std::min(clip, z));
  }
  return s;
}

}  // namespace gcorreml
#endif
