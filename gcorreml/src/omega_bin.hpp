// Bottom layer: the Markov precision factor Phi of one LD chain (Factor16, band16.hpp) on disk, so a panel's
// Omega = Phi' Phi is computed once (gcorreml_omega) and every fit reads it [PI: "如果这里需要额外结构，我们为啥不
// 直接存那样的结构？"]. One file per chain:
//   <dir>/Omega_<first block>_<last block>.t<thresh>.r<ridge>.bin
//   char magic[8] = "GCOMEGA2"; int32 nb; float64 thresh, ridge, logdet_completion;
//   int32 block[nb]; int32 k[nb];
//   per block t, for P0, P1: int32 rows, cols; float32 inv_scale; uint16 h[rows * cols] (FP16, column-major)
// thresh (eigen cutoff of the blocks, 0 = every stored eigenpair) and ridge are those Phi was built with.
#ifndef GCORREML_OMEGA_BIN_HPP
#define GCORREML_OMEGA_BIN_HPP

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "band16.hpp"

namespace gcorreml {

inline std::string omega_path(const std::string& dir, int first, int last, double thresh, double ridge) {
  std::ostringstream s;
  s << dir << "/Omega_" << first << "_" << last << ".t" << thresh << ".r" << ridge << ".bin";
  return s.str();
}

inline void write_omega(const std::string& path, const Factor16& F, const std::vector<int>& blocks, double thresh,
                        double ridge) {
  std::ofstream out(path + ".tmp", std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + path + ".tmp");
  out.write("GCOMEGA2", 8);
  const std::int32_t nb = F.n();
  out.write(reinterpret_cast<const char*>(&nb), 4);
  const double hd[3] = {thresh, ridge, F.logdet_completion};
  out.write(reinterpret_cast<const char*>(hd), sizeof(hd));
  std::vector<std::int32_t> b(blocks.begin(), blocks.end()), k(F.k.begin(), F.k.end());
  out.write(reinterpret_cast<const char*>(b.data()), 4 * nb);
  out.write(reinterpret_cast<const char*>(k.data()), 4 * nb);
  auto put = [&](const Mat16& m) {
    const std::int32_t rc[2] = {m.rows, m.cols};
    out.write(reinterpret_cast<const char*>(rc), 8);
    out.write(reinterpret_cast<const char*>(&m.inv_scale), 4);
    out.write(reinterpret_cast<const char*>(m.h.data()), 2 * static_cast<std::streamsize>(m.h.size()));
  };
  for (int t = 0; t < nb; ++t) { put(F.P0[t]); put(F.P1[t]); }
  out.close();
  if (!out) throw std::runtime_error("write failed: " + path + ".tmp");
  if (std::rename((path + ".tmp").c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename to " + path);
}

// k: the eigenpairs the fit uses per block of the chain; they must be those Phi was built with.
inline Factor16 read_omega(const std::string& path, const std::vector<int>& k) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path + " (build it with gcorreml_omega)");
  char magic[8];
  in.read(magic, 8);
  if (!in || std::memcmp(magic, "GCOMEGA2", 8) != 0)
    throw std::runtime_error("not an Omega file of the one-neighbour format (rebuild it with gcorreml_omega): " + path);
  std::int32_t nb = 0;
  in.read(reinterpret_cast<char*>(&nb), 4);
  double hd[3];
  in.read(reinterpret_cast<char*>(hd), sizeof(hd));
  std::vector<std::int32_t> b(nb), kk(nb);
  in.read(reinterpret_cast<char*>(b.data()), 4 * nb);
  in.read(reinterpret_cast<char*>(kk.data()), 4 * nb);
  if (!in || nb != static_cast<int>(k.size()) || !std::equal(k.begin(), k.end(), kk.begin()))
    throw std::runtime_error(path + ": built for other blocks or eigen sizes than this fit uses");
  Factor16 F;
  F.k = k;
  F.off.assign(nb + 1, 0);
  for (int i = 0; i < nb; ++i) F.off[i + 1] = F.off[i] + k[i];
  F.logdet_completion = hd[2];
  auto get = [&]() {
    Mat16 m;
    std::int32_t rc[2];
    in.read(reinterpret_cast<char*>(rc), 8);
    in.read(reinterpret_cast<char*>(&m.inv_scale), 4);
    m.rows = rc[0]; m.cols = rc[1];
    m.h.resize(static_cast<std::size_t>(m.rows) * m.cols);
    in.read(reinterpret_cast<char*>(m.h.data()), 2 * static_cast<std::streamsize>(m.h.size()));
    return m;
  };
  for (int t = 0; t < nb; ++t) { F.P0.push_back(get()); F.P1.push_back(get()); }
  if (!in) throw std::runtime_error("short read: " + path);
  return F;
}

}  // namespace gcorreml
#endif
