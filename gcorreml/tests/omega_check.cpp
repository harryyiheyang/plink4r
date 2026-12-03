// Check of the Omega files: Phi of every chain built from the stored band (build_ld_chain) and Phi read from the
// Omega files (read_ld_chains, as every fit does) are equal bit for bit.
// usage: omega_check EIGEN_DIR OMEGA_DIR snp_table.tsv [threads]
#include <cstring>
#include <iostream>
#include "../src/band_panel.hpp"
#include "../src/eigen_bin.hpp"
#include "../src/io.hpp"

using namespace gcorreml;

int main(int argc, char** argv) try {
  if (argc < 4) throw std::runtime_error("usage: omega_check EIGEN_DIR OMEGA_DIR snp_table.tsv [threads]");
  const int threads = argc >= 5 ? std::stoi(argv[4]) : 8;
  const Panel panel = read_panel(argv[3], {});
  std::vector<int> kk;
  for (int b : panel.blocks) {
    const std::string path = std::string(argv[1]) + "/block" + std::to_string(b) + ".eigen.bin";
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    kk.push_back(read_eigen_head(in, path, 0.0).k);
  }
  const std::vector<LdChain> rd = read_ld_chains(argv[1], argv[2], panel.blocks, kk, 0.0, 0.0, threads);
  bool same = true;
  for (const LdChain& ch : rd) {
    const Factor16 F = build_ld_chain(argv[1], panel.blocks, ch, 0.0, threads);
    bool s = F.logdet_completion == ch.Om.logdet_completion;
    for (int t = 0; t < F.n(); ++t)
      for (int p = 0; p < 3; ++p) {
        const Mat16& a = (p == 0 ? F.P0 : p == 1 ? F.P1 : F.P2)[t];
        const Mat16& b = (p == 0 ? ch.Om.P0 : p == 1 ? ch.Om.P1 : ch.Om.P2)[t];
        s = s && a.rows == b.rows && a.cols == b.cols && a.inv_scale == b.inv_scale &&
            std::memcmp(a.h.data(), b.h.data(), 2 * a.h.size()) == 0;
      }
    std::cout << "chain from block " << panel.blocks[ch.idx.front()] << ": " << (s ? "identical" : "DIFFERENT") << "\n";
    same = same && s;
  }
  std::cout << (same ? "PASS" : "FAIL") << " (Phi read from the Omega files == Phi built from the band, bit for bit)\n";
  return same ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << "omega_check error: " << e.what() << "\n";
  return 2;
}
