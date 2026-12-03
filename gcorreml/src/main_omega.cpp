// gcorreml_omega: once per LD panel, the factor Phi of the Markov precision Omega = Phi' Phi of every LD chain
// (band_omega.hpp), from the stored band H, written as Omega files (omega_bin.hpp) that every cross-block fit reads.
// The blocks of a chain are computed in parallel; chains one after another.
#include <chrono>
#include <iostream>
#include <thread>
#include "band_panel.hpp"
#include "eigen_bin.hpp"
#include "io.hpp"

using namespace gcorreml;

int main(int argc, char** argv) try {
  std::string eigen_dir, snps, out_dir;
  double thresh = 0, ridge = 0;
  int threads = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto need = [&]() -> std::string {
      if (++i >= argc) throw std::runtime_error("missing value after " + k);
      return argv[i];
    };
    if (k == "--eigen") eigen_dir = need();
    else if (k == "--snps") snps = need();
    else if (k == "--out-dir") out_dir = need();
    else if (k == "--thresh") thresh = std::stod(need());
    else if (k == "--ridge") ridge = std::stod(need());
    else if (k == "--threads") threads = std::stoi(need());
    else throw std::runtime_error("unknown option " + k);
  }
  if (eigen_dir.empty() || snps.empty() || out_dir.empty())
    throw std::runtime_error("usage: gcorreml_omega --eigen DIR --snps snp_table.tsv --out-dir DIR [--thresh 0] [--ridge 0] [--threads n]");
  if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency());
  using clk = std::chrono::steady_clock;
  auto secs = [](clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); };
  const auto t0 = clk::now();
  const Panel panel = read_panel(snps, {});
  const int B = static_cast<int>(panel.blocks.size());
  std::vector<int> kk(B);
  for (int b = 0; b < B; ++b) {
    const std::string path = eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin";
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    kk[b] = read_eigen_head(in, path, thresh).k;
  }
  const std::vector<LdChain> chains = ld_chain_layout(eigen_dir, panel.blocks, kk);
  std::cerr << B << " blocks in " << chains.size() << " LD chain(s); thresh " << thresh << ", ridge " << ridge << ", "
            << threads << " threads\n";
  for (const LdChain& ch : chains) {
    const auto tc = clk::now();
    const Factor16 F = build_ld_chain(eigen_dir, panel.blocks, ch, ridge, threads);
    std::vector<int> nums;
    for (int i : ch.idx) nums.push_back(panel.blocks[i]);
    const std::string path = omega_path(out_dir, nums.front(), nums.back(), thresh, ridge);
    write_omega(path, F, nums, thresh, ridge);
    std::cerr << path << ": " << nums.size() << " blocks, " << F.dim() << " eigenpairs, " << secs(tc) << " s\n";
  }
  std::cerr << "total: " << secs(t0) << " s\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "gcorreml_omega error: " << e.what() << "\n";
  return 1;
}
