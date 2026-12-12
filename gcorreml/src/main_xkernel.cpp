// gcorreml_xkernel: builds and stores the cross-block kernels of every block (xkern.hpp, formula (*)) for one panel,
// eigen cutoff and annotation set [PI: "用 B"]; trait-free, built once and read by gcorreml_single_mcp --kernels. Kernels
// int16 (kern16.hpp), built by int16 x int16 products with float32 accumulation (i16.hpp), written as GCXK0002, as
// PartitionPRS's copy (ppr_gc_xkernel.cpp) [PI: "隔壁更新了工具：cpu是int16-->fp32，我们跟着"].
// Steps: (1) the kept eigen sizes and the chains (runs of consecutive blocks joined by a band file, one chromosome each);
// (2) OpenMP over chains, largest first, one chain per thread: along the chain the block kernels F_x^(v) (add_kernels) of
// the blocks within --band of the current block t are held, Ft_x^(t) by (*) is written to <out>/block<b>.xk.bin and the
// block kernels left behind are freed. Output also <out>/xkernels.tsv (the settings) and a summary line on stderr.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <thread>
#include "omp_err.hpp"
#include "eigen_bin.hpp"
#include "io.hpp"
#include "xkern.hpp"

using namespace gcorreml;

int main(int argc, char** argv) try {
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  auto secs = [&]() { return std::chrono::duration<double>(clk::now() - t0).count(); };
  std::string eigen_dir, snps, out;
  std::vector<std::string> cols;
  double thresh = 0.995;    // eigen cutoff (as gcorreml_single_mcp --thresh)
  int dense_min = 64;       // as gcorreml_single_mcp --dense-min
  int band = 1;             // neighbours on each side; 1 matches 2 on the 9 genome-wide replicates [PI: "我可能以后都不存3x3"]
  double band_scale = 1.0;  // multiplies the cross-block LD (0: block-diagonal kernels, for checks)
  int threads = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto need = [&]() -> std::string {
      if (++i >= argc) throw std::runtime_error("missing value after " + k);
      return argv[i];
    };
    if (k == "--eigen") eigen_dir = need();
    else if (k == "--snps") snps = need();
    else if (k == "--annot-cols") { std::stringstream ss(need()); for (std::string f; std::getline(ss, f, ',');) cols.push_back(f); }
    else if (k == "--out") out = need();
    else if (k == "--thresh") thresh = std::stod(need());
    else if (k == "--dense-min") dense_min = std::stoi(need());
    else if (k == "--band") band = std::stoi(need());
    else if (k == "--band-scale") band_scale = std::stod(need());
    else if (k == "--threads") threads = std::stoi(need());
    else throw std::runtime_error("unknown option " + k);
  }
  if (eigen_dir.empty() || snps.empty() || out.empty() || cols.empty())
    throw std::runtime_error(
        "usage: gcorreml_xkernel --eigen PANEL_DIR --snps snp_table.tsv --annot-cols c1,c2,... --out DIR\n"
        "        [--thresh 0.995] [--dense-min 64] [--band 1] [--band-scale 1] [--threads n]");
  if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency());
  const Panel panel = read_panel(snps, cols);
  const int B = static_cast<int>(panel.blocks.size()), K = static_cast<int>(cols.size());
  // (1) the kept eigen sizes, and the chains: runs of consecutive blocks joined by a band file (one chromosome each)
  std::vector<int> kk(B);
  OmpErr oe;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) oe.run([&] {
    const std::string path = eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin";
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    kk[b] = read_eigen_head(in, path, thresh).k;
  });
  oe.rethrow();
  std::vector<std::vector<int>> chains;
  for (int b = 0; b < B; ++b) {
    const bool cont = b > 0 && panel.blocks[b] == panel.blocks[b - 1] + 1 &&
                      file_exists(band_path(eigen_dir, panel.blocks[b - 1], panel.blocks[b]));
    if (!cont) chains.emplace_back();
    chains.back().push_back(b);
  }
  // (2) one chain per thread [PI 2026-12-11 "按chain分组…分chain算完后就累加，而不是放着到最后累加，openmp按chain分配"],
  // the largest (sum of k^2) first; along the chain only the block kernels within band of the current block are held
  const int C = static_cast<int>(chains.size());
  std::vector<double> work(C, 0);
  for (int c = 0; c < C; ++c) for (int b : chains[c]) work[c] += double(kk[b]) * kk[b];
  std::vector<int> order(C);
  for (int c = 0; c < C; ++c) order[c] = c;
  std::sort(order.begin(), order.end(), [&](int x, int y) { return work[x] > work[y]; });
  auto block_kernels = [&](int b) {
    EigenBlock16 eb = read_eigen_block16(eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", thresh);
    if (eb.m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": eigen.bin rows differ from the snp table");
    AddBlock bd;
    bd.idx.resize(K);
    bd.val.resize(K);
    for (int i = 0; i < eb.m; ++i)
      for (int c = 0; c < K; ++c)
        if (panel.annot[b][i][c] > 0) { bd.idx[c].push_back(i); bd.val[c].push_back(static_cast<float>(panel.annot[b][i][c])); }
    bd.Y = std::move(eb.Y);
    add_kernels(bd, dense_min);
    bd.idx.clear(); bd.val.clear();
    return bd;
  };
  std::vector<int> nn(B, 0);
  double bytes = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+ : bytes)
  for (int q = 0; q < C; ++q) oe.run([&] {
    const std::vector<int>& ch = chains[order[q]];
    const int L = static_cast<int>(ch.size());
    std::map<int, AddBlock> win;  // chain position -> block kernels, positions i - band .. i + band
    for (int i = 0; i < L; ++i) {
      while (!win.empty() && win.begin()->first < i - band) win.erase(win.begin());
      for (int j = std::max(0, i - band); j <= std::min(L - 1, i + band); ++j)
        if (!win.count(j)) win.emplace(j, block_kernels(ch[j]));
      const int t = ch[i], bt = panel.blocks[t];
      std::vector<const AddBlock*> nb;
      std::vector<RowsI16> H;
      std::vector<int> after;
      for (int d = -band; d <= band; ++d) {
        const int j = i + d;
        if (d == 0 || j < 0 || j >= L) continue;
        const int v = ch[j], bv = panel.blocks[v];
        if (!file_exists(band_path(eigen_dir, std::min(bt, bv), std::max(bt, bv)))) continue;
        H.push_back(read_band_rows(eigen_dir, bt, bv, kk[t], kk[v], static_cast<float>(band_scale)));
        nb.push_back(&win.at(j));
        if (d > 0) after.push_back(bv);
      }
      const AddBlock x = cross_kernels(win.at(i), nb, H, dense_min);
      write_xkern(out + "/block" + std::to_string(bt) + ".xk.bin", bt, x, after, thresh);
      nn[t] = static_cast<int>(nb.size());
      double by = 2.0 * x.F0.q.size() + 4.0 * x.F0.d.size();
      for (int c = 0; c < K; ++c) by += 2.0 * x.Fd[c].q.size() + 4.0 * x.Fd[c].d.size() + 2.0 * x.Gc[c].q.size() + 4.0 * x.Gc[c].s.size();
      bytes += by;
    }
  });
  oe.rethrow();
  std::cerr << B << " blocks in " << C << " chains\n";
  std::ofstream man(out + "/xkernels.tsv");
  man << "eigen\t" << eigen_dir << "\nsnps\t" << snps << "\nthresh\t" << thresh << "\ndense_min\t" << dense_min << "\nband\t" << band
      << "\nband_scale\t" << band_scale << "\nannot_cols\t";
  for (int c = 0; c < K; ++c) man << (c ? "," : "") << cols[c];
  man << "\n";
  int nn_tot = 0;
  for (int v : nn) nn_tot += v;
  std::cerr << "cross kernels written: " << B << " blocks, " << nn_tot << " neighbour links, " << bytes / 1073741824.0
            << " GB; " << secs() << " s; " << out << "\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "gcorreml_xkernel error: " << e.what() << "\n";
  return 1;
}
