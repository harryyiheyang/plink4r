// gcorreml_xkernel: builds and stores the cross-block kernels of every block (xkern.hpp, formula (*)) for one panel,
// eigen cutoff and annotation set [PI: "用 B"]; trait-free, built once and read by gcorreml_single_mcp --kernels. Kernels
// int16 (kern16.hpp), built by int16 x int16 products with float32 accumulation (i16.hpp), written as GCXK0002, as
// PartitionPRS's copy (ppr_gc_xkernel.cpp) [PI: "隔壁更新了工具：cpu是int16-->fp32，我们跟着"].
// Steps: (1) the block kernels F_x^(v) of every block (add_kernels); (2) per block t, its neighbours within --band
// blocks on the same chromosome (those with a band file H_<min>_<max>.bin in the panel), Ft_x^(t) by (*), written to
// <out>/block<b>.xk.bin. Output also <out>/xkernels.tsv (the settings) and a line per block on stderr at the end.
#include <chrono>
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
  std::map<int, int> at;
  for (int b = 0; b < B; ++b) at[panel.blocks[b]] = b;
  // (1) block kernels
  std::vector<AddBlock> base(B);
  std::vector<int> kk(B);
  OmpErr oe;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) oe.run([&] {
    EigenBlock16 eb = read_eigen_block16(eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", thresh);
    if (eb.m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": eigen.bin rows differ from the snp table");
    AddBlock& bd = base[b];
    bd.idx.resize(K);
    bd.val.resize(K);
    for (int i = 0; i < eb.m; ++i)
      for (int c = 0; c < K; ++c)
        if (panel.annot[b][i][c] > 0) { bd.idx[c].push_back(i); bd.val[c].push_back(static_cast<float>(panel.annot[b][i][c])); }
    kk[b] = eb.k;
    bd.Y = std::move(eb.Y);
    add_kernels(bd, dense_min);
    bd.idx.clear(); bd.val.clear();
  });
  oe.rethrow();
  std::cerr << B << " blocks: block kernels " << secs() << " s\n";
  // (2) cross kernels, largest blocks first
  std::vector<int> order(B);
  for (int b = 0; b < B; ++b) order[b] = b;
  std::sort(order.begin(), order.end(), [&](int x, int y) { return kk[x] > kk[y]; });
  std::vector<int> nn(B, 0);
  double bytes = 0;
#pragma omp parallel for schedule(dynamic) num_threads(threads) reduction(+ : bytes)
  for (int q = 0; q < B; ++q) oe.run([&] {
    const int t = order[q], bt = panel.blocks[t];
    std::vector<const AddBlock*> nb;
    std::vector<RowsI16> H;
    std::vector<int> after;
    for (int d = -band; d <= band; ++d) {
      if (d == 0) continue;
      const auto it = at.find(bt + d);
      if (it == at.end()) continue;
      const int v = it->second, bv = bt + d;
      if (!file_exists(band_path(eigen_dir, std::min(bt, bv), std::max(bt, bv)))) continue;  // other chromosome
      H.push_back(read_band_rows(eigen_dir, bt, bv, kk[t], kk[v], static_cast<float>(band_scale)));
      nb.push_back(&base[v]);
      if (d > 0) after.push_back(bv);
    }
    const AddBlock x = cross_kernels(base[t], nb, H, dense_min);
    write_xkern(out + "/block" + std::to_string(bt) + ".xk.bin", bt, x, after, thresh);
    nn[t] = static_cast<int>(nb.size());
    double by = 2.0 * x.F0.q.size() + 4.0 * x.F0.d.size();
    for (int c = 0; c < K; ++c) by += 2.0 * x.Fd[c].q.size() + 4.0 * x.Fd[c].d.size() + 2.0 * x.Gc[c].q.size() + 4.0 * x.Gc[c].s.size();
    bytes += by;
  });
  oe.rethrow();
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
