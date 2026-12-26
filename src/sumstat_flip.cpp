// Flip check of GWAS summary statistics from eigen.bin: the typed SNPs whose z has the sign opposite to its
// prediction from the other typed SNPs of the block, far outside the error of that prediction (an allele-flipped
// SNP), are dropped one at a time. Copy of sumstat_impute.cpp, edited: per block the algebra is flip_block of
// la_kernel.cpp, compiled per instruction set; float32, OpenMP over blocks, longest first.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <chrono>
#include <string>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "eigen_bin.h"
#include "la_dispatch.h"
#include "resources.h"

using plink4r::EigenBlock;

namespace {

// m and the stored k from the first 8 bytes of block<N>.eigen.bin (0, 0 if unreadable).
void flip_block_header(const std::string& path, int& m, int& k) {
  m = 0; k = 0;
  std::ifstream in(path.c_str(), std::ios::binary);
  int32_t h[2] = {0, 0};
  if (in.read(reinterpret_cast<char*>(h), sizeof(h))) { m = h[0]; k = h[1]; }
}

// Flops of the first factorization (eigen space when k < nt, typed space otherwise), for longest-first scheduling.
double flip_block_cost(int k, int nt) {
  const double K = k, T = nt;
  return K < T ? T * K * K + K * K * K : T * T * K + T * T * T;
}

}  // namespace

// files: the eigen.bin of each block; blocks: their numbers (for messages and the log);
// typed_index: list of 0-based strictly increasing eigen-row indices per block; z: matching z-scores.
// A typed SNP is a candidate when z zhat < 0, |t| > t_min and |z| > z_min (zhat: its prediction from the other typed
// SNPs of the block, t: z - zhat over its standard error); candidates are dropped one at a time, the largest |t|
// first, at most ceil(max_frac * typed SNPs of the block).
// Returns, per block, list(order, zhat, t) over its typed SNPs: order 0 for a SNP kept, else its rank among the
// dropped; zhat and t of a dropped SNP when it was dropped, of a kept SNP at the end; attr block_log.
// [[Rcpp::export]]
Rcpp::List sumstat_flip_cpp(Rcpp::CharacterVector files, Rcpp::IntegerVector blocks, Rcpp::List typed_index,
                            Rcpp::List z, double thresh, double delta, double t_min, double z_min, double max_frac,
                            int threads) {
  const int T = plink4r::resolve_threads(threads);
  if (!(delta > 0)) Rcpp::stop("delta must be > 0");
  if (!(t_min > 0) || !(z_min >= 0) || !(max_frac >= 0 && max_frac <= 1))
    Rcpp::stop("t_min must be > 0, z_min >= 0 and max_frac in [0, 1]");
  const int nb = blocks.size();
  if (files.size() != nb || typed_index.size() != nb || z.size() != nb)
    Rcpp::stop("files, blocks, typed_index and z differ in length");
  const std::vector<std::string> fv = Rcpp::as<std::vector<std::string>>(files);
  std::vector<int> bv(nb);
  std::vector<std::vector<int>> tv(nb);
  std::vector<std::vector<float>> zv(nb);
  for (int i = 0; i < nb; ++i) {
    bv[i] = blocks[i];
    tv[i] = Rcpp::as<std::vector<int>>(typed_index[i]);
    zv[i] = Rcpp::as<std::vector<float>>(z[i]);
    if (zv[i].size() != tv[i].size()) Rcpp::stop("typed_index and z differ in length in block %d", bv[i]);
  }
  std::vector<double> cost(nb);
  for (int i = 0; i < nb; ++i) {
    int m, k;
    flip_block_header(fv[i], m, k);
    cost[i] = flip_block_cost(k, static_cast<int>(tv[i].size()));
  }
  std::vector<int> order(nb);
  for (int i = 0; i < nb; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return cost[a] > cost[b]; });
  const plink4r::LaFns& LA = plink4r::la();
  std::vector<std::vector<int>> ord(nb);
  std::vector<std::vector<float>> zh(nb), tt(nb);
  std::vector<std::string> err(nb);
  std::vector<int> mm(nb), kk(nb), ndrop(nb), cap(nb);
  std::vector<double> sec(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
#endif
  for (int o = 0; o < nb; ++o) {
    const int i = order[o];
    const auto t0 = std::chrono::steady_clock::now();
    try {
      const EigenBlock ld = plink4r::read_eigen_block(fv[i], thresh);
      mm[i] = ld.m; kk[i] = ld.k;
      const int nt = static_cast<int>(tv[i].size());
      for (int j = 0; j < nt; ++j)
        if (tv[i][j] < 0 || tv[i][j] >= ld.m || (j && tv[i][j] <= tv[i][j - 1])) throw std::runtime_error("bad typed_index");
      ord[i].assign(nt, 0); zh[i].assign(nt, 0.0f); tt[i].assign(nt, 0.0f);
      cap[i] = static_cast<int>(std::ceil(max_frac * nt));
      char e[256] = {0};
      const int nd = LA.flip_block(ld.U.data(), ld.m, ld.k, ld.lambda.data(), tv[i].data(), nt, zv[i].data(),
                                   static_cast<float>(delta), static_cast<float>(t_min), static_cast<float>(z_min),
                                   cap[i], ord[i].data(), zh[i].data(), tt[i].data(), e);
      if (nd < 0) throw std::runtime_error(e);
      ndrop[i] = nd;
    } catch (const std::exception& e) {
      err[i] = e.what();
    }
    sec[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  for (int i = 0; i < nb; ++i)
    if (!err[i].empty()) Rcpp::stop("block %d: %s", bv[i], err[i].c_str());
  Rcpp::List out(nb);
  Rcpp::IntegerVector ntyped(nb);
  Rcpp::LogicalVector capped(nb);
  for (int i = 0; i < nb; ++i) {
    out[i] = Rcpp::List::create(Rcpp::_["order"] = Rcpp::wrap(ord[i]), Rcpp::_["zhat"] = Rcpp::wrap(zh[i]),
                                Rcpp::_["t"] = Rcpp::wrap(tt[i]));
    ntyped[i] = static_cast<int>(tv[i].size());
    capped[i] = ndrop[i] > 0 && ndrop[i] >= cap[i];  // the limit max_frac stopped the block: more candidates may be left
  }
  out.attr("block_log") = Rcpp::DataFrame::create(Rcpp::_["block"] = bv, Rcpp::_["m"] = mm, Rcpp::_["k"] = kk,
                                                  Rcpp::_["n_typed"] = ntyped, Rcpp::_["n_drop"] = ndrop,
                                                  Rcpp::_["capped"] = capped, Rcpp::_["seconds"] = sec,
                                                  Rcpp::_["isa"] = LA.isa);
  return out;
}
