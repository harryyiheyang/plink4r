// Middle layer: the cross-block kernels of the single-trait model with cross-block LD [PI: "用 B"]. With the whitened
// scores w_t = Lambda_t^{-1/2} U_t' z_t of the blocks of one chromosome and the panel's whitened cross covariances
// H_tv = Lambda_t^{-1/2} U_t' R_tv U_v Lambda_v^{-1/2} (H_tt = I), the genetic part of z_t is sum_v R_tv b_v, so
//   Var(w_t) = sum_v H_tv K_v H_tv' + e I,   K_v = v_0 F_0^(v) + sum_c v_c F_c^(v)   (add_terms.hpp),
// i.e. each block keeps the additive form of add_terms.hpp with the kernels
//   Ft_x^(t) = sum_{|v - t| <= band} H_tv F_x^(v) H_tv'                                              (*)
// (parameter- and trait-free: built once per panel, cutoff and annotation set, gcorreml_xkernel, and stored). The fit
// uses each block's marginal law (a composite likelihood: blocks treated as independent in the likelihood, their score
// correlation counted in the sandwich through the neighbour lists).
// Band: the panel's band files H_<i>_<j>.bin (j - i = 1, 2, both in one chromosome: int32 i, j, k_i, k_j;
// float32 scale[k_j]; int16 [k_j][k_i], value = q * scale[column], at the stored eigenpairs) cut to the kept ones.
// Storage of a kernel (Ft): dense, its lower triangle in 16 bits (Sym16), or a factor Gt (Ft = Gt Gt', float32) when
// every contribution in (*) is a factor and their columns together are fewer than dense_min.
// File <dir>/block<b>.xk.bin: char magic[8] "GCXK0001"; int32 block, k, K, n_nbr; int32 nbr[n_nbr] (the panel blocks
// after b within band, whose scores are correlated with b's); float64 thresh; per kernel x = 0..K: int32 kind
// (0 none, 1 dense, 2 factor); dense: float32 inv_scale, int16-bit halves [k (k + 1) / 2]; factor: int32 cols,
// float32 [k * cols] column-major.
#ifndef GCORREML_XKERN_HPP
#define GCORREML_XKERN_HPP

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <vector>
#include "add_terms.hpp"

namespace gcorreml {

inline bool file_exists(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0;
}
inline std::string band_path(const std::string& panel, int i, int j) {
  return panel + "/H_" + std::to_string(i) + "_" + std::to_string(j) + ".bin";
}
// stored eigenpairs of a panel block (its eigen.bin header)
inline int eigen_stored_k(const std::string& panel, int b) {
  const std::string p = panel + "/block" + std::to_string(b) + ".eigen.bin";
  std::ifstream in(p, std::ios::binary);
  std::int32_t h[2];
  if (!in.read(reinterpret_cast<char*>(h), 8)) throw std::runtime_error("cannot read " + p);
  return h[1];
}
// H_ij (blocks i < j of the panel) cut to the leading ki x kj, float32; band_scale multiplies it
inline MatrixXf read_band(const std::string& panel, int i, int j, int ki, int kj, float band_scale) {
  const std::string p = band_path(panel, i, j);
  FILE* f = std::fopen(p.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + p);
  std::int32_t h[4];
  if (std::fread(h, 4, 4, f) != 4) throw std::runtime_error("bad header " + p);
  if (h[0] != i || h[1] != j || h[2] < ki || h[3] < kj)
    throw std::runtime_error(p + ": header (" + std::to_string(h[0]) + "," + std::to_string(h[1]) + "," +
                             std::to_string(h[2]) + "," + std::to_string(h[3]) + ") does not fit the blocks");
  if (h[2] != eigen_stored_k(panel, i) || h[3] != eigen_stored_k(panel, j))
    throw std::runtime_error(p + ": sizes differ from the stored eigenpairs of the blocks");
  const int Ri = h[2], Cj = h[3];
  std::vector<float> s(Cj);
  if (std::fread(s.data(), 4, Cj, f) != static_cast<std::size_t>(Cj)) throw std::runtime_error("bad body " + p);
  MatrixXf H(ki, kj);
  std::vector<std::int16_t> col(Ri);
  for (int c = 0; c < kj; ++c) {
    if (std::fread(col.data(), 2, Ri, f) != static_cast<std::size_t>(Ri)) throw std::runtime_error("bad body " + p);
    const float sc = s[c] * band_scale;
    for (int r = 0; r < ki; ++r) H(r, c) = sc * static_cast<float>(col[r]);
  }
  std::fclose(f);
  return H;
}

// Sym16 -> full symmetric float
inline MatrixXf sym_full(const Sym16& S) {
  const int k = S.n;
  MatrixXf F(k, k);
  std::size_t t = 0;
  for (int j = 0; j < k; ++j)
    for (int i = j; i < k; ++i) { F(i, j) = F(j, i) = S.inv_scale * static_cast<float>(S.h[t++]); }
  return F;
}

// One block's cross kernels (*) from the block kernels of the block (own) and of its neighbours (H[v]: H_tv, k_t x k_v)
inline AddBlock cross_kernels(const AddBlock& own, const std::vector<const AddBlock*>& nb, const std::vector<MatrixXf>& H,
                              int dense_min) {
  const int k = own.F0.n, K = static_cast<int>(own.Fd.size()), V = static_cast<int>(nb.size());
  AddBlock out;
  out.Fd.assign(K, Sym16());
  out.Gc.assign(K, MatrixXf());
  // one kernel: own part (dense D or factor G) plus each neighbour's
  auto one = [&](const Sym16* D0, const MatrixXf* G0, auto getD, auto getG, Sym16& dense, MatrixXf& fac, bool force_dense) {
    int cols = 0;
    bool any = false, all_fac = true;
    if (D0 && !D0->empty()) { any = true; all_fac = false; }
    if (G0 && G0->cols() > 0) { any = true; cols += static_cast<int>(G0->cols()); }
    for (int v = 0; v < V; ++v) {
      const Sym16* D = getD(v);
      const MatrixXf* G = getG(v);
      if (D && !D->empty()) { any = true; all_fac = false; }
      if (G && G->cols() > 0) { any = true; cols += static_cast<int>(G->cols()); }
    }
    if (!any) return;
    if (all_fac && !force_dense && cols < dense_min) {
      fac.resize(k, cols);
      int at = 0;
      if (G0 && G0->cols() > 0) { fac.middleCols(at, G0->cols()) = *G0; at += static_cast<int>(G0->cols()); }
      for (int v = 0; v < V; ++v) {
        const MatrixXf* G = getG(v);
        if (G && G->cols() > 0) { fac.middleCols(at, G->cols()).noalias() = H[v] * *G; at += static_cast<int>(G->cols()); }
      }
      return;
    }
    MatrixXf F = MatrixXf::Zero(k, k);
    if (D0 && !D0->empty()) F = sym_full(*D0);
    if (G0 && G0->cols() > 0) F.noalias() += *G0 * G0->transpose();
    for (int v = 0; v < V; ++v) {
      const Sym16* D = getD(v);
      const MatrixXf* G = getG(v);
      if (D && !D->empty()) {
        const MatrixXf T = H[v] * sym_full(*D);
        F.noalias() += T * H[v].transpose();
      } else if (G && G->cols() > 0) {
        const MatrixXf Z = H[v] * *G;
        F.noalias() += Z * Z.transpose();
      }
    }
    dense = Sym16::from(F);
  };
  MatrixXf none;
  one(&own.F0, nullptr, [&](int v) { return &nb[v]->F0; }, [&](int) { return static_cast<const MatrixXf*>(nullptr); },
      out.F0, none, true);
  for (int c = 0; c < K; ++c)
    one(&own.Fd[c], &own.Gc[c], [&](int v) { return &nb[v]->Fd[c]; }, [&](int v) { return &nb[v]->Gc[c]; },
        out.Fd[c], out.Gc[c], false);
  return out;
}

inline void write_xkern(const std::string& path, int block, const AddBlock& bd, const std::vector<int>& nbr, double thresh) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + path);
  const std::int32_t K = static_cast<std::int32_t>(bd.Fd.size()), k = bd.F0.n, nn = static_cast<std::int32_t>(nbr.size());
  const std::int32_t b = block;
  std::fwrite("GCXK0001", 1, 8, f);
  std::fwrite(&b, 4, 1, f); std::fwrite(&k, 4, 1, f); std::fwrite(&K, 4, 1, f); std::fwrite(&nn, 4, 1, f);
  for (int v : nbr) { const std::int32_t x = v; std::fwrite(&x, 4, 1, f); }
  std::fwrite(&thresh, 8, 1, f);
  auto put = [&](const Sym16& D, const MatrixXf* G) {
    std::int32_t kind = !D.empty() ? 1 : (G && G->cols() > 0 ? 2 : 0);
    std::fwrite(&kind, 4, 1, f);
    if (kind == 1) { std::fwrite(&D.inv_scale, 4, 1, f); std::fwrite(D.h.data(), 2, D.h.size(), f); }
    if (kind == 2) {
      const std::int32_t c = static_cast<std::int32_t>(G->cols());
      std::fwrite(&c, 4, 1, f);
      std::fwrite(G->data(), 4, G->size(), f);
    }
  };
  put(bd.F0, nullptr);
  for (int c = 0; c < K; ++c) put(bd.Fd[c], &bd.Gc[c]);
  if (std::fclose(f) != 0) throw std::runtime_error("cannot write " + path);
}

// reads a block's cross kernels into bd (F0, Fd, Gc) and its neighbour list; checks k, K and thresh
inline std::vector<int> read_xkern(const std::string& path, int block, int k, int K, double thresh, AddBlock& bd) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  char magic[8];
  std::int32_t h[4];
  auto rd = [&](void* p, std::size_t sz, std::size_t n) {
    if (std::fread(p, sz, n, f) != n) throw std::runtime_error("short read " + path);
  };
  rd(magic, 1, 8);
  if (std::string(magic, 8) != "GCXK0001") throw std::runtime_error("not a cross-kernel file: " + path);
  rd(h, 4, 4);
  if (h[0] != block || h[1] != k || h[2] != K)
    throw std::runtime_error(path + ": block/k/K (" + std::to_string(h[0]) + "," + std::to_string(h[1]) + "," +
                             std::to_string(h[2]) + ") differ from the fit's (" + std::to_string(block) + "," +
                             std::to_string(k) + "," + std::to_string(K) + ")");
  std::vector<int> nbr(h[3]);
  for (int i = 0; i < h[3]; ++i) { std::int32_t x; rd(&x, 4, 1); nbr[i] = x; }
  double th;
  rd(&th, 8, 1);
  if (th != thresh) throw std::runtime_error(path + ": built at cutoff " + std::to_string(th) + ", the fit uses " + std::to_string(thresh));
  bd.Fd.assign(K, Sym16());
  bd.Gc.assign(K, MatrixXf());
  auto get = [&](Sym16& D, MatrixXf* G) {
    std::int32_t kind;
    rd(&kind, 4, 1);
    if (kind == 1) {
      D.n = k;
      rd(&D.inv_scale, 4, 1);
      D.h.resize(static_cast<std::size_t>(k) * (k + 1) / 2);
      rd(D.h.data(), 2, D.h.size());
    } else if (kind == 2) {
      if (!G) throw std::runtime_error(path + ": factor baseline kernel");
      std::int32_t c;
      rd(&c, 4, 1);
      G->resize(k, c);
      rd(G->data(), 4, G->size());
    } else if (kind != 0) {
      throw std::runtime_error(path + ": bad kernel kind");
    }
  };
  get(bd.F0, nullptr);
  for (int c = 0; c < K; ++c) get(bd.Fd[c], &bd.Gc[c]);
  std::fclose(f);
  return nbr;
}

}  // namespace gcorreml
#endif
