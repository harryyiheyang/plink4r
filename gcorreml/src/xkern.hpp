// kernels in int16 (kern16.hpp), the cross kernels by int16 x int16 products with float32 accumulation (i16.hpp), as
// PartitionPRS (2026-12-04) [PI: "隔壁更新了工具：cpu是int16-->fp32，我们跟着"].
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
// Storage of a kernel (Ft): dense (SymI16: int16 lower triangle, a scale per row and column), or a factor Gt
// (ColsI16: Ft = Gt Gt', int16 with a scale per column) when every contribution in (*) is a factor and their columns
// together are fewer than dense_min. Products (i16.hpp): with H_tv by rows (int16, row scales r_i), F_v = D C D / Q16,
// E = D C by columns requantised (scales e_j), T = H_tv F_v by rows: T_ij = r_i e_j d_j (H_i . E_j), requantised per row
// (t_i); then (H_tv F_v H_tv')_ii' = t_i r_i' (T_i . H_i'). A factor G_v: Z = H_tv G_v by rows, (Z Z')_ii' = z_i z_i'
// (Z_i . Z_i'). No float32 copy of a whole int16 matrix is made; each output column is a float32 buffer.
// File <dir>/block<b>.xk.bin: char magic[8] "GCXK0002"; int32 block, k, K, n_nbr; int32 nbr[n_nbr] (the panel blocks
// after b within band, whose scores are correlated with b's); float64 thresh; per kernel x = 0..K: int32 kind
// (0 none, 1 dense, 2 factor); dense: float32 d[k], int16 C [k (k + 1) / 2] (packed lower triangle by columns, F = D C D
// / 32767); factor: int32 cols, float32 s[cols], int16 q[k * cols] column-major.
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
// format number of the kernel files (PartitionPRS's provisional spec: change it here only)
constexpr char XK_MAGIC[9] = "GCXK0002";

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
// H_tv (k_t x k_v) by rows, int16 with row scales, from the panel's band file of the two blocks (t < v: H_tv is the
// file's matrix, columns scaled, requantised per row; t > v: the file holds H_vt, whose columns are H_tv's rows), cut to
// the kept eigenpairs; band_scale multiplies it
inline RowsI16 read_band_rows(const std::string& panel, int bt, int bv, int kt, int kv, float band_scale) {
  const int i = std::min(bt, bv), j = std::max(bt, bv);
  const std::string p = band_path(panel, i, j);
  FILE* f = std::fopen(p.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + p);
  std::int32_t h[4];
  if (std::fread(h, 4, 4, f) != 4) throw std::runtime_error("bad header " + p);
  const int ki = bt < bv ? kt : kv, kj = bt < bv ? kv : kt;
  if (h[0] != i || h[1] != j || h[2] < ki || h[3] < kj)
    throw std::runtime_error(p + ": header (" + std::to_string(h[0]) + "," + std::to_string(h[1]) + "," +
                             std::to_string(h[2]) + "," + std::to_string(h[3]) + ") does not fit the blocks");
  if (h[2] != eigen_stored_k(panel, i) || h[3] != eigen_stored_k(panel, j))
    throw std::runtime_error(p + ": sizes differ from the stored eigenpairs of the blocks");
  const int Ri = h[2], Cj = h[3];
  std::vector<float> sc(Cj);
  if (std::fread(sc.data(), 4, Cj, f) != static_cast<std::size_t>(Cj)) throw std::runtime_error("bad body " + p);
  RowsI16 H;
  H.r = kt; H.c = kv; H.s.resize(kt); H.q.resize(static_cast<std::size_t>(kt) * kv);
  std::vector<std::int16_t> col(Ri);
  if (bt > bv) {  // file column c (block t's eigenpair c) is H_tv's row c
    for (int c = 0; c < kj; ++c) {
      if (std::fread(col.data(), 2, Ri, f) != static_cast<std::size_t>(Ri)) throw std::runtime_error("bad body " + p);
      std::copy(col.data(), col.data() + kv, H.q.data() + static_cast<std::size_t>(kv) * c);
      H.s[c] = sc[c] * band_scale;
    }
    gcorreml::clamp16(H.q.data(), H.q.size());
  } else {  // file columns are H_tv's columns: rows requantised with their own scales
    std::vector<std::int16_t> Q(static_cast<std::size_t>(Ri) * kj);
    for (int c = 0; c < kj; ++c)
      if (std::fread(Q.data() + static_cast<std::size_t>(Ri) * c, 2, Ri, f) != static_cast<std::size_t>(Ri)) throw std::runtime_error("bad body " + p);
    std::vector<float> row(kv);
    for (int r = 0; r < kt; ++r) {
      for (int c = 0; c < kv; ++c) row[c] = sc[c] * band_scale * static_cast<float>(Q[static_cast<std::size_t>(Ri) * c + r]);
      H.s[r] = gcorreml::quant16(row.data(), kv, H.q.data() + static_cast<std::size_t>(kv) * r);
    }
  }
  std::fclose(f);
  return H;
}

// One block's cross kernels (*) from the block kernels of the block (own) and of its neighbours (H[v]: H_tv by rows)
inline AddBlock cross_kernels(const AddBlock& own, const std::vector<const AddBlock*>& nb, const std::vector<RowsI16>& H,
                              int dense_min) {
  const int k = own.F0.n, K = static_cast<int>(own.Fd.size()), V = static_cast<int>(nb.size());
  AddBlock out;
  out.Fd.assign(K, SymI16());
  out.Gc.assign(K, ColsI16());
  // one product term P Q' (rows of both, row scales): F_ii' += p_i q_i' (P_i . Q_i')
  struct Term { RowsI16 P; const RowsI16* Q; };
  // T = H_tv F_v by rows (F_v dense): E = D C by columns, requantised; T_ij = r_i e_j d_j (H_i . E_j)
  auto h_times_dense = [&](const RowsI16& Hv, const SymI16& F) {
    const int kv = F.n;
    std::vector<std::int16_t> C(static_cast<std::size_t>(kv) * kv);
    F.full_c(C.data());
    RowsI16 Et;  // E by columns, stored as rows of E' (row j = column j of E)
    Et.r = kv; Et.c = kv; Et.s.resize(kv); Et.q.resize(static_cast<std::size_t>(kv) * kv);
    std::vector<float> buf(kv);
    for (int j = 0; j < kv; ++j) {
      const std::int16_t* cj = C.data() + static_cast<std::size_t>(kv) * j;
      for (int l = 0; l < kv; ++l) buf[l] = F.d[l] * static_cast<float>(cj[l]);
      Et.s[j] = gcorreml::quant16(buf.data(), kv, Et.q.data() + static_cast<std::size_t>(kv) * j) * F.d[j] * (1.0f / Q16);
    }
    RowsI16 T;
    T.r = Hv.r; T.c = kv; T.s.resize(Hv.r); T.q.resize(static_cast<std::size_t>(Hv.r) * kv);
    for (int i = 0; i < Hv.r; ++i) {
      gcorreml::dot_rows_i16(Hv.row(i), Et.q.data(), static_cast<std::size_t>(kv), 0, kv, kv, buf.data());
      for (int j = 0; j < kv; ++j) buf[j] *= Hv.s[i] * Et.s[j];
      T.s[i] = gcorreml::quant16(buf.data(), kv, T.q.data() + static_cast<std::size_t>(kv) * i);
    }
    return T;
  };
  // Z = H_tv G_v by rows (G_v a factor): Z_ij = r_i g_j (H_i . G_j)
  auto h_times_fac = [&](const RowsI16& Hv, const ColsI16& G) {
    RowsI16 Gt;  // G's columns as rows (G_j contiguous)
    Gt.r = G.c; Gt.c = G.r; Gt.s = G.s; Gt.q = G.q;
    RowsI16 Z;
    Z.r = Hv.r; Z.c = G.c; Z.s.resize(Hv.r); Z.q.resize(static_cast<std::size_t>(Hv.r) * G.c);
    std::vector<float> buf(G.c);
    for (int i = 0; i < Hv.r; ++i) {
      gcorreml::dot_rows_i16(Hv.row(i), Gt.q.data(), static_cast<std::size_t>(G.r), 0, G.c, G.r, buf.data());
      for (int j = 0; j < G.c; ++j) buf[j] *= Hv.s[i] * G.s[j];
      Z.s[i] = gcorreml::quant16(buf.data(), G.c, Z.q.data() + static_cast<std::size_t>(G.c) * i);
    }
    return Z;
  };
  auto one = [&](const SymI16* D0, const ColsI16* G0, auto getD, auto getG, SymI16& dense, ColsI16& fac, bool force_dense) {
    int cols = 0;
    bool any = false, all_fac = true;
    if (D0 && !D0->empty()) { any = true; all_fac = false; }
    if (G0 && G0->cols() > 0) { any = true; cols += G0->cols(); }
    for (int v = 0; v < V; ++v) {
      const SymI16* D = getD(v);
      const ColsI16* G = getG(v);
      if (D && !D->empty()) { any = true; all_fac = false; }
      if (G && G->cols() > 0) { any = true; cols += G->cols(); }
    }
    if (!any) return;
    if (all_fac && !force_dense && cols < dense_min) {  // the factor [G0, H_tv G_v, ...], column by column
      fac.r = k; fac.c = cols; fac.s.resize(cols); fac.q.resize(static_cast<std::size_t>(k) * cols);
      int at = 0;
      if (G0 && G0->cols() > 0) {
        std::copy(G0->q.begin(), G0->q.end(), fac.q.begin());
        std::copy(G0->s.begin(), G0->s.end(), fac.s.begin());
        at = G0->cols();
      }
      std::vector<float> buf(k);
      for (int v = 0; v < V; ++v) {
        const ColsI16* G = getG(v);
        if (!G || G->cols() == 0) continue;
        for (int j = 0; j < G->cols(); ++j, ++at) {
          for (int i = 0; i < k; ++i) buf[i] = H[v].s[i] * G->s[j] * gcorreml::dot_i16(H[v].row(i), G->col(j), G->r);
          fac.s[at] = gcorreml::quant16(buf.data(), k, fac.q.data() + static_cast<std::size_t>(k) * at);
        }
      }
      return;
    }
    std::vector<Term> terms;
    if (G0 && G0->cols() > 0) { terms.push_back({rows_of(*G0), nullptr}); }
    for (int v = 0; v < V; ++v) {
      const SymI16* D = getD(v);
      const ColsI16* G = getG(v);
      if (D && !D->empty()) terms.push_back({h_times_dense(H[v], *D), &H[v]});
      else if (G && G->cols() > 0) terms.push_back({h_times_fac(H[v], *G), nullptr});
    }
    for (Term& tm : terms) if (!tm.Q) tm.Q = &tm.P;  // Z Z' and G0 G0'
    std::vector<float> diag(k, 0.0f), buf(k);
    if (D0 && !D0->empty()) for (int i = 0; i < k; ++i) diag[i] = D0->d[i] * D0->d[i] * static_cast<float>(D0->q[SymI16::off(k, i)]) * (1.0f / Q16);
    for (const Term& tm : terms)
      for (int i = 0; i < k; ++i) diag[i] += tm.P.s[i] * tm.Q->s[i] * gcorreml::dot_i16(tm.P.row(i), tm.Q->row(i), tm.P.c);
    dense = SymI16::build(k, diag.data(), [&](int j, float* col) {
      const int len = k - j;
      if (D0 && !D0->empty()) {
        const std::size_t o = SymI16::off(k, j);
        for (int l = 0; l < len; ++l) col[l] = D0->at(o + l, j + l, j);
      } else {
        std::fill(col, col + len, 0.0f);
      }
      for (const Term& tm : terms) {  // (P Q')_lj for l >= j: Q_j against the rows l of P
        gcorreml::dot_rows_i16(tm.Q->row(j), tm.P.q.data(), static_cast<std::size_t>(tm.P.c), j, k, tm.P.c, buf.data());
        for (int l = 0; l < len; ++l) col[l] += tm.P.s[j + l] * tm.Q->s[j] * buf[l];
      }
    });
  };
  ColsI16 none;
  one(&own.F0, nullptr, [&](int v) { return &nb[v]->F0; }, [&](int) { return static_cast<const ColsI16*>(nullptr); },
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
  std::fwrite(XK_MAGIC, 1, 8, f);
  std::fwrite(&b, 4, 1, f); std::fwrite(&k, 4, 1, f); std::fwrite(&K, 4, 1, f); std::fwrite(&nn, 4, 1, f);
  for (int v : nbr) { const std::int32_t x = v; std::fwrite(&x, 4, 1, f); }
  std::fwrite(&thresh, 8, 1, f);
  auto put = [&](const SymI16& D, const ColsI16* G) {
    std::int32_t kind = !D.empty() ? 1 : (G && G->cols() > 0 ? 2 : 0);
    std::fwrite(&kind, 4, 1, f);
    if (kind == 1) { std::fwrite(D.d.data(), 4, D.d.size(), f); std::fwrite(D.q.data(), 2, D.q.size(), f); }
    if (kind == 2) {
      const std::int32_t c = G->cols();
      std::fwrite(&c, 4, 1, f);
      std::fwrite(G->s.data(), 4, G->s.size(), f);
      std::fwrite(G->q.data(), 2, G->q.size(), f);
    }
  };
  put(bd.F0, nullptr);
  for (int c = 0; c < K; ++c) put(bd.Fd[c], &bd.Gc[c]);
  if (std::fclose(f) != 0) throw std::runtime_error("cannot write " + path);
}

// reads a block's cross kernels into bd (F0, Fd, Gc) and its neighbour list; checks the format, k, K and thresh
inline std::vector<int> read_xkern(const std::string& path, int block, int k, int K, double thresh, AddBlock& bd) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  char magic[8];
  std::int32_t h[4];
  auto rd = [&](void* p, std::size_t sz, std::size_t n) {
    if (std::fread(p, sz, n, f) != n) throw std::runtime_error("short read " + path);
  };
  rd(magic, 1, 8);
  if (std::string(magic, 8) != XK_MAGIC) throw std::runtime_error("not a cross-kernel file: " + path);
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
  bd.Fd.assign(K, SymI16());
  bd.Gc.assign(K, ColsI16());
  auto get = [&](SymI16& D, ColsI16* G) {
    std::int32_t kind;
    rd(&kind, 4, 1);
    if (kind == 1) {
      D.n = k;
      D.d.resize(k);
      rd(D.d.data(), 4, k);
      D.q.resize(static_cast<std::size_t>(k) * (k + 1) / 2);
      rd(D.q.data(), 2, D.q.size());
    } else if (kind == 2) {
      if (!G) throw std::runtime_error(path + ": factor baseline kernel");
      std::int32_t c;
      rd(&c, 4, 1);
      G->r = k; G->c = c;
      G->s.resize(c);
      rd(G->s.data(), 4, c);
      G->q.resize(static_cast<std::size_t>(k) * c);
      rd(G->q.data(), 2, G->q.size());
    } else if (kind != 0) {
      throw std::runtime_error(path + ": bad kernel kind");
    }
  };
  get(bd.F0, nullptr);
  for (int c = 0; c < K; ++c) get(bd.Fd[c], &bd.Gc[c]);
  std::fclose(f);
  return nbr;
}

// scales a block's kernels (after make_packr) on both sides by diag(sc): F -> S F S; dense kernels through their shared
// row scaling r, factor kernels G -> S G (requantized per column)
inline void scale_kernels(AddBlock& bd, const Eigen::VectorXd& sc) {
  const int k = static_cast<int>(bd.r.size());
  for (int l = 0; l < k; ++l) bd.r[l] *= static_cast<float>(sc[l]);
  std::vector<float> col(k);
  for (auto& G : bd.Gc) {
    if (G.empty()) continue;
    for (int j = 0; j < G.c; ++j) {
      std::int16_t* q = G.q.data() + static_cast<std::size_t>(G.r) * j;
      for (int l = 0; l < G.r; ++l) col[l] = G.s[j] * static_cast<float>(q[l]) * static_cast<float>(sc[l]);
      G.s[j] = quant16(col.data(), G.r, q);
    }
  }
}

}  // namespace gcorreml
#endif
