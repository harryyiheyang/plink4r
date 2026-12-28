// One thread's block of variants with the score c and information A of every variant, for the scans that write a text
// table (assoc_stream.cpp, gwas_kin_stream.cpp, gxe_kin_stream.cpp). With the matrices of scan_matrices.h:
//   A = Z'WZ [+ the related samples' part] - M'M,   B = Z'R2 Z - M2'M - M'M2 + M'H M  (sandwich variance).
#ifndef PLINK4R_SCORE_BLOCK_H
#define PLINK4R_SCORE_BLOCK_H
#include <algorithm>
#include <vector>
#include "dense_ops.h"
#include "la_dispatch.h"
#include "scan_block.h"
#include "scan_matrices.h"

namespace plink4r {

struct ScoreBlock : ScanBlock {
  int S = 0, m1 = 0, m2 = 0;
  std::vector<double> c, A, B;  // cap x S, cap x S x S, cap x S x S
  std::vector<int> rank;        // identified_columns() of the variant (identified.h)

  void init(const ScanMatrices& L, int capacity, bool dos) {
    ScanBlock::init(capacity, L.n, dos);
    S = L.S; m1 = L.m1; m2 = L.m2;
    const std::size_t R = std::min(kScanRowChunk, n), C = cap;
    G_.assign(R * C, 0.0); G2_.assign(R * C, 0.0);
    C1_.assign(m1 * C, 0.0); C2_.assign(m2 * C, 0.0);
    c.assign(S * C, 0.0); A.assign(S * S * C, 0.0);
    if (L.robust) B.assign(S * S * C, 0.0);
    rank.assign(C, 0);
  }
  // Bytes of one variant of a block, for scan_block_size().
  static double var_bytes(const ScanMatrices& L, bool dos) {
    return ScanBlock::var_bytes(L.n, dos) + 16.0 * std::min<int>(kScanRowChunk, L.n) + 8.0 * (L.m1 + L.m2) +
           8.0 * (L.S + 2 * L.S * L.S + 4) + kRowBytes;
  }

  // L1'G and L2'(G o G) of the first nb slots, G expanded kScanRowChunk rows at a time.
  void products(const ScanMatrices& L, int nb) {
    const LaFns& LA = la();
    for (int row0 = 0; row0 < n; row0 += kScanRowChunk) {
      const int rows = std::min(kScanRowChunk, n - row0);
      for (int s = 0; s < nb; ++s) {
        double* g = &G_[static_cast<std::size_t>(s) * rows];
        double* g2 = &G2_[static_cast<std::size_t>(s) * rows];
        centred(s, row0, rows, g);
        for (int i = 0; i < rows; ++i) g2[i] = g[i] * g[i];
      }
      const int beta = row0 > 0;
      LA.dgemm_tn(L.L1 + row0, rows, m1, n, G_.data(), nb, rows, C1_.data(), m1, beta);
      LA.dgemm_tn(L.L2 + row0, rows, m2, n, G2_.data(), nb, rows, C2_.data(), m2, beta);
    }
  }
  const double* c1(int s) const { return &C1_[static_cast<std::size_t>(s) * m1]; }
  const double* c2(int s) const { return &C2_[static_cast<std::size_t>(s) * m2]; }
  double* score(int s) { return &c[static_cast<std::size_t>(s) * S]; }
  double* info(int s) { return &A[static_cast<std::size_t>(s) * S * S]; }
  double* meat(int s) { return B.empty() ? nullptr : &B[static_cast<std::size_t>(s) * S * S]; }

  // Zt = Z - V M of slot s (n x S), by explicit projection: Z_j = g o e_j, E n x S, V n x k, M k x S.
  const double* projected(int s, const double* E, const double* V, const double* M, int k) {
    const std::size_t N = n;
    z_.resize(N); Zt_.resize(N * S);
    centred(s, 0, n, z_.data());
    for (int j = 0; j < S; ++j) {
      double* zt = &Zt_[j * N];
      for (std::size_t i = 0; i < N; ++i) zt[i] = z_[i] * E[j * N + i];
      subtract_combination(zt, V, M + j * k, n, k);
    }
    return Zt_.data();
  }

 private:
  std::vector<double> G_, G2_, C1_, C2_, z_, Zt_;
};

// A = Z'WZ + R - M'M (zwz by pairs; R S x S or nullptr) and zz, the diagonal of Z'WZ + R. True when some column lost more
// than 1 - 1 / kKappaMax of zz to the subtraction: A is then better computed from Z - V M.
inline bool information(const double* zwz, const double* R, const double* M, int k, int S, double* A, double* zz) {
  bool ill = false;
  for (int j = 0; j < S; ++j) {
    for (int l = 0; l < S; ++l) {
      const double a = zwz[pair_index(S, j, l)] + (R ? R[j + l * S] : 0.0);
      A[j + l * S] = a - dot(M + j * k, M + l * k, k);
      if (l == j) zz[j] = a;
    }
    if (!(A[j + j * S] > zz[j] / kKappaMax)) ill = true;
  }
  return ill;
}

// B = Z'R2 Z - M2'M - M'M2 + M'H M (zr2z by pairs; H k x k, symmetric).
inline void sandwich_meat(const double* zr2z, const double* M, const double* M2, const double* H, int k, int S,
                          double* B) {
  std::vector<double> HM(static_cast<std::size_t>(k) * S);
  for (int l = 0; l < S; ++l)
    for (int a = 0; a < k; ++a) HM[l * k + a] = dot(H + static_cast<std::size_t>(a) * k, M + l * k, k);
  for (int j = 0; j < S; ++j)
    for (int l = 0; l < S; ++l)
      B[j + l * S] = zr2z[pair_index(S, j, l)] - dot(M2 + j * k, M + l * k, k) - dot(M + j * k, M2 + l * k, k) +
                     dot(M + j * k, &HM[l * k], k);
}

}  // namespace plink4r
#endif
