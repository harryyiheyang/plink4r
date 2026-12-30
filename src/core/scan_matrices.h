// The fixed matrices of a scan: every sum over the samples that a variant's statistics need is an entry of L1'g or
// L2'(g o g). For Z = [g e_0, ..., g e_{S-1}], e_0 = 1, and the columns Q (n x k), r and, for the sandwich variance,
// F (n x k) of the null model, and the weights w:
//   L1 = [Q o e_j | r o e_j | F o e_j]    gives  M = Q'Z (k x S),  Z'r (S),  M2 = F'Z (k x S)
//   L2 = [w o e_j o e_l | r^2 o e_j o e_l], j <= l    gives  Z'WZ,  Z'diag(r^2)Z    (pair_index of dense_ops.h)
#ifndef PLINK4R_SCAN_MATRICES_H
#define PLINK4R_SCAN_MATRICES_H
#include <cstddef>
#include <vector>
#include "dense_ops.h"

namespace plink4r {

struct ScanMatrices {
  int n = 0, k = 0, S = 0, m1 = 0, m2 = 0;
  bool robust = false;
  const double* L1 = nullptr;  // n x m1
  const double* L2 = nullptr;  // n x m2

  ScanMatrices() = default;
  ScanMatrices(const ScanMatrices&) = delete;  // L1 and L2 may point into it
  ScanMatrices& operator=(const ScanMatrices&) = delete;

  // F: nullptr without the sandwich variance; w: nullptr for 1; E: n x S, the columns e_j. Q, r, F and w must outlive
  // this object: without interactions they are used in place where they already lie as L1 and L2.
  void build(int n_, int k_, int S_, const double* Q, const double* r, const double* F, const double* w,
             const double* E) {
    n = n_; k = k_; S = S_; robust = F != nullptr;
    const std::size_t N = n, kN = N * k;
    const int P = S * (S + 1) / 2;
    m1 = k * S * (robust ? 2 : 1) + S;
    m2 = P * (robust ? 2 : 1);
    if (S == 1 && r == Q + kN && (!robust || F == r + N)) {
      L1 = Q;
    } else {
      own1_.resize(N * m1);
      double* d = own1_.data();
      d = times(Q, k, E, d);
      d = times(r, 1, E, d);
      if (robust) times(F, k, E, d);
      L1 = own1_.data();
    }
    if (S == 1 && !robust && w) { L2 = w; return; }
    own2_.resize(N * m2);
    for (int j = 0; j < S; ++j)
      for (int l = j; l < S; ++l) {
        const double* ej = E + j * N;
        const double* el = E + l * N;
        double* d = &own2_[pair_index(S, j, l) * N];
        for (std::size_t i = 0; i < N; ++i) d[i] = (w ? w[i] : 1.0) * ej[i] * el[i];
        if (!robust) continue;
        d += P * N;
        for (std::size_t i = 0; i < N; ++i) d[i] = r[i] * r[i] * ej[i] * el[i];
      }
    L2 = own2_.data();
  }

  // The parts of c1 = L1'g and c2 = L2'(g o g).
  const double* M(const double* c1) const { return c1; }
  const double* Zr(const double* c1) const { return c1 + k * S; }
  const double* M2(const double* c1) const { return c1 + k * S + S; }
  const double* ZWZ(const double* c2) const { return c2; }
  const double* ZR2Z(const double* c2) const { return c2 + S * (S + 1) / 2; }

 private:
  // The columns of A (n x m) times e_0, then times e_1, ...; returns the end of what was written at d.
  double* times(const double* A, int m, const double* E, double* d) const {
    const std::size_t N = n;
    for (int j = 0; j < S; ++j)
      for (int c = 0; c < m; ++c, d += N) {
        const double* a = A + c * N;
        const double* e = E + j * N;
        for (std::size_t i = 0; i < N; ++i) d[i] = a[i] * e[i];
      }
    return d;
  }
  std::vector<double> own1_, own2_;
};

}  // namespace plink4r
#endif
