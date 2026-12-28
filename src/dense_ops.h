// The smallest pieces of the scans' algebra on column-major doubles.
#ifndef PLINK4R_DENSE_OPS_H
#define PLINK4R_DENSE_OPS_H
#include <cstddef>
#include <utility>

namespace plink4r {

inline double dot(const double* a, const double* b, int len) {
  double s = 0.0;
  for (int i = 0; i < len; ++i) s += a[i] * b[i];
  return s;
}

// z -= V m, V n x k.
inline void subtract_combination(double* z, const double* V, const double* m, int n, int k) {
  for (int c = 0; c < k; ++c) {
    const double mc = m[c];
    const double* v = V + static_cast<std::size_t>(c) * n;
    for (int i = 0; i < n; ++i) z[i] -= v[i] * mc;
  }
}

// out = diag(s) X, X n x p.
inline void scale_rows(const double* X, const double* s, std::size_t n, int p, double* out) {
  for (int c = 0; c < p; ++c)
    for (std::size_t i = 0; i < n; ++i) out[c * n + i] = s[i] * X[c * n + i];
}

// A (S x S) = Z' diag(w) Z, Z n x S; w: nullptr for 1.
inline void weighted_cross(const double* Z, const double* w, int n, int S, double* A) {
  for (int j = 0; j < S; ++j)
    for (int l = j; l < S; ++l) {
      const double* a = Z + static_cast<std::size_t>(j) * n;
      const double* b = Z + static_cast<std::size_t>(l) * n;
      double s = 0.0;
      for (int i = 0; i < n; ++i) s += (w ? w[i] : 1.0) * a[i] * b[i];
      A[j + l * S] = A[l + j * S] = s;
    }
}

// Place of the pair (j, l) among the S (S + 1) / 2 pairs j <= l.
inline int pair_index(int S, int j, int l) {
  if (j > l) std::swap(j, l);
  return j * S - j * (j - 1) / 2 + (l - j);
}

}  // namespace plink4r
#endif
