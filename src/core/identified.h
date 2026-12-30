// Which columns can be estimated: the one rule for aliased covariates and for the NA of a variant.
#ifndef PLINK4R_IDENTIFIED_H
#define PLINK4R_IDENTIFIED_H
#include <cmath>
#include <cstddef>
#include <vector>

namespace plink4r {

constexpr double kKappaMax = 1e4;  // see ill_conditioned()

// A column is a linear combination of others when they leave at most tol of its sum of squares zz. In exact arithmetic
// they leave 0; computed, a rounding error of either sign.
inline bool aliased(double left, double zz, double tol) { return !(left > tol * zz); }

// left = zz - (what the covariates explain) lost so much to the subtraction that it is better computed from the column
// itself after its projection.
inline bool ill_conditioned(double left, double zz) { return !(left > zz / kKappaMax); }

// The columns of Z (0-based) that are not a linear combination of earlier ones, from G = Z'Z (p x p, column-major,
// leading dimension ld): what is left of a column is its pivot in the Cholesky factorisation over the columns kept.
// zz: when G is what a projection left of columns whose sums of squares were zz (nullptr: it is not). The rounding errors
// of G are then in proportion to zz, and those of the pivot of column j to (sum_a |c_a| sqrt(zz_a))^2, with c the
// combination z_j - sum_a c_a z_a that it is the square of: the pivot is held against that. (Held against zz_j, the
// errors pass when an earlier pivot is small and c large, e.g. three carriers and four columns.)
inline std::vector<int> independent_columns(const double* G, int ld, int p, const double* zz, double tol) {
  std::vector<int> keep;
  std::vector<double> L(static_cast<std::size_t>(p) * p, 0.0), v(p), c(p);
  for (int j = 0; j < p; ++j) {
    const int m = static_cast<int>(keep.size());
    const double* g = G + static_cast<std::size_t>(j) * ld;
    double d = g[j];
    for (int a = 0; a < m; ++a) {
      double s = g[keep[a]];
      for (int b = 0; b < a; ++b) s -= L[a + static_cast<std::size_t>(b) * p] * v[b];
      v[a] = s / L[a + static_cast<std::size_t>(a) * p];
      d -= v[a] * v[a];
    }
    double whole = g[j];
    if (zz) {
      double root = std::sqrt(zz[j]);
      for (int a = m - 1; a >= 0; --a) {  // c = L^-T v
        double s = v[a];
        for (int b = a + 1; b < m; ++b) s -= L[b + static_cast<std::size_t>(a) * p] * c[b];
        c[a] = s / L[a + static_cast<std::size_t>(a) * p];
        root += std::fabs(c[a]) * std::sqrt(zz[keep[a]]);
      }
      whole = root * root;
    }
    if (aliased(d, whole, tol)) continue;
    for (int a = 0; a < m; ++a) L[m + static_cast<std::size_t>(a) * p] = v[a];
    L[m + static_cast<std::size_t>(m) * p] = std::sqrt(d);
    keep.push_back(j);
  }
  return keep;
}

// Z = [g, g e_1, ..., g e_{S-1}], A (S x S) its information given the covariates, zz the S weighted sums of squares of
// its columns before that. Returns how many leading columns are identified: 0 when g is a combination of the
// covariates; j < S when column j is one of them and the columns before it (e.g. no exposed sample carries the allele:
// g (e - mean(e)) = -mean(e) g).
inline int identified_columns(const double* A, const double* zz, int S, double tol) {
  if (aliased(A[0], zz[0], tol)) return 0;
  if (S == 1) return 1;
  const std::vector<int> keep = independent_columns(A, S, S, zz, tol);
  int j = 1;
  while (j < static_cast<int>(keep.size()) && keep[j] == j) ++j;
  return j;
}

}  // namespace plink4r
#endif
