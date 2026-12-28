// Which coefficients of a variant can be estimated: the one rule of every scan for NA.
#ifndef PLINK4R_IDENTIFIED_H
#define PLINK4R_IDENTIFIED_H
#include <vector>

namespace plink4r {

// A column is a linear combination of others when they leave at most tol of its sum of squares zz. In exact arithmetic
// they leave 0; computed, a rounding error of either sign.
inline bool aliased(double left, double zz, double tol) { return !(left > tol * zz); }

// Z = [g, g e_1, ..., g e_{S-1}], A (S x S) its information given the covariates, zz the S weighted sums of squares of
// its columns before that. Returns how many leading columns are identified: 0 when g is a combination of the
// covariates; j < S when column j is one of them and the columns before it (e.g. no exposed sample carries the allele:
// g (e - mean(e)) = -mean(e) g). What is left of column j is the j-th pivot of the Cholesky factorisation of A.
inline int identified_columns(const double* A, const double* zz, int S, double tol) {
  if (aliased(A[0], zz[0], tol)) return 0;
  if (S == 1) return 1;
  std::vector<double> L(static_cast<std::size_t>(S) * S, 0.0);  // unit lower triangle; its diagonal holds the pivots
  for (int j = 0; j < S; ++j) {
    for (int l = 0; l <= j; ++l) {
      double a = A[j + l * S];
      for (int k = 0; k < l; ++k) a -= L[j + k * S] * L[l + k * S] * L[k + k * S];
      L[j + l * S] = l < j ? a / L[l + l * S] : a;
    }
    if (aliased(L[j + j * S], zz[j], tol)) return j;
  }
  return S;
}

}  // namespace plink4r
#endif
