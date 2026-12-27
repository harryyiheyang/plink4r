// Whether the S coefficients of Z = [g, g e_1, ..., g e_{S-1}] can be told apart: used by both G x E streams
// (assoc_stream.cpp, gxe_kin_stream.cpp). They cannot when, e.g., no exposed sample carries the allele: then
// g (e - mean(e)) = -mean(e) g. In exact arithmetic A is singular; computed, its last pivot is a rounding error of
// either sign, so it is compared with the size of its column.
#ifndef PLINK4R_INTERACTION_RANK_H
#define PLINK4R_INTERACTION_RANK_H
#include <vector>

namespace plink4r {

// A: S x S, the information of Z given the covariates; zz: the S weighted sums of squares of the columns of Z before
// that adjustment. The j-th pivot of the Cholesky factorisation of A is what is left of zz[j] given the covariates
// and the columns before j; false when it is at most tol * zz[j] for some j.
inline bool interaction_identified(const double* A, const double* zz, int S, double tol) {
  std::vector<double> L(static_cast<std::size_t>(S) * S, 0.0);  // unit lower triangle; its diagonal holds the pivots
  for (int j = 0; j < S; ++j) {
    for (int l = 0; l <= j; ++l) {
      double a = A[j + l * S];
      for (int k = 0; k < l; ++k) a -= L[j + k * S] * L[l + k * S] * L[k + k * S];
      L[j + l * S] = l < j ? a / L[l + l * S] : a;
    }
    if (!(L[j + j * S] > tol * zz[j])) return false;
  }
  return true;
}

}  // namespace plink4r
#endif
