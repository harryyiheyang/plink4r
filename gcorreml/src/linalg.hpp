// Bottom layer: LAPACK symmetric eigendecomposition + small symmetric-matrix helpers.
#ifndef GCORREML_LINALG_HPP
#define GCORREML_LINALG_HPP

#include <Eigen/Dense>
#include <stdexcept>
#include <vector>

extern "C" {
void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda, double* w,
             double* work, const int* lwork, int* iwork, const int* liwork, int* info);
}

namespace gcorreml {

using Eigen::MatrixXd;
using Eigen::VectorXd;

// In place: A (n x n, symmetric, column-major) -> eigenvectors in A, eigenvalues ascending in w.
inline void eigh_inplace(MatrixXd& A, VectorXd& w) {
  const int n = static_cast<int>(A.rows());
  w.resize(n);
  int info = 0, lwork = -1, liwork = -1;
  double wq = 0; int iq = 0;
  dsyevd_("V", "L", &n, A.data(), &n, w.data(), &wq, &lwork, &iq, &liwork, &info);
  lwork = static_cast<int>(wq); liwork = iq;
  std::vector<double> work(lwork); std::vector<int> iwork(liwork);
  dsyevd_("V", "L", &n, A.data(), &n, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
  if (info != 0) throw std::runtime_error("dsyevd failed, info=" + std::to_string(info));
}

// vech indexing of a T x T symmetric matrix: p = T(T+1)/2 pairs (k >= l), diagonal first within column order.
struct Vech {
  int T, p;
  std::vector<int> ki, li;        // row, col of each vech entry (ki >= li)
  explicit Vech(int T_) : T(T_), p(T_ * (T_ + 1) / 2) {
    for (int l = 0; l < T; ++l)
      for (int k = l; k < T; ++k) { ki.push_back(k); li.push_back(l); }
  }
  MatrixXd unpack(const double* th) const {
    MatrixXd M = MatrixXd::Zero(T, T);
    for (int a = 0; a < p; ++a) { M(ki[a], li[a]) = th[a]; M(li[a], ki[a]) = th[a]; }
    return M;
  }
  void pack(const MatrixXd& M, double* th) const {
    for (int a = 0; a < p; ++a) th[a] = M(ki[a], li[a]);
  }
};

}  // namespace gcorreml
#endif
