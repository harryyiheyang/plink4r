// Bottom layer: LAPACK symmetric eigendecomposition + small symmetric-matrix helpers.
#ifndef GCORREML_LINALG_HPP
#define GCORREML_LINALG_HPP

#include <Eigen/Dense>
#include <algorithm>
#include <stdexcept>
#include <vector>

extern "C" {
void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda, double* w,
             double* work, const int* lwork, int* iwork, const int* liwork, int* info);
void ssyevd_(const char* jobz, const char* uplo, const int* n, float* a, const int* lda, float* w,
             float* work, const int* lwork, int* iwork, const int* liwork, int* info);
void spotrf_(const char* uplo, const int* n, float* a, const int* lda, int* info);
int strsm_(const char* side, const char* uplo, const char* transa, const char* diag, const int* m, const int* n,
            const float* alpha, const float* a, const int* lda, float* b, const int* ldb);
int ssyrk_(const char* uplo, const char* trans, const int* n, const int* k, const float* alpha, const float* a,
            const int* lda, const float* beta, float* c, const int* ldc);
void openblas_set_num_threads(int) __attribute__((weak));
}

namespace gcorreml {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using Eigen::MatrixXf;
using Eigen::VectorXf;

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

// The same in FP32.
inline void eigh_inplace(MatrixXf& A, VectorXf& w) {
  const int n = static_cast<int>(A.rows());
  w.resize(n);
  int info = 0, lwork = -1, liwork = -1;
  float wq = 0; int iq = 0;
  ssyevd_("V", "L", &n, A.data(), &n, w.data(), &wq, &lwork, &iq, &liwork, &info);
  lwork = static_cast<int>(wq); liwork = iq;
  std::vector<float> work(lwork); std::vector<int> iwork(liwork);
  ssyevd_("V", "L", &n, A.data(), &n, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
  if (info != 0) throw std::runtime_error("ssyevd failed, info=" + std::to_string(info));
}

// BLAS threads. Every program starts with BLAS serial (the loops over blocks, chains and traits are the parallel
// level); a function whose outer loop is shorter than the threads it has raises BLAS to the rest
// (fit_flat_full.hpp). blas_max: the most threads OpenBLAS was built for (cluster OpenBLAS: MAX_THREADS = 20).
inline void set_blas_threads(int n, int blas_max = 20) {
  if (openblas_set_num_threads) openblas_set_num_threads(std::max(1, std::min(n, blas_max)));
}
namespace detail {
inline const bool blas_serial_at_start = (set_blas_threads(1), true);
}  // namespace detail

// In place: S (n x n, symmetric) -> its lower Cholesky factor L (upper triangle zeroed), LAPACK spotrf.
// jitter: numerical fallback when the factorization fails, jitter * mean diagonal added, x10 each retry.
inline void potrf_lower(MatrixXf& S, double jitter) {
  const int n = static_cast<int>(S.rows());
  if (n == 0) return;
  const MatrixXf S0 = S;
  const float md = std::abs(S0.diagonal().mean());
  float eps = static_cast<float>(jitter) * (md > 0 ? md : 1.f);
  for (int info = 1; info != 0;) {
    spotrf_("L", &n, S.data(), &n, &info);
    if (info != 0) {
      S = S0;
      S.diagonal().array() += eps;
      eps *= 10.f;
    }
  }
  S.triangularView<Eigen::StrictlyUpper>().setZero();
}

// B <- op(L)^{-1} B (L lower, n x n; B n x r). trans: L' instead of L.
inline void trsm_left_lower(const MatrixXf& L, MatrixXf& B, bool trans) {
  const int n = static_cast<int>(L.rows()), r = static_cast<int>(B.cols());
  if (n == 0 || r == 0) return;
  const float one = 1.f;
  strsm_("L", "L", trans ? "T" : "N", "N", &n, &r, &one, L.data(), &n, B.data(), &n);
}

// C <- beta C + alpha A' A (lower triangle of C updated; A k x n).
inline void syrk_lower_t(const MatrixXf& A, MatrixXf& C, float alpha, float beta) {
  const int n = static_cast<int>(A.cols()), k = static_cast<int>(A.rows());
  if (n == 0 || k == 0) return;
  ssyrk_("L", "T", &n, &k, &alpha, A.data(), &k, &beta, C.data(), &n);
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
