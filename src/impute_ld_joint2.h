// fill2: the LD of a working window over two panel blocks a < b of one chromosome (adjacent, or b = a + 2 with no
// working row in a + 1), as one factor that the one-block code takes unchanged (impute_kernel.h: build_impute_ld).
//
// With F_t = U_t diag(sqrt(lambda_t)) of block t and G_t = F_t on the working rows S_t of block t, the joint LD of
// the window S = (S_a, S_b) is
//   R_SS = G M G',  G = blockdiag(G_a, G_b),  M = [ I  H ; H'  I ]   (H = H_ab, k_a x k_b; ld_cross_bin.h).
// M is positive definite (checked when the panel was built). Its Cholesky factor is
//   L = [ I  0 ; H'  L22 ],  L22 L22' = I - H'H   (k_b x k_b, double),
// so R_SS = Gt Gt' with
//   Gt = G L = [ G_a      0       ]   rows S_a
//              [ G_b H'   G_b L22 ]   rows S_b          (|S| x K, K = k_a + k_b).
// joint_factor2 returns Gt as an EigenBlock J with lambda = 1, the one-block form R = U diag(lambda) U': la().build_C
// then takes Woodbury (K <= |S|) or the direct route (|S| < K), as for one block.
//
// The trap: build_C (la_kernel.cpp) takes a shortcut when the working rows are every row of the block (rows =
// 0 .. m - 1): C = U diag(lam / (lam + delta)) U', exact only for an orthonormal U. Gt is not orthonormal, so J carries
// one extra all-zero last row (J.m = |S| + 1) and is used with rows = 0 .. |S| - 1: the working rows are never the
// whole of J, the shortcut cannot fire, and the zero row is never read.
//
// The factor is computed in double and Gt is stored in float (as U is); the products G_b (.) go through la().sgemm_nn
// in column slices under OpenMP (ordinary Eigen in this translation unit runs on SSE2). Errors are thrown as
// std::runtime_error.
#ifndef PLINK4R_IMPUTE_LD_JOINT2_H
#define PLINK4R_IMPUTE_LD_JOINT2_H

#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "eigen_bin.h"
#include "la_dispatch.h"

namespace plink4r {
namespace jf2 {

// G_t = U_t[rows, ] diag(sqrt(lambda_t)), float (|rows| x k_t)
inline Eigen::MatrixXf rows_factor(const EigenBlock& E, const std::vector<int>& rows) {
  const int n = static_cast<int>(rows.size()), k = E.k;
  Eigen::MatrixXf G(n, k);
  for (int j = 0; j < k; ++j) {
    const float s = static_cast<float>(std::sqrt(std::max(0.0, static_cast<double>(E.lambda[j]))));
    for (int i = 0; i < n; ++i) G(i, j) = E.U(rows[i], j) * s;
  }
  return G;
}

// out (leading dimension ldo) = G W, G n x k, W k x nc; column c of W is zero above row c - off (W ends in a lower
// triangle that starts at column off), so a slice of columns from c0 on multiplies only rows max(0, c0 - off) .. k - 1.
inline void mul_slices(const Eigen::MatrixXf& G, const Eigen::MatrixXf& W, int off, float* out, int ldo, int T) {
  const int n = static_cast<int>(G.rows()), k = static_cast<int>(G.cols()), nc = static_cast<int>(W.cols());
  const auto sgemm = la().sgemm_nn;
  const int S = 64, ns = (nc + S - 1) / S;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
#endif
  for (int s = 0; s < ns; ++s) {
    const int c0 = s * S, w = std::min(S, nc - c0), r0 = std::max(0, c0 - off);
    sgemm(G.data() + static_cast<std::size_t>(r0) * n, n, k - r0, n, W.data() + static_cast<std::size_t>(c0) * k + r0,
          w, k, out + static_cast<std::size_t>(c0) * ldo, ldo);
  }
}

}  // namespace jf2

// A, B: the eigen blocks a < b (read with the same thresh); Hab: k_a x k_b (read_cross_H); rows_a, rows_b: the working
// rows of each block (0-based eigen rows, increasing, both non-empty). Returns J: rows 0 .. |S_a| - 1 = S_a, then S_b,
// then the zero guard row.
inline EigenBlock joint_factor2(const EigenBlock& A, const EigenBlock& B, const Eigen::MatrixXd& Hab,
                                const std::vector<int>& rows_a, const std::vector<int>& rows_b, int T) {
  const int ka = A.k, kb = B.k, na = static_cast<int>(rows_a.size()), nb = static_cast<int>(rows_b.size());
  if (Hab.rows() != ka || Hab.cols() != kb) throw std::runtime_error("H does not match the eigenpairs of the two blocks");
  if (na == 0 || nb == 0) throw std::runtime_error("fill2 needs working rows in both blocks");
  for (int r : rows_a) if (r < 0 || r >= A.m) throw std::runtime_error("rows out of range (first block)");
  for (int r : rows_b) if (r < 0 || r >= B.m) throw std::runtime_error("rows out of range (second block)");
  const int K = ka + kb, n = na + nb, ldo = n + 1;
  // L22: Cholesky of I - H'H in double; H'H by la().dgemm_tn in column slices
  Eigen::MatrixXd S(kb, kb);
  {
    const auto dgemm = la().dgemm_tn;
    const int W = 64, ns = (kb + W - 1) / W;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
#endif
    for (int s = 0; s < ns; ++s) {
      const int c0 = s * W, nc = std::min(W, kb - c0);
      dgemm(Hab.data(), ka, kb, ka, Hab.data() + static_cast<std::size_t>(c0) * ka, nc, ka,
            S.data() + static_cast<std::size_t>(c0) * kb, kb, 0);
    }
  }
  S *= -1.0;
  S.diagonal().array() += 1.0;
  Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt(S);  // in place: L22 in the lower triangle of S
  if (llt.info() != Eigen::Success) throw std::runtime_error("M not positive definite (Cholesky of I - H'H failed)");
  // W = [ H' | L22 ] (k_b x K, float; the strict upper triangle of L22 is 0)
  Eigen::MatrixXf Wb = Eigen::MatrixXf::Zero(kb, K);
  Wb.leftCols(ka) = Hab.transpose().cast<float>();
  for (int j = 0; j < kb; ++j)
    for (int i = j; i < kb; ++i) Wb(i, ka + j) = static_cast<float>(S(i, j));
  S.resize(0, 0);
  EigenBlock J;
  J.m = n + 1;  // + the all-zero guard row (see the top of the file)
  J.k = K;
  J.sum_lambda = K;
  J.lambda = Eigen::VectorXf::Ones(K);
  J.U = Eigen::MatrixXf::Zero(ldo, K);
  J.U.topLeftCorner(na, ka) = jf2::rows_factor(A, rows_a);
  {
    const Eigen::MatrixXf Gb = jf2::rows_factor(B, rows_b);
    jf2::mul_slices(Gb, Wb, ka, J.U.data() + na, ldo, T);  // rows S_b: [ G_b H' | G_b L22 ]
  }
  return J;
}

}  // namespace plink4r
#endif
