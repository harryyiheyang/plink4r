// fill3: the LD of a working window over three consecutive panel blocks a < b < c of one chromosome, as one factor
// that the one-block code takes unchanged (impute_kernel.h: build_impute_ld).
//
// With F_t = U_t diag(sqrt(lambda_t)) of block t and G_t = F_t on the working rows S_t of block t, the joint LD of
// the window S = (S_a, S_b, S_c) is
//   R_SS = G M G',  G = blockdiag(G_a, G_b, G_c),  M = [ I  H_ab  H_ac ; H_ab'  I  H_bc ; H_ac'  H_bc'  I ]
// (H_xy: k_x x k_y; ld_cross_bin.h). M is positive definite for every 3 consecutive blocks (checked when the panel
// was built). With L = the dense Cholesky factor of M (K x K, double, K = k_a + k_b + k_c; L11 = I), R_SS = Gt Gt' with
//   Gt = G L = [ G_a              0              0           ]   rows S_a
//              [ G_b L21          G_b L22        0           ]   rows S_b
//              [ G_c L31          G_c L32        G_c L33     ]   rows S_c
// (the zero upper block triangle is not multiplied). joint_factor3 returns Gt as an EigenBlock J with lambda = 1, the
// one-block form R = U diag(lambda) U': la().build_C then takes Woodbury (K <= |S|) or the direct route (|S| < K), as
// for one block.
//
// The trap: build_C (la_kernel.cpp) takes a shortcut when the working rows are every row of the block (rows =
// 0 .. m - 1): C = U diag(lam / (lam + delta)) U', exact only for an orthonormal U. Gt is not orthonormal, so J carries
// one extra all-zero last row (J.m = |S| + 1) and is used with rows = 0 .. |S| - 1: the working rows are never the
// whole of J, the shortcut cannot fire, and the zero row is never read.
//
// The factor is computed in double and Gt is stored in float (as U is); the products G_t (.) go through la().sgemm_nn
// in column slices under OpenMP (ordinary Eigen in this translation unit runs on SSE2). Errors are thrown as
// std::runtime_error.
#ifndef PLINK4R_IMPUTE_LD_JOINT3_H
#define PLINK4R_IMPUTE_LD_JOINT3_H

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
namespace jf3 {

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

// Rows r0 .. r0 + k - 1 of the lower triangle of L, columns 0 .. r0 + k - 1, as float (the strict upper part of the
// diagonal block is 0).
inline Eigen::MatrixXf lower_rows(const Eigen::MatrixXd& L, int r0, int k) {
  const int nc = r0 + k;
  Eigen::MatrixXf W(k, nc);
  for (int j = 0; j < nc; ++j)
    for (int i = 0; i < k; ++i) W(i, j) = r0 + i >= j ? static_cast<float>(L(r0 + i, j)) : 0.0f;
  return W;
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

}  // namespace jf3

// A, B, C: the eigen blocks a < b < c (read with the same thresh); Hab (k_a x k_b), Hac (k_a x k_c), Hbc (k_b x k_c)
// (read_cross_H); rows_a, rows_b, rows_c: the working rows of each block (0-based eigen rows, increasing, all
// non-empty). Returns J: rows S_a, then S_b, then S_c, then the zero guard row.
inline EigenBlock joint_factor3(const EigenBlock& A, const EigenBlock& B, const EigenBlock& C, const Eigen::MatrixXd& Hab,
                                const Eigen::MatrixXd& Hac, const Eigen::MatrixXd& Hbc, const std::vector<int>& rows_a,
                                const std::vector<int>& rows_b, const std::vector<int>& rows_c, int T) {
  const int ka = A.k, kb = B.k, kc = C.k;
  const int na = static_cast<int>(rows_a.size()), nb = static_cast<int>(rows_b.size()), nc = static_cast<int>(rows_c.size());
  if (Hab.rows() != ka || Hab.cols() != kb || Hac.rows() != ka || Hac.cols() != kc || Hbc.rows() != kb || Hbc.cols() != kc)
    throw std::runtime_error("H does not match the eigenpairs of the three blocks");
  if (na == 0 || nb == 0 || nc == 0) throw std::runtime_error("fill3 needs working rows in all three blocks");
  for (int r : rows_a) if (r < 0 || r >= A.m) throw std::runtime_error("rows out of range (first block)");
  for (int r : rows_b) if (r < 0 || r >= B.m) throw std::runtime_error("rows out of range (second block)");
  for (int r : rows_c) if (r < 0 || r >= C.m) throw std::runtime_error("rows out of range (third block)");
  const int K = ka + kb + kc, n = na + nb + nc, ldo = n + 1;
  Eigen::MatrixXf Wb, Wc;
  {
    // M: identity diagonal blocks and the H' below them (the lower triangle is what the Cholesky reads); dense LLT in place
    Eigen::MatrixXd M = Eigen::MatrixXd::Identity(K, K);
    M.block(ka, 0, kb, ka) = Hab.transpose();
    M.block(ka + kb, 0, kc, ka) = Hac.transpose();
    M.block(ka + kb, ka, kc, kb) = Hbc.transpose();
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt(M);
    if (llt.info() != Eigen::Success) throw std::runtime_error("M not positive definite (Cholesky of the joint M failed)");
    Wb = jf3::lower_rows(M, ka, kb);       // [ L21 L22 ]
    Wc = jf3::lower_rows(M, ka + kb, kc);  // [ L31 L32 L33 ]
  }
  EigenBlock J;
  J.m = n + 1;  // + the all-zero guard row (see the top of the file)
  J.k = K;
  J.sum_lambda = K;
  J.lambda = Eigen::VectorXf::Ones(K);
  J.U = Eigen::MatrixXf::Zero(ldo, K);
  J.U.topLeftCorner(na, ka) = jf3::rows_factor(A, rows_a);
  {
    const Eigen::MatrixXf Gb = jf3::rows_factor(B, rows_b);
    jf3::mul_slices(Gb, Wb, ka, J.U.data() + na, ldo, T);
  }
  {
    const Eigen::MatrixXf Gc = jf3::rows_factor(C, rows_c);
    jf3::mul_slices(Gc, Wc, ka + kb, J.U.data() + na + nb, ldo, T);
  }
  return J;
}

}  // namespace plink4r
#endif
