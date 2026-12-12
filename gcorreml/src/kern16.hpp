// int16 storage of the kernels on the CPU path, the types and layout of PartitionPRS
// (ppr/src/gc/kern16.hpp, 2026-12-04). Every matrix kept and reused is int16 with float scales;
// products of two int16 matrices are int16 x int16 with float32 accumulation (i16.hpp).
//   SymI16:  a symmetric positive semi-definite k x k kernel F = D C D / Q16, d_l = sqrt(F_ll) (D = diag(d)), C int16
//            (|C| <= Q16: C is the correlation form of F), lower triangle packed by columns (column j holds rows
//            j..k-1 from offset j k - j (j - 1) / 2). One scale per row and column: entries of very different size
//            (large diagonal, small off-diagonal) keep their relative precision.
//   ColsI16: a k x n factor (F = G G'), column j = s_j q(:, j), column-major.
//   RowsI16: an r x c matrix row-major, row i = s_i q(i, :) (operands of int16 x int16 products, built per use).
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>
#include "i16.hpp"

namespace gcorreml {

using gcorreml::Q16;

struct SymI16 {
  int n = 0;
  std::vector<float> d;            // n
  std::vector<std::int16_t> q;     // n (n + 1) / 2, packed lower triangle by columns
  bool empty() const { return q.empty(); }
  static std::size_t off(int n, int j) { return static_cast<std::size_t>(j) * n - static_cast<std::size_t>(j) * (j - 1) / 2; }
  // from the diagonal and a function writing column j's lower part (rows j..n-1, n - j floats) into a buffer
  template <class ColFn>
  static SymI16 build(int n, const float* diag, ColFn col) {
    SymI16 m;
    m.n = n;
    m.d.resize(n);
    for (int l = 0; l < n; ++l) m.d[l] = diag[l] > 0 ? std::sqrt(diag[l]) : 0.0f;
    m.q.resize(static_cast<std::size_t>(n) * (n + 1) / 2);
    std::vector<float> buf(n);
    std::size_t t = 0;
    for (int j = 0; j < n; ++j) {
      col(j, buf.data());
      for (int l = j; l < n; ++l, ++t) {
        const float dd = m.d[l] * m.d[j];
        m.q[t] = dd > 0 ? gcorreml::q16(buf[l - j] / dd, (float)Q16) : 0;
      }
    }
    return m;
  }
  // value of column j's lower part at row l >= j (float)
  float at(std::size_t t, int l, int j) const { return d[l] * d[j] * static_cast<float>(q[t]) * (1.0f / Q16); }
  // the full symmetric C (n x n int16, column-major) and the scales: F(l, j) = d_l d_j C(l, j) / Q16
  void full_c(std::int16_t* C) const {
    std::size_t t = 0;
    for (int j = 0; j < n; ++j)
      for (int l = j; l < n; ++l, ++t) C[static_cast<std::size_t>(n) * j + l] = C[static_cast<std::size_t>(n) * l + j] = q[t];
  }
};

struct ColsI16 {
  int r = 0, c = 0;
  std::vector<float> s;            // c
  std::vector<std::int16_t> q;     // r c, column-major
  int cols() const { return c; }
  bool empty() const { return c == 0; }
  const std::int16_t* col(int j) const { return q.data() + static_cast<std::size_t>(r) * j; }
};

struct RowsI16 {
  int r = 0, c = 0;
  std::vector<float> s;            // r
  std::vector<std::int16_t> q;     // r c, row-major
  const std::int16_t* row(int i) const { return q.data() + static_cast<std::size_t>(c) * i; }
};

// a ColsI16 (k x n) as rows (requantised per row)
inline RowsI16 rows_of(const ColsI16& G) {
  RowsI16 R;
  R.r = G.r; R.c = G.c; R.s.resize(G.r); R.q.resize(static_cast<std::size_t>(G.r) * G.c);
  std::vector<float> buf(G.c);
  for (int i = 0; i < G.r; ++i) {
    for (int j = 0; j < G.c; ++j) buf[j] = G.s[j] * static_cast<float>(G.col(j)[i]);
    R.s[i] = gcorreml::quant16(buf.data(), G.c, R.q.data() + static_cast<std::size_t>(G.c) * i);
  }
  return R;
}

}  // namespace gcorreml
