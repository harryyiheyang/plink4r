// Bottom layer: Y = Lam^{1/2} U' (k x m) of one LD block kept as 16-bit integers, the eigen.bin payload.
// Y(c, j) = f_c q[j + m c], f_c = sqrt(lambda_c) scale_c, q int16 stored by eigenvector (as on disk).
// Resident memory is 2 bytes per entry; a caller expands one block at a time into its own float
// (or double) workspace.
#ifndef GCORREML_Y16_HPP
#define GCORREML_Y16_HPP

#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <vector>

namespace gcorreml {

struct Y16 {
  int k = 0, m = 0;
  std::vector<std::int16_t> q;  // m * k, eigenvector c contiguous: q[j + m c]
  std::vector<float> f;         // k: sqrt(lambda_c) * scale_c

  // Y into a k x m float workspace (resized when needed).
  void to_float(Eigen::MatrixXf& Y) const {
    Y.resize(k, m);
    for (int j = 0; j < m; ++j)
      for (int c = 0; c < k; ++c) Y(c, j) = f[c] * static_cast<float>(q[static_cast<std::size_t>(c) * m + j]);
  }
  Eigen::MatrixXd to_double() const {
    Eigen::MatrixXd Y(k, m);
    for (int j = 0; j < m; ++j)
      for (int c = 0; c < k; ++c)
        Y(c, j) = static_cast<double>(f[c]) * q[static_cast<std::size_t>(c) * m + j];
    return Y;
  }
  // Quantize a k x m matrix, one scale per row (max |row| -> qmax).
  static Y16 from(const Eigen::MatrixXd& Y, int qmax = 32767) {
    Y16 y;
    y.k = static_cast<int>(Y.rows());
    y.m = static_cast<int>(Y.cols());
    y.q.resize(static_cast<std::size_t>(y.k) * y.m);
    y.f.resize(y.k);
    for (int c = 0; c < y.k; ++c) {
      const double mx = Y.row(c).cwiseAbs().maxCoeff();
      const double s = mx > 0 ? mx / qmax : 1.0;
      y.f[c] = static_cast<float>(s);
      for (int j = 0; j < y.m; ++j)
        y.q[static_cast<std::size_t>(c) * y.m + j] = static_cast<std::int16_t>(std::lround(Y(c, j) / s));
    }
    return y;
  }
};

}  // namespace gcorreml
#endif
