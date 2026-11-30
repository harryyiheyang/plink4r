// H_<a>_<b>.bin reader: the cross-block LD factor of two blocks a < b of one chromosome (b - a = 1 or 2) of a plink4r
// panel (the file is named by R: .ld_cross_file). With F_t = U_t diag(sqrt(lambda_t)) of block t (eigen_bin.h), the
// panel LD between the two blocks is R_ab = F_a H F_b'. Layout:
//   int32 a; int32 b; int32 k_a; int32 k_b; float32 scale[k_b]; int16 H[k_a * k_b] (col-major, h = q * scale[col])
// Errors are thrown as std::runtime_error.
#ifndef PLINK4R_LD_CROSS_BIN_H
#define PLINK4R_LD_CROSS_BIN_H

#include <RcppEigen.h>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "eigen_bin.h"

namespace plink4r {

// H of blocks a < b, cut to its top-left k_a x k_b part: k_a, k_b = the eigenpairs kept of the two blocks
// (read_eigen_block with the same thresh keeps the leading pairs, so the cut is the matching submatrix). The header
// must name blocks a and b, and k_a, k_b must not exceed the stored sizes.
inline Eigen::MatrixXd read_cross_H(const std::string& path, int a, int b, int k_a, int k_b) {
  std::ifstream in(path.c_str(), std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open " + path);
  const std::uint64_t size = static_cast<std::uint64_t>(in.tellg());
  in.seekg(0);
  if (size < 16) throw std::runtime_error("short H file: " + path);
  int32_t hd[4] = {0, 0, 0, 0};
  read_n(in, hd, 4, path);
  const int32_t fa = hd[0], fb = hd[1], ka = hd[2], kb = hd[3];
  if (ka <= 0 || kb <= 0 || size != 16ull + 4ull * kb + 2ull * static_cast<std::uint64_t>(ka) * kb)
    throw std::runtime_error("bad H header (size mismatch): " + path);
  if (fa != a || fb != b)
    throw std::runtime_error("the header names blocks " + std::to_string(fa) + " and " + std::to_string(fb) +
                             ", expected " + std::to_string(a) + " and " + std::to_string(b) + ": " + path);
  if (k_a <= 0 || k_b <= 0 || k_a > ka || k_b > kb)
    throw std::runtime_error("H is " + std::to_string(ka) + " x " + std::to_string(kb) + ", the eigen blocks need " +
                             std::to_string(k_a) + " x " + std::to_string(k_b) + ": " + path);
  std::vector<float> scale(kb);
  read_n(in, scale.data(), scale.size(), path);
  std::vector<int16_t> q(static_cast<std::size_t>(ka) * k_b);  // the first k_b columns
  read_n(in, q.data(), q.size(), path);
  Eigen::MatrixXd H(k_a, k_b);
  for (int j = 0; j < k_b; ++j) {
    const double s = scale[j];
    for (int i = 0; i < k_a; ++i) H(i, j) = q[static_cast<std::size_t>(j) * ka + i] * s;
  }
  return H;
}

}  // namespace plink4r
#endif
