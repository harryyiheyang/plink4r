// Bottom layer: H_<i>_<j>.bin reader (off-diagonal blocks of the whitened LD, plink4r reduced panel).
//  int32 i; int32 j; int32 k_i; int32 k_j; float32 scale[k_j]; int16 Q[k_i * k_j] (column-major),
//  H(r, c) = Q[c * k_i + r] * scale[c].
// H_ij = Lam_i^{-1/2} U_i' R_ij U_j Lam_j^{-1/2}: the cross-covariance of the whitened projections
// w_i = Lam_i^{-1/2} U_i' z_i and w_j under the null. Rows/columns follow the eigen order of the two
// blocks (descending eigenvalue), so a block read with fewer eigenpairs keeps the leading ones.
#ifndef GCORREML_HBLOCK_BIN_HPP
#define GCORREML_HBLOCK_BIN_HPP

#include <Eigen/Dense>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <vector>

namespace gcorreml {

// Leading ki x kj corner of H_<i>_<j>.bin, kept as stored: int16 with one scale per column.
struct H16 {
  int ki = 0, kj = 0;
  std::vector<std::int16_t> q;  // ki * kj, column-major
  std::vector<float> scale;     // kj
  Eigen::MatrixXf to_float() const {
    Eigen::MatrixXf H(ki, kj);
    for (int c = 0; c < kj; ++c)
      for (int r = 0; r < ki; ++r) H(r, c) = static_cast<float>(q[static_cast<std::size_t>(c) * ki + r]) * scale[c];
    return H;
  }
};

inline H16 read_h16(const std::string& path, int i, int j, int ki, int kj) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open " + path);
  const std::uint64_t size = static_cast<std::uint64_t>(in.tellg());
  in.seekg(0);
  std::int32_t hd[4];
  in.read(reinterpret_cast<char*>(hd), sizeof(hd));
  if (!in) throw std::runtime_error("short read: " + path);
  const std::int32_t fi = hd[0], fj = hd[1], Ki = hd[2], Kj = hd[3];
  if (fi != i || fj != j) throw std::runtime_error("block ids in " + path + " do not match its name");
  if (Ki <= 0 || Kj <= 0 || ki > Ki || kj > Kj)
    throw std::runtime_error("bad dimensions in " + path);
  if (size != 16ull + 4ull * Kj + 2ull * static_cast<std::uint64_t>(Ki) * Kj)
    throw std::runtime_error("unknown H layout (size mismatch): " + path);
  H16 h;
  h.ki = ki;
  h.kj = kj;
  std::vector<float> scale(Kj);
  in.read(reinterpret_cast<char*>(scale.data()), 4 * static_cast<std::streamsize>(Kj));
  h.scale.assign(scale.begin(), scale.begin() + kj);
  h.q.resize(static_cast<std::size_t>(ki) * kj);
  std::vector<std::int16_t> col(Ki);
  for (int c = 0; c < kj; ++c) {
    in.read(reinterpret_cast<char*>(col.data()), 2 * static_cast<std::streamsize>(Ki));
    if (!in) throw std::runtime_error("short read: " + path);
    std::copy(col.begin(), col.begin() + ki, h.q.begin() + static_cast<std::size_t>(c) * ki);
  }
  return h;
}

}  // namespace gcorreml
#endif
