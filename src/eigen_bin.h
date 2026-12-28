// eigen.bin reader (the file of a block is named by R: .ld_block_file). Two layouts, told apart by file size:
//  SBayesRC : int32 m; int32 k; float32 sumLambda; float32 thresh; float32 lam[k]; float32 U[m*k] (col-major)
//  plink4r  : int32 m; int32 k; float64 sumLambda; float32 thresh; float64 lam[k]; float32 scale[k]; int16 U[m*k] (col-major, u = q*scale)
#ifndef PLINK4R_EIGEN_BIN_H
#define PLINK4R_EIGEN_BIN_H

#include <RcppEigen.h>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace plink4r {

struct EigenBlock {
  int m = 0, k = 0;
  double sum_lambda = 0;
  float file_thresh = 0;
  Eigen::VectorXf lambda;
  Eigen::MatrixXf U;
};

template <typename T>
inline void read_n(std::ifstream& in, T* dst, std::size_t n, const std::string& path) {
  in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(sizeof(T) * n));
  if (!in) throw std::runtime_error("short read: " + path);
}

// m and the stored k from the first 8 bytes of an eigen.bin (0, 0 if unreadable).
inline void eigen_block_size(const std::string& path, int& m, int& k) {
  m = 0; k = 0;
  std::ifstream in(path.c_str(), std::ios::binary);
  int32_t h[2] = {0, 0};
  if (in.read(reinterpret_cast<char*>(h), sizeof(h))) { m = h[0]; k = h[1]; }
}

// What an eigen.bin holds before U. k = the eigenpairs kept under thresh (thresh <= 0: every stored one; otherwise the
// smallest k reaching thresh * sum_lambda), lambda theirs; p4r = the plink4r layout, whose scale is of every stored column.
struct EigenHeader {
  int m = 0, k = 0;
  bool p4r = false;
  double sum_lambda = 0;
  float file_thresh = 0;
  Eigen::VectorXf lambda;
  std::vector<float> scale;
};

// Opens path into `in` and reads its header; `in` is then at U.
inline EigenHeader read_eigen_header(std::ifstream& in, const std::string& path, double thresh) {
  in.open(path.c_str(), std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open " + path);
  const std::uint64_t size = static_cast<std::uint64_t>(in.tellg());
  in.seekg(0);
  int32_t m = 0, kf = 0;
  read_n(in, &m, 1, path);
  read_n(in, &kf, 1, path);
  if (m <= 0 || kf <= 0 || kf > m) throw std::runtime_error("bad dimensions: " + path);
  const std::uint64_t sz_sbrc = 16ull + 4ull * kf + 4ull * m * kf;
  const std::uint64_t sz_p4r = 20ull + 12ull * kf + 2ull * m * kf;
  EigenHeader b;
  b.m = m;
  std::vector<double> lam(kf);
  if (size == sz_p4r) {
    b.p4r = true;
    read_n(in, &b.sum_lambda, 1, path);
    read_n(in, &b.file_thresh, 1, path);
    read_n(in, lam.data(), kf, path);
    b.scale.resize(kf);
    read_n(in, b.scale.data(), kf, path);
  } else if (size == sz_sbrc) {
    float s = 0;
    read_n(in, &s, 1, path);
    b.sum_lambda = s;
    read_n(in, &b.file_thresh, 1, path);
    std::vector<float> lf(kf);
    read_n(in, lf.data(), kf, path);
    for (int j = 0; j < kf; ++j) lam[j] = lf[j];
  } else {
    throw std::runtime_error("unknown eigen.bin layout (size mismatch): " + path);
  }
  b.k = kf;
  if (thresh > 0) {
    if (thresh > b.file_thresh + 1e-6) throw std::runtime_error("thresh exceeds the file cutoff: " + path);
    double cum = 0;
    for (int j = 0; j < kf; ++j) {
      cum += lam[j];
      if (cum >= thresh * b.sum_lambda) { b.k = j + 1; break; }
    }
  }
  b.lambda.resize(b.k);
  for (int j = 0; j < b.k; ++j) b.lambda[j] = static_cast<float>(lam[j]);
  return b;
}

// The block with U as float, from either layout.
inline EigenBlock read_eigen_block(const std::string& path, double thresh) {
  std::ifstream in;
  EigenHeader h = read_eigen_header(in, path, thresh);
  EigenBlock b;
  b.m = h.m; b.k = h.k; b.sum_lambda = h.sum_lambda; b.file_thresh = h.file_thresh;
  b.lambda.swap(h.lambda);
  b.U.resize(b.m, b.k);
  if (h.p4r) {
    std::vector<int16_t> q(static_cast<std::size_t>(b.m) * b.k);
    read_n(in, q.data(), q.size(), path);
    for (int j = 0; j < b.k; ++j)
      for (int i = 0; i < b.m; ++i) b.U(i, j) = q[static_cast<std::size_t>(j) * b.m + i] * h.scale[j];
  } else {
    read_n(in, b.U.data(), static_cast<std::size_t>(b.m) * b.k, path);
  }
  return b;
}

// A block of the plink4r layout as stored: U kept as its int16 q (m x k, column-major, u = q * scale), no float U.
struct EigenBlockQ16 {
  int m = 0, k = 0;
  double sum_lambda = 0;
  float file_thresh = 0;
  Eigen::VectorXf lambda;
  Eigen::VectorXf scale;        // scale[j] of the kept columns
  std::vector<std::int16_t> q;  // m x k, column-major
};

// The block as stored: the plink4r layout only (the SBayesRC layout is an error), q and scale kept as read.
inline EigenBlockQ16 read_eigen_block_q16(const std::string& path, double thresh) {
  std::ifstream in;
  EigenHeader h = read_eigen_header(in, path, thresh);
  if (!h.p4r) throw std::runtime_error("not the plink4r int16 eigen.bin layout: " + path);
  EigenBlockQ16 b;
  b.m = h.m; b.k = h.k; b.sum_lambda = h.sum_lambda; b.file_thresh = h.file_thresh;
  b.lambda.swap(h.lambda);
  b.scale = Eigen::Map<const Eigen::VectorXf>(h.scale.data(), b.k);
  b.q.resize(static_cast<std::size_t>(b.m) * b.k);
  read_n(in, b.q.data(), b.q.size(), path);
  return b;
}

}  // namespace plink4r
#endif
