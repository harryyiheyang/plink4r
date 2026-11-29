// Bottom layer: block<N>.eigen.bin reader, both layouts, told apart by file size.
//  SBayesRC : int32 m; int32 k; float32 sumLambda; float32 thresh; float32 lam[k]; float32 U[k][m]
//             (each eigenvector contiguous)
//  plink4r  : int32 m; int32 k; float64 sumLambda; float32 thresh; float64 lam[k]; float32 scale[k];
//             int16 U[m*k] (column-major, u = q * scale)
#ifndef GCORREML_EIGEN_BIN_HPP
#define GCORREML_EIGEN_BIN_HPP

#include <Eigen/Dense>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gcorreml {

struct EigenBlock {
  int m = 0, k = 0;
  Eigen::VectorXd lam;   // descending, length k
  Eigen::MatrixXd U;     // m x k
};

template <typename T>
static void read_n(std::ifstream& in, T* dst, std::size_t n, const std::string& path) {
  in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(sizeof(T) * n));
  if (!in) throw std::runtime_error("short read: " + path);
}

// thresh <= 0 keeps every stored eigenpair; otherwise the smallest k whose lambda sum reaches
// thresh * sumLambda.
inline EigenBlock read_eigen_block(const std::string& path, double thresh) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open " + path);
  const std::uint64_t size = static_cast<std::uint64_t>(in.tellg());
  in.seekg(0);
  std::int32_t m = 0, kf = 0;
  read_n(in, &m, 1, path);
  read_n(in, &kf, 1, path);
  if (m <= 0 || kf <= 0 || kf > m) throw std::runtime_error("bad dimensions: " + path);
  const std::uint64_t sz_sbrc = 16ull + 4ull * kf + 4ull * (std::uint64_t)m * kf;
  const std::uint64_t sz_p4r = 20ull + 12ull * kf + 2ull * (std::uint64_t)m * kf;
  EigenBlock b;
  b.m = m;
  std::vector<double> lam(kf);
  double sum_lambda = 0;
  bool p4r;
  std::vector<float> scale;
  if (size == sz_p4r) {
    p4r = true;
    float ft = 0;
    read_n(in, &sum_lambda, 1, path);
    read_n(in, &ft, 1, path);
    read_n(in, lam.data(), kf, path);
    scale.resize(kf);
    read_n(in, scale.data(), kf, path);
  } else if (size == sz_sbrc) {
    p4r = false;
    float s = 0, ft = 0;
    read_n(in, &s, 1, path);
    read_n(in, &ft, 1, path);
    sum_lambda = s;
    std::vector<float> lf(kf);
    read_n(in, lf.data(), kf, path);
    for (int j = 0; j < kf; ++j) lam[j] = lf[j];
  } else {
    throw std::runtime_error("unknown eigen.bin layout (size mismatch): " + path);
  }
  int k = kf;
  if (thresh > 0) {
    double cum = 0;
    for (int j = 0; j < kf; ++j) {
      cum += lam[j];
      if (cum >= thresh * sum_lambda) { k = j + 1; break; }
    }
  }
  b.k = k;
  b.lam.resize(k);
  for (int j = 0; j < k; ++j) b.lam[j] = lam[j];
  b.U.resize(m, k);
  if (p4r) {
    std::vector<std::int16_t> q(static_cast<std::size_t>(m) * k);
    read_n(in, q.data(), q.size(), path);
    for (int j = 0; j < k; ++j)
      for (int i = 0; i < m; ++i)
        b.U(i, j) = static_cast<double>(q[static_cast<std::size_t>(j) * m + i]) * scale[j];
  } else {
    std::vector<float> uf(static_cast<std::size_t>(m) * k);
    read_n(in, uf.data(), uf.size(), path);   // eigenvector j contiguous: U[j][m]
    for (int j = 0; j < k; ++j)
      for (int i = 0; i < m; ++i)
        b.U(i, j) = uf[static_cast<std::size_t>(j) * m + i];
  }
  return b;
}

}  // namespace gcorreml
#endif
