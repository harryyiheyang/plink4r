// Bottom layer: block<N>.eigen.bin reader, both layouts, told apart by file size. The eigenvectors are
// kept in 16 bits (Y16) [PI's call: "尽量降低内存"]; no double copy of U is made.
//  SBayesRC : int32 m; int32 k; float32 sumLambda; float32 thresh; float32 lam[k]; float32 U[k][m]
//             (each eigenvector contiguous)
//  plink4r  : int32 m; int32 k; float64 sumLambda; float32 thresh; float64 lam[k]; float32 scale[k];
//             int16 U[m*k] (column-major, u = q * scale)
#ifndef GCORREML_EIGEN_BIN_HPP
#define GCORREML_EIGEN_BIN_HPP

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "y16.hpp"

namespace gcorreml {

template <typename T>
static void read_n(std::ifstream& in, T* dst, std::size_t n, const std::string& path) {
  in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(sizeof(T) * n));
  if (!in) throw std::runtime_error("short read: " + path);
}

// Header of one eigen.bin: dimensions, eigenvalues (the k kept), scales (plink4r layout) and the
// stream positioned at the eigenvectors. thresh <= 0 keeps every stored eigenpair; otherwise the
// smallest k whose lambda sum reaches thresh * sumLambda.
struct EigenHead {
  int m = 0, k = 0, kf = 0;
  bool p4r = false;
  double sum_lambda = 0;      // the trace of the block's LD (all eigenvalues, stored or not)
  std::vector<double> lam;    // k
  std::vector<float> scale;   // kf (plink4r layout only)
};

inline EigenHead read_eigen_head(std::ifstream& in, const std::string& path, double thresh) {
  const std::uint64_t size = static_cast<std::uint64_t>(in.tellg());
  in.seekg(0);
  std::int32_t m = 0, kf = 0;
  read_n(in, &m, 1, path);
  read_n(in, &kf, 1, path);
  if (m <= 0 || kf <= 0 || kf > m) throw std::runtime_error("bad dimensions: " + path);
  const std::uint64_t sz_sbrc = 16ull + 4ull * kf + 4ull * (std::uint64_t)m * kf;
  const std::uint64_t sz_p4r = 20ull + 12ull * kf + 2ull * (std::uint64_t)m * kf;
  EigenHead h;
  h.m = m;
  h.kf = kf;
  std::vector<double> lam(kf);
  double sum_lambda = 0;
  if (size == sz_p4r) {
    h.p4r = true;
    float ft = 0;
    read_n(in, &sum_lambda, 1, path);
    read_n(in, &ft, 1, path);
    read_n(in, lam.data(), kf, path);
    h.scale.resize(kf);
    read_n(in, h.scale.data(), kf, path);
  } else if (size == sz_sbrc) {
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
  h.k = k;
  h.sum_lambda = sum_lambda;
  h.lam.assign(lam.begin(), lam.begin() + k);
  return h;
}

// One block with Y = Lam^{1/2} U' kept in 16 bits (y16.hpp). The plink4r payload is taken as stored;
// the SBayesRC float payload is quantized with one scale per eigenvector (max |u| -> qmax).
struct EigenBlock16 {
  int m = 0, k = 0;
  double sum_lambda = 0; // the trace of the block's LD
  Eigen::VectorXd lam;   // k
  Y16 Y;
};

inline EigenBlock16 read_eigen_block16(const std::string& path, double thresh, int qmax = 32767) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open " + path);
  const EigenHead h = read_eigen_head(in, path, thresh);
  const int m = h.m, k = h.k;
  EigenBlock16 b;
  b.m = m;
  b.k = k;
  b.sum_lambda = h.sum_lambda;
  b.lam = Eigen::Map<const Eigen::VectorXd>(h.lam.data(), k);
  b.Y.m = m;
  b.Y.k = k;
  b.Y.q.resize(static_cast<std::size_t>(m) * k);
  b.Y.f.resize(k);
  if (h.p4r) {
    read_n(in, b.Y.q.data(), b.Y.q.size(), path);   // the leading k eigenvectors
    for (int c = 0; c < k; ++c) b.Y.f[c] = static_cast<float>(std::sqrt(h.lam[c]) * h.scale[c]);
  } else {
    std::vector<float> uf(m);
    for (int c = 0; c < k; ++c) {
      read_n(in, uf.data(), uf.size(), path);
      float mx = 0;
      for (float x : uf) mx = std::max(mx, std::abs(x));
      const double s = mx > 0 ? mx / qmax : 1.0;
      for (int j = 0; j < m; ++j)
        b.Y.q[static_cast<std::size_t>(c) * m + j] = static_cast<std::int16_t>(std::lround(uf[j] / s));
      b.Y.f[c] = static_cast<float>(std::sqrt(h.lam[c]) * s);
    }
  }
  return b;
}

// Y Z (k x T) for Z (m x T), Y = Lam^{1/2} U' of the 16-bit block; sums in double.
inline Eigen::MatrixXd mul16(const EigenBlock16& b, const Eigen::MatrixXd& Z) {
  const int m = b.m, k = b.k, T = static_cast<int>(Z.cols());
  Eigen::MatrixXd R(k, T);
  for (int c = 0; c < k; ++c) {
    const std::int16_t* qc = b.Y.q.data() + static_cast<std::size_t>(c) * m;
    for (int t = 0; t < T; ++t) {
      const double* zt = Z.data() + static_cast<std::size_t>(t) * m;
      double s = 0;
      for (int j = 0; j < m; ++j) s += qc[j] * zt[j];
      R(c, t) = static_cast<double>(b.Y.f[c]) * s;
    }
  }
  return R;
}

// Y' V (m x T) for V (k x T); sums in double.
inline Eigen::MatrixXd mul16t(const EigenBlock16& b, const Eigen::MatrixXd& V) {
  const int m = b.m, k = b.k, T = static_cast<int>(V.cols());
  Eigen::MatrixXd R = Eigen::MatrixXd::Zero(m, T);
  for (int t = 0; t < T; ++t) {
    double* rt = R.data() + static_cast<std::size_t>(t) * m;
    for (int c = 0; c < k; ++c) {
      const std::int16_t* qc = b.Y.q.data() + static_cast<std::size_t>(c) * m;
      const double a = static_cast<double>(b.Y.f[c]) * V(c, t);
      for (int j = 0; j < m; ++j) rt[j] += a * qc[j];
    }
  }
  return R;
}

// Whitened projections w = Lam^{-1/2} U' Z = Lam^{-1} Y Z (k x T).
inline Eigen::MatrixXd project16(const EigenBlock16& b, const Eigen::MatrixXd& Z) {
  Eigen::MatrixXd w = mul16(b, Z);
  for (int c = 0; c < b.k; ++c) w.row(c) /= b.lam[c];
  return w;
}

}  // namespace gcorreml
#endif
