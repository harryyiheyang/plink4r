// Bottom layer: storage in 16 bits, FP16 with one power-of-two scale per block [PI's call: "全部用你说的FP16计算，
// FP32累加，尽量降低内存"]: Mat16 (one block) and Factor16, the Markov factor Phi of Omega (band_omega.hpp).
// Blocks are expanded to FP32 where they are used (factorizations, products, GPU upload).
#ifndef GCORREML_BAND16_HPP
#define GCORREML_BAND16_HPP

#include <Eigen/Dense>
#include <cmath>
#include <vector>
#include "band_omega.hpp"

namespace gcorreml {

struct Mat16 {
  int rows = 0, cols = 0;
  float inv_scale = 1.f;            // value = h / scale
  std::vector<Eigen::half> h;       // rows * cols, column-major
  // largest |entry| is mapped near 2^f16_exp (FP16 max 65504, smallest normal 6.1e-5)
  static Mat16 from(const MatrixXf& M, int f16_exp = 14) {
    Mat16 m;
    m.rows = static_cast<int>(M.rows());
    m.cols = static_cast<int>(M.cols());
    const float mx = M.size() ? M.cwiseAbs().maxCoeff() : 0.f;
    const float s = mx > 0 ? std::ldexp(1.0f, f16_exp - static_cast<int>(std::ceil(std::log2(mx)))) : 1.f;
    m.inv_scale = 1.f / s;
    m.h.resize(M.size());
    for (Eigen::Index t = 0; t < M.size(); ++t) m.h[t] = Eigen::half(M.data()[t] * s);
    return m;
  }
  MatrixXf to_float() const {
    MatrixXf M(rows, cols);
    for (std::size_t t = 0; t < h.size(); ++t) M.data()[t] = static_cast<float>(h[t]) * inv_scale;
    return M;
  }
};

// A symmetric n x n matrix in 16 bits, its lower triangle only, packed by columns [PI: "批准下三角"]: column j holds
// rows j..n-1 from offset j n - j (j - 1) / 2; n (n + 1) / 2 entries, half of a Mat16.
struct Sym16 {
  int n = 0;
  float inv_scale = 1.f;            // value = h / scale
  std::vector<Eigen::half> h;
  bool empty() const { return h.empty(); }
  static std::size_t off(int n, int j) {
    return static_cast<std::size_t>(j) * n - static_cast<std::size_t>(j) * (j - 1) / 2;
  }
  // from the lower triangle of M; largest |entry| mapped near 2^f16_exp (as Mat16)
  static Sym16 from(const MatrixXf& M, int f16_exp = 14) {
    Sym16 m;
    m.n = static_cast<int>(M.rows());
    float mx = 0.f;
    for (int j = 0; j < m.n; ++j) mx = std::max(mx, M.col(j).tail(m.n - j).cwiseAbs().maxCoeff());
    const float s = mx > 0 ? std::ldexp(1.0f, f16_exp - static_cast<int>(std::ceil(std::log2(mx)))) : 1.f;
    m.inv_scale = 1.f / s;
    m.h.resize(static_cast<std::size_t>(m.n) * (m.n + 1) / 2);
    std::size_t t = 0;
    for (int j = 0; j < m.n; ++j)
      for (int i = j; i < m.n; ++i) m.h[t++] = Eigen::half(M(i, j) * s);
    return m;
  }
};

// The Markov factor Phi of Omega (band_omega.hpp) in 16 bits; Omega = Phi' Phi stays positive semi-definite.
struct Factor16 {
  std::vector<int> k, off;
  std::vector<Mat16> P0, P1, P2;   // as BandFactor; P1[0], P2[0], P2[1] empty
  double logdet_completion = 0;
  int n() const { return static_cast<int>(k.size()); }
  int dim() const { return off.back(); }
  static Factor16 from(const BandFactor& F) {
    Factor16 f;
    f.k = F.k;
    f.off = F.off;
    f.logdet_completion = F.logdet_completion;
    for (int t = 0; t < F.n(); ++t) {
      f.P0.push_back(Mat16::from(F.P0[t]));
      f.P1.push_back(Mat16::from(F.P1[t]));
      f.P2.push_back(Mat16::from(F.P2[t]));
    }
    return f;
  }
  BandFactor to_float() const {
    BandFactor F;
    F.k = k;
    F.off = off;
    F.logdet_completion = logdet_completion;
    for (int t = 0; t < n(); ++t) {
      F.P0.push_back(P0[t].to_float());
      F.P1.push_back(P1[t].to_float());
      F.P2.push_back(P2[t].to_float());
    }
    return F;
  }
  BandMat omega() const { return to_float().omega(); }
};

// Omega X = Phi' (Phi X) from the 16-bit factor.
inline MatrixXf band_symv(const Factor16& F16, const MatrixXf& X) { return factor_symv(F16.to_float(), X); }

}  // namespace gcorreml
#endif
