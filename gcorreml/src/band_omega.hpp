// Bottom layer: the precision Omega of the Markov (maximum-determinant) completion of a chain's
// whitened LD. The panel stores, for consecutive blocks of one chromosome, Rt(i,i) = I and
// Rt(i,i+1) = H_{i,i+1}, Rt(i,i+2) = H_{i,i+2}; beyond two blocks nothing is stored. Filling the
// rest with zeros is not positive definite in general; the completion whose inverse is zero beyond
// the band (blocks two apart conditionally independent given the ones between) is, whenever every
// 3-block window is, and it reproduces every stored block exactly. Its precision is
//   Omega = sum_t embed(W_t^{-1}) - sum_t embed(O_t^{-1}),
// W_t = Rt on blocks (t, t+1, t+2), O_t = Rt on the overlap (t, t+1) of windows t-1 and t.
#ifndef GCORREML_BAND_OMEGA_HPP
#define GCORREML_BAND_OMEGA_HPP

#include <functional>
#include <string>
#include "band_chol.hpp"

namespace gcorreml {

// hblk(i, j), j = i+1 or i+2: the stored k_i x k_j block Rt(i,j) of the chain.
// ridge: added to the diagonal of every window before inversion (0 = the stored LD as is).
inline BandMat markov_precision(const std::vector<int>& k,
                                const std::function<MatrixXd(int, int)>& hblk, double ridge) {
  const int nb = static_cast<int>(k.size());
  BandMat Om;
  Om.resize(k);
  if (nb == 1) {
    Om.D[0] = MatrixXd::Identity(k[0], k[0]) / (1.0 + ridge);
    return Om;
  }
  std::vector<MatrixXd> H1(nb - 1), H2(std::max(nb - 2, 0));
  for (int i = 0; i + 1 < nb; ++i) H1[i] = hblk(i, i + 1);
  for (int i = 0; i + 2 < nb; ++i) H2[i] = hblk(i, i + 2);
  // dense window on blocks first..first+w-1, inverted; sign +1 adds, -1 subtracts into Om
  auto add_window = [&](int first, int w, double sign) {
    std::vector<int> o(w + 1, 0);
    for (int a = 0; a < w; ++a) o[a + 1] = o[a] + k[first + a];
    MatrixXd W = MatrixXd::Identity(o[w], o[w]) * (1.0 + ridge);
    for (int a = 0; a + 1 < w; ++a) {
      W.block(o[a], o[a + 1], k[first + a], k[first + a + 1]) = H1[first + a];
      W.block(o[a + 1], o[a], k[first + a + 1], k[first + a]) = H1[first + a].transpose();
    }
    if (w == 3) {
      W.block(o[0], o[2], k[first], k[first + 2]) = H2[first];
      W.block(o[2], o[0], k[first + 2], k[first]) = H2[first].transpose();
    }
    Eigen::LLT<MatrixXd> llt(W);
    if (llt.info() != Eigen::Success)
      throw std::runtime_error("LD window at chain position " + std::to_string(first) +
                               " is not positive definite");
    const MatrixXd Wi = llt.solve(MatrixXd::Identity(o[w], o[w]));
    for (int a = 0; a < w; ++a) {
      const int i = first + a;
      Om.D[i] += sign * Wi.block(o[a], o[a], k[i], k[i]);
      if (a + 1 < w) Om.L1[i] += sign * Wi.block(o[a + 1], o[a], k[i + 1], k[i]);
      if (a + 2 < w) Om.L2[i] += sign * Wi.block(o[a + 2], o[a], k[i + 2], k[i]);
    }
  };
  if (nb == 2) {
    add_window(0, 2, 1.0);
    return Om;
  }
  for (int t = 0; t + 2 < nb; ++t) add_window(t, 3, 1.0);
  for (int t = 1; t + 2 < nb; ++t) add_window(t, 2, -1.0);
  for (int i = 0; i < nb; ++i) Om.D[i] = 0.5 * (Om.D[i] + Om.D[i].transpose());
  return Om;
}

}  // namespace gcorreml
#endif
