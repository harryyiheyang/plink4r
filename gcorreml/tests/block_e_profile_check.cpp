// Check of src/gpu/block_e_profile.cuh on the host: a mock pass with diagonal blocks,
//   V_b = diag(g lambda_l + e_b D_l + tau2 / lambda_l),  parameters theta = (g, e, tau2), D_l = 1,
// where the device scales D by e_b / e. Exact ll, score and average information per block. Data are drawn with
// block-specific true intercepts; the profile's e_b must equal the per-block MLE (golden-section on ll_b), and the
// component must be restored. Build: make block_e_profile_check (no GPU, no MPI).
#include <cmath>
#include <iostream>
#include <random>
#include "../src/gpu/block_e_profile.cuh"

using namespace gcorreml;
using Eigen::VectorXd;

struct MockPass {
  std::vector<VectorXd> lam, w;
  std::vector<std::vector<float>> D;  // the intercept's component per block
  void set_diag(int, const std::vector<std::vector<float>>& d) { D = d; }
  double ll_at(int b, const VectorXd& th, double emult) const {
    double ll = 0;
    for (int l = 0; l < lam[b].size(); ++l) {
      const double v = th[0] * lam[b][l] + th[1] * emult + th[2] / lam[b][l];
      ll += -0.5 * (std::log(v) + w[b][l] * w[b][l] / v);
    }
    return ll;
  }
  void pass(const VectorXd& th, const std::vector<char>*, std::vector<detail::AddTerms>& out) {
    const int B = static_cast<int>(lam.size());
    out.resize(B);
    for (int b = 0; b < B; ++b) {
      detail::AddTerms& r = out[b];
      r.sc = VectorXd::Zero(3); r.I = Eigen::MatrixXd::Zero(3, 3); r.ll = 0;
      for (int l = 0; l < lam[b].size(); ++l) {
        const double c[3] = {lam[b][l], D[b][l], 1.0 / lam[b][l]};
        const double v = th[0] * c[0] + th[1] * c[1] + th[2] * c[2], t = w[b][l] / v;
        r.ll += -0.5 * (std::log(v) + w[b][l] * t);
        for (int x = 0; x < 3; ++x) {
          r.sc[x] += -0.5 * (c[x] / v - t * c[x] * t);
          for (int y = 0; y < 3; ++y) r.I(x, y) += 0.5 * (c[x] * t) * (c[y] * t) / v;
        }
      }
    }
  }
};

int main() {
  std::mt19937_64 rng(7);
  const int B = 60;
  MockPass mp;
  VectorXd th(3);
  th << 0.02, 1.5, 0.01;
  std::vector<double> etrue(B);
  std::gamma_distribution<double> ga(8.0, 1.5 / 8.0);
  std::normal_distribution<double> nz;
  for (int b = 0; b < B; ++b) {
    const int k = 100 + 40 * (b % 20);
    VectorXd lam(k), w(k);
    for (int l = 0; l < k; ++l) lam[l] = 200.0 * std::pow(0.97, l) + 0.05;
    etrue[b] = ga(rng);
    for (int l = 0; l < k; ++l) w[l] = std::sqrt(th[0] * lam[l] + etrue[b] + th[2] / lam[l]) * nz(rng);
    mp.lam.push_back(lam); mp.w.push_back(w);
    mp.D.push_back(std::vector<float>(k, 1.0f));
  }
  const auto base = mp.D;
  std::vector<int> idx(B);
  for (int b = 0; b < B; ++b) idx[b] = b;
  BlockEOpts o;
  o.passes = 12;
  const BlockEProfile pr = block_e_profile(mp, th, 1, 0, base, idx, B, o);
  double maxd = 0, maxll = 0;
  for (int b = 0; b < B; ++b) {  // per-block MLE of e_b by golden section on ll_b(e_b) (emult = e_b / e)
    double lo = 1e-3, hi = 20, g = (std::sqrt(5.0) - 1) / 2;
    for (int it = 0; it < 200; ++it) {
      const double a = hi - g * (hi - lo), c = lo + g * (hi - lo);
      if (mp.ll_at(b, th, a / th[1]) > mp.ll_at(b, th, c / th[1])) hi = c; else lo = a;
    }
    const double eh = 0.5 * (lo + hi);
    maxd = std::max(maxd, std::fabs(eh - pr.e[b]) / pr.se[b]);
    maxll = std::max(maxll, mp.ll_at(b, th, eh / th[1]) - pr.ll[b]);
  }
  bool restored = mp.D == base;
  std::cout << "passes " << pr.passes << "; max |e_b - MLE| / SE " << maxd << "; max ll gap " << maxll
            << "; component restored " << restored << "\n";
  const bool ok = maxd < 1e-2 && maxll < 1e-5 && restored;
  std::cout << (ok ? "PASS" : "FAIL") << "\n";
  return ok ? 0 : 1;
}
