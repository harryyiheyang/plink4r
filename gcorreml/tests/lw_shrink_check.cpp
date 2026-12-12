// Unit check of src/lw_shrink.hpp: (1) the closed-form Hilbert transform of the Epanechnikov KDE against a brute-force principal
// value integral on a fine grid; (2) dd/dc against central differences; (3) on a simulated sample covariance (p = 300, n = 1500,
// true spectrum 0.5 / 1 / 4), the shrunk eigenvalues against the oracle u_i' Sigma u_i, compared with the sample eigenvalues.
// usage: lw_shrink_check   (exit 0 on PASS)
#include <Eigen/Dense>
#include <algorithm>
#include <iostream>
#include <random>
#include "../src/lw_shrink.hpp"

using namespace gcorreml;

int main() {
  bool ok = true;
  // (1) Hilbert transform: KDE over 40 centres, evaluated at the centres
  std::vector<double> cen;
  std::mt19937_64 rng(7);
  std::gamma_distribution<double> ga(2.0, 0.5);
  for (int i = 0; i < 40; ++i) cen.push_back(0.05 + ga(rng));
  const int p = static_cast<int>(cen.size());
  const double npan = 2000.0;
  LwBlock b = lw_prepare(cen, p, npan);
  const double h = std::pow(npan, -1.0 / 3.0);
  auto fx = [&](double x) {
    double s = 0;
    for (double c : cen) s += lw_kernel((x - c) / (c * h)) / (c * h);
    return s / p;
  };
  double lo = 1e9, hi = -1e9;
  for (double c : cen) { lo = std::min(lo, c - std::sqrt(5.0) * c * h); hi = std::max(hi, c + std::sqrt(5.0) * c * h); }
  double maxerr = 0, maxhf = 0;
  for (int t = 0; t < p; ++t) {
    const double x = cen[t], fxx = fx(x);
    const int G = 400000;
    const double dt = (hi - lo) / G;
    double s = 0;
    for (int g = 0; g < G; ++g) {  // midpoint rule on (f(t) - f(x)) / (t - x), then the f(x) log term
      const double tt = lo + (g + 0.5) * dt;
      s += (fx(tt) - fxx) / (tt - x) * dt;
    }
    const double hfn = (s + fxx * std::log((hi - x) / (x - lo))) / M_PI;
    maxerr = std::max(maxerr, std::abs(hfn - b.hf[t]));
    maxhf = std::max(maxhf, std::abs(b.hf[t]));
  }
  std::cout << "(1) Hilbert transform: max |closed form - numerical| " << maxerr << " (max |Hf| " << maxhf << ")\n";
  ok = ok && maxerr < 1e-3 * maxhf;
  // (2) derivative in c
  std::vector<double> d0, dd, dp, dm;
  const double c = 0.3, e = 1e-6;
  lw_shrunk(b, c, d0, &dd);
  lw_shrunk(b, c + e, dp);
  lw_shrunk(b, c - e, dm);
  double derr = 0, dmax = 0;
  for (int t = 0; t < p; ++t) { derr = std::max(derr, std::abs((dp[t] - dm[t]) / (2 * e) - dd[t])); dmax = std::max(dmax, std::abs(dd[t])); }
  std::cout << "(2) dd/dc: max |analytic - central difference| " << derr << " (max |dd/dc| " << dmax << ")\n";
  ok = ok && derr < 1e-5 * std::max(1.0, dmax);
  // (3) oracle on a simulated sample covariance
  const int P = 300, N = 1500;
  Eigen::VectorXd tru(P);
  for (int i = 0; i < P; ++i) tru[i] = i < P / 2 ? 0.5 : (i < 5 * P / 6 ? 1.0 : 4.0);
  std::normal_distribution<double> nd(0, 1);
  Eigen::MatrixXd X(N, P);
  for (int i = 0; i < N; ++i) for (int j = 0; j < P; ++j) X(i, j) = std::sqrt(tru[j]) * nd(rng);
  const Eigen::MatrixXd S = X.transpose() * X / N;
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(S);
  const Eigen::VectorXd lam = es.eigenvalues();
  const Eigen::MatrixXd U = es.eigenvectors();
  std::vector<double> lv(lam.data(), lam.data() + P);
  LwBlock sb = lw_prepare(lv, P, static_cast<double>(N));
  std::vector<double> ds;
  lw_shrunk(sb, static_cast<double>(P) / N, ds);
  double mse_s = 0, mse_d = 0;
  for (int i = 0; i < P; ++i) {
    const double orc = U.col(i).dot(tru.asDiagonal() * U.col(i));
    mse_s += (lam[i] - orc) * (lam[i] - orc);
    mse_d += (ds[i] - orc) * (ds[i] - orc);
  }
  std::cout << "(3) oracle u'Sigma u: MSE of sample eigenvalues " << mse_s / P << ", of shrunk eigenvalues " << mse_d / P
            << " (smallest sample " << lam.minCoeff() << " -> shrunk " << *std::min_element(ds.begin(), ds.end()) << ")\n";
  ok = ok && mse_d < 0.5 * mse_s;
  std::cout << (ok ? "PASS" : "FAIL") << "\n";
  return ok ? 0 : 1;
}
