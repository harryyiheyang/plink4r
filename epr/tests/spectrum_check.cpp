// Checks of spectrum.hpp.
// (1) The closed-form Hilbert transform of the Epanechnikov kernel against the principal-value integral.
// (2) Low rank: Sigma = Q diag(l) Q' of rank r in dimension p, n draws, S = X'X/n. The formula on the r nonzero
//     sample eigenvalues with c = r/n against the truth u_i' Sigma u_i, and against using lambda_i itself.
// usage: spectrum_check [p=900] [r=300] [n=1200] [seed=1] [spread=100]
#include <Eigen/Dense>
#include <cmath>
#include <iostream>
#include <random>
#include "spectrum.hpp"

using Eigen::MatrixXd;
using Eigen::VectorXd;

int main(int argc, char** argv) {
  const int p = argc > 1 ? std::atoi(argv[1]) : 900, r = argc > 2 ? std::atoi(argv[2]) : 300;
  const int n = argc > 3 ? std::atoi(argv[3]) : 1200, seed = argc > 4 ? std::atoi(argv[4]) : 1;
  const double spread = argc > 5 ? std::atof(argv[5]) : 100.0;   // largest over smallest population eigenvalue
  const double pi = 3.14159265358979323846, s5 = std::sqrt(5.0);
  bool ok = true;

  // (1) Hk(x) = (1/pi) PV int k(t) / (t - x) dt, by the midpoint rule on a grid symmetric about x
  double worst = 0;
  for (double x : {-4.0, -1.3, 0.0, 0.7, 2.0, 3.5, 10.0}) {
    const int G = 2000000;
    const double L = 2 * s5 + std::abs(x), d = L / G;
    double v = 0;
    for (int g = 0; g < G; ++g) {
      const double u = (g + 0.5) * d;   // t = x + u and t = x - u
      v += (epr::epan_kernel(x + u) - epr::epan_kernel(x - u)) / u * d;
    }
    v /= pi;
    worst = std::max(worst, std::abs(v - epr::epan_hilbert(x)));
  }
  std::cout << "Hilbert transform of the kernel: largest difference from the integral " << worst << "\n";
  ok = ok && worst < 1e-5;
  // the closed form and the series agree where both are accurate, and the series keeps -1/(pi x) far away
  double wj = 0, wf = 0;
  for (double x : {8.0, 10.0, 12.0, 20.0})
    wj = std::max(wj, std::abs(epr::epan_hilbert(x, 1e300) / epr::epan_hilbert(x, 0.0) - 1.0));
  for (double x : {1e3, 1e5, 1e7, 1e9, -1e8})
    wf = std::max(wf, std::abs(epr::epan_hilbert(x) * pi * x + 1.0 + 1.0 / (x * x)));
  std::cout << "closed form against the series at |x| 8 to 20: largest relative difference " << wj
            << "; far away, largest error of Hk(x) pi x + 1 + 1/x^2: " << wf << "\n";
  ok = ok && wj < 1e-10 && wf < 1e-5;

  // (2) low-rank population
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> g(0.0, 1.0);
  MatrixXd A(p, r);
  for (int j = 0; j < r; ++j)
    for (int i = 0; i < p; ++i) A(i, j) = g(rng);
  const MatrixXd Q = Eigen::HouseholderQR<MatrixXd>(A).householderQ() * MatrixXd::Identity(p, r);
  VectorXd l(r);
  for (int j = 0; j < r; ++j) l[j] = 20.0 * std::pow(1.0 / spread, double(j) / (r - 1));   // 20 down to 20 / spread
  MatrixXd Z(n, r);
  for (int j = 0; j < r; ++j)
    for (int i = 0; i < n; ++i) Z(i, j) = g(rng) * std::sqrt(l[j]);
  const MatrixXd X = Z * Q.transpose();
  const MatrixXd S = X.transpose() * X / n;
  Eigen::SelfAdjointEigenSolver<MatrixXd> es(S);
  const MatrixXd Sigma = Q * l.asDiagonal() * Q.transpose();
  VectorXd lam(r), truth(r);
  for (int i = 0; i < r; ++i) {
    const int c = p - 1 - i;
    lam[i] = es.eigenvalues()[c];
    truth[i] = es.eigenvectors().col(c).dot(Sigma * es.eigenvectors().col(c));
  }
  const double zero_max = es.eigenvalues().head(p - r).cwiseAbs().maxCoeff();
  const epr::LwSpectrum s = epr::lw_spectrum(lam, n);
  const double e_f = ((s.delta - truth).array().abs() / truth.array()).mean();
  const double e_n = ((lam - truth).array().abs() / truth.array()).mean();
  const int t0 = r - r / 10;   // the smallest tenth
  const double e_ft = ((s.delta - truth).tail(r - t0).array().abs() / truth.tail(r - t0).array()).mean();
  const double e_nt = ((lam - truth).tail(r - t0).array().abs() / truth.tail(r - t0).array()).mean();
  std::cout << "p " << p << ", r " << r << ", n " << n << ", c = r/n " << s.c << "; largest of the p - r zero eigenvalues "
            << zero_max << "\n"
            << "mean relative error against u' Sigma u: formula " << e_f << ", lambda itself " << e_n << "\n"
            << "smallest tenth of the directions:        formula " << e_ft << ", lambda itself " << e_nt << "\n"
            << "truth / lambda in the smallest tenth: mean " << (truth.tail(r - t0).array() / lam.tail(r - t0).array()).mean()
            << "; formula's rho there: mean " << (s.delta.tail(r - t0).array() / lam.tail(r - t0).array()).mean() << "\n"
            << "largest tenth: truth / lambda from " << (truth.head(r / 10).array() / lam.head(r / 10).array()).minCoeff()
            << " to " << (truth.head(r / 10).array() / lam.head(r / 10).array()).maxCoeff() << "; formula's rho from "
            << (s.delta.head(r / 10).array() / lam.head(r / 10).array()).minCoeff() << " to "
            << (s.delta.head(r / 10).array() / lam.head(r / 10).array()).maxCoeff() << "\n";
  // the formula beats lambda itself, and in the smallest tenth it recovers at least three quarters of the mean shift
  const double mt = (truth.tail(r - t0).array() / lam.tail(r - t0).array()).mean();
  const double mf = (s.delta.tail(r - t0).array() / lam.tail(r - t0).array()).mean();
  ok = ok && e_f < e_n && e_ft < e_nt && std::abs(mf - mt) < 0.25 * std::abs(mt - 1.0);
  std::cout << (ok ? "all checks passed\n" : "CHECK FAILED\n");
  return ok ? 0 : 1;
}
