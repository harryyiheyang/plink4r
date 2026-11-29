// Build: g++ -O3 -fopenmp -I<eigen3> -I../../src kernel_check.cpp -o kernel_check
// Run:   ./kernel_check M B R        (joint vs unstratified, 3 traits)
//        ./kernel_check M B 1 indep  (independent traits, fixed lambda: joint == univariate)
// Standalone checks of src/sldsc_kernel.h on data simulated from the model itself (SNPs independent).
#include <cstdio>
#include <random>
#include "sldsc_kernel.h"
using namespace plink4r::sldsc;
int main(int argc, char** argv) {
  const int M = atoi(argv[1]), B = atoi(argv[2]), R = atoi(argv[3]), T = 3, C = 4; const bool indep = argc > 4;
  std::mt19937 rng(7); std::normal_distribution<double> nd; std::uniform_real_distribution<double> ud(0, 1);
  // LD scores: base L0 in [1, 300]; annotation 1 enriched in LOW-LD SNPs (fraction decreasing in L0), 2-3 noise
  Mat Lm(M, C);
  for (int j = 0; j < M; ++j) {
    double l0 = 1 + 299 * std::pow(ud(rng), 2); Lm(j, 0) = l0;
    Lm(j, 1) = l0 * 0.4 * std::exp(-l0 / 60) * (0.5 + ud(rng));
    Lm(j, 2) = l0 * 0.2 * ud(rng); Lm(j, 3) = l0 * 0.05 * ud(rng);
  }
  const double Mref = 1e6;
  Vec acov(C); acov << Mref, 0.1 * Mref, 0.1 * Mref, 0.025 * Mref;
  // true per-annotation T x T matrices (tau per SNP); totals = sum_c Tc acov_c
  std::vector<Mat> Tc(C, Mat::Zero(T, T));
  Mat base(T, T); base << 0.20, 0.06, 0.03, 0.06, 0.30, 0.10, 0.03, 0.10, 0.25;   // total from base column
  Mat Aint(T, T); Aint << 1.02, 0.15, 0.05, 0.15, 1.05, 0.20, 0.05, 0.20, 1.00;   // intercepts (ecov off-diagonal)
  Mat enr(T, T);  enr << 0.40, 0.25, -0.10, 0.25, 0.30, 0.05, -0.10, 0.05, 0.20;  // annotation 1 contribution
  if (indep) { base = Mat(base.diagonal().asDiagonal()); enr = Mat(enr.diagonal().asDiagonal()); Aint = Mat(Aint.diagonal().asDiagonal()); }
  Tc[0] = base / Mref; Tc[1] = enr / acov[1];
  Mat truth = Mat::Zero(T, T); for (int c = 0; c < C; ++c) truth += Tc[c] * acov[c];
  const double Nn = 5e4;
  Input in; in.L = Lm; in.Z.resize(M, T); in.N = Vec::Constant(T, Nn); in.acov = acov; in.M_ref = Mref;
  for (int b = 0; b <= B; ++b) in.start.push_back(static_cast<int>((long)b * M / B));
  Control ct; if (indep) { ct.n_reweight = 0; ct.lambda = 1e-3; } for (int g = 0; g < 40; ++g) ct.grid.push_back(std::pow(10.0, -8 + 10.0 * g / 39)); ct.threads = 4;
  Pairs pr(T); const int P = pr.P();
  // replicate loop: stratified (C=4) vs unstratified (base only)
  Mat est_s(R, P), est_u(R, P), int_s(R, P), int_u(R, P), se_s(R, P), ise_s(R, P);
  double maxdiff_univ = 0;
  for (int r = 0; r < R; ++r) {
    for (int j = 0; j < M; ++j) {
      Mat S = Aint; for (int c = 0; c < C; ++c) S += Nn * Tc[c] * Lm(j, c);
      Eigen::LLT<Mat> ll(S); Vec e(T); for (int t = 0; t < T; ++t) e[t] = nd(rng);
      in.Z.row(j) = (ll.matrixL() * e).transpose();
    }
    Result a = fit_joint(in, ct);
    Input iu = in; iu.L = in.L.leftCols(1); iu.acov = in.acov.head(1);
    Result u = fit_joint(iu, ct);
    for (int p = 0; p < P; ++p) { est_s(r, p) = a.total[p]; est_u(r, p) = u.total[p]; int_s(r, p) = a.coef(0, p);
      int_u(r, p) = u.coef(0, p); se_s(r, p) = a.total_se[p]; ise_s(r, p) = a.se(0, p); }
    if (r == 0) {  // diagonal pair of the joint fit vs the univariate fit of that trait
      for (int t = 0; t < T; ++t) { Input i1 = in; i1.Z = in.Z.col(t); i1.N = in.N.segment(t,1); Result o = fit_joint(i1, ct);
        int pd = 0; for (int a2 = 0; a2 < t; ++a2) pd += T - a2;
        maxdiff_univ = std::max(maxdiff_univ, (o.coef.col(0) - a.coef.col(pd)).cwiseAbs().maxCoeff() / a.coef.col(pd).cwiseAbs().maxCoeff()); }
      printf("lambda %.2e (unstrat %.2e)\n", a.lambda, u.lambda);
    }
  }
  printf("M=%d B=%d R=%d; joint diag pair vs univariate fit, max rel diff %.2e\n", M, B, R, maxdiff_univ);
  printf("pair  truth_tot  strat_mean strat_sd mean_jkse | unstrat_mean unstrat_sd || truth_int strat_int_mean sd jkse | unstrat_int_mean sd\n");
  for (int p = 0; p < P; ++p) { int s = pr.s[p], t = pr.t[p];
    auto mean = [&](const Mat& X){ return X.col(p).mean(); };
    auto sd = [&](const Mat& X){ double m = X.col(p).mean(); return std::sqrt((X.col(p).array() - m).square().sum() / (R - 1)); };
    printf("%d%d  %8.4f  %8.4f %8.4f %8.4f | %8.4f %8.4f || %6.3f  %8.4f %8.4f %8.4f | %8.4f %8.4f\n", s, t, truth(s, t),
      mean(est_s), sd(est_s), mean(se_s), mean(est_u), sd(est_u), Aint(s, t), mean(int_s), sd(int_s), mean(ise_s), mean(int_u), sd(int_u)); }
  // MSE of ecov (off-diagonal intercepts) and gcov
  double mi_s = 0, mi_u = 0, mg_s = 0, mg_u = 0; int np = 0;
  for (int p = 0; p < P; ++p) { if (pr.s[p] == pr.t[p]) continue; ++np; double ti = Aint(pr.s[p], pr.t[p]), tg = truth(pr.s[p], pr.t[p]);
    mi_s += (int_s.col(p).array() - ti).square().mean(); mi_u += (int_u.col(p).array() - ti).square().mean();
    mg_s += (est_s.col(p).array() - tg).square().mean(); mg_u += (est_u.col(p).array() - tg).square().mean(); }
  printf("MSE ecov: stratified %.3e  unstratified %.3e ; MSE gcov: stratified %.3e  unstratified %.3e\n", mi_s/np, mi_u/np, mg_s/np, mg_u/np);
}
