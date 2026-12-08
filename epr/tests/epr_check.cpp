// Unit check of epr_terms (one synthetic block): (1) at nu = 0 it returns gcorreml's add_terms; (2) at nu > 0 its
// log-likelihood, score and average information agree with a direct double-precision computation of
// V = P K P + e_t P from the float kernels (score also against finite differences of that log-likelihood).
#include <iostream>
#include <random>
#include "epr_terms.hpp"

using namespace gcorreml;

int main() {
  std::mt19937 rng(7);
  std::normal_distribution<double> nd;
  std::uniform_real_distribution<double> ud;
  const int m = 400, n_ref = 300, K = 3;
  // an LD matrix from a random reference sample with local correlation
  MatrixXd X(n_ref, m);
  for (int i = 0; i < n_ref; ++i) {
    double prev = nd(rng);
    for (int j = 0; j < m; ++j) { prev = 0.9 * prev + std::sqrt(1 - 0.81) * nd(rng); X(i, j) = prev + 0.3 * nd(rng); }
  }
  for (int j = 0; j < m; ++j) { X.col(j).array() -= X.col(j).mean(); X.col(j) /= X.col(j).norm(); }
  MatrixXd R = X.transpose() * X;
  VectorXd ev;
  eigh_inplace(R, ev);  // ascending
  const double trace = ev.cwiseMax(0.0).sum();
  int k = 0;
  double cum = 0;
  for (int c = m - 1; c >= 0; --c) { cum += ev[c]; ++k; if (cum >= 0.995 * trace) break; }
  VectorXd lam(k);
  MatrixXd Y(k, m);
  for (int c = 0; c < k; ++c) { lam[c] = ev[m - 1 - c]; Y.row(c) = std::sqrt(lam[c]) * R.col(m - 1 - c).transpose(); }
  // annotations: sparse (factor kernel), dense binary, dense continuous
  MatrixXd A = MatrixXd::Zero(m, K);
  for (int j = 0; j < m; ++j) { A(j, 0) = ud(rng) < 0.05; A(j, 1) = ud(rng) < 0.4; A(j, 2) = ud(rng) < 0.5 ? ud(rng) : 0.0; }
  AddBlock ab;
  ab.Y = Y16::from(Y);
  ab.idx.resize(K); ab.val.resize(K);
  for (int j = 0; j < m; ++j)
    for (int c = 0; c < K; ++c) if (A(j, c) > 0) { ab.idx[c].push_back(j); ab.val[c].push_back(static_cast<float>(A(j, c))); }
  const MatrixXd Yq = ab.Y.to_double();
  add_kernels(ab, 64);
  make_packr(ab);
  ab.w.resize(k);
  for (int c = 0; c < k; ++c) ab.w[c] = 1.5 * nd(rng);
  EprBlock eb;
  eb.k = ab;
  eb.lam = lam;
  eb.sum_lambda = trace;
  eb.cnt = VectorXd::Zero(K + 1);
  eb.cnt[0] = m;
  for (int c = 0; c < K; ++c) eb.cnt[1 + c] = A.col(c).sum();
  VectorXd th(K + 2);
  th << 0.004, 0.02, 0.003, 0.006, 1.1;
  int bad = 0;
  auto rel = [](double x, double y) { return std::abs(x - y) / std::max(1e-12, std::max(std::abs(x), std::abs(y))); };

  // (1) nu = 0
  epr_set_nu(eb, 0.0, 0.995, 0.9, 0.0);
  const detail::AddTerms g0 = detail::add_terms(ab, th), e0 = detail::epr_terms(eb, th);
  const double d1 = std::max({std::abs(g0.ll - e0.ll), (g0.sc - e0.sc).cwiseAbs().maxCoeff(), (g0.I - e0.I).cwiseAbs().maxCoeff()});
  std::cout << "(1) nu = 0: max |epr_terms - add_terms| over ll, score, AI = " << d1 << (d1 == 0 ? "  identical" : "  DIFFERENT") << "\n";
  bad += d1 != 0;

  // (2) nu > 0 against the direct computation
  const double nu = 1.0 / 250;
  epr_set_nu(eb, nu, 0.995, 0.9, 0.0);
  std::cout << "k " << k << ", gamma_t " << eb.gamma << ", sum log rho " << eb.logrho << ", nu h2-term at theta "
            << nu * (eb.cnt[0] * th[0] + eb.cnt[1] * th[1] + eb.cnt[2] * th[2] + eb.cnt[3] * th[3]) << "\n";
  std::vector<MatrixXd> F(K + 1);
  F[0] = Yq * Yq.transpose();
  for (int c = 0; c < K; ++c) F[1 + c] = Yq * A.col(c).asDiagonal() * Yq.transpose();
  VectorXd rho(k);
  for (int l = 0; l < k; ++l) rho[l] = static_cast<double>(eb.sr[l]) * eb.sr[l];
  auto direct = [&](const VectorXd& t, VectorXd* sc, MatrixXd* AI) {
    MatrixXd Kv = MatrixXd::Zero(k, k);
    double e = t[K + 1];
    for (int x = 0; x <= K; ++x) { Kv += t[x] * F[x]; e += nu * eb.cnt[x] * t[x]; }
    MatrixXd V = rho.asDiagonal() * Kv * rho.asDiagonal();
    V.diagonal() += e * rho;
    Eigen::LLT<MatrixXd> llt(V);
    const VectorXd tt = llt.solve(ab.w);
    double logdet = 0;
    for (int i = 0; i < k; ++i) logdet += 2 * std::log(llt.matrixL()(i, i));
    if (sc) {
      const MatrixXd Vi = llt.solve(MatrixXd::Identity(k, k));
      std::vector<MatrixXd> Dx(K + 2);
      for (int x = 0; x <= K; ++x) {
        Dx[x] = rho.asDiagonal() * F[x] * rho.asDiagonal();
        Dx[x].diagonal() += nu * eb.cnt[x] * rho;
      }
      Dx[K + 1] = rho.asDiagonal();
      sc->resize(K + 2);
      MatrixXd Rm(k, K + 2);
      for (int x = 0; x < K + 2; ++x) {
        (*sc)[x] = -0.5 * ((Vi.cwiseProduct(Dx[x])).sum() - tt.dot(Dx[x] * tt));
        Rm.col(x) = llt.matrixL().solve(Dx[x] * tt);
      }
      *AI = 0.5 * Rm.transpose() * Rm;
    }
    return -0.5 * (logdet + ab.w.dot(tt));
  };
  VectorXd scd;
  MatrixXd AId;
  const double lld = direct(th, &scd, &AId);
  const detail::AddTerms e1 = detail::epr_terms(eb, th);
  std::cout << "(2) log-likelihood: epr_terms " << e1.ll << ", direct " << lld << ", relative difference " << rel(e1.ll, lld) << "\n";
  bad += rel(e1.ll, lld) > 1e-4;
  for (int x = 0; x < K + 2; ++x) {
    VectorXd tp = th, tm = th;
    const double h = 1e-4 * th[x];
    tp[x] += h; tm[x] -= h;
    const double fd = (direct(tp, nullptr, nullptr) - direct(tm, nullptr, nullptr)) / (2 * h);
    std::cout << "    score[" << x << "]: epr_terms " << e1.sc[x] << ", direct " << scd[x] << ", finite difference " << fd
              << "; relative difference to direct " << rel(e1.sc[x], scd[x]) << "\n";
    bad += rel(e1.sc[x], scd[x]) > 5e-3 || rel(fd, scd[x]) > 1e-3;
  }
  double dI = 0;
  for (int x = 0; x < K + 2; ++x) for (int y = 0; y < K + 2; ++y) dI = std::max(dI, rel(e1.I(x, y), AId(x, y)));
  std::cout << "    average information: largest relative difference to direct " << dI << "\n";
  bad += dI > 5e-3;
  // the active set: an inactive annotation gets a zero score and information row
  std::vector<char> act = {1, 0, 1};
  const detail::AddTerms e2 = detail::epr_terms(eb, th, &act);
  const bool ok_act = e2.sc[2] == 0 && e2.I.row(2).cwiseAbs().maxCoeff() == 0 && e2.sc[1] == e1.sc[1] && e2.sc[0] == e1.sc[0];
  std::cout << "    active set: inactive annotation zeroed, others unchanged: " << (ok_act ? "yes" : "NO") << "\n";
  bad += !ok_act;
  std::cout << (bad ? "FAILED" : "all checks passed") << "\n";
  return bad != 0;
}
