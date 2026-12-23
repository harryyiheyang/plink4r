// One block: P the panel LD (nugget added), S the published in-sample r.
//   min over T of  -log det T + sum_anchors s_ij (T - Q)_ij + ridge/2 |T - Q|^2_anchors + bound * sum_gaps |(T - Q)_ij|,   Q = P^-1,
// with T = Q on the free pairs (a SNP the study does not publish). Its solution R = T^-1 is the matrix closest to P (Kullback-Leibler)
// with R_ij = s_ij on the anchors and |R_ij| <= bound on the gaps (both SNPs published, the pair not). It is positive definite.
// ADMM: T from one symmetric eigendecomposition per iteration, T - Q in closed form (ridge on the anchors, soft threshold on the gaps).
#include <RcppEigen.h>
#include <R_ext/BLAS.h>
#include <R_ext/Lapack.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <vector>
#include "eigen_bin.h"
#ifndef FCONE
#define FCONE
#endif
using Eigen::MatrixXd; using Eigen::VectorXd;

namespace {

// A = V diag(w) V' (ascending); A is overwritten
void sym_eigen(MatrixXd& A, VectorXd& w, MatrixXd& V, std::vector<double>& work, std::vector<int>& iwork, std::vector<int>& isup) {
  const int m = A.rows(); w.resize(m); V.resize(m, m); isup.resize(2 * m);
  int found = 0, info = 0, lw = -1, liw = -1, iq = 0, il = 0, iu = 0; double wq = 0, vl = 0, vu = 0, tol = 0;
  F77_CALL(dsyevr)("V", "A", "L", &m, A.data(), &m, &vl, &vu, &il, &iu, &tol, &found, w.data(), V.data(), &m, isup.data(), &wq, &lw, &iq, &liw, &info FCONE FCONE FCONE);
  lw = (int)wq; liw = iq; if ((int)work.size() < lw) work.resize(lw); if ((int)iwork.size() < liw) iwork.resize(liw);
  F77_CALL(dsyevr)("V", "A", "L", &m, A.data(), &m, &vl, &vu, &il, &iu, &tol, &found, w.data(), V.data(), &m, isup.data(), work.data(), &lw, iwork.data(), &liw, &info FCONE FCONE FCONE);
  if (info != 0 || found != m) throw std::runtime_error("the eigendecomposition failed");
}

// M = V diag(d) V', d > 0
void from_eigen(const MatrixXd& V, const VectorXd& d, MatrixXd& B, MatrixXd& M) {
  const int m = V.rows(); const double one = 1, zero = 0;
  B = V * d.cwiseSqrt().asDiagonal(); M.resize(m, m);
  F77_CALL(dsyrk)("L", "N", &m, &m, &one, B.data(), &m, &zero, M.data(), &m FCONE FCONE);
  for (int j = 0; j < m; ++j) for (int i = j + 1; i < m; ++i) M(j, i) = M(i, j);
}

MatrixXd correlation(MatrixXd M) {
  const VectorXd d = M.diagonal().cwiseMax(1e-12).cwiseSqrt().cwiseInverse();
  M = d.asDiagonal() * M * d.asDiagonal(); return M;
}

// plink4r layout, int16 columns
void write_eigen(const std::string& path, const VectorXd& w, const MatrixXd& V, double energy) {
  const std::int32_t m = V.rows(); const double sum = w.cwiseMax(0.).sum(); std::int32_t k = 0; double cum = 0;
  while (k < m && cum < energy * sum) { cum += std::max(w[m - 1 - k], 0.); ++k; }
  std::ofstream out(path.c_str(), std::ios::binary); if (!out) throw std::runtime_error("cannot write " + path);
  const float th = (float)energy; out.write((const char*)&m, 4); out.write((const char*)&k, 4); out.write((const char*)&sum, 8); out.write((const char*)&th, 4);
  std::vector<double> lam(k); std::vector<float> sc(k); std::vector<std::int16_t> q((std::size_t)m * k);
  for (int c = 0; c < k; ++c) {
    lam[c] = w[m - 1 - c]; const auto v = V.col(m - 1 - c); const double s = v.cwiseAbs().maxCoeff() / 32767; sc[c] = (float)s;
    for (int i = 0; i < m; ++i) q[(std::size_t)c * m + i] = (std::int16_t)std::lround(v[i] / s);
  }
  out.write((const char*)lam.data(), 8ll * k); out.write((const char*)sc.data(), 4ll * k); out.write((const char*)q.data(), 2ll * m * k);
  if (!out) throw std::runtime_error("short write: " + path);
}

}  // namespace

// panel: eigen file of the block; i, j (1-based rows of the block), r: the published pairs; sign: -1 where the study counts the other
// allele; published: SNP present in the study's LD. align: turn the signs of the
// study towards the panel (false: signs as given).
// [[Rcpp::export]]
Rcpp::List complete_block_cpp(const std::string& panel, const std::vector<int>& i, const std::vector<int>& j, const std::vector<double>& r,
                              Eigen::VectorXd sign, const std::vector<bool>& published, double bound, bool align, double nugget, double ridge,
                              double step, double relax, int maxit, double tol, double energy, const std::string& out, bool return_matrix) {
  MatrixXd P; { const ldanchor::EigenBlock e = ldanchor::read_eigen_block(panel, 0); const MatrixXd F = e.U.cast<double>() * e.lambda.cast<double>().cwiseMax(0.).cwiseSqrt().asDiagonal(); P = correlation(F * F.transpose()); }
  const int m = P.rows(); const std::size_t np = r.size();
  if (sign.size() != m || (int)published.size() != m || i.size() != np || j.size() != np) Rcpp::stop("sign, published and the pairs must match the block");
  for (std::size_t q = 0; q < np; ++q) if (i[q] < 1 || j[q] < 1 || i[q] > m || j[q] > m || i[q] == j[q]) Rcpp::stop("a pair outside the block");
  auto agree = [&](double lo) { double n = 0, s = 0; for (std::size_t q = 0; q < np; ++q) if (std::fabs(r[q]) > lo) { ++n; s += r[q] * sign[i[q] - 1] * sign[j[q] - 1] * P(i[q] - 1, j[q] - 1) > 0; } return n ? s / n : NA_REAL; };
  const double agree0 = agree(.5); int flips = 0;
  if (align) {
    // Groups of SNPs grow along the pairs in decreasing |r_study r_panel|; when two groups meet, all pairs between them vote and the
    // smaller group is turned when they disagree with the panel. Then single SNPs, the worst first.
    std::vector<std::vector<std::pair<int, double>>> nb(m); std::vector<std::size_t> ord(np); std::vector<double> x(np);
    for (std::size_t q = 0; q < np; ++q) { ord[q] = q; x[q] = r[q] * P(i[q] - 1, j[q] - 1); nb[i[q] - 1].push_back({j[q] - 1, x[q]}); nb[j[q] - 1].push_back({i[q] - 1, x[q]}); }
    std::sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b) { return std::fabs(x[a]) > std::fabs(x[b]); });
    std::vector<int> group(m); std::vector<std::vector<int>> member(m); for (int a = 0; a < m; ++a) { group[a] = a; member[a] = {a}; }
    const VectorXd given = sign;
    for (std::size_t q : ord) {
      int g = group[i[q] - 1], h = group[j[q] - 1]; if (g == h || x[q] == 0) continue;
      if (member[g].size() > member[h].size()) std::swap(g, h);
      double vote = 0; for (int a : member[g]) for (const auto& c : nb[a]) if (group[c.first] == h) vote += c.second * sign[a] * sign[c.first];
      for (int a : member[g]) { if (vote < 0) sign[a] = -sign[a]; group[a] = h; member[h].push_back(a); }
      member[g].clear();
    }
    VectorXd h = VectorXd::Zero(m); for (int a = 0; a < m; ++a) for (const auto& c : nb[a]) h[a] += c.second * sign[a] * sign[c.first];
    for (int n = 0; n < 10 * m; ++n) {
      int a; if (h.minCoeff(&a) >= 0) break;
      for (const auto& c : nb[a]) h[c.first] -= 2 * c.second * sign[a] * sign[c.first];
      h[a] = -h[a]; sign[a] = -sign[a];
    }
    if (sign.dot(given) < 0) sign = -sign;
    flips = (int)((sign.array() * given.array()) < 0).count();
  }
  // kind of a pair: 0 free, 1 anchor, 2 gap
  MatrixXd S = MatrixXd::Identity(m, m); Eigen::Matrix<std::uint8_t, -1, -1> kind(m, m);
  for (int b = 0; b < m; ++b) for (int a = 0; a < m; ++a) kind(a, b) = a == b ? 1 : (published[a] && published[b] ? 2 : 0);
  for (std::size_t q = 0; q < np; ++q) { const int a = i[q] - 1, b = j[q] - 1; S(a, b) = S(b, a) = r[q] * sign[a] * sign[b]; kind(a, b) = kind(b, a) = 1; }
  auto miss = [&](const MatrixXd& R) { double s = 0; for (std::size_t q = 0; q < np; ++q) { const double d = R(i[q] - 1, j[q] - 1) - S(i[q] - 1, j[q] - 1); s += d * d; } return np ? std::sqrt(s / np) : 0.; };
  auto over = [&](const MatrixXd& R) { double n = 0, s = 0; for (int b = 0; b < m; ++b) for (int a = b + 1; a < m; ++a) if (kind(a, b) == 2) { ++n; s += std::fabs(R(a, b)) > 1.2 * bound; } return n ? s / n : 0.; };
  const double miss0 = miss(P), over0 = over(P);
  std::vector<double> work; std::vector<int> iwork, isup; VectorXd w; MatrixXd V, B, A = (1 - nugget) * P, T, Q; A.diagonal().array() += nugget;
  sym_eigen(A, w, V, work, iwork, isup); from_eigen(V, w.cwiseMax(.1 * nugget).cwiseInverse(), B, Q);
  MatrixXd D = MatrixXd::Zero(m, m), U = MatrixXd::Zero(m, m), R = P, Rold; VectorXd t(m); int it = 0; double change = 0; bool conv = false;
  while (it < maxit) {
    A = step * (Q + D - U);
    for (int b = 0; b < m; ++b) for (int a = 0; a < m; ++a) if (kind(a, b) == 1) A(a, b) -= S(a, b);
    sym_eigen(A, w, V, work, iwork, isup);
    // eigenvalues of T; its inverse is written without cancellation for large negative w
    for (int a = 0; a < m; ++a) { const double g = std::sqrt(w[a] * w[a] + 4 * step); t[a] = w[a] >= 0 ? (w[a] + g) / (2 * step) : 2 / (g - w[a]); }
    from_eigen(V, t, B, T); ++it;
#define LDA_LOOP for (int b = 0; b < m; ++b) for (int a = 0; a < m; ++a)
    LDA_LOOP {
      const double x = relax * (T(a, b) - Q(a, b)) + (1 - relax) * D(a, b), y = x + U(a, b); double d = 0;
      if (kind(a, b) == 1) d = step * y / (step + ridge); else if (kind(a, b) == 2) d = y > bound / step ? y - bound / step : (y < -bound / step ? y + bound / step : 0);
      U(a, b) = y - d; D(a, b) = d;
    }
    if (it % 5 == 0 || it == maxit) {
      Rold = R; from_eigen(V, t.cwiseInverse(), B, R); R = correlation(R);
      change = std::sqrt((R - Rold).squaredNorm() / ((double)m * m)); Rcpp::checkUserInterrupt();
      if (change < tol) { conv = true; break; }
    }
  }
  const double miss1 = miss(R), over1 = over(R); A = R; sym_eigen(A, w, V, work, iwork, isup);
  if (!out.empty()) write_eigen(out, w, V, energy);
  Rcpp::List res = Rcpp::List::create(Rcpp::Named("snps") = m, Rcpp::Named("published") = (int)std::count(published.begin(), published.end(), true), Rcpp::Named("pairs") = (double)np,
    Rcpp::Named("same_sign_given") = agree0, Rcpp::Named("same_sign") = agree(.5), Rcpp::Named("flips") = flips, Rcpp::Named("anchor_rms_panel") = miss0, Rcpp::Named("anchor_rms") = miss1,
    Rcpp::Named("gap_over_panel") = over0, Rcpp::Named("gap_over") = over1, Rcpp::Named("min_eigen") = w[0], Rcpp::Named("iterations") = it, Rcpp::Named("converged") = conv, Rcpp::Named("change") = change);
  res["sign"] = sign; res["ldscore"] = Eigen::VectorXd(R.colwise().squaredNorm().transpose()); if (return_matrix) res["R"] = R;
  return res;
}
