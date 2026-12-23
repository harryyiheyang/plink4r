// [[Rcpp::depends(RcppEigen)]]
// The offset step, run once per trait. Per LD block: w = Lambda^-1/2 U' z, and the significant signals taken off w as fixed effects.
// A SNP is a hit when z_j^2 > z2_min (e + s l_j) (e, s: ld_intercept). Windows of `width` SNPs are laid around the hits,
// largest first, cut where they meet an earlier window. In each window SuSiE (L single effects, prior variance on the
// grid V) runs on w with noise variance e + s lambda per direction (background included). An effect is kept when
// its credible set has purity >= purity_min and holds a hit. The composites X w_l, w_l = alpha_l sign(mu_l) on the
// credible set, of all windows of a block enter one OLS on w; effects with a Pratt index gamma_l w_l'z / N < 0 are
// dropped and the rest refitted. The OLS fit is the offset.
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>
#include "eigen_bin.h"
#include "ld_intercept.h"
#include "offset_file.h"
#ifdef _OPENMP
#include <omp.h>
#endif
using Eigen::ArrayXd; using Eigen::ArrayXXd; using Eigen::MatrixXd; using Eigen::VectorXd; using Eigen::MatrixXf;

namespace {

struct Rule { double z2_min, purity_min, cs_cover, tol; int L, width, maxit, cs_max; ArrayXd V; };

struct Signal { int lead, size; double z, purity, gamma, pratt; std::vector<int> snp; std::vector<double> weight; };

struct Window { int lo, hi; };

std::vector<Window> windows(const ArrayXd& ratio, const Rule& r) {
  std::vector<int> hit;
  for (int j = 0; j < ratio.size(); ++j) if (ratio[j] > r.z2_min) hit.push_back(j);
  std::sort(hit.begin(), hit.end(), [&](int a, int b) { return ratio[a] > ratio[b]; });
  std::vector<Window> W;
  for (int j : hit) {
    int lo = std::max(0, j - r.width / 2), hi = std::min((int)ratio.size(), j - r.width / 2 + r.width);
    bool inside = false;
    for (const Window& w : W) {
      if (j >= w.lo && j < w.hi) { inside = true; break; }
      if (w.hi <= j) lo = std::max(lo, w.hi); else hi = std::min(hi, w.lo);
    }
    if (!inside) W.push_back({lo, hi});
  }
  return W;
}

// SuSiE effects of one window; X = Lambda^1/2 U_window' (k x m), iD = 1 / noise variance per direction
void susie(const MatrixXd& X, const VectorXd& w, const VectorXd& iD, const Rule& r, MatrixXd& alpha, MatrixXd& mu) {
  const int m = X.cols(), nv = r.V.size();
  const MatrixXd Xd = iD.asDiagonal() * X;
  const ArrayXd xx = X.cwiseProduct(Xd).colwise().sum().transpose().array();
  alpha = MatrixXd::Zero(m, r.L); mu = MatrixXd::Zero(m, r.L);
  ArrayXXd l0(m, nv), l1(m, nv);
  for (int v = 0; v < nv; ++v) { l0.col(v) = -.5 * (1 + r.V[v] * xx).log(); l1.col(v) = .5 * r.V[v] / (1 + r.V[v] * xx); }
  VectorXd res = w;
  for (int it = 0; it < r.maxit; ++it) {
    double change = 0;
    for (int l = 0; l < r.L; ++l) {
      const VectorXd old = alpha.col(l).cwiseProduct(mu.col(l));
      if (it > 0) res.noalias() += X * old;
      const ArrayXd s = (Xd.transpose() * res).array(), s2 = s.square();
      double best = 0; int bv = -1;                       // best = 0: no effect
      for (int v = 0; v < nv; ++v) {
        const ArrayXd b = l0.col(v) + s2 * l1.col(v);
        const double mx = b.maxCoeff(), ml = mx + std::log((b - mx).exp().mean());
        if (ml > best) { best = ml; bv = v; }
      }
      if (bv < 0) { alpha.col(l).setZero(); mu.col(l).setZero(); }
      else {
        const ArrayXd b = l0.col(bv) + s2 * l1.col(bv), a = (b - b.maxCoeff()).exp();
        alpha.col(l) = (a / a.sum()).matrix();
        mu.col(l) = (s * r.V[bv] / (1 + r.V[bv] * xx)).matrix();
      }
      const VectorXd now = alpha.col(l).cwiseProduct(mu.col(l));
      res.noalias() -= X * now;
      change = std::max(change, (now - old).cwiseAbs().maxCoeff());
    }
    if (change < r.tol) break;
  }
}

VectorXd ols(const MatrixXd& G, const VectorXd& w) { return G.colPivHouseholderQr().solve(w); }

}  // namespace

// files: eigen.bin per block; row: B + 1 starts of the blocks in z and ldscore (panel row order); out: offset file.
// [[Rcpp::export]]
Rcpp::List offset_build_cpp(const std::vector<std::string>& files, const std::string& out, const Rcpp::NumericVector& row,
                            const Rcpp::NumericVector& z, const Rcpp::NumericVector& ldscore, double n, double z2_cap, double e_min,
                            double ld_cut, int L, int width, double z2_min, double purity_min, double cs_cover, int cs_max,
                            const Eigen::ArrayXd& V, int maxit, double tol, int threads) {
  const int B = files.size();
  if (row.size() != B + 1 || row[B] != z.size() || ldscore.size() != z.size()) Rcpp::stop("files, row, z and ldscore do not fit together");
  const LdLine line = ld_intercept(z, ldscore, z2_cap, e_min, 50, 1e-6);
  const double e = line.e, slope = line.slope;
  Rule r{z2_min, purity_min, cs_cover, tol, L, width, maxit, cs_max, V};
  std::vector<ArrayXd> Z(B), D(B);
  for (int b = 0; b < B; ++b) {
    const R_xlen_t f = row[b], m = row[b + 1] - row[b];
    Z[b] = Eigen::Map<const ArrayXd>(&z[0] + f, m); D[b] = Eigen::Map<const ArrayXd>(&ldscore[0] + f, m);
    for (R_xlen_t j = 0; j < m; ++j) { if (!std::isfinite(Z[b][j])) Z[b][j] = 0; if (!std::isfinite(D[b][j])) D[b][j] = 1; }
  }
  std::vector<VectorXd> lam(B), w(B), off(B);
  std::vector<std::vector<Signal>> S(B);
  std::vector<int> nwin(B, 0);
  std::vector<double> trace(B, 0);
  std::vector<std::string> err(B);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
  for (int b = 0; b < B; ++b) try {
    const gcorreml::EigenBlock E = gcorreml::read_eigen_block(files[b], ld_cut);
    if (E.m != Z[b].size() || E.m != D[b].size()) throw std::runtime_error("the z-scores or LD scores do not match the panel rows");
    lam[b] = E.lambda.cast<double>(); trace[b] = E.sum_lambda;
    const VectorXd root = lam[b].cwiseSqrt();
    w[b] = (E.U.transpose() * Z[b].cast<float>().matrix()).cast<double>().cwiseQuotient(root);
    off[b] = VectorXd::Zero(E.k);
    const ArrayXd ratio = Z[b].square() / (e + slope * D[b].max(1.0));
    const std::vector<Window> W = windows(ratio, r);
    nwin[b] = W.size();
    if (W.empty()) continue;
    const VectorXd iD = (e + slope * lam[b].array()).inverse().matrix();
    std::vector<Signal>& Sb = S[b];
    std::vector<VectorXd> G;
    // windows of one block are fitted in turn, each on w minus the fits of the earlier ones; the joint OLS below settles the sizes
    VectorXd fitted = VectorXd::Zero(E.k);
    for (const Window& q : W) {
      const int m = q.hi - q.lo;
      const MatrixXd X = root.asDiagonal() * E.U.middleRows(q.lo, m).transpose().cast<double>();
      MatrixXd al, mu;
      susie(X, w[b] - fitted, iD, r, al, mu);
      fitted += X * al.cwiseProduct(mu).rowwise().sum();
      const VectorXd norm = X.colwise().norm().transpose();
      for (int l = 0; l < L; ++l) {
        if (al.col(l).sum() <= 0) continue;
        std::vector<int> o(m); std::iota(o.begin(), o.end(), 0);
        std::sort(o.begin(), o.end(), [&](int x, int y) { return al(x, l) > al(y, l); });
        int c = 0; double cum = 0, zmax = 0; while (c < m && cum < cs_cover) { cum += al(o[c], l); zmax = std::max(zmax, ratio[q.lo + o[c]]); ++c; }
        if (c > cs_max || zmax <= z2_min) continue;
        double pure = 1;
        for (int x = 0; x < c && pure >= purity_min; ++x) for (int y = x + 1; y < c && pure >= purity_min; ++y)
          pure = std::min(pure, std::fabs(X.col(o[x]).dot(X.col(o[y]))) / (norm[o[x]] * norm[o[y]]));
        if (pure < purity_min) continue;
        Signal s; s.lead = q.lo + o[0]; s.size = c; s.z = Z[b][s.lead]; s.purity = pure; s.gamma = s.pratt = 0;
        VectorXd g = VectorXd::Zero(E.k);
        for (int x = 0; x < c; ++x) { const double a = al(o[x], l) * (mu(o[x], l) >= 0 ? 1 : -1); s.snp.push_back(q.lo + o[x]); s.weight.push_back(a); g += a * X.col(o[x]); }
        Sb.push_back(s); G.push_back(g);
      }
    }
    for (int pass = 0; pass < 2 && !Sb.empty(); ++pass) {
      MatrixXd M(E.k, Sb.size());
      for (std::size_t i = 0; i < G.size(); ++i) M.col(i) = G[i];
      const VectorXd g = ols(M, w[b]);
      off[b] = M * g;
      std::vector<Signal> keep; std::vector<VectorXd> Gk;
      for (std::size_t i = 0; i < Sb.size(); ++i) {
        double wz = 0; for (std::size_t x = 0; x < Sb[i].snp.size(); ++x) wz += Sb[i].weight[x] * Z[b][Sb[i].snp[x]];
        Sb[i].gamma = g[i]; Sb[i].pratt = g[i] * wz / n;
        if (Sb[i].pratt > 0) { keep.push_back(Sb[i]); Gk.push_back(G[i]); }
      }
      if (pass == 1 || keep.size() == Sb.size()) break;
      Sb = keep; G = Gk;
      if (Sb.empty()) off[b].setZero();
    }
  } catch (const std::exception& x) { err[b] = x.what(); }
  R_xlen_t K = 0; int ns = 0;
  for (int b = 0; b < B; ++b) { if (!err[b].empty()) Rcpp::stop("%s: %s", files[b], err[b]); K += lam[b].size(); ns += S[b].size(); }
  gcorreml::Projection p;
  p.n = n; p.m = z.size(); p.e = e; p.slope = slope; p.trace = trace; p.start.assign(B + 1, 0);
  p.lambda.resize(K); p.w.resize(K); p.offset.resize(K);
  double fixed = 0;
  for (int b = 0; b < B; ++b) {
    const int f = p.start[b], k = lam[b].size(); p.start[b + 1] = f + k;
    p.lambda.segment(f, k) = lam[b].cast<float>(); p.w.segment(f, k) = w[b].cast<float>(); p.offset.segment(f, k) = off[b].cast<float>();
    fixed += off[b].squaredNorm() / n;
  }
  gcorreml::write_projection(p, out);
  Rcpp::IntegerVector sb(ns), sl(ns), sn(ns); Rcpp::NumericVector sz(ns), sp(ns), sg(ns), sr(ns); Rcpp::List snp(ns), wt(ns);
  for (int b = 0, i = 0; b < B; ++b) for (const Signal& s : S[b]) {
    sb[i] = b + 1; sl[i] = s.lead + 1; sn[i] = s.size; sz[i] = s.z; sp[i] = s.purity; sg[i] = s.gamma; sr[i] = s.pratt;
    Rcpp::IntegerVector q(s.snp.begin(), s.snp.end()); snp[i] = q + 1; wt[i] = Rcpp::wrap(s.weight); ++i;
  }
  return Rcpp::List::create(Rcpp::Named("file") = out, Rcpp::Named("ldsc_e") = e, Rcpp::Named("ldsc_slope") = slope, Rcpp::Named("offset_h2") = fixed,
    Rcpp::Named("windows") = nwin,
    Rcpp::Named("signals") = Rcpp::DataFrame::create(Rcpp::Named("block") = sb, Rcpp::Named("row") = sl, Rcpp::Named("z") = sz,
      Rcpp::Named("cs_size") = sn, Rcpp::Named("purity") = sp, Rcpp::Named("gamma") = sg, Rcpp::Named("pratt") = sr),
    Rcpp::Named("cs_rows") = snp, Rcpp::Named("cs_weights") = wt);
}
