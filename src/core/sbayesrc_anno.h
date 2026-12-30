// The annotation prior of SBayesRC (used by sbayesrc.cpp): a probit model per mixture class i, on the SNPs with class >= i,
//   P(class_j > i | class_j >= i) = Phi(x_j' alpha_i),  alpha_ai ~ N(0, s2_i) (the intercept flat),
//   s2_i ~ scaled inverse chi^2(df, scale).
// AnnoData holds the annotations, shared by all traits; AnnoState the effects of one trait. The latent normals l and the sums
// X'l are drawn in the SNP sweep of sbayesrc.cpp; AnnoState::sample then draws alpha by single-site Gibbs, intercept first.
#ifndef PLINK4R_SBAYESRC_ANNO_H
#define PLINK4R_SBAYESRC_ANNO_H

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include "host.h"
#include "sbayesrc_math.h"

namespace plink4r {
namespace sb {

constexpr float kAnnoOne = 16384.0f;  // int16 code of 1

// sum x x' of int16 codes over the SNPs of each class, exact in int64; lower triangle, row by row.
struct AnnoGram {
  int p = 0, classes = 0;
  std::size_t tri = 0;
  std::vector<std::int64_t> g;
  std::vector<int> nz;
  void init(int p_, int classes_) {
    p = p_; classes = classes_; tri = static_cast<std::size_t>(p) * (p + 1) / 2;
    g.assign(tri * classes, 0);
    nz.resize(p + 1);
  }
  void clear() { std::fill(g.begin(), g.end(), 0); }
  void add(int cls, const std::int16_t* x) {
    int n = 0;
    for (int a = 0; a < p; ++a) { nz[n] = a; n += x[a] != 0; }
    std::int64_t* G = g.data() + tri * cls;
    for (int i = 0; i < n; ++i) {
      const std::int32_t xa = x[nz[i]];
      std::int64_t* row = G + static_cast<std::size_t>(nz[i]) * (nz[i] + 1) / 2;
      for (int j = 0; j <= i; ++j) row[nz[j]] += xa * static_cast<std::int32_t>(x[nz[j]]);
    }
  }
  void merge(const AnnoGram& o) { for (std::size_t i = 0; i < g.size(); ++i) g[i] += o.g[i]; }
  // sum of the classes from .. classes - 1, as values
  Eigen::MatrixXd matrix(int from) const {
    Eigen::MatrixXd M(p, p);
    const double sc = 1.0 / (static_cast<double>(kAnnoOne) * kAnnoOne);
    for (int a = 0; a < p; ++a)
      for (int b = 0; b <= a; ++b) {
        std::int64_t s = 0;
        for (int c = from; c < classes; ++c) s += g[tri * c + static_cast<std::size_t>(a) * (a + 1) / 2 + b];
        M(a, b) = M(b, a) = static_cast<double>(s) * sc;
      }
    return M;
  }
};

// Annotations as int16 codes of (x - min) / range, SNP by SNP; column 0 is the intercept.
struct AnnoData {
  int m = 0, p = 0;
  std::vector<std::int16_t> X;       // m x p, row-major
  std::vector<double> lo, range;     // x = lo + range * code / kAnnoOne
  std::vector<double> mean, msq;     // of x
  std::vector<char> binary;
  Eigen::MatrixXd XtX;               // of the coded columns

  const std::int16_t* row(int j) const { return X.data() + static_cast<std::size_t>(j) * p; }

  // get(a, v): writes the m values of annotation a (from 0, without the intercept) to v
  template <class Get>
  void load(int m_, int n_anno, const Get& get, int threads) {
    m = m_; p = n_anno + 1;
    lo.assign(p, 0.0); range.assign(p, 1.0); mean.assign(p, 1.0); msq.assign(p, 1.0); binary.assign(p, 1);
    X.assign(static_cast<std::size_t>(m) * p, static_cast<std::int16_t>(kAnnoOne));
    std::vector<float> v(m);
    for (int a = 1; a < p; ++a) {
      get(a - 1, v.data());
      double mn = std::numeric_limits<double>::infinity(), mx = -mn, s = 0, ss = 0;
      for (float y : v) {
        if (!std::isfinite(y)) stop("annotation %d has a value that is not finite", a);
        mn = std::min<double>(mn, y); mx = std::max<double>(mx, y);
      }
      if (!(mx > mn)) stop("annotation %d has the same value for every SNP: leave it out", a);
      lo[a] = mn; range[a] = mx - mn;
      const double ir = 1.0 / range[a];
      for (int j = 0; j < m; ++j) {
        const double y = v[j];
        if (std::abs(y) > 1e-6 && std::abs(y - 1.0) > 1e-6) binary[a] = 0;
        s += y; ss += y * y;
        X[static_cast<std::size_t>(j) * p + a] = static_cast<std::int16_t>(std::lround((y - mn) * ir * kAnnoOne));
      }
      mean[a] = s / m; msq[a] = ss / m;
    }
    AnnoGram total;
    total.init(p, 1);
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
    {
      AnnoGram part;
      part.init(p, 1);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int j = 0; j < m; ++j) part.add(0, row(j));
#ifdef _OPENMP
#pragma omp critical
#endif
      total.merge(part);
    }
    XtX = total.matrix(0);
  }
};

struct AnnoState {
  const AnnoData* D = nullptr;
  int nc = 0;             // probit models: classes less one
  Eigen::MatrixXf alpha;  // p x nc, effects of the coded columns
  std::vector<float> s2;
  float scale = 1;
  double df = 4;
  float empty = -10;

  // start: the intercepts that give the class probabilities pi, other effects 0
  void init(const AnnoData* D_, const Eigen::VectorXf& pi, double scale_, double df_, double empty_) {
    D = D_; nc = static_cast<int>(pi.size()) - 1; scale = static_cast<float>(scale_); df = df_;
    empty = static_cast<float>(empty_);
    alpha = Eigen::MatrixXf::Zero(D->p, nc);
    for (int i = 0; i < nc; ++i) {
      const float q = pi.tail(nc - i).sum() / pi.tail(nc + 1 - i).sum();
      alpha(0, i) = static_cast<float>(qnorm01(q));
    }
    s2.assign(nc, scale);
  }

  // A[a * stride + offset + i * istride] = alpha(a, i) / kAnnoOne: coefficients for the codes
  void coef(float* A, int stride, int offset, int istride) const {
    for (int a = 0; a < D->p; ++a)
      for (int i = 0; i < nc; ++i)
        A[static_cast<std::size_t>(a) * stride + offset + static_cast<std::size_t>(i) * istride] = alpha(a, i) * (1.0f / kAnnoOne);
  }

  // Xtl: p x nc, X'l of each model; gram: classes 1 .. nc (0-based); n[i]: SNPs in model i
  void sample(const Eigen::MatrixXd& Xtl, const AnnoGram& gram, const std::vector<std::int64_t>& n, std::uint64_t seed,
              std::uint64_t iter) {
    const int p = D->p;
    std::vector<float> ssq(nc, 0.0f);
    for (int i = 0; i < nc; ++i) {
      if (n[i] == 0) {
        alpha.col(i).setZero();
        alpha(0, i) = empty;
        continue;
      }
      const Eigen::MatrixXd A = i == 0 ? D->XtX : gram.matrix(i - 1);
      const double inv_s2 = 1.0 / s2[i];
      Eigen::VectorXd a = alpha.col(i).cast<double>();
      Eigen::VectorXd r = Xtl.col(i) - A * a;  // X'(l - X alpha)
      Stream rs(seed, iter, TAG_ANNO_ALPHA, i);
      for (int k = 0; k < p; ++k) {
        // prior precision of the coded column: 1 / (s2 range^2)
        const double v = 1.0 / (A(k, k) + (k == 0 ? 0.0 : inv_s2 / (D->range[k] * D->range[k])));
        const double y = v * (r[k] + A(k, k) * a[k]) + std::sqrt(v) * rs.norm();
        const double d = y - a[k];
        r -= A.col(k) * d;
        a[k] = y;
      }
      alpha.col(i) = a.cast<float>();
      double sq = 0;
      for (int k = 1; k < p; ++k) { const double x = a[k] / D->range[k]; sq += x * x; }
      ssq[i] = static_cast<float>(sq);
    }
    for (int i = 0; i < nc; ++i) {
      Stream rs(seed, iter, TAG_ANNO_SIGMA, i);
      s2[i] = static_cast<float>(rs.invChiSq(df + (p - 1), ssq[i] + static_cast<float>(df) * scale));
    }
  }

  // effects of the annotations as given: alpha_a / range_a, the intercept moved by the minima
  Eigen::MatrixXd effects() const {
    Eigen::MatrixXd E = alpha.cast<double>();
    for (int i = 0; i < nc; ++i)
      for (int a = 1; a < D->p; ++a) { E(a, i) /= D->range[a]; E(0, i) -= E(a, i) * D->lo[a]; }
    return E;
  }

  // Class probabilities (p x (nc + 1)) of a SNP that has annotation a alone (1 if binary, else one SD); row 0: none.
  Eigen::MatrixXd class_prob(const Eigen::MatrixXd& effect) const {
    Eigen::MatrixXd P(D->p, nc + 1);
    for (int a = 0; a < D->p; ++a) {
      const double unit = D->binary[a] ? 1.0 : std::sqrt(std::max(D->msq[a] - D->mean[a] * D->mean[a], 0.0));
      double left = 1;
      for (int i = 0; i < nc; ++i) {
        const double q = pnorm01(effect(0, i) + (a == 0 ? 0.0 : unit * effect(a, i)));
        P(a, i) = left * (1 - q);
        left *= q;
      }
      P(a, nc) = left;
    }
    return P;
  }

  // Per-SNP heritability enrichment of the sampled effects (beta with stride ld, m SNPs). Binary: the regression of beta^2 on
  // the annotation through the origin over the mean beta^2; otherwise 1 + slope / mean beta^2, the regression with intercept.
  std::vector<double> enrichment(const float* beta, std::size_t ld, double vg) const {
    const int p = D->p;
    std::vector<double> acc(p, 0.0), e(p, 0.0);
    double sum = 0;
    for (int j = 0; j < D->m; ++j) {
      const float b = beta[j * ld];
      if (b == 0.0f) continue;
      const double b2 = static_cast<double>(b) * b;
      sum += b2;
      const std::int16_t* x = D->row(j);
      for (int a = 0; a < p; ++a) if (x[a] != 0) acc[a] += b2 / kAnnoOne * x[a];
    }
    e[0] = 1;
    if (vg < 1e-5) return e;
    const double per = vg / D->m;
    for (int a = 0; a < p; ++a) {
      const double xy = (D->range[a] * acc[a] + D->lo[a] * sum) / D->m;  // mean of x beta^2
      if (D->binary[a]) e[a] = xy / D->msq[a] / per;
      else {
        const double sd2 = D->msq[a] - D->mean[a] * D->mean[a];
        e[a] = 1 + std::sqrt(sd2) * (xy - D->mean[a] * sum / D->m) / sd2 / per;
      }
    }
    return e;
  }
};

}  // namespace sb
}  // namespace plink4r
#endif
