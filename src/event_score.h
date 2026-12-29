// The score of one coefficient of a variant in a model of events (logistic, Cox), sample by sample, for the tests whose P
// value the normal distribution gets wrong when there are few events. With mu the means of the null model, w their
// variances (mu (1 - mu), or mu) and V the basis with Q = W V (null_object.h), the coefficient whose weights on the columns
// of Z are a has the score
//   u = sum_i gt_i (y_i - mu_i),   gt = Z a - V (Q'Z a).
// Only the carriers (samples whose genotype is not the commoner homozygote) need their gt_i, so a variant costs in
// proportion to them. The others share their genotype and differ in gt_i by what the covariates take: they count as samples
// that all have the mean gt and the mean mu of that group, and what is left of the variance is normal. (fastSPA, Dey et al.
// 2017, has all of the group normal; that misses its skewness when the variant is common.)
#ifndef PLINK4R_EVENT_SCORE_H
#define PLINK4R_EVENT_SCORE_H
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include "anchor.h"
#include "cgf_binomial.h"
#include "cgf_poisson.h"
#include "null_object.h"
#include "scan_block.h"

namespace plink4r {

// One thread's variant.
struct EventCarriers {
  int slot = -1;                       // of the block
  std::vector<int> id;                 // the carriers
  std::vector<double> z, w, mu, gt;    // of each: centred genotype, weight, mean, gt
  Eigen::MatrixXd M, A;                // Q'Z (k x S); Z'WZ - M'M (S x S)
  double var = 0;                      // of u
  double w0 = 0, n0 = 0, mu0 = 0;      // the samples that are not carriers: their sum of w, and as in cgf_binomial.h
  double g0 = 0, rest = 0;
  AnchoredModel model;
};

class EventScore {
 public:
  // E: n x S, 1 and the interaction columns.
  void init(const NullModel& N, const double* E, int S) {
    N_ = &N; E_ = E; S_ = S; k_ = N.event_rank();
    const std::size_t n = N.n;
    const Eigen::Map<const Eigen::MatrixXd> V(N.event_basis(), N.n, k_), Em(E, N.n, S);
    Eigen::ArrayXd w(N.n);
    for (std::size_t i = 0; i < n; ++i) w[i] = N.event_variance(N.mu[i]);
    const Eigen::MatrixXd WE = (Em.array().colwise() * w).matrix();
    Vt_ = V.transpose();
    VWE_.noalias() = V.transpose() * WE;
    EWE_.noalias() = Em.transpose() * WE;
    mu_sum_ = 0;
    for (double m : N.mu) mu_sum_ += m;
  }
  static double thread_bytes(int n, int S) { return (52.0 + 8.0 * S) * n; }
  static double shared_bytes(int n, int k) { return 8.0 * n * k; }

  // Slot s of W: its carriers, with M = Q'Z and A = Z'WZ - M'M as the scan has them (M nullptr: both are computed
  // here, from the carriers).
  void load(const ScanBlock& W, int s, const double* M, const double* A, EventCarriers& C) const {
    const double mean = W.mean[s], base = mean > 1.0 ? 2.0 : 0.0, b = base - mean;  // b: a sample that is not a carrier
    C.slot = s;
    C.id.clear(); C.z.clear();
    if (W.dosage) {
      const std::uint16_t* d = &W.g16[static_cast<std::size_t>(s) * W.n];
      const int home = static_cast<int>(100 * base);
      for (int i = 0; i < W.n; ++i)
        if (d[i] != home) { C.id.push_back(i); C.z.push_back(d[i] == PgenFile::kMissing ? 0.0 : d[i] * 0.01 - mean); }
    } else {
      const unsigned char* p = &W.g8[s * W.sb];
      const unsigned home = base > 0 ? 2u : 0u, row = home * 0x55u;
      const double value[4] = {-mean, 1.0 - mean, 2.0 - mean, 0.0};
      for (std::size_t y = 0; y < W.sb; ++y) {
        const unsigned v = p[y];
        if (v == row) continue;
        for (int q = 0; q < 4; ++q) {
          const unsigned c = (v >> (2 * q)) & 3u;
          const int i = static_cast<int>(4 * y) + q;
          if (c != home && i < W.n) { C.id.push_back(i); C.z.push_back(value[c]); }
        }
      }
    }
    const int m = static_cast<int>(C.id.size());
    C.w.resize(m); C.mu.resize(m); C.gt.resize(m);
    double mu0 = mu_sum_;
    C.w0 = EWE_(0, 0);
    for (int c = 0; c < m; ++c) {
      C.mu[c] = N_->mu[C.id[c]];
      C.w[c] = N_->event_variance(C.mu[c]);
      C.w0 -= C.w[c];
      mu0 -= C.mu[c];
    }
    C.n0 = 0;
    if (m < N_->n && C.w0 > 0 && mu0 > 0) {
      C.mu0 = mu0 / (N_->n - m);
      C.n0 = C.w0 / N_->event_variance(C.mu0);
    }
    if (M) {
      C.M = Eigen::Map<const Eigen::MatrixXd>(M, k_, S_);
      C.A = Eigen::Map<const Eigen::MatrixXd>(A, S_, S_);
      return;
    }
    C.M = b * VWE_;
    C.A = b * b * EWE_;
    const std::size_t n = N_->n;
    for (int j = 0; j < S_; ++j) {
      const double* ej = E_ + j * n;
      for (int c = 0; c < m; ++c) C.gt[c] = C.w[c] * (C.z[c] - b) * ej[C.id[c]];
      for (int c = 0; c < m; ++c) C.M.col(j) += C.gt[c] * Vt_.col(C.id[c]);
      for (int l = 0; l <= j; ++l) {
        const double* el = E_ + l * n;
        double t = 0;
        for (int c = 0; c < m; ++c) t += C.gt[c] * (C.z[c] + b) * el[C.id[c]];
        C.A(j, l) += t;
      }
    }
    for (int j = 0; j < S_; ++j)
      for (int l = 0; l <= j; ++l) C.A(j, l) = C.A(l, j) = C.A(j, l) - C.M.col(j).dot(C.M.col(l));
  }

  // gt of the coefficient with the weights a (S), and the variance of its score.
  void direct(EventCarriers& C, const Eigen::VectorXd& a) const {
    const std::size_t n = N_->n;
    const int m = static_cast<int>(C.id.size());
    std::fill(C.gt.begin(), C.gt.end(), 0.0);
    for (int j = 0; j < S_; ++j) {
      if (a[j] == 0) continue;
      const double* e = E_ + j * n;
      for (int c = 0; c < m; ++c) C.gt[c] += a[j] * C.z[c] * e[C.id[c]];
    }
    const Eigen::VectorXd Ma = C.M * a;
    for (int c = 0; c < m; ++c) C.gt[c] -= Ma.dot(Vt_.col(C.id[c]));
    C.var = a.dot(C.A * a);
    // V has the intercept, so sum w gt = 0 over all samples
    double carried = 0, wg = 0;
    for (int c = 0; c < m; ++c) {
      carried += C.w[c] * C.gt[c] * C.gt[c];
      wg += C.w[c] * C.gt[c];
    }
    if (C.n0 > 0) {
      C.g0 = -wg / C.w0;
      carried += C.w0 * C.g0 * C.g0;
    }
    C.rest = std::max(0.0, C.var - carried);
  }

  // The |z| with the P value of a score that is z standard deviations from 0, by the saddlepoint approximation; |z|
  // itself where that fails.
  double tail_z(const EventCarriers& C, double z) const {
    if (!(C.var > 0)) return std::fabs(z);
    const double u = z * std::sqrt(C.var);
    const int m = static_cast<int>(C.id.size());
    const double s = N_->events == NullModel::kBinary
                         ? spa_z(BinomialCgf{C.gt.data(), C.mu.data(), m, C.n0, C.g0, C.mu0, C.rest}, u, C.var)
                         : spa_z(PoissonCgf{C.gt.data(), C.mu.data(), m, C.n0, C.g0, C.mu0, C.rest}, u, C.var);
    return std::isfinite(s) && s > 0 ? s : std::fabs(z);
  }

  // The coefficients of the first S1 columns of Z in a logistic model, whose one-step estimates are `step`, held together by
  // an anchor of c samples each (anchor.h; c < 0: the square root of the number of cases). Without an anchor (c = 0), and in
  // the Cox model, `step`.
  Eigen::VectorXd beta(EventCarriers& C, const Eigen::VectorXd& step, double c) const {
    if (c == 0 || N_->events != NullModel::kBinary) return step;
    const int m = static_cast<int>(C.id.size()), S1 = static_cast<int>(step.size());
    const std::size_t n = N_->n;
    AnchoredModel& F = C.model;
    F.c = c < 0 ? std::sqrt(mu_sum_) : c;
    F.A = C.A.topLeftCorner(S1, S1);
    F.n0 = C.n0;
    F.mu.assign(C.mu.begin(), C.mu.end());
    F.mu.push_back(C.n0 > 0 ? C.mu0 : 0.5);
    F.G.resize(static_cast<std::size_t>(S1) * (m + 1));
    Eigen::Map<Eigen::VectorXd> g0(F.G.data() + static_cast<std::size_t>(m) * S1, S1);
    g0.setZero();
    F.rest = F.A;
    Eigen::VectorXd sum = Eigen::VectorXd::Zero(S1);  // of w gt
    for (int i = 0; i < m; ++i) {
      double* gi = F.G.data() + static_cast<std::size_t>(i) * S1;
      const double* v = Vt_.data() + static_cast<std::size_t>(C.id[i]) * k_;
      for (int j = 0; j < S1; ++j) gi[j] = C.z[i] * E_[j * n + C.id[i]] - dot(C.M.data() + static_cast<std::size_t>(j) * k_, v, k_);
      for (int j = 0; j < S1; ++j) {
        sum[j] += C.w[i] * gi[j];
        for (int l = 0; l < S1; ++l) F.rest(l, j) -= C.w[i] * gi[l] * gi[j];
      }
    }
    if (C.n0 > 0) {
      g0 = -sum / C.w0;
      F.rest.noalias() -= C.w0 * g0 * g0.transpose();
    }
    return F.solve(step);
  }

 private:
  const NullModel* N_ = nullptr;
  const double* E_ = nullptr;
  int S_ = 0, k_ = 0;
  Eigen::MatrixXd Vt_;         // k x n: V by samples, as the carriers are read
  Eigen::MatrixXd VWE_, EWE_;  // V'W E (k x S), E'W E (S x S)
  double mu_sum_ = 0;  // the cases (events) of the null model, which are those of the data
};

}  // namespace plink4r
#endif
