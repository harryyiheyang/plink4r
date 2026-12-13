// Middle layer, GPU: the pass provider of the block-mixture intercept model, over any inner pass (RankPass) [PI 2026-12-13:
// "我们这里需要自己给尺度，我觉得就是1/1.3/1.8/2.5/5，比例是xxx（最后最稀有）"; "prior weights不能看数据，否则就是poster weights，有bias";
// "这是一开始我们猜一个比例"]. Each block b belongs to one class k of a fixed grid of intercept scales s_k with a fixed prior
// weight pi_k (guessed beforehand, never estimated from the data):
//   w_b ~ sum_k pi_k N(0, V_bk),  V_bk = sum_x theta_x C_x (x != e) + theta_e s_k D_e,b,
// D_e,b the intercept's diagonal component (ones), theta_e the intercept parameter (the model keeps it fixed at 1, so the
// class intercepts are s_k themselves). One inner pass per class with D_e scaled by s_k (set_diag); per block
//   ll_b = log sum_k pi_k exp(ll_bk),  r_bk = pi_k exp(ll_bk - ll_b)  (the block's posterior class probabilities),
//   score_b = sum_k r_bk score_bk     (exact: the derivative of ll_b),
//   AI_b = sum_k r_bk AI_bk - [sum_k r_bk sc_bk sc_bk' - score_b score_b']   (Louis: the complete-data average
//          information minus the between-class spread of the scores; used for the Newton direction and the sandwich bread;
//          the step is accepted on the exact ll_b). Without the correction (complete-data information only), 40 mock
//          replicates (tests/mix_pass_check.cpp data) gave tau2 SD / mean SE 1.22 and 12-15 passes; with it 0.93 and 8.5.
// K classes cost K inner passes. The posteriors of the last pass are kept for the outputs.
#ifndef GCORREML_MIX_PASS_CUH
#define GCORREML_MIX_PASS_CUH

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include "add_terms_gpu.cuh"

namespace gcorreml {

template <class Inner>
class MixPass {
 public:
  // inner: the pass with the model's components; je: the intercept's diagonal component; base[i]: its D_e for the inner
  // pass's i-th own block (as uploaded); scale, prior: the grid and its prior weights (prior sums to 1); B: all blocks
  MixPass(Inner& inner, int je, std::vector<std::vector<float>> base, std::vector<double> scale,
          std::vector<double> prior, int B)
      : in_(inner), je_(je), base_(std::move(base)), s_(std::move(scale)), pi_(std::move(prior)), B_(B) {
    if (s_.empty() || s_.size() != pi_.size()) throw std::runtime_error("mix_pass: grid and prior weights differ in length");
    double t = 0;
    for (std::size_t k = 0; k < s_.size(); ++k) {
      if (!(s_[k] > 0)) throw std::runtime_error("mix_pass: a grid scale is not positive");
      if (!(pi_[k] > 0)) throw std::runtime_error("mix_pass: a prior weight is not positive");
      t += pi_[k];
    }
    if (std::fabs(t - 1.0) > 1e-6) throw std::runtime_error("mix_pass: the prior weights do not sum to 1");
  }
  void set_w(const std::vector<AddBlock>& mine) { in_.set_w(mine); }
  void pass(const VectorXd& th, const std::vector<char>* active, std::vector<detail::AddTerms>& out) {
    const int K = static_cast<int>(s_.size());
    tk_.resize(K);
    for (int k = 0; k < K; ++k) {
      std::vector<std::vector<float>> d(base_);
      for (auto& v : d) for (float& x : v) x *= static_cast<float>(s_[k]);
      in_.set_diag(je_, d);
      in_.pass(th, active, tk_[k]);
    }
    out.resize(B_);
    post_.assign(static_cast<std::size_t>(B_) * K, 0.0);
    llk_.assign(static_cast<std::size_t>(B_) * K, 0.0);
    for (int b = 0; b < B_; ++b) {
      double mx = -std::numeric_limits<double>::infinity();
      for (int k = 0; k < K; ++k) {
        llk_[b * K + k] = tk_[k][b].ll;
        mx = std::max(mx, std::log(pi_[k]) + tk_[k][b].ll);
      }
      detail::AddTerms& r = out[b];
      const int np = static_cast<int>(tk_[0][b].sc.size());
      r.sc = VectorXd::Zero(np);
      r.I = MatrixXd::Zero(np, np);
      r.t_fac = r.t_all = 0;
      if (!std::isfinite(mx)) { r.ll = -std::numeric_limits<double>::infinity(); continue; }
      double z = 0;
      for (int k = 0; k < K; ++k) z += std::exp(std::log(pi_[k]) + tk_[k][b].ll - mx);
      r.ll = mx + std::log(z);
      for (int k = 0; k < K; ++k) {
        const double p = std::exp(std::log(pi_[k]) + tk_[k][b].ll - r.ll);
        post_[b * K + k] = p;
        if (p > 0) { r.sc += p * tk_[k][b].sc; r.I += p * tk_[k][b].I - p * tk_[k][b].sc * tk_[k][b].sc.transpose(); }
      }
      r.I += r.sc * r.sc.transpose();
    }
  }
  int n_classes() const { return static_cast<int>(s_.size()); }
  const std::vector<double>& scale() const { return s_; }
  const std::vector<double>& prior() const { return pi_; }
  // after a pass: posterior class probability of block b, class k; per-class ll_bk
  double post(int b, int k) const { return post_[static_cast<std::size_t>(b) * s_.size() + k]; }
  double ll_class(int b, int k) const { return llk_[static_cast<std::size_t>(b) * s_.size() + k]; }
  int n_params() const { return in_.n_params(); }
  int n_resident() const { return in_.n_resident(); }
  double kernel_gb() const { return in_.kernel_gb(); }
  double workspace_gb() const { return in_.workspace_gb(); }

 private:
  Inner& in_;
  int je_;
  std::vector<std::vector<float>> base_;
  std::vector<double> s_, pi_;
  int B_;
  std::vector<std::vector<detail::AddTerms>> tk_;
  std::vector<double> post_, llk_;
};

}  // namespace gcorreml
#endif
