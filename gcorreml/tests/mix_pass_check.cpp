// Check of src/gpu/mix_pass.cuh with the single-trait driver (fit_mcp_gpu.cuh) on the host, no GPU, no MPI: a mock inner
// pass with diagonal blocks, components (in the table's order) F_0 = lambda, F_1..F_K = lambda a_c (a_c 0/1 per direction),
// the intercept's diagonal D_e (scaled per class through set_diag) and tau2 / lambda:
//   V_bk = diag(v_0 lambda + sum_c v_c lambda a_c + theta_e s_k D_e + tau2 / lambda),  exact ll, score, AI per block.
// Data: every block draws its intercept class from the grid with the prior weights; annotation 1 enriched, the others null.
// Checks: (1) the mixture score against central differences of the mixture log-likelihood; (2) the mixture fit
// (theta_e fixed at 1) recovers v, tau2 within 4 sandwich SE and selects annotation 1 only; (3) the posterior classes
// against the truth. Printed for comparison: the same data fitted by the one-intercept model (e free).
// Build: make build/test/mix_pass_check.
#include <cmath>
#include <iostream>
#include <random>
#include "../src/gpu/fit_mcp_gpu.cuh"
#include "../src/gpu/mix_pass.cuh"

using namespace gcorreml;
using Eigen::MatrixXd;
using Eigen::VectorXd;

struct Mock {
  int K = 0;
  std::vector<VectorXd> lam, w;
  std::vector<MatrixXd> A;            // k x K annotation weights per block
  std::vector<std::vector<float>> D;  // the intercept's component
  void set_w(const std::vector<AddBlock>&) {}
  void set_diag(int j, const std::vector<std::vector<float>>& d) { if (j != 0) throw std::runtime_error("mock: j"); D = d; }
  int n_params() const { return K + 3; }
  int n_resident() const { return 0; }
  double kernel_gb() const { return 0; }
  double workspace_gb() const { return 0; }
  void pass(const VectorXd& th, const std::vector<char>* active, std::vector<detail::AddTerms>& out) {
    const int B = static_cast<int>(lam.size()), np = K + 3;
    out.resize(B);
    for (int b = 0; b < B; ++b) {
      detail::AddTerms& r = out[b];
      r.ll = 0; r.sc = VectorXd::Zero(np); r.I = MatrixXd::Zero(np, np);
      std::vector<double> c(np);
      for (int l = 0; l < lam[b].size(); ++l) {
        c[0] = lam[b][l];
        for (int a = 0; a < K; ++a) c[1 + a] = lam[b][l] * A[b](l, a);
        c[K + 1] = D[b][l];
        c[K + 2] = 1.0 / lam[b][l];
        double v = 0;
        for (int x = 0; x < np; ++x) v += th[x] * c[x];
        if (!(v > 0)) { r.ll = -std::numeric_limits<double>::infinity(); break; }
        const double t = w[b][l] / v;
        r.ll += -0.5 * (std::log(v) + w[b][l] * t);
        for (int x = 0; x < np; ++x) {
          if (active && !(*active)[x]) continue;
          r.sc[x] += -0.5 * (c[x] / v - t * c[x] * t);
          for (int y = 0; y < np; ++y) if (!active || (*active)[y]) r.I(x, y) += 0.5 * (c[x] * t) * (c[y] * t) / v;
        }
      }
    }
  }
};

int main() {
  std::mt19937_64 rng(11);
  const int B = 400, K = 3;
  const std::vector<double> grid = {1, 1.3, 1.8, 2.5, 5}, prior = {0.40, 0.30, 0.17, 0.10, 0.03};
  VectorXd truth(K + 3);
  truth << 0.004, 0.006, 0.0, 0.0, 1.0, 0.02;  // v_0, v_1 (enriched), v_2, v_3 (null), theta_e, tau2
  Mock mk;
  mk.K = K;
  std::vector<int> cls(B);
  std::discrete_distribution<int> pick(prior.begin(), prior.end());
  std::bernoulli_distribution ann(0.3);
  std::normal_distribution<double> nz;
  for (int b = 0; b < B; ++b) {
    const int k = 120 + 10 * (b % 15);
    VectorXd lam(k), w(k);
    MatrixXd A(k, K);
    for (int l = 0; l < k; ++l) {
      lam[l] = 300.0 * std::pow(0.95, l) + 0.05;
      for (int a = 0; a < K; ++a) A(l, a) = ann(rng);
    }
    cls[b] = pick(rng);
    for (int l = 0; l < k; ++l) {
      double v = truth[0] * lam[l] + grid[cls[b]] + truth[K + 2] / lam[l];
      for (int a = 0; a < K; ++a) v += truth[1 + a] * lam[l] * A(l, a);
      w[l] = std::sqrt(v) * nz(rng);
    }
    mk.lam.push_back(lam); mk.w.push_back(w); mk.A.push_back(A);
    mk.D.push_back(std::vector<float>(k, 1.0f));
  }
  const auto base = mk.D;
  std::vector<AddBlock> blocks(B);
  std::vector<std::vector<int>> nbr(B);
  MixPass<Mock> mix(mk, 0, base, grid, prior, B);
  // the intercept is the diagonal component 0 of the mock: param K + 1
  bool ok = true;
  {  // (1) score against central differences
    VectorXd th = truth;
    th[0] *= 1.1; th[K + 2] *= 0.8;
    std::vector<detail::AddTerms> r;
    mix.pass(th, nullptr, r);
    VectorXd sc = VectorXd::Zero(K + 3);
    for (auto& x : r) sc += x.sc;
    double worst = 0;
    for (int i : {0, 1, 2, K + 2}) {
      const double h = 1e-6 * std::max(1e-3, std::fabs(th[i]));
      auto tot = [&](double d) {
        VectorXd t2 = th; t2[i] += d;
        std::vector<detail::AddTerms> q;
        mix.pass(t2, nullptr, q);
        double s = 0;
        for (auto& x : q) s += x.ll;
        return s;
      };
      const double fd = (tot(h) - tot(-h)) / (2 * h);
      worst = std::max(worst, std::fabs(fd - sc[i]) / std::max(1.0, std::fabs(fd)));
    }
    std::cout << "(1) mixture score vs central differences: worst relative error " << worst << "\n";
    ok = ok && worst < 1e-4;
  }
  std::vector<ParamSpec> spec(K + 3);
  spec[0].name = "baseline"; spec[0].role = ParamSpec::BASELINE;
  for (int c = 0; c < K; ++c) { spec[1 + c].name = "a" + std::to_string(c + 1); spec[1 + c].role = ParamSpec::ANNOT; spec[1 + c].penalised = true; }
  spec[K + 1].name = "intercept"; spec[K + 1].role = ParamSpec::NOISE; spec[K + 1].fixed = true;
  spec[K + 2].name = "tau2"; spec[K + 2].role = ParamSpec::NOISE; spec[K + 2].lower = 0;
  McpOpts o;
  {  // (2) the mixture fit
    double em = 0;
    for (std::size_t k = 0; k < grid.size(); ++k) em += prior[k] * grid[k];
    VectorXd th0 = VectorXd::Zero(K + 3);
    th0[0] = 0.006; th0[K + 1] = 1.0;
    McpFit f = fit_mcp_gpu(blocks, nbr, spec, th0, {0, K + 2}, o, mix);
    std::cout << "(2) mixture fit:";
    for (int i = 0; i < K + 3; ++i) std::cout << " " << spec[i].name << " " << f.theta[i] << " (se " << std::sqrt(f.cov(i, i)) << ", truth " << truth[i] << ")";
    std::cout << "; passes " << f.passes << "\n";
    for (int i : {0, 1, K + 2}) ok = ok && std::fabs(f.theta[i] - truth[i]) < 4 * std::sqrt(f.cov(i, i));
    ok = ok && f.selected[0] && !f.selected[1] && !f.selected[2];
    std::vector<detail::AddTerms> r;
    mix.pass(f.theta, nullptr, r);
    int hit = 0;
    std::vector<double> mp(grid.size(), 0.0);
    for (int b = 0; b < B; ++b) {
      int best = 0;
      for (int k = 0; k < (int)grid.size(); ++k) { mp[k] += mix.post(b, k) / B; if (mix.post(b, k) > mix.post(b, best)) best = k; }
      hit += best == cls[b];
    }
    std::cout << "(3) posterior classes: largest-posterior class = truth in " << hit << " of " << B << " blocks; mean posterior";
    for (double p : mp) std::cout << " " << p;
    std::cout << "\n";
    ok = ok && hit > 0.6 * B;
  }
  {  // the same data, one intercept (e free, the tau model)
    mk.set_diag(0, base);
    spec[K + 1].fixed = false;
    VectorXd th0 = VectorXd::Zero(K + 3);
    th0[0] = 0.006; th0[K + 1] = 1.5;
    McpFit f = fit_mcp_gpu(blocks, nbr, spec, th0, {0, K + 1, K + 2}, o, mk);
    std::cout << "one-intercept fit (for comparison):";
    for (int i = 0; i < K + 3; ++i) std::cout << " " << spec[i].name << " " << f.theta[i] << " (se " << std::sqrt(f.cov(i, i)) << ")";
    std::cout << "\n";
  }
  std::cout << (ok ? "PASS" : "FAIL") << "\n";
  return ok ? 0 : 1;
}
