// Middle layer, GPU over MPI ranks: the per-block profile of the intercept at a fitted model (a diagnostic of
// locus-specific inflation; no new model). The signal and every other diagonal parameter stay at the fit theta; block b
// gets its own intercept e_b in place of the common e:
//   V_b = sum_x theta_x C_x (x != e) + e_b D_e,b,   D_e,b the intercept's diagonal component of block b (ones).
// e_b enters the device as a per-block multiplier of D_e (D_e,b := (e_b / e) D_e,b with theta_e = e kept), so the pass is
// the model's own and one pass gives every block's ll_b, its score and average information in e_b:
//   d ll_b / d e_b = sc_b,e / s_b,   AI in e_b = AI_b,ee / s_b^2,   s_b = e_b / e.
// Per block, Newton on e_b from e (the common value): a step that lowers ll_b is halved at the next pass; e_b is kept
// >= floor. After `passes` passes: e_b, its SE 1 / sqrt(AI), ll_b at e and at e_b. The diagonal component is restored
// at the end. A block whose Cholesky fails at a trial e_b (ll -inf) has the step halved.
#ifndef GCORREML_BLOCK_E_PROFILE_CUH
#define GCORREML_BLOCK_E_PROFILE_CUH

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include "add_terms_gpu.cuh"

namespace gcorreml {

struct BlockEOpts {
  int passes = 8;          // passes of the per-block Newton
  double floor = 1e-3;     // lower bound of e_b
  double tol = 1e-4;       // a block whose last Newton step is below tol (in e units) is held
};

struct BlockEProfile {
  std::vector<double> e, se, ll0, ll;  // per block of all B: e_b, SE, ll_b at the common e, ll_b at e_b
  std::vector<int> halvings;
  int passes = 0;
};

// dev: the pass of the fit (RankPass, or any provider with pass() and set_diag()); theta: the fit; ie: the
// intercept's parameter index, je its diagonal component; base[i]: D_e of this rank's block idx[i] as uploaded; B: all blocks
template <class Pass>
BlockEProfile block_e_profile(Pass& dev, const VectorXd& theta, int ie, int je,
                              const std::vector<std::vector<float>>& base, const std::vector<int>& idx, int B,
                              const BlockEOpts& o) {
  const double e = theta[ie];
  if (!(e > 0)) throw std::runtime_error("block_e_profile: the common intercept is not positive");
  BlockEProfile r;
  r.e.assign(B, e); r.se.assign(B, std::numeric_limits<double>::quiet_NaN());
  r.ll0.assign(B, 0.0); r.ll.assign(B, 0.0); r.halvings.assign(B, 0);
  std::vector<double> step(B, 0.0), cur_e(B, e), cur_ll(B, -std::numeric_limits<double>::infinity());
  std::vector<char> held(B, 0);
  std::vector<detail::AddTerms> bt;
  auto upload = [&](const std::vector<double>& eb) {
    std::vector<std::vector<float>> d(base.size());
    for (std::size_t i = 0; i < base.size(); ++i) {
      const float s = static_cast<float>(eb[idx[i]] / e);
      d[i] = base[i];
      for (float& x : d[i]) x *= s;
    }
    dev.set_diag(je, d);
  };
  std::vector<double> trial(B, e);
  for (int it = 0; it < o.passes; ++it) {
    if (it > 0) upload(trial);
    dev.pass(theta, nullptr, bt);
    ++r.passes;
    bool any = false;
    for (int b = 0; b < B; ++b) {
      const double llb = bt[b].ll;
      if (it == 0) r.ll0[b] = llb;
      if (!(llb >= cur_ll[b])) {  // worse (or failed): back to the current point, half the step
        if (it == 0) throw std::runtime_error("block_e_profile: a block fails at the common intercept");
        step[b] *= 0.5;
        ++r.halvings[b];
        trial[b] = std::max(o.floor, cur_e[b] + step[b]);
        any = true;
        continue;
      }
      cur_e[b] = trial[b]; cur_ll[b] = llb;
      const double s = cur_e[b] / e;
      const double g = bt[b].sc[ie] / s, h = bt[b].I(ie, ie) / (s * s);
      r.se[b] = h > 0 ? 1.0 / std::sqrt(h) : std::numeric_limits<double>::quiet_NaN();
      if (held[b] || !(h > 0)) { held[b] = 1; continue; }
      step[b] = g / h;
      if (std::fabs(step[b]) < o.tol) { held[b] = 1; continue; }
      trial[b] = std::max(o.floor, cur_e[b] + step[b]);
      step[b] = trial[b] - cur_e[b];
      any = true;
    }
    if (!any) break;
  }
  for (int b = 0; b < B; ++b) { r.e[b] = cur_e[b]; r.ll[b] = cur_ll[b]; }
  dev.set_diag(je, base);  // restore the model's component
  return r;
}

}  // namespace gcorreml
#endif
