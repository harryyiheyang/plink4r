// gcorreml_single_mcp_emix_gpu: the tau model (gcorreml_single_mcp_tau_gpu) with a block-specific intercept drawn from a fixed
// grid with fixed prior weights [PI 2026-12-13: "1/1.3/1.8/2.5/5，比例是xxx（最后最稀有）"; "prior weights不能看数据"]:
//   w_b ~ sum_k pi_k N(0, v_0 F_0 + sum_c v_c F_c + s_k I + tau2 Lambda^-1),
// the intercept parameter fixed at 1 (its component scaled by s_k per class, mix_pass.cuh), tau2 genome-wide, free (>= 0,
// not penalised) or fixed by --tau2. Start: v_0 by moments at the prior mean intercept sum_k pi_k s_k with tau2 = 0 (or the
// fixed value), then Newton on (v_0, tau2) with the annotations at 0 under the mixture. Run: single_mcp_mix_run.cuh.
#include <sstream>
#include "single_mcp_mix_run.cuh"

int main(int argc, char** argv) {
  using namespace gcorreml;
  SingleMcpModel m;
  m.program = "gcorreml_single_mcp_emix_gpu";
  m.diag = {elementwise([](double) { return 1.0; }, true), elementwise([](double l) { return 1.0 / l; })};  // s_k I, tau2 Lambda^-1
  m.options = {{"--tau2", "[--tau2 x (default: estimated, >= 0)]"}};
  m.start = [](const StartInput& in) {
    ModelStart s;
    const bool tfix = in.opt.count("--tau2") > 0;
    s.theta0 = VectorXd::Zero(in.K + 3);
    s.theta0[0] = v0_moments(in, in.e_mean); s.theta0[in.K + 1] = 1.0; s.theta0[in.K + 2] = tfix ? in.opt.at("--tau2") : 0.0;
    ParamSpec pe; pe.name = "intercept"; pe.role = ParamSpec::NOISE; pe.fixed = true;
    ParamSpec pt; pt.name = "tau2"; pt.role = ParamSpec::NOISE; pt.fixed = tfix; pt.lower = 0.0;
    s.diag_spec = {pe, pt};
    s.pre = {0};
    if (!tfix) s.pre.push_back(in.K + 2);
    std::ostringstream o; o << "start: v_0 by moments at the prior mean intercept " << in.e_mean << " (moment h2 "
                            << s.theta0[0] * in.m_tot / in.n << "), tau2 " << s.theta0[in.K + 2] << (tfix ? " (fixed)" : "");
    s.note = o.str();
    return s;
  };
  return run_single_mcp_mix(argc, argv, m);
}
