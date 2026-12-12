// gcorreml_single_mcp_tau_gpu: intercept free plus tau2 / lambda (as b93c426's epr, on the GPU with the cross-block
// kernels): the comparison of gcorreml_single_mcp_fixe_tau_gpu. tau2 free (>= 0, not penalised) or fixed by --tau2.
// Model: V = v_0 F_0 + sum_c v_c F_c + e I + tau2 Lambda^-1. Start: the flat fit (v_0, e) with tau2 = 0 (or the fixed
// value), then Newton on (v_0, e, tau2) with the annotations at 0. Run: single_mcp_run.cuh.
#include <sstream>
#include "single_mcp_run.cuh"

int main(int argc, char** argv) {
  using namespace gcorreml;
  SingleMcpModel m;
  m.program = "gcorreml_single_mcp_tau_gpu";
  m.diag = {elementwise([](double) { return 1.0; }, true), elementwise([](double l) { return 1.0 / l; })};  // e I, tau2 Lambda^-1
  m.options = {{"--tau2", "[--tau2 x (default: estimated, >= 0)]"}};
  m.start = [](const StartInput& in) {
    ModelStart s;
    const bool tfix = in.opt.count("--tau2") > 0;
    double g, e;
    flat_start(in, g, e);
    s.theta0 = VectorXd::Zero(in.K + 3);
    s.theta0[0] = g; s.theta0[in.K + 1] = e; s.theta0[in.K + 2] = tfix ? in.opt.at("--tau2") : 0.0;
    ParamSpec pe; pe.name = "intercept"; pe.role = ParamSpec::NOISE;
    ParamSpec pt; pt.name = "tau2"; pt.role = ParamSpec::NOISE; pt.fixed = tfix; pt.lower = 0.0;
    s.diag_spec = {pe, pt};
    if (!tfix) s.pre = {0, in.K + 1, in.K + 2};
    std::ostringstream o; o << "flat fit: h2 " << g * in.m_tot / in.n << ", intercept " << e << "; tau2 start "
                            << s.theta0[in.K + 2] << (tfix ? " (fixed)" : "");
    s.note = o.str();
    return s;
  };
  return run_single_mcp(argc, argv, m);
}
