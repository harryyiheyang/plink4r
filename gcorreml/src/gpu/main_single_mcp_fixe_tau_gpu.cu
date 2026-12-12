// gcorreml_single_mcp_fixe_tau_gpu: intercept fixed (--intercept, default 1) plus an isotropic noise variance of z, tau2,
// which is tau2 / lambda_l after whitening (the diagonal component 1 / lambda of the block's kept eigenvalues) [PI: "e=1+tauI";
// Robust SparsePro]. tau2 free (>= 0, not penalised) or fixed by --tau2. Model: V = v_0 F_0 + sum_c v_c F_c + e I + tau2 Lambda^-1.
// Start: v_0 by moments at e with tau2 = 0 (or the fixed value), then Newton on (v_0, tau2) with the annotations at 0 (the
// MCP starts from the baseline fit that holds tau2, as b93c426). Run: single_mcp_run.cuh.
#include <sstream>
#include "single_mcp_run.cuh"

int main(int argc, char** argv) {
  using namespace gcorreml;
  SingleMcpModel m;
  m.program = "gcorreml_single_mcp_fixe_tau_gpu";
  m.diag = {elementwise([](double) { return 1.0; }, true), elementwise([](double l) { return 1.0 / l; })};  // e I, tau2 Lambda^-1
  m.options = {{"--intercept", "[--intercept 1]"}, {"--tau2", "[--tau2 x (default: estimated, >= 0)]"}};
  m.start = [](const StartInput& in) {
    ModelStart s;
    const double e = in.opt.count("--intercept") ? in.opt.at("--intercept") : 1.0;
    const bool tfix = in.opt.count("--tau2") > 0;
    s.theta0 = VectorXd::Zero(in.K + 3);
    s.theta0[0] = v0_moments(in, e); s.theta0[in.K + 1] = e; s.theta0[in.K + 2] = tfix ? in.opt.at("--tau2") : 0.0;
    ParamSpec pe; pe.name = "intercept"; pe.role = ParamSpec::NOISE; pe.fixed = true;
    ParamSpec pt; pt.name = "tau2"; pt.role = ParamSpec::NOISE; pt.fixed = tfix; pt.lower = 0.0;
    s.diag_spec = {pe, pt};
    s.pre = {0};
    if (!tfix) s.pre.push_back(in.K + 2);
    std::ostringstream o; o << "start at fixed intercept " << e << ", tau2 " << s.theta0[in.K + 2] << (tfix ? " (fixed)" : "")
                            << ": moment h2 " << s.theta0[0] * in.m_tot / in.n;
    s.note = o.str();
    return s;
  };
  return run_single_mcp(argc, argv, m);
}
