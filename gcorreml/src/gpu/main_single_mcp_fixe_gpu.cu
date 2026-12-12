// gcorreml_single_mcp_fixe_gpu: the intercept held fixed (--intercept, default 1) [PI: "固定intercept是1，然后用矫正特征值"].
// Model: V = v_0 F_0 + sum_c v_c F_c + e I, e fixed. Start: v_0 by moments at e, then Newton on v_0 alone with the
// annotations at 0. The intercept is written as given, its SE NA. Run: single_mcp_run.cuh.
#include <sstream>
#include "single_mcp_run.cuh"

int main(int argc, char** argv) {
  using namespace gcorreml;
  SingleMcpModel m;
  m.program = "gcorreml_single_mcp_fixe_gpu";
  m.diag = {elementwise([](double) { return 1.0; }, true)};  // e I
  m.options = {{"--intercept", "[--intercept 1]"}};
  m.start = [](const StartInput& in) {
    ModelStart s;
    const double e = in.opt.count("--intercept") ? in.opt.at("--intercept") : 1.0;
    s.theta0 = VectorXd::Zero(in.K + 2);
    s.theta0[0] = v0_moments(in, e); s.theta0[in.K + 1] = e;
    ParamSpec pe; pe.name = "intercept"; pe.role = ParamSpec::NOISE; pe.fixed = true;
    s.diag_spec = {pe};
    s.pre = {0};
    std::ostringstream o; o << "start at fixed intercept " << e << ": moment h2 " << s.theta0[0] * in.m_tot / in.n;
    s.note = o.str();
    return s;
  };
  return run_single_mcp(argc, argv, m);
}
