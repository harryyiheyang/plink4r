// gcorreml_single_mcp_gpu: gcorreml_single_mcp (main_single_mcp.cpp) with the passes on one GPU. Model: V = v_0 F_0 +
// sum_c v_c F_c + e I; the intercept e free. Start: the flat fit (v_0, e), as the CPU entry. Run: single_mcp_run.cuh.
#include <sstream>
#include "single_mcp_run.cuh"

int main(int argc, char** argv) {
  using namespace gcorreml;
  SingleMcpModel m;
  m.program = "gcorreml_single_mcp_gpu";
  m.diag = {elementwise([](double) { return 1.0; }, true)};  // e I
  m.start = [](const StartInput& in) {
    ModelStart s;
    double g, e;
    flat_start(in, g, e);
    s.theta0 = VectorXd::Zero(in.K + 2);
    s.theta0[0] = g; s.theta0[in.K + 1] = e;
    ParamSpec pe; pe.name = "intercept"; pe.role = ParamSpec::NOISE;
    s.diag_spec = {pe};
    std::ostringstream o; o << "flat fit: h2 " << g * in.m_tot / in.n << ", intercept " << e;
    s.note = o.str();
    return s;
  };
  return run_single_mcp(argc, argv, m);
}
