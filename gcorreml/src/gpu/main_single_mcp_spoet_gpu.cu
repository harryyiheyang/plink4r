// gcorreml_single_mcp_spoet_gpu: the tau2 model on S-POET-shrunk eigenvalues [PI 2026-12-12: "头部特征值有膨胀…用
// nonlinear shrinkage算neff"; "尾部质量 p - sum(特征值) 补上"]. Per block (k kept eigenvalues, p SNPs, n = --n-eff):
//   M = p - sum lambda (the tail mass), cbar = M / (p - k - k p / n), lambda'_t = lambda_t - cbar p / n
// (Wang & Fan 2017, Ann. Stat. 45:1342, doi:10.1214/16-AOS1487). The data are whitened by lambda', the kernels rescaled to
// it (single_mcp_run.cuh, lam_adjust). Model: V = v_0 F_0 + sum_c v_c F_c + e I + tau2 Lambda'^-1. n_eff fixed per run
// (profile it over a grid). Start as gcorreml_single_mcp_tau_gpu.
#include <sstream>
#include "single_mcp_run.cuh"

namespace {
struct Spoet { double M = 0, cbar = 0, shift = 0; };
inline Spoet spoet(const Eigen::VectorXd& lam, int p, double n) {
  Spoet s;
  const int k = static_cast<int>(lam.size());
  s.M = p - lam.sum();
  s.cbar = s.M / (p - k - static_cast<double>(k) * p / n);
  s.shift = s.cbar * p / n;
  return s;
}
}  // namespace

int main(int argc, char** argv) {
  using namespace gcorreml;
  SingleMcpModel m;
  m.program = "gcorreml_single_mcp_spoet_gpu";
  m.diag = {elementwise([](double) { return 1.0; }, true), elementwise([](double l) { return 1.0 / l; })};  // e I, tau2 Lambda'^-1
  m.options = {{"--n-eff", "--n-eff n (S-POET sample size, required)"}, {"--tau2", "[--tau2 x (default: estimated, >= 0)]"}};
  m.lam_adjust = [](const VectorXd& lam, int p, const std::map<std::string, double>& opt) {
    if (!opt.count("--n-eff")) throw std::runtime_error("--n-eff is required");
    const Spoet s = spoet(lam, p, opt.at("--n-eff"));
    const VectorXd la = lam.array() - s.shift;
    if (la.minCoeff() <= 0) throw std::runtime_error("--n-eff too small: a shrunk eigenvalue <= 0");
    return la;
  };
  m.block_header = "tail_mass\ttail_mass_shrunk\tcbar\tshift";  // from lambda' (the lam the run passes)
  m.block_info = [](const VectorXd& lamS, int p, const std::map<std::string, double>& opt) {
    const double n = opt.at("--n-eff"), k = static_cast<double>(lamS.size());
    const double MS = p - lamS.sum();               // = M + k shift
    const double cbar = MS / (p - k);               // M + k cbar p / n = cbar (p - k)
    const double shift = cbar * p / n;
    std::ostringstream x;
    x << MS - k * shift << "\t" << MS << "\t" << cbar << "\t" << shift;
    return x.str();
  };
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
                            << s.theta0[in.K + 2] << (tfix ? " (fixed)" : "") << "; n_eff " << in.opt.at("--n-eff");
    s.note = o.str();
    return s;
  };
  return run_single_mcp(argc, argv, m);
}
