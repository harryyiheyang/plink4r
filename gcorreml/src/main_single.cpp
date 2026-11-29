// gcorreml_single: single-trait stratified REML from GWAS summary statistics and blockwise eigen LD.
// Heritability, the LDSC-type intercept and annotation enrichment tau, with the shrinkage of tau
// chosen by K-fold cross-validation over LD blocks. See README.md.
#include <chrono>
#include <cstring>
#include <iostream>
#include <sstream>
#include <thread>

#include "fit_flat.hpp"
#include "single_data.hpp"

extern "C" void openblas_set_num_threads(int) __attribute__((weak));

using namespace gcorreml;

namespace {

struct Args {
  std::string eigen_dir, snps, sumstats, out = "gcorreml_single";
  std::vector<std::string> annot_cols;
  double thresh = 0, chi2_min = 80, n_div = 1000;
  int threads = 0;
  SingleOpts so;
};

std::vector<std::string> split(const std::string& s, char sep = ',') {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string f; std::getline(ss, f, sep);) out.push_back(f);
  return out;
}
std::vector<double> numbers(const std::string& s) {
  std::vector<double> v;
  for (const auto& x : split(s)) v.push_back(std::stod(x));
  return v;
}

Args parse(int argc, char** argv) {
  Args a;
  auto need = [&](int& i) -> std::string {
    if (++i >= argc) throw std::runtime_error("missing value after " + std::string(argv[i - 1]));
    return argv[i];
  };
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--eigen") a.eigen_dir = need(i);
    else if (k == "--snps") a.snps = need(i);
    else if (k == "--sumstats") a.sumstats = need(i);
    else if (k == "--annot-cols") a.annot_cols = split(need(i));
    else if (k == "--out") a.out = need(i);
    else if (k == "--thresh") a.thresh = std::stod(need(i));
    else if (k == "--clip-chi2-min") a.chi2_min = std::stod(need(i));
    else if (k == "--clip-n-div") a.n_div = std::stod(need(i));
    else if (k == "--threads") a.threads = std::stoi(need(i));
    else if (k == "--maxit") a.so.maxit = std::stoi(need(i));
    else if (k == "--tol") a.so.tol = std::stod(need(i));
    else if (k == "--mix-v") a.so.mix_v = numbers(need(i));
    else if (k == "--mix-share") a.so.mix_share = numbers(need(i));
    else if (k == "--phi-grid") a.so.phi_grid = numbers(need(i));
    else if (k == "--cv-folds") a.so.cv_folds = std::stoi(need(i));
    else if (k == "--cv-patience") a.so.cv_patience = std::stoi(need(i));
    else throw std::runtime_error("unknown option " + k);
  }
  if (a.eigen_dir.empty() || a.snps.empty() || a.sumstats.empty() || a.annot_cols.empty())
    throw std::runtime_error(
        "usage: gcorreml_single --eigen DIR --snps snp_table.tsv --sumstats trait.ma --annot-cols c1,c2,...\n"
        "        [--out prefix] [--thresh x] [--threads n] [--clip-chi2-min 80] [--clip-n-div 1000]\n"
        "        [--mix-v 1,10,100] [--mix-share 45,35,20]\n"
        "        [--phi-grid 1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1] [--cv-folds 5] [--cv-patience 2]\n"
        "        [--maxit 60] [--tol 1e-8]");
  if (a.so.mix_v.size() != a.so.mix_share.size()) throw std::runtime_error("--mix-v and --mix-share differ in length");
  if (a.so.phi_grid.empty()) throw std::runtime_error("--phi-grid is empty");
  if (a.so.cv_folds < 2) throw std::runtime_error("--cv-folds must be at least 2");
  return a;
}

double jk_se(const std::vector<double>& x) {
  const int B = static_cast<int>(x.size());
  double m = 0;
  for (double v : x) m += v;
  m /= B;
  double s = 0;
  for (double v : x) s += (v - m) * (v - m);
  return std::sqrt(s * (B - 1.0) / B);
}

double seconds(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

}  // namespace

int main(int argc, char** argv) try {
  const auto t_start = std::chrono::steady_clock::now();
  Args a = parse(argc, argv);
  if (a.threads <= 0) a.threads = std::max(1u, std::thread::hardware_concurrency());
  a.so.threads = a.threads;
  if (openblas_set_num_threads) openblas_set_num_threads(1);  // blocks run in parallel, BLAS stays serial

  SingleData D = load_single(a.eigen_dir, a.snps, a.sumstats, a.annot_cols, a.thresh, a.chi2_min, a.n_div, a.threads);
  const int B = static_cast<int>(D.blocks.size());
  const int C = static_cast<int>(a.annot_cols.size());
  const double n = D.n, m_tot = D.m_tot;
  const VectorXd& abar = D.abar;
  const auto t_proj = std::chrono::steady_clock::now();
  std::cerr << "read+project: " << seconds(t_start, t_proj) << " s\n";

  FlatFit flat = fit_flat(D.lam, D.W, 1, a.so.maxit, a.so.tol, a.threads);
  const auto t_flat = std::chrono::steady_clock::now();
  std::cerr << "flat fit: " << seconds(t_proj, t_flat) << " s (" << flat.iters << " iterations), h2 "
            << flat.G(0, 0) * m_tot / n << ", intercept " << flat.E(0, 0) << "\n";

  SingleFit fit = fit_strat_single(D.blocks, flat.G(0, 0), flat.E(0, 0), a.so);
  const auto t_fit = std::chrono::steady_clock::now();
  std::cerr << "stratified fit: " << seconds(t_flat, t_fit) << " s (" << fit.passes << " passes over the data, "
            << fit.path.size() << " values of phi, selected phi " << fit.phi << ")\n";

  // derived quantities and their LOBO jackknife standard errors
  // per-SNP effect variance: var_j = s0 + sum_c a_jc s_c, s_c = (g / n) tau_c, s0 = (g / n)(1 - tau' abar)
  auto derive = [&](const VectorXd& th) {
    VectorXd d(C + 3);  // h2, intercept, s0, s_1..s_C
    const double g = th[C];
    d[0] = g * m_tot / n;
    d[1] = th[C + 1];
    d[2] = g / n * (1.0 - th.head(C).dot(abar));
    for (int c = 0; c < C; ++c) d[3 + c] = g / n * th[c];
    return d;
  };
  const VectorXd hat = derive(fit.theta);
  std::vector<std::vector<double>> jd(C + 3, std::vector<double>(B)), jt(C, std::vector<double>(B));
  for (int b = 0; b < B; ++b) {
    const VectorXd d = derive(fit.theta_jk[b]);
    for (int i = 0; i < C + 3; ++i) jd[i][b] = d[i];
    for (int c = 0; c < C; ++c) jt[c][b] = fit.theta_jk[b][c];
  }

  std::ofstream sum(a.out + "_summary.tsv");
  sum << "h2\th2_se\tintercept\tintercept_se\tphi\tloglik\tpasses\n"
      << hat[0] << "\t" << jk_se(jd[0]) << "\t" << hat[1] << "\t" << jk_se(jd[1]) << "\t" << fit.phi << "\t"
      << fit.ll << "\t" << fit.passes << "\n";
  std::ofstream to(a.out + "_tau.tsv");
  to << "annot\ttau\ttau_se";
  for (std::size_t m = 0; m < a.so.mix_v.size(); ++m) to << "\tresp" << m + 1;
  to << "\n";
  for (int c = 0; c < C; ++c) {
    to << a.annot_cols[c] << "\t" << fit.theta[c] << "\t" << jk_se(jt[c]);
    for (std::size_t m = 0; m < a.so.mix_v.size(); ++m) to << "\t" << fit.resp(c, m);
    to << "\n";
  }
  std::ofstream so(a.out + "_sigma2.tsv");
  so << "component\tsigma2\tsigma2_se\n" << "baseline\t" << hat[2] << "\t" << jk_se(jd[2]) << "\n";
  for (int c = 0; c < C; ++c) so << a.annot_cols[c] << "\t" << hat[3 + c] << "\t" << jk_se(jd[3 + c]) << "\n";
  std::ofstream cv(a.out + "_cv.tsv");
  cv << "phi\tcv_loglik\tloglik\tpasses\n";
  cv.precision(12);
  for (const auto& p : fit.path) cv << p.phi << "\t" << p.cv << "\t" << p.ll << "\t" << p.passes << "\n";
  std::cerr << "total: " << seconds(t_start, std::chrono::steady_clock::now()) << " s; outputs " << a.out
            << "_summary.tsv, _tau.tsv, _sigma2.tsv, _cv.tsv\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "gcorreml_single error: " << e.what() << "\n";
  return 1;
}
