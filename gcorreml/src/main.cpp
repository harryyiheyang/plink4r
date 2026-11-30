// gcorreml: joint REML of genetic covariance (gcov), estimation-error covariance (ecov) and
// shared annotation enrichment from GWAS summary statistics and blockwise eigen LD (eigen.bin).
// Pure C++ command line tool; see README.md.
#include <chrono>
#include <thread>
#include <cstring>
#include <iostream>
#include <sstream>

#include "eigen_bin.hpp"
#include "fit_flat.hpp"
#include "fit_strat.hpp"
#include "fit_fm.hpp"
#include "io.hpp"
#include "test_fm.hpp"

using namespace gcorreml;

namespace {

struct Args {
  std::string eigen_dir, snps, out = "gcorreml";
  std::vector<std::string> sumstats, annot_cols;
  double thresh = 0, chi2_min = 0, n_div = 1000;  // chi2_min 0 = no clipping (default)
  int maxit = 60, threads = 0;
  double tol = 1e-8;
  bool shrink = true, test_fm = false, fm = false;
  int fm_rank = 0;
  std::vector<double> mix_v = {1, 10, 100}, mix_share = {45, 35, 20};
};

std::vector<std::string> split(const std::string& s, char sep = ',') {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string f; std::getline(ss, f, sep);) out.push_back(f);
  return out;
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
    else if (k == "--sumstats") a.sumstats = split(need(i));
    else if (k == "--annot-cols") a.annot_cols = split(need(i));
    else if (k == "--out") a.out = need(i);
    else if (k == "--thresh") a.thresh = std::stod(need(i));
    else if (k == "--clip-chi2-min") a.chi2_min = std::stod(need(i));
    else if (k == "--clip-n-div") a.n_div = std::stod(need(i));
    else if (k == "--maxit") a.maxit = std::stoi(need(i));
    else if (k == "--tol") a.tol = std::stod(need(i));
    else if (k == "--threads") a.threads = std::stoi(need(i));
    else if (k == "--no-shrink") a.shrink = false;
    else if (k == "--test-fm") a.test_fm = true;
    else if (k == "--fm") a.fm = true;
    else if (k == "--fm-rank") a.fm_rank = std::stoi(need(i));
    else if (k == "--mix-v") { auto v = split(need(i)); a.mix_v.clear(); for (auto& x : v) a.mix_v.push_back(std::stod(x)); }
    else if (k == "--mix-share") { auto v = split(need(i)); a.mix_share.clear(); for (auto& x : v) a.mix_share.push_back(std::stod(x)); }
    else throw std::runtime_error("unknown option " + k);
  }
  if (a.eigen_dir.empty() || a.snps.empty() || a.sumstats.size() < 1)
    throw std::runtime_error(
        "usage: gcorreml --eigen DIR --snps snp_table.tsv --sumstats t1.ma,t2.ma[,...]\n"
        "        [--annot-cols c1,c2,...] [--out prefix] [--thresh x] [--threads n]\n"
        "        [--clip-chi2-min X (0 = no clip, default)] [--clip-n-div 1000] [--no-shrink]\n"
        "        [--mix-v 1,10,100] [--mix-share 45,35,20] [--maxit 60] [--tol 1e-8]");
  if (a.mix_v.size() != a.mix_share.size()) throw std::runtime_error("--mix-v and --mix-share differ in length");
  return a;
}

// Derived outputs from a parameter vector [tau?, vechG, vechE].
struct Derived {
  MatrixXd Om, E;
  VectorXd tau;
};
Derived derive(const VectorXd& th, int C, const Vech& vh, double m_tot, const VectorXd& n) {
  Derived d;
  d.tau = th.head(C);
  MatrixXd G = vh.unpack(th.data() + C);
  d.E = vh.unpack(th.data() + C + vh.p);
  d.Om = G * m_tot;
  for (int s = 0; s < vh.T; ++s)
    for (int t = 0; t < vh.T; ++t) d.Om(s, t) /= std::sqrt(n[s] * n[t]);
  return d;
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

}  // namespace

int main(int argc, char** argv) try {
  auto t_start = std::chrono::steady_clock::now();
  Args a = parse(argc, argv);
  const int T = static_cast<int>(a.sumstats.size());
  if (a.threads <= 0) a.threads = std::max(1u, std::thread::hardware_concurrency());

  Panel panel = read_panel(a.snps, a.annot_cols);
  const int B = static_cast<int>(panel.blocks.size());
  const int C = static_cast<int>(a.annot_cols.size());
  std::vector<Sumstats> ss;
  VectorXd n(T);
  for (int t = 0; t < T; ++t) {
    ss.push_back(read_sumstats(a.sumstats[t], panel, a.chi2_min, a.n_div));
    n[t] = ss[t].n_median;
    std::cerr << a.sumstats[t] << ": matched " << ss[t].matched << ", missing " << ss[t].missing
              << " (z=0), median N " << n[t] << ", extreme |z| (chi2 > max(80, N/1000)): "
              << ss[t].extreme << (a.chi2_min > 0 ? " (clipped)" : " (kept)") << "\n";
  }

  // read blocks, project
  double m_tot = 0;
  std::vector<BlockData> bd(B);
  std::vector<VectorXd> lam(B);
  std::vector<MatrixXd> W(B);
#pragma omp parallel for schedule(dynamic) num_threads(a.threads) reduction(+ : m_tot)
  for (int b = 0; b < B; ++b) {
    EigenBlock eb = read_eigen_block(a.eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin",
                                     a.thresh);
    if (eb.m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": eigen.bin rows " +
                               std::to_string(eb.m) + " != snp table rows " + std::to_string(panel.snp[b].size()));
    m_tot += eb.m;
    MatrixXd Z(eb.m, T);
    for (int t = 0; t < T; ++t)
      for (int i = 0; i < eb.m; ++i) Z(i, t) = ss[t].z[b][i];
    MatrixXd w = eb.U.transpose() * Z;
    for (int i = 0; i < eb.k; ++i) w.row(i) /= std::sqrt(eb.lam[i]);
    lam[b] = eb.lam;
    W[b] = w;
    bd[b].lam = eb.lam;
    bd[b].W = w;
    if (C > 0) {
      bd[b].Yf = (eb.lam.cwiseSqrt().asDiagonal() * eb.U.transpose()).cast<float>();
      bd[b].Ac.resize(eb.m, C);
      for (int i = 0; i < eb.m; ++i)
        for (int c = 0; c < C; ++c) bd[b].Ac(i, c) = panel.annot[b][i][c];
    }
  }
  VectorXd abar = VectorXd::Zero(C), vmult = VectorXd::Ones(C);
  if (C > 0) {  // center annotations at the global means
    VectorXd nonzero = VectorXd::Zero(C);
    for (int b = 0; b < B; ++b) {
      abar += bd[b].Ac.colwise().sum().transpose();
      nonzero += (bd[b].Ac.array() != 0.0).cast<double>().colwise().sum().matrix().transpose();
    }
    abar /= m_tot;
    // sparse annotations (coverage <= 1%) are barely penalized: prior variance x 100  [PI's call]
    for (int c = 0; c < C; ++c)
      if (nonzero[c] / m_tot <= 0.01) vmult[c] = 100.0;
    for (int b = 0; b < B; ++b) bd[b].Ac.rowwise() -= abar.transpose();
    std::cerr << "annotation means:";
    for (int c = 0; c < C; ++c)
      std::cerr << " " << a.annot_cols[c] << "=" << abar[c]
                << (vmult[c] > 1 ? " (sparse: prior x100)" : "");
    std::cerr << "\n";
  }
  auto t_proj = std::chrono::steady_clock::now();
  std::cerr << "read+project: " << std::chrono::duration<double>(t_proj - t_start).count() << " s\n";

  Vech vh(T);
  FlatFit flat = fit_flat(lam, W, T, a.maxit, a.tol, a.threads);
  auto t_flat = std::chrono::steady_clock::now();
  std::cerr << "flat fit: " << std::chrono::duration<double>(t_flat - t_proj).count() << " s ("
            << flat.iters << " iterations)\n";

  StratFit strat;
  bool with_strat = C > 0;
  if (with_strat) {
    StratOpts so;
    so.maxit = a.maxit; so.tol = a.tol; so.threads = a.threads; so.shrink = a.shrink;
    so.mix_v = a.mix_v; so.mix_share = a.mix_share; so.vmult = vmult;
    strat = fit_strat(bd, flat.G, flat.E, so);
    auto t_s = std::chrono::steady_clock::now();
    std::cerr << "stratified fit: " << std::chrono::duration<double>(t_s - t_flat).count() << " s ("
              << strat.iters << " iterations)\n";
    if (a.test_fm) {
      FmTest ft = fm_score_test(bd, strat.tau, strat.G, strat.E, vh, a.annot_cols, a.threads);
      std::cerr << "fm score test: " << std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - t_s).count()
                << " s; G-projection check (max rel dev): " << ft.check << "\n";
      std::ofstream fo(a.out + "_fmtest.tsv");
      fo << "annot\tT2\tF\tdf1\tdf2\tp\n";
      for (const auto& r : ft.rows)
        fo << r.name << "\t" << r.T2 << "\t" << r.F << "\t" << r.df1 << "\t" << r.df2 << "\t"
           << r.p << "\n";
    }
    if (a.fm || a.fm_rank > 0) {
      auto t_f0 = std::chrono::steady_clock::now();
      // binary annotations: the quadratic diagonal merges with the linear kernel
      std::vector<bool> is_bin(C, true);
      for (int b = 0; b < B && C > 0; ++b)
        for (int i = 0; i < bd[b].Ac.rows(); ++i)
          for (int c = 0; c < C; ++c) {
            const double v = bd[b].Ac(i, c) + abar[c];
            if (v != 0.0 && v != 1.0) is_bin[c] = false;
          }
      std::vector<FmKernel> kers;
      if (a.fm_rank > 0) {
        // pure FM kernels: diagonal of each annotation (linear for binary, square for
        // continuous) and every pair, all under Tau = V V'
        kers.push_back({-1, -1, "baseline"});
        for (int c = 0; c < C; ++c)
          kers.push_back({c, is_bin[c] ? -1 : c, a.annot_cols[c]});
        for (int c = 0; c < C; ++c)
          for (int c2 = c + 1; c2 < C; ++c2)
            kers.push_back({c, c2, a.annot_cols[c] + "x" + a.annot_cols[c2]});
      } else {
        kers = fm_linear_kernels(a.annot_cols);
      }
      FmFit fm = fit_fm(bd, strat.tau, strat.G, strat.E, abar, vh, kers, a.threads);
      std::cerr << "fm fit (MINQUE at the partition weight): "
                << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_f0).count()
                << " s\n";
      // output scale: baseline and Theta like gcov (m_tot / sqrt(n_s n_t)); ecov unscaled.
      auto vidx2 = [&](int s, int t) { return s * T - s * (s - 1) / 2 + (t - s); };
      std::ofstream fo(a.out + "_fm.tsv");
      fo << "term\ttrait1\ttrait2\test\tse\tse_sw\n";
      const int Bn = static_cast<int>(fm.theta_jk.size());
      auto emit = [&](const std::string& term, int blk, bool scaled) {
        for (int s = 0; s < T; ++s)
          for (int t = s; t < T; ++t) {
            const int ix = blk * vh.p + vidx2(s, t);
            const double sca = scaled ? m_tot / std::sqrt(n[s] * n[t]) : 1.0;
            std::vector<double> xj;
            for (const auto& th : fm.theta_jk) xj.push_back(sca * th[ix]);
            double mje = 0; for (double v : xj) mje += v; mje /= Bn;
            double sje = 0; for (double v : xj) sje += (v - mje) * (v - mje);
            fo << term << "\t" << s + 1 << "\t" << t + 1 << "\t" << sca * fm.theta[ix] << "\t"
               << std::sqrt(sje * (Bn - 1.0) / Bn) << "\t"
               << sca * std::sqrt(std::max(fm.cov_sw(ix, ix), 0.0)) << "\n";
          }
      };
      const int NKf = static_cast<int>(kers.size());
      for (int kk = 0; kk < NKf; ++kk) emit(kers[kk].name, kk, true);
      emit("ecov", NKf, false);
      // Phase 3: stacked rank-K projection of the pure-FM kernel estimates
      if (a.fm_rank > 0) {
        const int pC = T * C;
        MatrixXd Tst = MatrixXd::Zero(pC, pC);
        for (int kk = 1; kk < NKf; ++kk) {
          MatrixXd Th = fm.Theta[kk - 1];
          for (int s2 = 0; s2 < T; ++s2)
            for (int t2 = 0; t2 < T; ++t2) Th(s2, t2) *= m_tot / std::sqrt(n[s2] * n[t2]);
          const int c1 = kers[kk].c1, c2 = kers[kk].c2 < 0 ? kers[kk].c1 : kers[kk].c2;
          if (c1 == c2) Tst.block(c1 * T, c1 * T, T, T) = Th;
          else {  // the pair kernel carries M + M', each off-diagonal block gets half
            Tst.block(c1 * T, c2 * T, T, T) = 0.5 * Th;
            Tst.block(c2 * T, c1 * T, T, T) = 0.5 * Th;
          }
        }
        Eigen::SelfAdjointEigenSolver<MatrixXd> est(Tst);
        std::cerr << "fm rank-" << a.fm_rank << " stacked spectrum (scaled):";
        for (int j = 0; j < pC; ++j) std::cerr << " " << est.eigenvalues()(pC - 1 - j);
        std::cerr << "\n";
        // A-metric Gauss-Newton rank fit in internal scale, then per-trait rescale of the rows
        double objv = 0;
        VectorXd phif;
        MatrixXd Vr = fm_rank_refine(fm, kers, vh, C, a.fm_rank, &objv, &phif);
        std::cerr << "fm ARD factor scales:";
        for (int f = 0; f < a.fm_rank; ++f) std::cerr << " " << phif[f];
        std::cerr << "\n";
        for (int c = 0; c < C; ++c)
          for (int t = 0; t < T; ++t) Vr.row(c * T + t) *= std::sqrt(m_tot / n[t]);
        // order factors by scaled norm
        std::vector<int> ord(a.fm_rank);
        for (int f = 0; f < a.fm_rank; ++f) ord[f] = f;
        std::sort(ord.begin(), ord.end(), [&](int x, int y) {
          return Vr.col(x).squaredNorm() > Vr.col(y).squaredNorm();
        });
        std::ofstream ro(a.out + "_fmrank.tsv");
        ro << "factor\teigval\tannot\ttrait\tloading\n";
        std::cerr << "fm rank fit: GN objective " << objv << "; factor norms^2";
        for (int f0 = 0; f0 < a.fm_rank; ++f0) {
          const int f = ord[f0];
          const double ev = Vr.col(f).squaredNorm();
          if (f0 < 5) std::cerr << " " << ev;
          for (int c = 0; c < C; ++c)
            for (int t = 0; t < T; ++t)
              ro << f0 + 1 << "\t" << ev << "\t" << a.annot_cols[c] << "\t" << t + 1 << "\t"
                 << Vr(c * T + t, f) << "\n";
        }
        std::cerr << "\n";
      }
      // Phase 2: MASH group mixture on the Theta_c blocks -> PIP and shrunk estimates
      // (linear-kernel path only; the rank-K grouping comes with the Phase 3 refinement)
      if (a.fm_rank == 0) {
      FmSel sel = fm_select(fm, strat.G, vh, C, a.mix_v, vmult);
      std::ofstream so2(a.out + "_fmsel.tsv");
      so2 << "annot\tpip";
      for (const auto& nm : sel.comp_names) so2 << "\t" << nm;
      so2 << "\ttop_eig_sel\n";
      for (int c = 0; c < C; ++c) {
        so2 << a.annot_cols[c] << "\t" << sel.pip[c];
        for (int j = 0; j < sel.resp.cols(); ++j) so2 << "\t" << sel.resp(c, j);
        MatrixXd Th = vh.unpack(sel.theta_sel.data() + (c + 1) * vh.p);
        for (int s2 = 0; s2 < T; ++s2)
          for (int t2 = 0; t2 < T; ++t2) Th(s2, t2) *= m_tot / std::sqrt(n[s2] * n[t2]);
        Eigen::SelfAdjointEigenSolver<MatrixXd> es2(Th);
        so2 << "\t" << es2.eigenvalues()(T - 1) << "\n";
      }
      std::cerr << "fm selection: phi " << sel.phi << ", PIP";
      for (int c = 0; c < C; ++c) std::cerr << " " << a.annot_cols[c] << "=" << sel.pip[c];
      std::cerr << "\n";
      }
      // per-annotation top direction (eigenvector of the scaled Theta; linear path)
      for (int c = 0; c < C && a.fm_rank == 0; ++c) {
        MatrixXd Th = fm.Theta[c];
        for (int s = 0; s < T; ++s)
          for (int t = 0; t < T; ++t) Th(s, t) *= m_tot / std::sqrt(n[s] * n[t]);
        Eigen::SelfAdjointEigenSolver<MatrixXd> es(Th);
        std::cerr << "fm " << a.annot_cols[c] << ": top eigenvalue "
                  << es.eigenvalues()(T - 1) << ", direction";
        for (int t = 0; t < T; ++t) std::cerr << " " << es.eigenvectors()(t, T - 1);
        std::cerr << "\n";
      }
    }
  }

  // outputs with LOBO jackknife SEs
  auto write_matrix = [&](const std::string& path, const MatrixXd& M) {
    std::ofstream o(path);
    for (int s = 0; s < M.rows(); ++s) {
      for (int t = 0; t < M.cols(); ++t) o << (t ? "\t" : "") << M(s, t);
      o << "\n";
    }
  };

  const int Cfit = with_strat ? C : 0;
  VectorXd th(Cfit + 2 * vh.p);
  if (with_strat) {
    th.head(C) = strat.tau;
    vh.pack(strat.G, th.data() + C);
    vh.pack(strat.E, th.data() + C + vh.p);
  } else {
    vh.pack(flat.G, th.data());
    vh.pack(flat.E, th.data() + vh.p);
  }
  Derived hat = derive(th, Cfit, vh, m_tot, n);
  const auto& jk = with_strat ? strat.theta_jk : flat.theta_jk;
  std::vector<Derived> djk;
  for (const auto& t : jk) djk.push_back(derive(t, Cfit, vh, m_tot, n));

  // SEs: LOBO jackknife is the default (most robust [PI's call]); the analytic sandwich
  // cov_sw = I^{-1} J I^{-1} is reported beside it. Delta method for Om and rg.
  const MatrixXd& csw = with_strat ? strat.cov_sw : flat.cov_sw;
  auto vidx = [&](int s, int t) { return s * T - s * (s - 1) / 2 + (t - s); };  // s <= t
  auto rg_se = [&](const MatrixXd& cov, int s, int t) {
    if (s == t) return 0.0;
    const int ix[3] = {Cfit + vidx(s, t), Cfit + vidx(s, s), Cfit + vidx(t, t)};
    const double sc3[3] = {m_tot / std::sqrt(n[s] * n[t]), m_tot / n[s], m_tot / n[t]};
    const double rg = hat.Om(s, t) / std::sqrt(hat.Om(s, s) * hat.Om(t, t));
    const double gr[3] = {1.0 / std::sqrt(hat.Om(s, s) * hat.Om(t, t)),
                          -0.5 * rg / hat.Om(s, s), -0.5 * rg / hat.Om(t, t)};
    double v = 0;
    for (int u = 0; u < 3; ++u)
      for (int w = 0; w < 3; ++w) v += gr[u] * sc3[u] * gr[w] * sc3[w] * cov(ix[u], ix[w]);
    return std::sqrt(std::max(v, 0.0));
  };

  std::ofstream sum(a.out + "_summary.tsv");
  sum << "trait1\ttrait2\tgcov\tgcov_se\trg\trg_se\tecov\tecov_se"
      << "\tgcov_se_sw\trg_se_sw\tecov_se_sw\n";
  for (int s = 0; s < T; ++s)
    for (int t = s; t < T; ++t) {
      std::vector<double> xg, xr, xe;
      for (const auto& d : djk) {
        xg.push_back(d.Om(s, t));
        xr.push_back(d.Om(s, t) / std::sqrt(d.Om(s, s) * d.Om(t, t)));
        xe.push_back(d.E(s, t));
      }
      const double rg = hat.Om(s, t) / std::sqrt(hat.Om(s, s) * hat.Om(t, t));
      const int ag = Cfit + vidx(s, t), ae = Cfit + vh.p + vidx(s, t);
      const double sca = m_tot / std::sqrt(n[s] * n[t]);
      sum << s + 1 << "\t" << t + 1 << "\t" << hat.Om(s, t) << "\t" << jk_se(xg) << "\t" << rg << "\t"
          << jk_se(xr) << "\t" << hat.E(s, t) << "\t" << jk_se(xe)
          << "\t" << sca * std::sqrt(csw(ag, ag)) << "\t" << rg_se(csw, s, t)
          << "\t" << std::sqrt(csw(ae, ae)) << "\n";
    }
  write_matrix(a.out + "_gcov.tsv", hat.Om);
  write_matrix(a.out + "_ecov.tsv", hat.E);
  if (with_strat) {
    std::ofstream to(a.out + "_tau.tsv");
    to << "annot\ttau\ttau_se";
    for (std::size_t m = 0; m < a.mix_v.size(); ++m) to << "\tresp" << m + 1;
    to << "\ttau_se_sw\n";
    for (int c = 0; c < C; ++c) {
      std::vector<double> xt;
      for (const auto& d : djk) xt.push_back(d.tau[c]);
      to << a.annot_cols[c] << "\t" << strat.tau[c] << "\t" << jk_se(xt);
      for (std::size_t m = 0; m < a.mix_v.size(); ++m) to << "\t" << strat.resp(c, m);
      to << "\t" << std::sqrt(csw(c, c)) << "\n";
    }
    std::cerr << "phi (mixture global scale): " << strat.phi << "\n";
  }
  std::cerr << "total: "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count()
            << " s; outputs " << a.out << "_summary.tsv";
  if (with_strat) std::cerr << ", _tau.tsv";
  std::cerr << ", _gcov.tsv, _ecov.tsv\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "gcorreml error: " << e.what() << "\n";
  return 1;
}
