// Check of the device pass (src/gpu/add_terms_gpu.cuh) against detail::add_terms (add_terms.hpp) on real blocks:
// the blocks are read as gcorreml_single_mcp reads them (eigen files, one trait's z, the cross-block kernels), then
// for each theta the device pass and the CPU terms are compared per block: ll (relative), every score entry relative
// to its scale max(|s_x|, sqrt(I_xx)), every AI entry relative to max(|I_xy|, sqrt(I_xx I_yy)). A double-precision
// reference from the same int16 kernels (V by LLT, V^{-1} explicitly) is the judge: GPU vs double decides; CPU vs double and
// GPU vs CPU are printed for information, with the worst GPU vs CPU score entry.
// thetas: (1) the flat fit's baseline and intercept, annotations 0; (2) every annotation at v_0 / 2 (even c) or
// v_0 / 5 (odd c); (3) as (2) with the odd annotations inactive (a selection pass); (4), (5): (2), (3) plus the
// diagonal component tau2 / lambda (GPU vs double only).
// usage: add_terms_gpu_check --eigen DIR --snps snp_table.tsv --sumstats trait.tsv --kernels XK_DIR --annot-cols c1,...
//        --blocks b1,b2,... [--thresh 0.995] [--streams 4] [--tau2-check 0.01]
#include <cmath>
#include <limits>
#include <iostream>
#include <map>
#include <sstream>
#include "../src/eigen_bin.hpp"
#include "../src/fit_flat.hpp"
#include "../src/io.hpp"
#include "../src/xkern.hpp"
#include "../src/gpu/add_terms_gpu.cuh"

using namespace gcorreml;

static std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string f; std::getline(ss, f, ',');) out.push_back(f);
  return out;
}

int main(int argc, char** argv) try {
  std::map<std::string, std::string> o;
  for (int i = 1; i + 1 < argc; i += 2) o[argv[i]] = argv[i + 1];
  for (const char* k : {"--eigen", "--snps", "--sumstats", "--kernels", "--annot-cols", "--blocks"})
    if (!o.count(k)) throw std::runtime_error(std::string("missing ") + k);
  const double thresh = o.count("--thresh") ? std::stod(o["--thresh"]) : 0.995;
  const std::vector<std::string> cols = split(o["--annot-cols"]);
  const int K = static_cast<int>(cols.size()), np = K + 2;
  Panel panel = read_panel(o["--snps"], cols);
  Sumstats ss = read_sumstats(o["--sumstats"], panel);
  std::map<int, int> at;
  for (std::size_t b = 0; b < panel.blocks.size(); ++b) at[panel.blocks[b]] = static_cast<int>(b);
  std::vector<AddBlock> blocks;
  std::vector<VectorXd> lam;
  std::vector<MatrixXd> W;
  std::vector<int> bnum;
  for (const std::string& s : split(o["--blocks"])) {
    const int bn = std::stoi(s), b = at.at(bn);
    EigenBlock16 eb = read_eigen_block16(o["--eigen"] + "/block" + s + ".eigen.bin", thresh);
    MatrixXd z(eb.m, 1);
    for (int i = 0; i < eb.m; ++i) z(i, 0) = ss.z[b][i];
    AddBlock bd;
    bd.w = project16(eb, z).col(0);
    read_xkern(o["--kernels"] + "/block" + s + ".xk.bin", bn, eb.k, K, thresh, bd);
    make_packr(bd);
    std::cout << "block " << bn << ": k " << eb.k << "\n";
    lam.push_back(eb.lam);
    W.push_back(bd.w);
    bnum.push_back(bn);
    blocks.push_back(std::move(bd));
  }
  const int B = static_cast<int>(blocks.size());
  FlatFit flat = fit_flat(lam, W, 1, 100, 1e-8, 4);
  const double v0 = flat.G(0, 0), e0 = flat.E(0, 0);
  GpuPassOpts go;
  if (o.count("--streams")) go.n_streams = std::stoi(o["--streams"]);
  DiagComponents d1(1), d2(2);  // {identity}; {identity, 1 / lambda}
  for (int b = 0; b < B; ++b) {
    const int k = static_cast<int>(lam[b].size());
    std::vector<float> one(k, 1.0f), inv(k);
    for (int l = 0; l < k; ++l) inv[l] = static_cast<float>(1.0 / lam[b][l]);
    d1[0].push_back(one); d2[0].push_back(one); d2[1].push_back(inv);
  }
  AddTermsGpu dev(blocks, K, d1, go);
  std::vector<VectorXd> th(3, VectorXd::Zero(np));
  th[0][0] = v0; th[0][K + 1] = e0;
  th[1] = th[0];
  for (int c = 0; c < K; ++c) th[1][1 + c] = v0 / (c % 2 == 0 ? 2.0 : 5.0);
  th[2] = th[1];
  std::vector<char> act(K, 1), act_p(np, 1);
  for (int c = 1; c < K; c += 2) { act[c] = 0; act_p[1 + c] = 0; th[2][1 + c] = 0; }
  // the diagonal component tau2 / lambda (gcorreml_single_mcp_*tau_gpu): thetas 4 and 5 = 2 and 3 plus tau2 (--tau2-check)
  const double tau2 = o.count("--tau2-check") ? std::stod(o["--tau2-check"]) : 0.01;
  const int np2 = np + 1;
  std::vector<VectorXd> th2(2, VectorXd::Zero(np2));
  th2[0].head(np) = th[1]; th2[0][np] = tau2;
  th2[1].head(np) = th[2]; th2[1][np] = tau2;
  std::vector<char> act_p2(np2, 1);
  for (int c = 1; c < K; c += 2) act_p2[1 + c] = 0;
  // double-precision reference: the same int16 kernels expanded to double, V by LLT, V^{-1} explicitly
  auto ref_terms = [&](const AddBlock& bd, const std::vector<MatrixXd>& F, const VectorXd& t_th, const std::vector<char>* a,
                       const std::vector<VectorXd>& Dl) {
    const int k = static_cast<int>(bd.w.size()), npx = static_cast<int>(t_th.size()), Jx = static_cast<int>(Dl.size());
    detail::AddTerms r;
    r.sc = VectorXd::Zero(npx);
    MatrixXd V = MatrixXd::Zero(k, k);
    for (int x = 0; x <= K; ++x) if (t_th[x] != 0 && F[x].size()) V += t_th[x] * F[x];
    for (int jd = 0; jd < Jx; ++jd) V.diagonal() += t_th[K + 1 + jd] * Dl[jd];
    Eigen::LLT<MatrixXd> llt(V);
    if (llt.info() != Eigen::Success) { r.ll = -std::numeric_limits<double>::infinity(); r.I = MatrixXd::Zero(npx, npx); return r; }
    const MatrixXd Lm = llt.matrixL();
    double logdet = 0;
    for (int i = 0; i < k; ++i) logdet += 2 * std::log(Lm(i, i));
    const VectorXd t = llt.solve(bd.w);
    r.ll = -0.5 * (logdet + bd.w.dot(t));
    const MatrixXd Vi = llt.solve(MatrixXd::Identity(k, k));
    MatrixXd R = MatrixXd::Zero(k, npx);
    for (int x = 0; x <= K; ++x) {
      const bool on = !(a && !(*a)[x]);
      if (!on || F[x].size() == 0) continue;
      const VectorXd Ft = F[x] * t;
      r.sc[x] = -0.5 * (Vi.cwiseProduct(F[x]).sum() - t.dot(Ft));
      R.col(x) = Ft;
    }
    for (int jd = 0; jd < Jx; ++jd) {
      const int x = K + 1 + jd;
      if (a && !(*a)[x]) continue;
      const VectorXd Dt = Dl[jd].cwiseProduct(t);
      r.sc[x] = -0.5 * (Vi.diagonal().dot(Dl[jd]) - t.dot(Dt));
      R.col(x) = Dt;
    }
    const MatrixXd LR = Lm.triangularView<Eigen::Lower>().solve(R);
    r.I = 0.5 * LR.transpose() * LR;
    return r;
  };
  // kernel x of a block in double (0: F_0; 1 + c: annotation c; empty when the annotation has no SNP in the block)
  auto expand = [&](const AddBlock& bd) {
    const int k = static_cast<int>(bd.w.size());
    std::vector<MatrixXd> F(K + 1);
    auto packed = [&](const AddBlock::PackR& P) {
      MatrixXd M(k, k);
      for (int j = 0; j < k; ++j)
        for (int l = j; l < k; ++l)
          M(l, j) = M(j, l) = static_cast<double>(bd.r[l]) * bd.r[j] * P.g[j] * P.q[SymI16::off(k, j) + (l - j)];
      return M;
    };
    F[0] = packed(bd.F0r);
    for (int c = 0; c < K; ++c) {
      if (bd.Fdr[c].k > 0) F[1 + c] = packed(bd.Fdr[c]);
      else if (bd.Gc[c].cols() > 0) {
        const ColsI16& G = bd.Gc[c];
        MatrixXd Gd(k, G.cols());
        for (int u = 0; u < G.cols(); ++u) for (int l = 0; l < k; ++l) Gd(l, u) = static_cast<double>(G.s[u]) * G.col(u)[l];
        F[1 + c] = Gd * Gd.transpose();
      }
    }
    return F;
  };
  // largest relative differences of x against the reference y, on y's scales; worst score entry
  struct Diff { double ll = 0, sc = 0, I = 0; int wb = -1, wx = -1; };
  auto cmp = [&](const detail::AddTerms& x, const detail::AddTerms& y, int b, Diff& d) {
    d.ll = std::max(d.ll, std::abs(x.ll - y.ll) / std::max(1e-300, std::abs(y.ll)));
    const int npx = static_cast<int>(y.sc.size());
    for (int i = 0; i < npx; ++i) {
      const double si = std::max(std::abs(y.sc[i]), std::sqrt(std::abs(y.I(i, i))));
      if (si > 0) {
        const double v = std::abs(x.sc[i] - y.sc[i]) / si;
        if (v > d.sc) { d.sc = v; d.wb = b; d.wx = i; }
      }
      for (int j = 0; j < npx; ++j) {
        const double sij = std::max(std::abs(y.I(i, j)), std::sqrt(std::abs(y.I(i, i) * y.I(j, j))));
        if (sij > 0) d.I = std::max(d.I, std::abs(x.I(i, j) - y.I(i, j)) / sij);
      }
    }
  };
  std::vector<std::vector<detail::AddTerms>> gt(3), ct(3, std::vector<detail::AddTerms>(B)), rt(3, std::vector<detail::AddTerms>(B));
  for (int it = 0; it < 3; ++it) {
    const std::vector<char>* a = it == 2 ? &act : nullptr;
    dev.pass(th[it], it == 2 ? &act_p : nullptr, gt[it]);
    for (int b = 0; b < B; ++b) ct[it][b] = detail::add_terms(blocks[b], th[it], a);
  }
  std::vector<std::vector<detail::AddTerms>> gt2(2), rt2(2, std::vector<detail::AddTerms>(B));
  {
    AddTermsGpu dev2(blocks, K, d2, go);
    for (int it = 0; it < 2; ++it) dev2.pass(th2[it], it == 1 ? &act_p2 : nullptr, gt2[it]);
  }
  for (int b = 0; b < B; ++b) {
    const std::vector<MatrixXd> F = expand(blocks[b]);
    const int k = static_cast<int>(lam[b].size());
    const VectorXd one = VectorXd::Ones(k), inv = lam[b].cwiseInverse();
    for (int it = 0; it < 3; ++it) rt[it][b] = ref_terms(blocks[b], F, th[it], it == 2 ? &act_p : nullptr, {one});
    for (int it = 0; it < 2; ++it) rt2[it][b] = ref_terms(blocks[b], F, th2[it], it == 1 ? &act_p2 : nullptr, {one, inv});
  }
  int bad = 0;
  for (int it = 0; it < 3; ++it) {
    Diff gd, cd, gc;
    for (int b = 0; b < B; ++b) { cmp(gt[it][b], rt[it][b], b, gd); cmp(ct[it][b], rt[it][b], b, cd); cmp(gt[it][b], ct[it][b], b, gc); }
    const bool ok = gd.ll <= 1e-6 && gd.sc <= 1e-3 && gd.I <= 1e-3;
    const std::string lab = "theta " + std::to_string(it + 1) + (it == 2 ? " (odd annotations inactive)" : "");
    std::cout << lab << ": GPU vs double: ll " << gd.ll << ", score " << gd.sc << ", AI " << gd.I << (ok ? "  PASS" : "  FAIL") << "\n";
    std::cout << lab << ": CPU vs double: ll " << cd.ll << ", score " << cd.sc << ", AI " << cd.I << "  (information)\n";
    std::cout << lab << ": GPU vs CPU:    ll " << gc.ll << ", score " << gc.sc << ", AI " << gc.I << "  (information)\n";
    if (gc.wb >= 0) {
      const int b = gc.wb, x = gc.wx;
      std::cout << lab << ": worst GPU vs CPU score entry: block " << bnum[b] << ", parameter " << x << ": GPU " << gt[it][b].sc[x]
                << ", CPU " << ct[it][b].sc[x] << ", double " << rt[it][b].sc[x] << ", sqrt(I_xx) " << std::sqrt(std::abs(ct[it][b].I(x, x))) << "\n";
    }
    bad += !ok;
  }
  for (int it = 0; it < 2; ++it) {  // the diagonal component 1 / lambda: GPU vs double only (no CPU counterpart)
    Diff gd;
    for (int b = 0; b < B; ++b) cmp(gt2[it][b], rt2[it][b], b, gd);
    const bool ok = gd.ll <= 1e-6 && gd.sc <= 1e-3 && gd.I <= 1e-3;
    std::cout << "theta " << it + 4 << " (theta " << it + 2 << " plus tau2 " << tau2 << " / lambda" << (it == 1 ? ", odd annotations inactive" : "")
              << "): GPU vs double: ll " << gd.ll << ", score " << gd.sc << ", AI " << gd.I << (ok ? "  PASS" : "  FAIL") << std::endl;
    bad += !ok;
  }
  {  // set_diag (block_e_profile.cuh): the identity scaled per block by s_b, against double; then restored, bit for bit
    std::vector<std::vector<float>> ds(B);
    std::vector<double> sb(B);
    for (int b = 0; b < B; ++b) {
      sb[b] = 0.5 + 0.4 * (b % 5);
      ds[b].assign(lam[b].size(), static_cast<float>(sb[b]));
    }
    dev.set_diag(0, ds);
    std::vector<detail::AddTerms> gs, gr;
    dev.pass(th[1], nullptr, gs);
    dev.set_diag(0, d1[0]);
    dev.pass(th[1], nullptr, gr);
    Diff gd;
    double same = 0;
    for (int b = 0; b < B; ++b) {
      const std::vector<MatrixXd> F = expand(blocks[b]);
      const VectorXd sone = VectorXd::Constant(lam[b].size(), sb[b]);
      cmp(gs[b], ref_terms(blocks[b], F, th[1], nullptr, {sone}), b, gd);
      same = std::max(same, std::abs(gr[b].ll - gt[1][b].ll) + (gr[b].sc - gt[1][b].sc).cwiseAbs().maxCoeff());
    }
    const bool ok = gd.ll <= 1e-6 && gd.sc <= 1e-3 && gd.I <= 1e-3 && same == 0;
    std::cout << "set_diag (identity times s_b per block, theta 2): GPU vs double: ll " << gd.ll << ", score " << gd.sc
              << ", AI " << gd.I << "; restored vs first pass: " << same << (ok ? "  PASS" : "  FAIL") << std::endl;
    bad += !ok;
  }
  std::cout << (bad ? "FAILED" : "all checks passed") << " (criteria: ll 1e-6, score and AI 1e-3 of scale)\n";
  return bad != 0;
} catch (const std::exception& e) {
  std::cerr << "add_terms_gpu_check error: " << e.what() << "\n";
  return 2;
}
