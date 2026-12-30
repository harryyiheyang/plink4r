// Conditional weights: the score weights of panel SNPs that the target lacks are predicted onto the target SNPs
// that have no weight; weights on SNPs in both are kept as they are.
// The whole computation is this one entry (the caller only reads the tables and writes the result):
//   1. quad_match (quad_match.h): target -> panel and weights -> panel (each on the panel build that places more
//      rows), and, when both are on the same build, the weights outside the panel -> target directly; a variant
//      repeated within the target or the weights is an error (dup = 0) or left out with every copy (dup = 1);
//   2. per LD block with weights to move (a weighted panel row absent from the target): O = the block rows in the
//      target without a weight (the receivers), M = every other row of the block; B_M = the weights of the rows
//      absent from the target, Bk = the kept weights (rows in both), each in panel orientation on the standardized
//      scale (times sd = sqrt(2 p (1 - p)), p = panel A1Freq); cond_weight_block (la_kernel.cpp) gives
//      Delta_O = (R_OO + delta I)^{-1} R_OM B_M and the score variance lost (with and without the move) and total;
//   3. Delta back to the allele scale of the target (/ sd, times the target's sign).
// Blocks run longest first, OpenMP over blocks; the dense algebra uses the instruction set chosen at run time.
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include "host.h"
#include "eigen_walk.h"
#include "la_dispatch.h"
#include "quad_match.h"
#include "missing.h"
#include "resources.h"
#include "weight_condition.h"

namespace plink4r {
namespace {

const char* cw_method_name(int code) {
  switch (code) { case 1: return "missing"; case 2: return "eigen"; case 3: return "typed"; default: return "none"; }
}

}  // namespace

ConditionedWeights weight_condition(const PanelColumns& panel, const VariantColumns& target, const VariantColumns& weight,
                                    const MatrixView<double>& W, double thresh, double delta, int slice, int dup, int threads) {
  const int T = resolve_threads(threads);
  if (!(delta > 0)) stop("delta must be > 0");
  const int np = static_cast<int>(panel.chr.size()), nt = static_cast<int>(target.chr.size()),
            nw = static_cast<int>(weight.chr.size()), q = W.ncol();
  if (W.nrow() != nw) stop("W must have one row per weight");
  const int na = kMissingInt;
  const std::vector<double>& pf = panel.freq;
  const std::vector<int>& pidx = panel.index;
  // 1. matching
  const std::vector<int>&pc = panel.chr, &p37 = panel.bp37, &p38 = panel.bp38, &tb = target.bp, &wb = weight.bp;
  std::vector<int> tc = target.chr, wc = weight.chr;
  const std::vector<std::string> pa1 = upper_all(panel.a1), pa2 = upper_all(panel.a2), ta1 = upper_all(target.a1),
                                 ta2 = upper_all(target.a2), wa1 = upper_all(weight.a1), wa2 = upper_all(weight.a2);
  const Quad P0{&pc, &p37, &pa1, &pa2}, P1{&pc, &p38, &pa1, &pa2}, Tq{&tc, &tb, &ta1, &ta2},
      Wq{&wc, &wb, &wa1, &wa2};
  // repeated variants within the target or the weights: an error, or every copy left out (chromosome code 0)
  const std::vector<char> tdup = quad_dup(Tq, na), wdup = quad_dup(Wq, na);
  for (const auto* d : {&tdup, &wdup}) {
    const bool is_t = d == &tdup;
    int nd = 0, first = -1;
    for (std::size_t j = 0; j < d->size(); ++j) if ((*d)[j]) { ++nd; if (first < 0) first = static_cast<int>(j); }
    if (nd && dup == 0)
      stop("%d %s rows repeat a variant (CHR, BP, allele pair), the first at row %d: give dup = \"drop\" to leave them out",
                 nd, is_t ? "target" : "weight", first + 1);
    std::vector<int>& chr = is_t ? tc : wc;
    for (std::size_t j = 0; j < d->size(); ++j) if ((*d)[j]) chr[j] = 0;
  }
  int bt = 0, bw = 0;
  const QuadHit th = quad_match_best(P0, P1, Tq, na, bt);
  const QuadHit wh = quad_match_best(P0, P1, Wq, na, bw);
  if (th.n == 0) stop("no target SNP found in the panel (by CHR, BP37 or BP38 and alleles): check the build and chromosome coding");
  if (wh.n == 0) stop("no weight SNP found in the panel (by CHR, BP37 or BP38 and alleles): check the build and chromosome coding");
  // weights outside the panel -> target directly, only when both tables are on the same build
  std::vector<int> wc_out, wb_out;
  std::vector<std::string> wa1_out, wa2_out;
  std::vector<int> out_idx;
  if (bt == bw)
    for (int j = 0; j < nw; ++j)
      if (wh.row[j] < 0 && wc[j] > 0) { out_idx.push_back(j); wc_out.push_back(wc[j]); wb_out.push_back(wb[j]); wa1_out.push_back(wa1[j]); wa2_out.push_back(wa2[j]); }
  const Quad Wo{&wc_out, &wb_out, &wa1_out, &wa2_out};
  QuadHit dh;
  if (!out_idx.empty()) dh = quad_match(Tq, Wo, na);
  // panel row -> target row (and sign), panel row -> weight row (and sign)
  std::vector<int> p2t(np, -1), p2w(np, -1), p2ts(np, 0), p2ws(np, 0);
  for (int j = 0; j < nt; ++j) if (th.row[j] >= 0) { p2t[th.row[j]] = j; p2ts[th.row[j]] = th.sign[j]; }
  for (int j = 0; j < nw; ++j) if (wh.row[j] >= 0) { p2w[wh.row[j]] = j; p2ws[wh.row[j]] = wh.sign[j]; }
  ConditionedWeights res;
  const std::size_t Nt = nt;
  res.beta.assign(Nt * q, 0.0); res.delta.assign(Nt * q, 0.0); res.w.assign(Nt * q, 0.0);
  res.target_panel.assign(nt, 0); res.target_weight.assign(nt, 0);
  std::vector<std::string>& wstat = res.weight_status;
  wstat.assign(nw, "lost");
  for (int j = 0; j < nw; ++j) if (wdup[j]) wstat[j] = "duplicate";
  auto sd_of = [&](int r) { const double p = pf[r]; return (std::isfinite(p) && p > 0 && p < 1) ? std::sqrt(2 * p * (1 - p)) : 0.0; };
  for (int j = 0; j < nt; ++j) res.target_panel[j] = th.row[j] >= 0;
  for (int r = 0; r < np; ++r)
    if (p2t[r] >= 0 && p2w[r] >= 0) {
      const int t = p2t[r], w = p2w[r];
      const double s = static_cast<double>(p2ts[r]) * p2ws[r];  // weight A1 vs target A1
      for (int c = 0; c < q; ++c) res.beta[c * Nt + t] = s * W(w, c);
      res.target_weight[t] = 1;
      wstat[w] = "target";
    }
  for (std::size_t j = 0; j < out_idx.size(); ++j)
    if (dh.row[j] >= 0) {
      const int t = dh.row[j], w = out_idx[j];
      for (int c = 0; c < q; ++c) res.beta[c * Nt + t] = dh.sign[j] * W(w, c);
      res.target_weight[t] = 1;
      wstat[w] = "target";
    }
  // 2. blocks with weights to move
  std::map<int, std::string> bfile;
  for (std::size_t i = 0; i < panel.blocks.size(); ++i) bfile[panel.blocks[i]] = panel.files[i];
  std::map<int, std::vector<int>> rows_of;
  for (int r = 0; r < np; ++r) rows_of[panel.block[r]].push_back(r);
  std::vector<int> job_block;
  std::vector<std::string> job_file;
  std::vector<std::vector<int>> job_rows;  // panel rows of the block
  for (auto& kv : rows_of) {
    bool move = false;
    for (int r : kv.second) if (p2w[r] >= 0 && p2t[r] < 0) { move = true; break; }
    if (!move) continue;
    const auto f = bfile.find(kv.first);
    if (f == bfile.end()) stop("no eigen.bin given for block %d", kv.first);
    job_block.push_back(kv.first); job_file.push_back(f->second); job_rows.push_back(kv.second);
  }
  const int nb = static_cast<int>(job_block.size());
  const LaFns& LA = la();
  std::vector<std::string> meth(nb);
  std::vector<int> mm(nb), kk(nb), nobs(nb), nmiss(nb), nmw(nb);
  std::vector<std::vector<double>> lost(nb, std::vector<double>(q)), lost0(nb, std::vector<double>(q)),
      total(nb, std::vector<double>(q));
  std::vector<std::vector<std::pair<int, std::vector<double>>>> add(nb);  // (target row, delta on its allele scale)
  std::vector<char> has_obs(nb, 0);
  const auto cost = [](int, int m, int k) { return static_cast<double>(m) * k * k; };
  const auto step = [&](int i, const EigenBlock& ld) {
    mm[i] = ld.m; kk[i] = ld.k;
    std::vector<int> row_at(ld.m, -1);  // eigen row -> panel row
    for (int r : job_rows[i]) {
      const int x = pidx[r];
      if (x < 0 || x >= ld.m) throw std::runtime_error("panel Index outside the block");
      row_at[x] = r;
    }
    std::vector<int> obs, miss;
    for (int x = 0; x < ld.m; ++x) (row_at[x] >= 0 && p2t[row_at[x]] >= 0 && p2w[row_at[x]] < 0 ? obs : miss).push_back(x);
    const int no = static_cast<int>(obs.size()), nm = static_cast<int>(miss.size());
    std::vector<double> B(static_cast<std::size_t>(nm) * q, 0.0), Bk(static_cast<std::size_t>(nm) * q, 0.0);
    int nw_m = 0;
    for (int a = 0; a < nm; ++a) {
      const int r = row_at[miss[a]];
      if (r < 0 || p2w[r] < 0) continue;
      const bool kept = p2t[r] >= 0;
      if (!kept) ++nw_m;
      std::vector<double>& dst = kept ? Bk : B;
      const double f = p2ws[r] * sd_of(r);
      for (int c = 0; c < q; ++c) dst[static_cast<std::size_t>(c) * nm + a] = f * W(p2w[r], c);
    }
    nobs[i] = no; nmiss[i] = nm; nmw[i] = nw_m; has_obs[i] = no > 0;
    std::vector<double> D(static_cast<std::size_t>(no) * q, 0.0);
    char e[256] = {0};
    const int code = LA.cond_weight_block(ld.U.data(), ld.m, ld.k, ld.lambda.data(), obs.data(), no, miss.data(), nm,
                                          B.data(), Bk.data(), q, delta, slice, D.data(), lost[i].data(), lost0[i].data(),
                                          total[i].data(), e);
    if (code < 0) throw std::runtime_error(e);
    meth[i] = cw_method_name(code);
    for (int a = 0; a < no; ++a) {
      const int r = row_at[obs[a]];
      const double sd = sd_of(r);
      if (sd <= 0) continue;
      std::vector<double> v(q);
      for (int c = 0; c < q; ++c) v[c] = p2ts[r] * D[static_cast<std::size_t>(c) * no + a] / sd;
      add[i].emplace_back(p2t[r], std::move(v));
    }
  };
  const std::vector<double> sec = eigen_walk(job_file, job_block, thresh, T, cost, step);
  // 3. delta on the target rows; status of the moved weights
  for (int i = 0; i < nb; ++i) {
    for (const auto& tv : add[i])
      for (int c = 0; c < q; ++c) res.delta[c * Nt + tv.first] += tv.second[c];
    for (int r : job_rows[i])
      if (p2w[r] >= 0 && p2t[r] < 0)
        wstat[p2w[r]] = sd_of(r) <= 0 ? "no_freq" : (has_obs[i] ? "moved" : "no_target_in_block");
  }
  for (std::size_t e = 0; e < res.w.size(); ++e) res.w[e] = res.beta[e] + res.delta[e];
  const std::size_t Nb = nb;
  res.kept.assign(Nb * q, missing_real()); res.kept_drop.assign(Nb * q, missing_real());
  for (int i = 0; i < nb; ++i)
    for (int c = 0; c < q; ++c)
      if (total[i][c] > 0) {
        res.kept[c * Nb + i] = 1 - lost[i][c] / total[i][c];
        res.kept_drop[c * Nb + i] = 1 - lost0[i][c] / total[i][c];
      }
  res.target_dup = tdup;
  res.build_target = bt; res.build_weight = bw; res.n_target_panel = th.n; res.n_weight_panel = wh.n;
  res.block = std::move(job_block); res.m = std::move(mm); res.k = std::move(kk); res.n_obs = std::move(nobs);
  res.n_miss = std::move(nmiss); res.n_miss_weighted = std::move(nmw); res.method = std::move(meth); res.seconds = sec;
  return res;
}

}  // namespace plink4r
