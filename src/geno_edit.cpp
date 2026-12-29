// geno_edit.cpp: new or rewritten geno objects from existing ones: take (rows / columns / flip), merge, fill of the
// missing cells (geno_fill_cpp, geno_write_cells), the 0.01 grid, and the missing cells as CSR.

#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
#include "host.h"
#include "anchor_fill.h"
#include "geno_store.h"
#include "geno_access.h"

using namespace geno_store;

namespace geno_store {

// Rebuilds D of column j from (row, q) entries in ascending row order and refreshes the column's sums,
// plane statistics, mean and sd. The planes must already hold the final H.
template <class Entries>
void rebuild_col(Geno& g, std::size_t j, double unit, Entries&& each) {
  g.D[j] = DCol();
  g.D[j].unit = unit;
  DBuilder db(g, j);
  each([&](std::size_t i, int q) { if (q) db.add(i, h_at(g.G, j, i), q); });
  db.finish();
  plane_stats(g, j);
  col_stats(g, j);
}

// Exact flip of one stored cell x = h + q / k -> 2 - x (k int16 steps per allele), in the canonical form of a
// direct load (q = +k/2 becomes h + 1, q = -k/2).
inline void flip_cell(unsigned int& h, int& q, int k) {
  h = 2u - h;
  q = -q;
  if (q == k / 2 && h < 2u) { ++h; q = -(k / 2); }
}

// A fill value must keep the int16 part in range.
inline bool fill_value_ok(double f) {
  if (!std::isfinite(f)) return false;
  const double hf = std::min(2.0, std::max(0.0, std::floor(f + 0.5)));
  return std::fabs(16384.0 * (f - hf)) <= 32767.0;
}

// Rewrites the missing cells of column j: a cell takes its per-cell value when given (rows ci[k..end),
// ascending, values cg; the first of repeated rows wins), else fc when hasc, else keeps its value.
template <class RowT>
void fill_column(Geno& g, std::size_t j, bool hasc, double fc, const RowT* ci, const double* cg, std::size_t k,
                 std::size_t end) {
  const std::vector<std::uint32_t>& Mj = g.M[j];
  if (Mj.empty() || (!hasc && k == end)) return;
  const std::size_t m = Mj.size();
  std::vector<int> nq(m, 0);
  std::vector<unsigned char> nh(m, 0), chg(m, 0);
  bool any = false;
  for (std::size_t r = 0; r < m; ++r) {
    const std::size_t i = Mj[r];
    while (k < end && static_cast<std::size_t>(ci[k]) < i) ++k;
    double f;
    if (k < end && static_cast<std::size_t>(ci[k]) == i) f = cg[k];
    else if (hasc) f = fc;
    else continue;
    unsigned int h;
    int q;
    quantize_fill(f, g.D[j].unit, h, q);
    nh[r] = static_cast<unsigned char>(h);
    nq[r] = q;
    chg[r] = 1;
    any = true;
  }
  if (!any) return;
  const std::size_t W = g.G.words;
  u64* lo = g.G.bits.data() + 2 * j * W;
  u64* hi = lo + W;
  for (std::size_t r = 0; r < m; ++r) {
    if (!chg[r]) continue;
    const std::size_t i = Mj[r];
    const u64 bit = u64(1) << (i & 63u);
    lo[i >> 6] &= ~bit;
    hi[i >> 6] &= ~bit;
    if (nh[r] == 1) lo[i >> 6] |= bit;
    else if (nh[r] == 2) hi[i >> 6] |= bit;
  }
  const DCol old = std::move(g.D[j]);
  rebuild_col(g, j, old.unit, [&](auto&& emit) {  // old D entries merged with the new missing-cell values, rows ascending
    std::size_t r = 0, e = 0;
    for (std::size_t w = 0; w < old.mask.size(); ++w)
      for (u64 bits = old.mask[w]; bits; bits &= bits - 1) {
        const std::size_t i = 64 * w + __builtin_ctzll(bits);
        const int q = old.q[e++];
        for (; r < m && Mj[r] < i; ++r) if (chg[r]) emit(Mj[r], nq[r]);
        if (r < m && Mj[r] == i) { emit(i, chg[r] ? nq[r] : q); ++r; }
        else emit(i, q);
      }
    for (; r < m; ++r) if (chg[r]) emit(Mj[r], nq[r]);
  });
}

}  // namespace geno_store

// A new geno = rows x cols of ptr (0-based, any order; repeats allowed), each cell copied as stored (no
// refill); flip[c] (optional) stores 2 - x in output column c, exactly on (H, D): h -> 2 - h, q -> -q
// (q = +8192 -> h + 1, -8192). Missing-cell rows follow the selected rows. ptr is unchanged.
// [[Rcpp::export]]
SEXP geno_take_cpp(SEXP ptr, const Rcpp::IntegerVector& rows, const Rcpp::IntegerVector& cols,
                   const Rcpp::LogicalVector& flip, int threads) {
  Rcpp::XPtr<Geno> a(ptr);
  threads = resolve_threads(threads);
  const std::size_t n0 = a->n, n = rows.size(), p = cols.size();
  if (flip.size() && static_cast<std::size_t>(flip.size()) != p) plink4r::stop("flip must have one value per column.");
  const std::vector<int> rw(rows.begin(), rows.end()), cl(cols.begin(), cols.end());
  std::vector<char> fl(p, 0);
  for (int r : rw) if (r < 0 || static_cast<std::size_t>(r) >= n0) plink4r::stop("rows out of range.");
  for (std::size_t c = 0; c < p; ++c) {
    if (cl[c] < 0 || static_cast<std::size_t>(cl[c]) >= a->p) plink4r::stop("cols out of range.");
    if (flip.size()) {
      if (flip[c] == NA_LOGICAL) plink4r::stop("flip must not be NA.");
      fl[c] = flip[c] ? 1 : 0;
    }
  }
  Rcpp::XPtr<Geno> g(new Geno, true);
  init_geno(*g, n, p);
  g->dosage = a->dosage;
  const std::size_t W = g->G.words;
  #pragma omp parallel num_threads(threads)
  {
    std::vector<std::int16_t> qbuf(n0, 0);
    std::vector<u64> mbuf(a->G.words, 0);
    #pragma omp for schedule(dynamic, 16)
    for (std::ptrdiff_t cc = 0; cc < static_cast<std::ptrdiff_t>(p); ++cc) {
      const std::size_t c = static_cast<std::size_t>(cc), j = static_cast<std::size_t>(cl[c]);
      const DCol& dc = a->D[j];
      std::size_t e = 0;
      for (std::size_t w = 0; w < dc.mask.size(); ++w)
        for (u64 bits = dc.mask[w]; bits; bits &= bits - 1) qbuf[64 * w + __builtin_ctzll(bits)] = dc.q[e++];
      for (std::uint32_t i : a->M[j]) mbuf[i >> 6] |= u64(1) << (i & 63u);
      u64* lo = g->G.bits.data() + 2 * c * W;
      u64* hi = lo + W;
      g->D[c].unit = dc.unit;
      DBuilder db(*g, c);
      std::vector<std::uint32_t>& Mc = g->M[c];
      for (std::size_t r = 0; r < n; ++r) {
        const std::size_t i = static_cast<std::size_t>(rw[r]);
        unsigned int h = h_at(a->G, j, i);
        int q = qbuf[i];
        if (fl[c]) flip_cell(h, q, unit_steps(dc.unit));
        if (h == 1u) lo[r >> 6] |= u64(1) << (r & 63u);
        else if (h == 2u) hi[r >> 6] |= u64(1) << (r & 63u);
        if (q) db.add(r, h, q);
        if ((mbuf[i >> 6] >> (i & 63u)) & 1u) Mc.push_back(static_cast<std::uint32_t>(r));
      }
      db.finish();
      plane_stats(*g, c);
      g->nmiss[c] = static_cast<double>(Mc.size());
      e = 0;
      for (std::size_t w = 0; w < dc.mask.size(); ++w)
        for (u64 bits = dc.mask[w]; bits; bits &= bits - 1) qbuf[64 * w + __builtin_ctzll(bits)] = 0;
      for (std::uint32_t i : a->M[j]) mbuf[i >> 6] = 0;
    }
  }
  finish_stats(*g);
  return g;
}

// A new geno merged from the objects ptrs. cols(k, c) / rows(k, r) (0-based, -1 = none) give the column of
// object k that is output column c and the row of object k that is output row r. Cell (r, c) is copied as
// stored (H, D, and whether it is a missing cell) from the first object k with rows(k, r) >= 0 and
// cols(k, c) >= 0. A cell no object holds becomes a missing cell of the result, filled with the observed mean
// of its column (over the cells copied that are not missing cells; 0 when there is none). The objects of a
// column must share the unit of D. A column held by one object in the output row order (rows(k, r) = r, all
// its rows) is copied word by word. Returns list(ptr, uncovered = cells no object holds, per column).
// [[Rcpp::export]]
Rcpp::List geno_merge_cpp(Rcpp::List ptrs, const Rcpp::IntegerMatrix& cols, const Rcpp::IntegerMatrix& rows,
                          int threads) {
  threads = resolve_threads(threads);
  const std::size_t K = ptrs.size(), p = cols.ncol(), n = rows.ncol();
  if (!K || static_cast<std::size_t>(cols.nrow()) != K || static_cast<std::size_t>(rows.nrow()) != K)
    plink4r::stop("cols and rows must have one row per object.");
  const int* cm = cols.begin();
  const int* rm = rows.begin();
  auto col = [cm, K](std::size_t k, std::size_t c) { return cm[k + c * K]; };
  auto row = [rm, K](std::size_t k, std::size_t r) { return rm[k + r * K]; };
  std::vector<const Geno*> a(K);
  for (std::size_t k = 0; k < K; ++k) a[k] = Rcpp::XPtr<Geno>(static_cast<SEXP>(ptrs[k])).get();
  std::vector<char> ident(K, 1);  // object k holds exactly the output rows, in their order
  bool dosage = false;
  for (std::size_t k = 0; k < K; ++k) {
    dosage = dosage || a[k]->dosage;
    if (a[k]->n != n) ident[k] = 0;
    for (std::size_t r = 0; r < n; ++r) {
      const int i = row(k, r);
      if (i >= 0 && static_cast<std::size_t>(i) >= a[k]->n) plink4r::stop("rows out of range.");
      if (i != static_cast<int>(r)) ident[k] = 0;
    }
  }
  for (std::size_t c = 0; c < p; ++c) {
    double unit = 0;
    bool first = true;
    for (std::size_t k = 0; k < K; ++k) {
      const int j = col(k, c);
      if (j < 0) continue;
      if (static_cast<std::size_t>(j) >= a[k]->p) plink4r::stop("cols out of range.");
      const double u = a[k]->D[j].unit;
      if (!first && u != unit) plink4r::stop("The objects hold column %d in different units (hard calls / dosages).", static_cast<int>(c) + 1);
      unit = u;
      first = false;
    }
    if (first) plink4r::stop("A column comes from no object.");
  }
  Rcpp::XPtr<Geno> g(new Geno, true);
  init_geno(*g, n, p);
  g->dosage = dosage;
  const std::size_t W = g->G.words;
  std::vector<std::size_t> base(K + 1, 0);  // start of object k in the per-thread row buffers
  for (std::size_t k = 0; k < K; ++k) base[k + 1] = base[k] + a[k]->n;
  Rcpp::NumericVector unc(p);
  double* uncp = unc.begin();
  #pragma omp parallel num_threads(threads)
  {
    std::vector<std::int16_t> qbuf, qo;
    std::vector<unsigned char> mbuf, ho, st;  // st: 0 copied, 1 copied missing cell, 2 held by no object
    std::vector<std::size_t> ks;
    #pragma omp for schedule(dynamic, 16)
    for (std::ptrdiff_t cc = 0; cc < static_cast<std::ptrdiff_t>(p); ++cc) {
      const std::size_t c = static_cast<std::size_t>(cc);
      u64* lo = g->G.bits.data() + 2 * c * W;
      u64* hi = lo + W;
      std::vector<std::uint32_t>& Mc = g->M[c];
      ks.clear();
      for (std::size_t k = 0; k < K; ++k) if (col(k, c) >= 0) ks.push_back(k);
      g->D[c].unit = a[ks[0]]->D[col(ks[0], c)].unit;
      DBuilder db(*g, c);
      if (ident[ks[0]]) {  // the first object holds every row in order: its column as it is
        const Geno& s = *a[ks[0]];
        const std::size_t j = static_cast<std::size_t>(col(ks[0], c));
        const DCol& dc = s.D[j];
        std::copy(s.G.lo(j), s.G.lo(j) + (n + 63) / 64, lo);
        std::copy(s.G.hi(j), s.G.hi(j) + (n + 63) / 64, hi);
        g->D[c].q.reserve(dc.q.size());
        std::size_t e = 0;
        for (std::size_t w = 0; w < dc.mask.size(); ++w)
          for (u64 bits = dc.mask[w]; bits; bits &= bits - 1) {
            const std::size_t i = 64 * w + __builtin_ctzll(bits);
            db.add(i, h_at(s.G, j, i), dc.q[e++]);
          }
        Mc = s.M[j];
      } else {
        if (qbuf.empty()) { qbuf.assign(base[K], 0); mbuf.assign(base[K], 0); qo.resize(n); ho.resize(n); st.resize(n); }
        for (std::size_t k : ks) {
          const DCol& dc = a[k]->D[col(k, c)];
          std::size_t e = 0;
          for (std::size_t w = 0; w < dc.mask.size(); ++w)
            for (u64 bits = dc.mask[w]; bits; bits &= bits - 1) qbuf[base[k] + 64 * w + __builtin_ctzll(bits)] = dc.q[e++];
          for (std::uint32_t i : a[k]->M[col(k, c)]) mbuf[base[k] + i] = 1;
        }
        const double unit = g->D[c].unit;
        const int us = unit_steps(unit);  // the observed sum, exactly, in int16 steps
        std::int64_t ss = 0;
        std::size_t no = 0, nu = 0;
        for (std::size_t r = 0; r < n; ++r) {
          st[r] = 2;
          for (std::size_t k : ks) {
            const int i = row(k, r);
            if (i < 0) continue;
            ho[r] = static_cast<unsigned char>(h_at(a[k]->G, static_cast<std::size_t>(col(k, c)), static_cast<std::size_t>(i)));
            qo[r] = qbuf[base[k] + i];
            st[r] = mbuf[base[k] + i];
            if (!st[r]) {
              ss += us * static_cast<std::int64_t>(ho[r]) + qo[r];
              ++no;
            }
            break;
          }
          if (st[r] == 2) ++nu;
        }
        unsigned int hf = 0;
        int qf = 0;
        const double so = static_cast<double>(ss) / us;
        if (nu) quantize_fill(no ? so / static_cast<double>(no) : 0.0, unit, hf, qf);
        uncp[c] = static_cast<double>(nu);
        for (std::size_t r = 0; r < n; ++r) {
          const unsigned int h = st[r] == 2 ? hf : ho[r];
          const int q = st[r] == 2 ? qf : qo[r];
          if (h == 1u) lo[r >> 6] |= u64(1) << (r & 63u);
          else if (h == 2u) hi[r >> 6] |= u64(1) << (r & 63u);
          if (q) db.add(r, h, q);
          if (st[r]) Mc.push_back(static_cast<std::uint32_t>(r));
        }
        for (std::size_t k : ks) {
          const DCol& dc = a[k]->D[col(k, c)];
          for (std::size_t w = 0; w < dc.mask.size(); ++w)
            for (u64 bits = dc.mask[w]; bits; bits &= bits - 1) qbuf[base[k] + 64 * w + __builtin_ctzll(bits)] = 0;
          for (std::uint32_t i : a[k]->M[col(k, c)]) mbuf[base[k] + i] = 0;
        }
      }
      db.finish();
      plane_stats(*g, c);
      g->nmiss[c] = static_cast<double>(Mc.size());
    }
  }
  finish_stats(*g);
  return Rcpp::List::create(Rcpp::Named("ptr") = g, Rcpp::Named("uncovered") = unc);
}

// The one fill routine: writes the missing cells (rows M[j]) of ptr. Column j's missing cells take the
// per-cell value when given (CSR: cells of column j at cell_ptr[j]..cell_ptr[j+1], 0-based row cell_i
// ascending, value cell_g; the first of repeated rows wins), else the column value f_j when defined, else keep
// their current value. f_j, for a column with missing cells (and selected: cols empty or cols[j]): the observed
// mean when use_mean (0 when every cell is missing); replaced by the anchored value (anchor_fill.h:
// (2 n af_j - obs_sum_j) / missing_j within [0, 2]) where af_j is finite; replaced by const_j where finite.
// af and fill_const are empty or one value per column. A value f is stored as H = round(f) (halves up, within
// 0..2) and D = f - H in the column's unit. Cells not missing are never touched. inplace = TRUE changes ptr itself (only
// for an object nobody else references yet); otherwise a modified copy is returned and ptr is unchanged.
// [[Rcpp::export]]
SEXP geno_fill_cpp(SEXP ptr, bool use_mean, const Rcpp::NumericVector& af, const Rcpp::NumericVector& fill_const,
                   const Rcpp::LogicalVector& cols, const Rcpp::IntegerVector& cell_ptr,
                   const Rcpp::IntegerVector& cell_i, const Rcpp::NumericVector& cell_g, bool inplace, int threads) {
  Rcpp::XPtr<Geno> src(ptr);
  threads = resolve_threads(threads);
  const std::size_t p = src->p;
  const double n = static_cast<double>(src->n);
  const bool hcell = cell_ptr.size() > 0;
  if ((af.size() && static_cast<std::size_t>(af.size()) != p) ||
      (fill_const.size() && static_cast<std::size_t>(fill_const.size()) != p) ||
      (cols.size() && static_cast<std::size_t>(cols.size()) != p))
    plink4r::stop("af, fill_const and cols must be empty or have one value per variant.");
  if (hcell) {
    if (static_cast<std::size_t>(cell_ptr.size()) != p + 1) plink4r::stop("cell_ptr must have p + 1 entries.");
    if (cell_i.size() != cell_g.size() || cell_ptr[p] != cell_i.size()) plink4r::stop("cell_i / cell_g do not match cell_ptr.");
  }
  std::vector<double> fill_c(p, std::nan(""));
  for (std::size_t j = 0; j < p; ++j) {
    const double m = src->nmiss[j];
    if (m == 0 || (cols.size() && cols[j] != TRUE)) continue;
    double f = std::nan("");
    if (use_mean) f = m < n ? obs_sum_col(*src, j) / (n - m) : 0.0;
    if (af.size() && std::isfinite(af[j])) f = plink4r::anchor_fill(n, af[j], obs_sum_col(*src, j), m);
    if (fill_const.size() && std::isfinite(fill_const[j])) f = fill_const[j];
    fill_c[j] = f;
  }
  for (std::size_t j = 0; j < p; ++j)
    if (!std::isnan(fill_c[j]) && !fill_value_ok(fill_c[j])) plink4r::stop("fill values must be finite and within (-2, 4).");
  for (R_xlen_t k = 0; k < cell_g.size(); ++k)
    if (!fill_value_ok(cell_g[k])) plink4r::stop("cell fill values must be finite and within (-2, 4).");
  Rcpp::XPtr<Geno> out = inplace ? src : Rcpp::XPtr<Geno>(new Geno(*src), true);
  Geno& g = *out;
  const double* fc = fill_c.data();
  const int* cp = hcell ? cell_ptr.begin() : nullptr;
  const int* ci = hcell ? cell_i.begin() : nullptr;
  const double* cg = hcell ? cell_g.begin() : nullptr;
  #pragma omp parallel for num_threads(threads) schedule(dynamic, 16)
  for (std::ptrdiff_t jj = 0; jj < static_cast<std::ptrdiff_t>(p); ++jj) {
    const std::size_t j = static_cast<std::size_t>(jj);
    const bool hasc = fc && std::isfinite(fc[j]);
    fill_column(g, j, hasc, hasc ? fc[j] : 0.0, ci, cg, cp ? static_cast<std::size_t>(cp[j]) : 0,
                cp ? static_cast<std::size_t>(cp[j + 1]) : 0);
  }
  return out;
}

// Every cell of ptr taken to the nearest 0.01 (halves up), as a dosage PGEN is read: the columns whose D is in
// another unit (hard calls with filled missing cells, 1/16384 steps) get H = that value rounded and D = the rest
// in steps of 0.01 (quantize_fill), so that every column is on the 0.01 grid (on_grid) and the products take the
// grid kernels. Hard calls are unchanged. inplace = TRUE changes ptr itself (only for an object nobody else
// references yet); otherwise a modified copy is returned and ptr is unchanged.
// [[Rcpp::export]]
SEXP geno_grid_cpp(SEXP ptr, bool inplace, int threads) {
  Rcpp::XPtr<Geno> src(ptr);
  threads = resolve_threads(threads);
  Rcpp::XPtr<Geno> out = inplace ? src : Rcpp::XPtr<Geno>(new Geno(*src), true);
  Geno& g = *out;
  const std::size_t W = g.G.words;
  #pragma omp parallel for num_threads(threads) schedule(dynamic, 16)
  for (std::ptrdiff_t jj = 0; jj < static_cast<std::ptrdiff_t>(g.p); ++jj) {
    const std::size_t j = static_cast<std::size_t>(jj);
    if (g.D[j].mask.empty() || g.D[j].unit == kDosUnit) continue;
    const DCol old = std::move(g.D[j]);
    std::vector<std::uint32_t> rows;
    std::vector<int> qs;
    u64* lo = g.G.bits.data() + 2 * j * W;
    u64* hi = lo + W;
    std::size_t e = 0;
    for (std::size_t w = 0; w < old.mask.size(); ++w)
      for (u64 bits = old.mask[w]; bits; bits &= bits - 1) {
        const std::size_t i = 64 * w + __builtin_ctzll(bits);
        const u64 bit = u64(1) << (i & 63u);
        const double x = static_cast<double>(h_at(g.G, j, i)) + old.q[e++] * old.unit;
        unsigned int h;
        int q;
        quantize_fill(x, kDosUnit, h, q);
        lo[w] &= ~bit;
        hi[w] &= ~bit;
        if (h == 1) lo[w] |= bit;
        else if (h == 2) hi[w] |= bit;
        rows.push_back(static_cast<std::uint32_t>(i));
        qs.push_back(q);
      }
    rebuild_col(g, j, kDosUnit, [&](auto&& emit) {
      for (std::size_t k = 0; k < rows.size(); ++k) emit(rows[k], qs[k]);
    });
  }
  return out;
}

// Missing cells of every column: CSR ptr (p + 1), 0-based row i (ascending within a column) and the value
// g the cell holds now.
// [[Rcpp::export]]
Rcpp::List geno_miss_cpp(SEXP ptr) {
  Rcpp::XPtr<Geno> g(ptr);
  const std::size_t p = g->p;
  Rcpp::IntegerVector cp(p + 1);
  std::size_t tot = 0;
  for (std::size_t j = 0; j < p; ++j) { cp[j] = static_cast<int>(tot); tot += g->M[j].size(); }
  cp[p] = static_cast<int>(tot);
  Rcpp::IntegerVector ri(tot);
  Rcpp::NumericVector rg(tot);
  std::size_t e = 0;
  for (std::size_t j = 0; j < p; ++j)
    for (std::uint32_t i : g->M[j]) {
      ri[e] = static_cast<int>(i);
      rg[e] = static_cast<double>(h_at(g->G, j, i)) + d_at(g->D[j], i);
      ++e;
    }
  return Rcpp::List::create(Rcpp::Named("ptr") = cp, Rcpp::Named("i") = ri, Rcpp::Named("g") = rg);
}

namespace plink4r {

void geno_write_cells(SEXP ptr, const std::vector<int>& cols, const std::vector<std::size_t>& off,
                      const std::vector<std::uint32_t>& rows, const std::vector<double>& vals, int threads) {
  Rcpp::XPtr<Geno> gp(ptr);
  Geno& g = *gp;
  threads = resolve_threads(threads);
  const std::size_t m = cols.size();
  if (off.size() != m + 1 || off[m] != rows.size() || rows.size() != vals.size())
    plink4r::stop("geno_write_cells: cols / off / rows / vals do not match.");
  for (int j : cols) if (j < 0 || static_cast<std::size_t>(j) >= g.p) plink4r::stop("geno_write_cells: column out of range.");
  for (double v : vals) if (!fill_value_ok(v)) plink4r::stop("cell fill values must be finite and within (-2, 4).");
  #pragma omp parallel for num_threads(threads) schedule(dynamic, 16)
  for (std::ptrdiff_t cc = 0; cc < static_cast<std::ptrdiff_t>(m); ++cc) {
    const std::size_t c = static_cast<std::size_t>(cc);
    fill_column(g, static_cast<std::size_t>(cols[c]), false, 0.0, rows.data(), vals.data(), off[c], off[c + 1]);
  }
}

}  // namespace plink4r
