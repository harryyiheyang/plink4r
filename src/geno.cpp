// geno: a PLINK BED / PGEN genotype matrix held in memory as X = H + D with
// the products SuSiE-style fine-mapping needs: X'X by exact popcount plus the
// D terms, X'M and X B by plane scans, and dense sub-blocks on demand.
// H is a 0/1/2 matrix in 2-bit planes (n p / 4 bytes). D is a sparse
// deviation: per variant a 1-bit nonzero mask and int16 values in units of
// that variant's `unit` (1/16384 for hard-call inputs, 0.01 for a dosage PGEN),
// allocated only for variants with a nonzero D. It holds
//   - dosage PGEN: dosage - H, the file's 1/16384 dosage taken to the nearest 0.01 (PI 2026-11-18: the
//     precision of imputed dosages) and H that value rounded;
//   - every input: the fill of a missing entry, f - H with H = round(f). At open f is the variant's lower
//     median (hard calls, D = 0) or its observed mean dosage (dosage PGEN, to 0.01); geno_fill_cpp writes any
//     other f, quantized to the variant's unit.
// Values are A1 (BED) / ALT (PGEN) dosages as in BEDMatrix. Centering and
// scaling are applied inside the products (prod_*) from mu and sd of the stored X.
// The rows of the cells that were missing in the file are kept per variant
// (M, ascending); a missing cell stores its current fill as H + D like any
// other cell. geno_fill_cpp rewrites those cells (the one fill routine),
// geno_take_cpp copies rows / columns with an optional exact flip x -> 2 - x.

#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include "anchor_fill.h"
#include "geno_kernel.h"
#include "geno_access.h"
#include "geno_table.h"
#include "pgen_reader.h"
#include "resources.h"
#include "la_dispatch.h"
#include <R_ext/Rdynload.h>

namespace {

using plink4r::PgenFile;

constexpr std::size_t kGroup = 64;          // variants per read group
constexpr std::size_t kDBlock = 8;          // mask words per prefix count (512 rows)
constexpr double kDUnit = 1.0 / 16384.0;    // value of one int16 step of D, hard-call inputs
constexpr double kDosUnit = 0.01;           // value of one int16 step of D, dosage PGEN
constexpr int kDosSteps = 100;              // steps of kDosUnit per allele

// int16 steps per allele of a column's unit (16384 or 100).
inline int unit_steps(double unit) {
  return unit == kDosUnit ? kDosSteps : 16384;
}

// D of one variant: nonzero mask over the samples (H words), int16 values
// q = D / unit in ascending row order, and the nonzero count before each block
// of kDBlock mask words. All empty when the variant's D is zero. unit is
// 1/16384 (hard-call inputs) or 0.01 (dosage PGEN).
struct DCol {
  std::vector<u64> mask;
  std::vector<std::int16_t> q;
  std::vector<std::uint32_t> pre;
  double unit = kDUnit;
};

struct Geno {
  std::size_t n = 0, p = 0;
  bool dosage = false;          // PGEN with dosages
  Planes G;                     // H: lo = [h == 1], hi = [h == 2]
  std::vector<DCol> D;
  std::vector<double> dsum, dsq, dhd;  // column sums of D, D^2 and H D
  std::vector<double> mu, sd;   // column mean and sd (n - 1) of X = H + D
  std::vector<double> nmiss;    // missing calls per variant before filling
  std::vector<std::vector<std::uint32_t>> M;  // rows of those missing calls per variant, ascending
  std::size_t dnnz() const {
    std::size_t s = 0;
    for (const DCol& c : D) s += c.q.size();
    return s;
  }
};

// Appends nonzero D entries of variant j in ascending row order and keeps its
// column sums; finish() stores the sums and builds the prefix counts.
struct DBuilder {
  Geno& g;
  std::size_t j;
  double ds = 0.0, dsq = 0.0, dh = 0.0;
  DBuilder(Geno& g_, std::size_t j_) : g(g_), j(j_) {}
  void add(std::size_t i, unsigned int h, int q) {
    DCol& c = g.D[j];
    if (c.mask.empty()) c.mask.assign(g.G.words, 0);
    c.mask[i >> 6] |= u64(1) << (i & 63u);
    c.q.push_back(static_cast<std::int16_t>(q));
    const double dd = q * g.D[j].unit;
    ds += dd;
    dsq += dd * dd;
    dh += h * dd;
  }
  void finish() {
    DCol& c = g.D[j];
    g.dsum[j] = ds;
    g.dsq[j] = dsq;
    g.dhd[j] = dh;
    if (c.mask.empty()) return;
    c.q.shrink_to_fit();
    c.pre.assign((c.mask.size() + kDBlock - 1) / kDBlock, 0);
    std::uint32_t cnt = 0;
    for (std::size_t w = 0; w < c.mask.size(); ++w) {
      if (w % kDBlock == 0) c.pre[w / kDBlock] = cnt;
      cnt += static_cast<std::uint32_t>(popcount64(c.mask[w]));
    }
  }
};

// A fill value f as H = round(f) (halves up, within 0..2) and the int16
// deviation q = round((f - H) / unit).
inline void quantize_fill(double f, double unit, unsigned int& h, int& q) {
  const double hf = std::min(2.0, std::max(0.0, std::floor(f + 0.5)));
  h = static_cast<unsigned int>(hf);
  q = static_cast<int>(std::lround((f - hf) / unit));
}

// Nonzeros of D column c in mask words before word w.
inline std::size_t d_rank(const DCol& c, std::size_t w) {
  const std::size_t blk = w / kDBlock;
  std::size_t k = blk < c.pre.size() ? c.pre[blk] : c.q.size();
  for (std::size_t x = blk * kDBlock; x < w; ++x) k += popcount64(c.mask[x]);
  return k;
}

// int16 value q of D column c at sample i (0 when not stored).
inline int q_at(const DCol& c, std::size_t i) {
  if (c.mask.empty()) return 0;
  const std::size_t w = i / 64, b = i % 64;
  if (!((c.mask[w] >> b) & 1u)) return 0;
  const std::size_t e = d_rank(c, w) + popcount64(c.mask[w] & ((u64(1) << b) - 1));
  return c.q[e];
}

// D of column c at sample i.
inline double d_at(const DCol& c, std::size_t i) {
  const int q = q_at(c, i);
  return q ? q * c.unit : 0.0;
}

// H of column j at sample i.
inline unsigned int h_at(const Planes& G, std::size_t j, std::size_t i) {
  const u64 bit = u64(1) << (i % 64);
  return (G.lo(j)[i / 64] & bit) ? 1u : (G.hi(j)[i / 64] & bit) ? 2u : 0u;
}


inline int resolve_threads(int threads) {
#ifdef _OPENMP
  return plink4r::resolve_threads(threads);
#else
  return 1;
#endif
}

// Every input reaches the object as a genovec (codes 0/1/2 = ALT / A1 count, 3 = missing; 32 samples per
// 64-bit word, first sample in the low bits; BED rows are recoded to it), plus, for a dosage PGEN, the file's
// sparse dosages. PGEN ALT counts match the BED A1 counts (as BEDMatrix): plink2 imports BED with A1 as ALT.

// The even bits of x (one bit of each 2-bit code) packed into the low 32 bits.
inline u64 pack_even(u64 x) {
  x &= 0x5555555555555555ULL;
  x = (x | (x >> 1)) & 0x3333333333333333ULL;
  x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0FULL;
  x = (x | (x >> 4)) & 0x00FF00FF00FF00FFULL;
  x = (x | (x >> 8)) & 0x0000FFFF0000FFFFULL;
  return (x | (x >> 16)) & 0x00000000FFFFFFFFULL;
}

// Planes of a genovec of n samples, word by word: lo = [code 1], hi = [code 2], miss = [code 3]; bits past n are 0.
void genovec_planes(const u64* gv, std::size_t n, std::size_t W, u64* lo, u64* hi, u64* miss) {
  const std::size_t gw = (n + 31) / 32, used = (n + 63) / 64;
  for (std::size_t w = 0; w < W; ++w) {
    if (w >= used) { lo[w] = hi[w] = miss[w] = 0; continue; }
    const u64 a = gv[2 * w], b = 2 * w + 1 < gw ? gv[2 * w + 1] : 0;
    const u64 l = pack_even(a) | (pack_even(b) << 32), h = pack_even(a >> 1) | (pack_even(b >> 1) << 32);
    lo[w] = l & ~h;
    hi[w] = h & ~l;
    miss[w] = l & h;
  }
  if (n % 64) {
    const u64 mask = (u64(1) << (n % 64)) - 1;
    lo[n / 64] &= mask;
    hi[n / 64] &= mask;
    miss[n / 64] &= mask;
  }
}

// The samples rows[0..ns-1] (0-based file rows, any order) of a variant read over all samples: genovec into gv
// (2 W words) and, when dosage_ct > 0, the dosages into present (W words) and main; returns their count.
// cum: (W_raw + 1) words of scratch for the rank of a sample among the dosages of the file row.
PLINK4R_POPCNT std::uint32_t gather_sparse(const PgenFile::Sparse& s, const std::vector<int>& rows, std::size_t W,
                            u64* gv, u64* present, std::uint16_t* main, std::vector<std::uint32_t>& cum) {
  std::memset(gv, 0, 2 * W * sizeof(u64));
  plink4r::compact_genovec(reinterpret_cast<const unsigned char*>(s.genovec), rows.data(), static_cast<int>(rows.size()),
                           false, reinterpret_cast<unsigned char*>(gv));
  if (!s.dosage_ct) return 0;
  std::size_t raw_max = 0;
  for (int r : rows) raw_max = std::max<std::size_t>(raw_max, static_cast<std::size_t>(r));
  const std::size_t rw = raw_max / 64 + 1;
  cum.assign(rw + 1, 0);
  for (std::size_t w = 0; w < rw; ++w) cum[w + 1] = cum[w] + static_cast<std::uint32_t>(popcount64(s.present[w]));
  std::memset(present, 0, W * sizeof(u64));
  std::uint32_t k = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const std::size_t r = static_cast<std::size_t>(rows[i]), w = r / 64, b = r % 64;
    if (!((s.present[w] >> b) & 1u)) continue;
    present[i / 64] |= u64(1) << (i % 64);
    main[k++] = s.main[cum[w] + popcount64(s.present[w] & ((u64(1) << b) - 1))];
  }
  return k;
}

// Fills the missing entries (mask miss) of variant j with the constant f:
// round(f) into the planes, the rest into D; records their rows in M[j].
void fill_missing(Geno& g, std::size_t j, const u64* miss, double f, bool fill, DBuilder& db) {
  const std::size_t W = g.G.words;
  u64* lo = g.G.bits.data() + 2 * j * W;
  u64* hi = lo + W;
  unsigned int h;
  int q;
  quantize_fill(f, g.D[j].unit, h, q);
  std::vector<std::uint32_t>& rows = g.M[j];
  for (std::size_t w = 0; w < W; ++w)
    for (u64 bits = miss[w]; bits; bits &= bits - 1) {
      const std::size_t i = 64 * w + __builtin_ctzll(bits);
      rows.push_back(static_cast<std::uint32_t>(i));
      if (!fill) continue;
      if (h == 1) lo[w] |= u64(1) << (i & 63u);
      else if (h == 2) hi[w] |= u64(1) << (i & 63u);
      if (q) db.add(i, h, q);
    }
}

// G.s[j] = sum h and G.v[j] = n sum h^2 - (sum h)^2 from the planes.
PLINK4R_POPCNT void plane_stats(Geno& g, std::size_t j) {
  std::int64_t c1 = 0, c2 = 0;
  const u64* lo = g.G.lo(j);
  const u64* hi = g.G.hi(j);
  for (std::size_t w = 0; w < g.G.words; ++w) {
    c1 += popcount64(lo[w]);
    c2 += popcount64(hi[w]);
  }
  const std::int64_t s = c1 + 2 * c2;
  g.G.s[j] = s;
  g.G.v[j] = static_cast<std::int64_t>(g.n) * (c1 + 4 * c2) - s * s;
}

// Column j from a genovec of the object's n samples (2 W words) and, for a dosage PGEN, its sparse dosages
// (present: one bit per sample, main: the dosages of the set bits in order, 1/16384 steps, dosage_ct of them).
// A cell is missing when its code is 3 and it has no dosage; the rows of missing cells go to M[j].
//   hard calls: H = the code; missing cells take the variant's lower median through H (left 0 when every
//     call is missing). Other fills: geno_fill_cpp afterwards.
//   dosage PGEN: a cell's dosage (the explicit one, else its code) taken to the nearest 0.01
//     (plink4r::dosage_grid), H = that value rounded (halves up), D = the rest as int16 steps of 0.01 in
//     [-50, 49]; missing cells take the variant's observed mean of those values, through H + D.
// Only words and the cells with a dosage or a missing call are visited. False when a dosage is above 2.
PLINK4R_POPCNT bool encode_variant(Geno& g, std::size_t j, const u64* gv, const u64* present, const std::uint16_t* main,
                    std::uint32_t dosage_ct, u64* miss) {
  const std::size_t W = g.G.words, n = g.n, used = (n + 63) / 64;
  u64* lo = g.G.bits.data() + 2 * j * W;
  u64* hi = lo + W;
  genovec_planes(gv, n, W, lo, hi, miss);
  const u64 tail = n % 64 ? (u64(1) << (n % 64)) - 1 : ~u64(0);
  auto pres = [&](std::size_t w) -> u64 { return dosage_ct ? present[w] & (w + 1 == used ? tail : ~u64(0)) : 0; };
  std::int64_t c1 = 0, c2 = 0, cm = 0;
  for (std::size_t w = 0; w < used; ++w) {
    const u64 pw = pres(w);
    lo[w] &= ~pw;
    hi[w] &= ~pw;
    miss[w] &= ~pw;
    c1 += popcount64(lo[w]);
    c2 += popcount64(hi[w]);
    cm += popcount64(miss[w]);
  }
  g.nmiss[j] = static_cast<double>(cm);
  g.M[j].reserve(static_cast<std::size_t>(cm));
  if (!g.dosage) {
    DBuilder db(g, j);
    if (cm) {
      const std::int64_t obs = static_cast<std::int64_t>(n) - cm;
      const std::int64_t c0 = obs - c1 - c2;
      const double f = obs ? (2 * c0 >= obs ? 0.0 : (2 * (c0 + c1) >= obs ? 1.0 : 2.0)) : 0.0;
      fill_missing(g, j, miss, f, obs > 0, db);
    }
    db.finish();
    plane_stats(g, j);
    return true;
  }
  g.D[j].unit = kDosUnit;
  std::uint64_t obs_sum = static_cast<std::uint64_t>(kDosSteps) * static_cast<std::uint64_t>(c1 + 2 * c2);
  for (std::uint32_t k = 0; k < dosage_ct; ++k) {
    if (main[k] > 32768u) return false;
    obs_sum += plink4r::dosage_grid(main[k]);
  }
  unsigned int hfill = 0;
  int qfill = 0;
  if (cm && static_cast<std::size_t>(cm) < n)
    quantize_fill(static_cast<double>(obs_sum) / kDosSteps / static_cast<double>(n - cm), kDosUnit, hfill, qfill);
  DBuilder db(g, j);
  std::uint32_t k = 0;
  for (std::size_t w = 0; w < used; ++w) {
    const u64 pw = pres(w), mw = miss[w];
    for (u64 bits = pw | mw; bits; bits &= bits - 1) {
      const unsigned int b = static_cast<unsigned int>(__builtin_ctzll(bits));
      const std::size_t i = 64 * w + b;
      unsigned int h;
      int q;
      if ((pw >> b) & 1u) {
        const unsigned int c = plink4r::dosage_grid(main[k++]);
        h = (c + kDosSteps / 2) / kDosSteps;
        q = static_cast<int>(c) - static_cast<int>(h) * kDosSteps;
      } else {
        h = hfill;
        q = qfill;
        g.M[j].push_back(static_cast<std::uint32_t>(i));
      }
      if (h == 1) lo[w] |= u64(1) << b;
      else if (h == 2) hi[w] |= u64(1) << b;
      if (q) db.add(i, h, q);
    }
  }
  db.finish();
  plane_stats(g, j);
  return true;
}

void init_geno(Geno& g, std::size_t n, std::size_t p) {
  if (n < 2) Rcpp::stop("The genotype matrix needs at least two samples.");
  if (!p) Rcpp::stop("No variants selected.");
  g.n = n;
  g.p = p;
  reset_planes(g.G, n, p);
  g.D.assign(p, DCol());
  g.dsum.assign(p, 0.0);
  g.dsq.assign(p, 0.0);
  g.dhd.assign(p, 0.0);
  g.nmiss.assign(p, 0.0);
  g.M.assign(p, std::vector<std::uint32_t>());
}

// mu[j] and sd[j] (n - 1) of X = H + D from the plane and D sums.
void col_stats(Geno& g, std::size_t j) {
  const double n = static_cast<double>(g.n);
  const double s = static_cast<double>(g.G.s[j]);
  const double v = static_cast<double>(g.G.v[j]);
  const double mean = (s + g.dsum[j]) / n;
  const double sumsq = (v + s * s) / n + 2.0 * g.dhd[j] + g.dsq[j];
  g.mu[j] = mean;
  const double var = (sumsq - n * mean * mean) / (n - 1);
  g.sd[j] = var > 0 ? std::sqrt(var) : 0.0;
}

void finish_stats(Geno& g) {
  g.mu.assign(g.p, 0.0);
  g.sd.assign(g.p, 0.0);
  for (std::size_t j = 0; j < g.p; ++j) col_stats(g, j);
}

std::vector<int> to_rows(const Rcpp::IntegerVector& x) {
  return std::vector<int>(x.begin(), x.end());
}

// Bytes held by H (2-bit planes) and by D (masks, int16 values, prefix
// counts, per-variant headers and the three column sums).
double bytes_h(const Geno& g) { return 8.0 * g.G.bits.size(); }
double bytes_d(const Geno& g) {
  double b = (static_cast<double>(sizeof(DCol)) + 3.0 * 8.0) * g.p;
  for (const DCol& c : g.D) b += 8.0 * c.mask.size() + 2.0 * c.q.size() + 4.0 * c.pre.size();
  return b;
}

constexpr std::size_t kDRows = 2048;  // rows per block of the D accumulation (a multiple of 64)
constexpr std::size_t kDCols = 256;   // D columns per work item of the D accumulation
constexpr std::size_t kDLine = 16;    // columns decoded together (one cache line of a row of Y)
constexpr std::size_t kDSpan = 1024;  // output rows per work item of the D accumulation

// s[a] += sum_k d[k] Y[r[k] * ld + a] for a < len, the terms added in the order of k (4 rows per pass over s).
using DAxpy = void (*)(const float*, std::size_t, const std::uint32_t*, const double*, std::size_t, double*,
                       std::size_t);

__attribute__((always_inline)) inline void d_axpy_body(const float* Y, std::size_t ld, const std::uint32_t* r,
                                                       const double* d, std::size_t m, double* s, std::size_t len) {
  std::size_t k = 0;
  for (; k + 4 <= m; k += 4) {
    const float *y0 = Y + r[k] * ld, *y1 = Y + r[k + 1] * ld, *y2 = Y + r[k + 2] * ld, *y3 = Y + r[k + 3] * ld;
    const double d0 = d[k], d1 = d[k + 1], d2 = d[k + 2], d3 = d[k + 3];
    #pragma omp simd
    for (std::size_t a = 0; a < len; ++a) {
      double v = s[a];
      v += d0 * y0[a];
      v += d1 * y1[a];
      v += d2 * y2[a];
      v += d3 * y3[a];
      s[a] = v;
    }
  }
  for (; k < m; ++k) {
    const float* y = Y + r[k] * ld;
    const double dk = d[k];
    #pragma omp simd
    for (std::size_t a = 0; a < len; ++a) s[a] += dk * y[a];
  }
}

void d_axpy_generic(const float* Y, std::size_t ld, const std::uint32_t* r, const double* d, std::size_t m,
                    double* s, std::size_t len) {
  d_axpy_body(Y, ld, r, d, m, s, len);
}

#ifdef GENO_KERNEL_X86
__attribute__((target("avx2,fma")))
void d_axpy_avx2(const float* Y, std::size_t ld, const std::uint32_t* r, const double* d, std::size_t m,
                 double* s, std::size_t len) {
  d_axpy_body(Y, ld, r, d, m, s, len);
}
#endif

// Chosen as select_kernel(): the AVX2 + FMA loop whenever la() picked avx2 or avx512 (an AVX-512 loop
// measured no faster: the loop is bound by reading Y).
DAxpy select_d_axpy() {
#ifdef GENO_KERNEL_X86
  if (std::strcmp(plink4r::la().isa, "generic") != 0) return d_axpy_avx2;
#endif
  return d_axpy_generic;
}

// S (py x pd, column-major) = sum_i Dd_bi wrow_i Y_ia: the D entries of gd (column b) against Y of gy (column a), the
// two over the same rows (wrow = nullptr: all 1). Y = (Hy + Dy / 2) / sc (dy = half: sc = unit / 2, Y = 2 H / unit + q,
// an integer below 2^17), (Hy + Dy) / sc (full: sc = unit / 2, Y = 2 H / unit + 2 q, below 2^18) or Hy (none: sc = 1);
// sc (py) receives the scale, so that sc_a Y_ia is the value Y stands for. float holds every such Y exactly. Per block
// of kDRows rows, Y of every column is decoded once into a row-major float buffer (row i contiguous over the columns);
// then work items of kDSpan rows x kDCols columns of S, shared out by OpenMP (disjoint outputs), add Dd_bi Y[i, ] to
// S[, b] for the nonzeros of their columns in the block, in double with the span of S and the rows of Y it reads in
// cache. Every S[a, b] sums its terms in ascending row order.
enum class DY { none, half, full };  // the part of Dy in Y: 0, Dy / 2, Dy

void d_accum(const Geno& gy, DY dy, const Geno& gd, const double* wrow, std::vector<double>& S, std::vector<double>& sc,
             int threads) {
  const std::size_t n = gy.n, py = gy.p, pd = gd.p;
  S.assign(py * pd, 0.0);
  sc.assign(py, 1.0);
  if (!gd.dnnz()) return;
  const DAxpy axpy = select_d_axpy();
  const std::size_t RB = std::min(kDRows, n);
  const double qmul = dy == DY::full ? 2.0 : 1.0;
  if (dy != DY::none)
    for (std::size_t a = 0; a < py; ++a) sc[a] = 0.5 * gy.D[a].unit;
  std::vector<double> val;  // val, row: the nonzeros of the block of gd, column by column
  std::vector<float> Y(RB * py);
  std::vector<std::uint32_t> row;
  std::vector<std::size_t> e0(pd), off(pd + 1, 0);  // per column of gd: first nonzero of the block, start in row / val
  const std::size_t ns = (py + kDSpan - 1) / kDSpan, ng = (pd + kDCols - 1) / kDCols, nc = (py + kDLine - 1) / kDLine;
  #pragma omp parallel num_threads(threads)
  {
    std::vector<double> yb(kDLine * RB);
    for (std::size_t i0 = 0; i0 < n; i0 += RB) {
      const std::size_t R = std::min(RB, n - i0), w0 = i0 / 64, w1 = (i0 + R + 63) / 64;
      #pragma omp for schedule(static)
      for (std::ptrdiff_t bb = 0; bb < static_cast<std::ptrdiff_t>(pd); ++bb) {
        const std::size_t b = static_cast<std::size_t>(bb);
        const DCol& c = gd.D[b];
        e0[b] = c.mask.empty() ? 0 : d_rank(c, w0);
        off[b + 1] = c.mask.empty() ? 0 : d_rank(c, w1) - e0[b];
      }
      #pragma omp single
      {
        std::partial_sum(off.begin(), off.end(), off.begin());
        if (row.size() < off[pd]) { row.resize(off[pd]); val.resize(off[pd]); }
      }
      const bool any = off[pd] > 0;
      #pragma omp barrier
      if (!any) continue;  // every thread has read off[pd] before the next block rewrites it
      #pragma omp for schedule(static)
      for (std::ptrdiff_t bb = 0; bb < static_cast<std::ptrdiff_t>(pd); ++bb) {  // the nonzeros of gd in the block
        const std::size_t b = static_cast<std::size_t>(bb);
        const DCol& c = gd.D[b];
        std::size_t e = e0[b], k = off[b];
        for (std::size_t w = w0; w < w1 && off[b + 1] > off[b]; ++w)
          for (u64 bits = c.mask[w]; bits; bits &= bits - 1) {
            const std::size_t r = 64 * (w - w0) + __builtin_ctzll(bits);
            const int q = c.q[e++];
            row[k] = static_cast<std::uint32_t>(r);
            val[k++] = wrow ? q * c.unit * wrow[i0 + r] : q * c.unit;
          }
      }
      #pragma omp for schedule(static)
      for (std::ptrdiff_t cc = 0; cc < static_cast<std::ptrdiff_t>(nc); ++cc) {  // Y of the block
        const std::size_t a0 = static_cast<std::size_t>(cc) * kDLine, na = std::min(kDLine, py - a0);
        for (std::size_t t = 0; t < na; ++t) {
          const std::size_t a = a0 + t;
          double* y = yb.data() + t * RB;
          std::fill(y, y + R, 0.0);
          const u64* lo = gy.G.lo(a);
          const u64* hi = gy.G.hi(a);
          for (std::size_t w = w0; w < w1; ++w) {
            for (u64 bits = lo[w]; bits; bits &= bits - 1) y[64 * (w - w0) + __builtin_ctzll(bits)] = 1.0;
            for (u64 bits = hi[w]; bits; bits &= bits - 1) y[64 * (w - w0) + __builtin_ctzll(bits)] = 2.0;
          }
          const double inv = 1.0 / sc[a];
          for (std::size_t r = 0; r < R; ++r) y[r] *= inv;
          if (dy == DY::none) continue;
          const DCol& c = gy.D[a];
          if (c.mask.empty()) continue;
          std::size_t e = d_rank(c, w0);
          for (std::size_t w = w0; w < w1; ++w)
            for (u64 bits = c.mask[w]; bits; bits &= bits - 1) y[64 * (w - w0) + __builtin_ctzll(bits)] += qmul * c.q[e++];
        }
        for (std::size_t r = 0; r < R; ++r)
          for (std::size_t t = 0; t < na; ++t) Y[r * py + a0 + t] = static_cast<float>(yb[t * RB + r]);
      }
      #pragma omp for schedule(dynamic, 1)
      for (std::ptrdiff_t it = 0; it < static_cast<std::ptrdiff_t>(ns * ng); ++it) {
        const std::size_t s0 = (static_cast<std::size_t>(it) % ns) * kDSpan, len = std::min(kDSpan, py - s0);
        const std::size_t b0 = (static_cast<std::size_t>(it) / ns) * kDCols, b1 = std::min(pd, b0 + kDCols);
        for (std::size_t b = b0; b < b1; ++b)
          if (off[b + 1] > off[b])
            axpy(Y.data() + s0, py, row.data() + off[b], val.data() + off[b], off[b + 1] - off[b], S.data() + s0 + b * py,
                 len);
      }  // implicit barrier: Y and the lists are rewritten for the next block after every work item of this one
    }
  }
}

// X'X += H'D + D'H + D'D (out is p x p), as S + S' with S[a, b] = sum_i D_bi (H_ai + D_ai / 2) (d_accum). With per-row
// weights wrow, D_bi is multiplied by wrow_i, giving X'WX += H'WD + D'WH + D'WD.
void add_d_xtx(const Geno& g, double* out, int threads, const double* wrow = nullptr) {
  const std::size_t p = g.p;
  if (!g.dnnz()) return;
  std::vector<double> S, sc;
  d_accum(g, DY::half, g, wrow, S, sc, threads);
  #pragma omp parallel for num_threads(threads) schedule(static)
  for (std::ptrdiff_t bb = 0; bb < static_cast<std::ptrdiff_t>(p); ++bb) {
    const std::size_t b = static_cast<std::size_t>(bb);
    for (std::size_t a = 0; a < p; ++a) out[a + b * p] += sc[a] * S[a + b * p] + sc[b] * S[b + a * p];
  }
}

// The D terms of A'B (a: p_a columns, b: p_b columns, same rows) added to out (p_a x p_b, holding Ha'Hb):
// (Ha + Da)'Db (d_accum with a's columns as Y, b's D entries visited) and Da'Hb (b's columns as Y without D, a's D
// entries visited, transposed).
void add_d_cross(const Geno& a, const Geno& b, double* out, int threads) {
  const std::size_t pa = a.p, pb = b.p;
  std::vector<double> S, sc;
  if (b.dnnz()) {
    d_accum(a, DY::full, b, nullptr, S, sc, threads);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (std::ptrdiff_t jj = 0; jj < static_cast<std::ptrdiff_t>(pb); ++jj) {
      const std::size_t j = static_cast<std::size_t>(jj);
      for (std::size_t i = 0; i < pa; ++i) out[i + j * pa] += sc[i] * S[i + j * pa];
    }
  }
  if (a.dnnz()) {
    d_accum(b, DY::none, a, nullptr, S, sc, threads);  // S is pb x pa, sc = 1
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (std::ptrdiff_t jj = 0; jj < static_cast<std::ptrdiff_t>(pb); ++jj) {
      const std::size_t j = static_cast<std::size_t>(jj);
      for (std::size_t i = 0; i < pa; ++i) out[i + j * pa] += S[j + i * pb];
    }
  }
}

} // namespace

// file: the genotype file as opened (geno_table.h), a BED; variants: 0-based variants of its table, the columns
// wanted; samples: 0-based file rows, the rows wanted.
// [[Rcpp::export]]
SEXP geno_open_bed_cpp(SEXP file, const Rcpp::IntegerVector& variants, const Rcpp::IntegerVector& samples,
                       int threads) {
  threads = resolve_threads(threads);
  const plink4r::GenoTable& gt = plink4r::geno_table(file);
  const std::string& path = gt.path;
  const int n_total = static_cast<int>(gt.samples.size());
  plink4r::BedFile bf(path, gt.samples.size(), gt.variants.lines(), 1);
  const std::size_t stride = bf.stride();
  Rcpp::XPtr<Geno> g(new Geno, true);
  const std::vector<int> rows = to_rows(samples);
  init_geno(*g, rows.size(), variants.size());
  const bool identity = plink4r::identity_samples(rows.data(), static_cast<int>(rows.size()), n_total);
  const std::size_t W = g->G.words, p = g->p;
  std::vector<unsigned char> buffer(kGroup * stride);
  std::vector<u64> gvbuf(static_cast<std::size_t>(threads) * 2 * W), missbuf(static_cast<std::size_t>(threads) * W);
  for (std::size_t g0 = 0; g0 < p; g0 += kGroup) {
    const std::size_t count = std::min(kGroup, p - g0);
    for (std::size_t k = 0; k < count; ++k) {
      const unsigned char* row = bf.read(static_cast<std::size_t>(gt.variants.line[variants[g0 + k]]), 0);
      if (!row) Rcpp::stop("Could not read BED file: " + path);
      std::memcpy(buffer.data() + k * stride, row, stride);
    }
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(count); ++k) {
      const int t = plink4r::thread_id();
      unsigned char* row = buffer.data() + static_cast<std::size_t>(k) * stride;
      plink4r::BedFile::to_counts(row, stride);
      u64* gv = gvbuf.data() + static_cast<std::size_t>(t) * 2 * W;
      std::memset(gv, 0, 2 * W * sizeof(u64));
      plink4r::compact_genovec(row, rows.data(), static_cast<int>(rows.size()), identity, reinterpret_cast<unsigned char*>(gv));
      encode_variant(*g, g0 + k, gv, nullptr, nullptr, 0, missbuf.data() + static_cast<std::size_t>(t) * W);
    }
    Rcpp::checkUserInterrupt();
  }
  finish_stats(*g);
  return g;
}

// file: the genotype file as opened (geno_table.h), a PGEN; variants: 0-based variants of its table, the columns
// wanted (each the count of one ALT allele of its line); samples: 0-based file rows, the rows wanted.
// Samples in ascending order are subset by pgenlib (word by word, dosages included) and encoded straight from the
// file's sparse form; any other order reads all samples and gathers the requested ones.
// [[Rcpp::export]]
SEXP geno_open_pgen_cpp(SEXP file_table, const Rcpp::IntegerVector& variants, const Rcpp::IntegerVector& samples,
                        int threads) {
  threads = resolve_threads(threads);
  const plink4r::GenoTable& gt = plink4r::geno_table(file_table);
  const std::string& path = gt.path;
  PgenFile file(path, gt.samples.size(), gt.variants.line_alleles, threads);
  Rcpp::XPtr<Geno> g(new Geno, true);
  const std::vector<int> rows = to_rows(samples);
  init_geno(*g, rows.size(), variants.size());
  g->dosage = file.dosage();
  bool ascending = true;
  for (std::size_t i = 1; i < rows.size() && ascending; ++i) ascending = rows[i] > rows[i - 1];
  if (ascending) file.set_samples(rows);
  const std::size_t W = g->G.words, p = g->p, n = g->n;
  std::vector<u64> missbuf(static_cast<std::size_t>(threads) * W), gvbuf, presbuf;
  std::vector<std::uint16_t> mainbuf;
  std::vector<std::vector<std::uint32_t>> cum(static_cast<std::size_t>(threads));
  if (!ascending) {
    gvbuf.assign(static_cast<std::size_t>(threads) * 2 * W, 0);
    presbuf.assign(static_cast<std::size_t>(threads) * W, 0);
    if (g->dosage) mainbuf.assign(static_cast<std::size_t>(threads) * n, 0);
  }
  for (std::size_t g0 = 0; g0 < p; g0 += kGroup) {
    const std::size_t count = std::min(kGroup, p - g0);
    int failed = -1, range = 0;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(count); ++k) {
      const int t = plink4r::thread_id();
      PgenFile::Sparse s;
      const int v = variants[g0 + k];
      if (!file.read_sparse(static_cast<std::size_t>(gt.variants.line[v]), gt.variants.alt[v], t, s)) {
        #pragma omp atomic write
        failed = gt.variants.line[v];
        continue;
      }
      u64* miss = missbuf.data() + static_cast<std::size_t>(t) * W;
      bool ok;
      if (ascending) {
        ok = encode_variant(*g, g0 + k, s.genovec, s.present, s.main, s.dosage_ct, miss);
      } else {
        u64* gv = gvbuf.data() + static_cast<std::size_t>(t) * 2 * W;
        u64* pres = presbuf.data() + static_cast<std::size_t>(t) * W;
        std::uint16_t* mn = g->dosage ? mainbuf.data() + static_cast<std::size_t>(t) * n : nullptr;
        const std::uint32_t dct = gather_sparse(s, rows, W, gv, pres, mn, cum[static_cast<std::size_t>(t)]);
        ok = encode_variant(*g, g0 + k, gv, pres, mn, dct, miss);
      }
      if (!ok) {
        #pragma omp atomic write
        range = 1;
      }
    }
    if (failed >= 0) Rcpp::stop(file.failure(static_cast<std::size_t>(failed)));
    if (range) Rcpp::stop("Dosage above 2 in PGEN file: " + path);
    Rcpp::checkUserInterrupt();
  }
  finish_stats(*g);
  return g;
}

namespace {

// Sum of the stored values of column j over all cells, in int16 steps of the column's unit (k per allele).
inline std::int64_t step_sum_col(const Geno& g, std::size_t j, int k) {
  std::int64_t tot = k * static_cast<std::int64_t>(g.G.s[j]);
  for (std::int16_t q : g.D[j].q) tot += q;
  return tot;
}

// Sum of the stored values of column j over its observed (not missing) cells, summed exactly in int16 steps, so
// the result equals the sum of the file's observed calls (hard calls) or 0.01 dosages. The missing rows (ascending)
// are walked together with the D mask, so the rank of a D value is counted once per word.
PLINK4R_POPCNT double obs_sum_col(const Geno& g, std::size_t j) {
  const DCol& c = g.D[j];
  const int k = unit_steps(c.unit);
  std::int64_t tot = step_sum_col(g, j, k);
  std::size_t w_at = 0, rank = 0;  // rank: D values in mask words before w_at
  for (std::uint32_t i : g.M[j]) {
    tot -= k * static_cast<std::int64_t>(h_at(g.G, j, i));
    if (c.mask.empty()) continue;
    const std::size_t w = i / 64, b = i % 64;
    for (; w_at < w; ++w_at) rank += popcount64(c.mask[w_at]);
    if ((c.mask[w] >> b) & 1u) tot -= c.q[rank + popcount64(c.mask[w] & ((u64(1) << b) - 1))];
  }
  return static_cast<double>(tot) / k;
}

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

}  // namespace

namespace {

// The kernels of the products, writing into caller buffers (column-major); the R functions below and the
// C-callable entry points (bottom of this file) both call them.

// Rows r0..r0+R-1 of stored column j (H + D) as T (float or double) into dst[0..R).
template <class T>
void decode_rows(const Geno& g, std::size_t j, std::size_t r0, std::size_t R, T* dst) {
  std::fill(dst, dst + R, T(0));
  const u64* lo = g.G.lo(j);
  const u64* hi = g.G.hi(j);
  const std::size_t w0 = r0 / 64, w1 = (r0 + R + 63) / 64;
  for (std::size_t x = w0; x < w1; ++x) {
    for (u64 bits = lo[x]; bits; bits &= bits - 1) {
      const std::size_t i = 64 * x + __builtin_ctzll(bits);
      if (i >= r0 && i < r0 + R) dst[i - r0] = T(1);
    }
    for (u64 bits = hi[x]; bits; bits &= bits - 1) {
      const std::size_t i = 64 * x + __builtin_ctzll(bits);
      if (i >= r0 && i < r0 + R) dst[i - r0] = T(2);
    }
  }
  const DCol& dc = g.D[j];
  if (!dc.mask.empty()) {
    std::size_t e = d_rank(dc, w0);
    for (std::size_t x = w0; x < w1 && x < dc.mask.size(); ++x)
      for (u64 bits = dc.mask[x]; bits; bits &= bits - 1) {
        const std::size_t i = 64 * x + __builtin_ctzll(bits);
        const double d = dc.q[e++] * dc.unit;
        if (i >= r0 && i < r0 + R) dst[i - r0] += static_cast<T>(d);
      }
  }
}

// The dense product loop of xtwx_float_into and xtx_dense_into, into o (P x P, P = g.p). Per
// block of RB rows, every column is decoded once into a shared buffer of T (column a at X[a * LD],
// LD = RB + pad: no power-of-two stride, which thrashes the cache); then the output tiles of TS x TS of the
// lower triangle are shared out by OpenMP (disjoint outputs), each adding its block product to o through
// tile(X, LD, r0, R, a0, na, b0, nb) of the thread's own worker from make(). The lower triangle is mirrored.
template <class T, class Make>
void dense_tiles(const Geno& g, std::size_t RB, std::size_t pad, std::size_t TS, double* o, int threads, Make make) {
  const std::size_t n = g.n, P = g.p, LD = RB + pad;
  const std::size_t nt = (P + TS - 1) / TS;
  std::vector<std::pair<std::size_t, std::size_t>> tiles;
  for (std::size_t b = 0; b < nt; ++b) for (std::size_t a = b; a < nt; ++a) tiles.emplace_back(a, b);
  std::vector<T> X(LD * P);
  std::fill(o, o + P * P, 0.0);
  #pragma omp parallel num_threads(threads)
  {
    auto tile = make();
    for (std::size_t r0 = 0; r0 < n; r0 += RB) {
      const std::size_t R = std::min(RB, n - r0);
      #pragma omp for schedule(static)
      for (std::ptrdiff_t aa = 0; aa < static_cast<std::ptrdiff_t>(P); ++aa)
        decode_rows(g, static_cast<std::size_t>(aa), r0, R, &X[static_cast<std::size_t>(aa) * LD]);
      #pragma omp for schedule(dynamic, 1)
      for (std::ptrdiff_t tt = 0; tt < static_cast<std::ptrdiff_t>(tiles.size()); ++tt) {
        const std::size_t a0 = tiles[tt].first * TS, b0 = tiles[tt].second * TS;
        tile(X.data(), LD, r0, R, a0, std::min(TS, P - a0), b0, std::min(TS, P - b0));
      }  // implicit barrier: the buffer is rewritten for the next block after every tile of this one
    }
  }
  for (std::size_t b = 0; b < P; ++b)  // mirror the lower triangle
    for (std::size_t a = b + 1; a < P; ++a) o[b + a * P] = o[a + b * P];
}

constexpr std::size_t kFTile = 256;    // columns per side of an output tile of the float kernel
constexpr std::size_t kFRows = 4096;   // rows per block of the float kernel
constexpr std::size_t kFPad = 16;      // floats after each column of the shared buffer (no power-of-two stride)

// X'WX into o (p x p), W = diag(w), any real w, in float products with double sums (dense_tiles). Blocks of kFRows rows, 16 KB per column of the shared buffer (66 MB at p = 4000, 329 MB
// at p = 20000); a tile copies its row group transposed and times w, multiplies it with its column group in
// the shared buffer by the run-time-dispatched serial sgemm and accumulates in double.
void xtwx_float_into(const Geno& g, const double* w, double* o, int threads) {
  const std::size_t P = g.p, RB = std::min(kFRows, g.n);
  const plink4r::LaFns& LA = plink4r::la();
  dense_tiles<float>(g, RB, kFPad, kFTile, o, threads, [&] {
    return [&, At = std::vector<float>(kFTile * RB), Pt = std::vector<float>(kFTile * kFTile)](
               const float* X, std::size_t LD, std::size_t r0, std::size_t R, std::size_t a0, std::size_t na,
               std::size_t b0, std::size_t nb) mutable {
      const float* xa = &X[a0 * LD];
      for (std::size_t r = 0; r < R; ++r) {  // A' : na x R, ld kFTile
        const double wr = w[r0 + r];
        for (std::size_t c = 0; c < na; ++c) At[c + r * kFTile] = static_cast<float>(xa[c * LD + r] * wr);
      }
      LA.sgemm_nn(At.data(), static_cast<int>(na), static_cast<int>(R), static_cast<int>(kFTile), &X[b0 * LD],
                  static_cast<int>(nb), static_cast<int>(LD), Pt.data(), static_cast<int>(kFTile));
      for (std::size_t y = 0; y < nb; ++y)
        for (std::size_t x = 0; x < na; ++x) o[(a0 + x) + (b0 + y) * P] += Pt[x + y * kFTile];
    };
  });
}

constexpr std::size_t kXTile = 256;    // columns per side of an output tile of the double X'X kernel
constexpr std::size_t kXRows = 2048;   // rows per block of the double X'X kernel
constexpr std::size_t kXPad = 8;       // doubles after each column of the shared buffer (no power-of-two stride)

// X'X into o (p x p) in double (dense_tiles): blocks of kXRows rows, 16 KB per
// column of the shared buffer (66 MB at p = 4000, 329 MB at p = 20000); a tile adds X_a'X_b of its row and
// column groups to o by the run-time-dispatched serial dgemm. Columns in 1/16384 steps hold multiples of 2^-14
// in [0, 2], so for n below 2^23 every product and partial sum is exact and the result equals the popcount one.
void xtx_dense_into(const Geno& g, double* o, int threads) {
  const std::size_t P = g.p, RB = std::min(kXRows, g.n);
  const plink4r::LaFns& LA = plink4r::la();
  dense_tiles<double>(g, RB, kXPad, kXTile, o, threads, [&] {
    return [&](const double* X, std::size_t LD, std::size_t, std::size_t R, std::size_t a0, std::size_t na,
               std::size_t b0, std::size_t nb) {
      LA.dgemm_tn(&X[a0 * LD], static_cast<int>(R), static_cast<int>(na), static_cast<int>(LD), &X[b0 * LD],
                  static_cast<int>(nb), static_cast<int>(LD), &o[a0 + b0 * P], static_cast<int>(P), 1);
    };
  });
}

constexpr double kDDenseFrac = 0.01;     // D nonzero fraction above which xtwx_bin_into uses the float kernel
constexpr std::size_t kGRows = 4096;   // rows per block of the grid kernels: int32 sums <= 4096 * 255 * 100 < 2^31 (igemm_tn)
constexpr std::size_t kGTile = 256;    // columns per side of an output tile of the grid kernels
constexpr std::size_t kGPad = 16;      // words after each row of the shared buffer, past igemm_tn's padding (no power-of-two stride)

// Whether every column is on the 0.01 grid: no D, or D in steps of 0.01 (dosage PGEN).
bool on_grid(const Geno& g) {
  for (const DCol& c : g.D)
    if (!c.mask.empty() && c.unit != kDosUnit) return false;
  return true;
}

constexpr std::size_t kGLine = 16;  // columns decoded together into the igemm buffer (one cache line of a word row)

// Rows r0..r0+R-1 (r0 a multiple of 64) of columns j0..j0+nj-1 (nj <= kGLine) as centred 0.01 steps c = 100 x - 100
// (an integer in -100..100; columns on the 0.01 grid) into the words of the igemm buffer X (igemm_pack: word (w, j)
// at X[w * LDP + j], igemm_rpw rows per word). Per word of 64 rows, each column is decoded branch-free from its two
// planes, its D entries are added, and the words are written kGLine columns at a time.
void decode_words(const Geno& g, std::size_t j0, std::size_t nj, std::size_t r0, std::size_t R, std::int32_t* X,
                  std::size_t LDP) {
  const plink4r::LaFns& LA = plink4r::la();
  const std::size_t w0 = r0 / 64, w1 = (r0 + R + 63) / 64, rpw = static_cast<std::size_t>(LA.igemm_rpw);
  std::size_t e[kGLine];
  for (std::size_t t = 0; t < nj; ++t) {
    const DCol& dc = g.D[j0 + t];
    e[t] = dc.mask.empty() ? 0 : d_rank(dc, w0);
  }
  std::int16_t v[kGLine][64];
  for (std::size_t x = w0; x < w1; ++x) {
    const std::size_t rows = std::min<std::size_t>(64, r0 + R - 64 * x);
    for (std::size_t t = 0; t < nj; ++t) {
      const std::size_t j = j0 + t;
      const u64 lo = g.G.lo(j)[x], hi = g.G.hi(j)[x];
      for (unsigned b = 0; b < 64; ++b)
        v[t][b] = static_cast<std::int16_t>(-kDosSteps + kDosSteps * static_cast<int>((lo >> b) & 1u) +
                                            2 * kDosSteps * static_cast<int>((hi >> b) & 1u));
      const DCol& dc = g.D[j];
      if (x < dc.mask.size())
        for (u64 bits = dc.mask[x]; bits; bits &= bits - 1) v[t][__builtin_ctzll(bits)] += dc.q[e[t]++];
    }
    LA.igemm_pack(&v[0][0], 64, static_cast<int>(nj), static_cast<int>(rows), X + ((64 * x - r0) / rpw) * LDP + j0,
                  static_cast<int>(LDP));
  }
}

// The dense product loop of xtx_grid_into, into o (P x P, P = g.p): dense_tiles with the shared buffer as the
// words of igemm_tn. Per block of RB rows (a multiple of 64), every column is decoded once into the buffer (decode_pairs; LDP =
// P + kIgemmPad + kGPad columns, the padding zero: igemm_tn reads past the last column, no power-of-two stride); then
// the output tiles of TS x TS of the lower triangle are shared out by OpenMP (disjoint outputs), each adding its
// block product to o through tile(X, LDP, KW, a0, na, b0, nb) of the thread's own worker from make(). The lower
// triangle is mirrored.
template <class Make>
void dense_tiles_pair(const Geno& g, std::size_t RB, std::size_t TS, double* o, int threads, Make make) {
  const std::size_t n = g.n, P = g.p, LDP = P + plink4r::kIgemmPad + kGPad, nt = (P + TS - 1) / TS;
  std::vector<std::pair<std::size_t, std::size_t>> tiles;
  for (std::size_t b = 0; b < nt; ++b) for (std::size_t a = b; a < nt; ++a) tiles.emplace_back(a, b);
  const std::size_t rpw = static_cast<std::size_t>(plink4r::la().igemm_rpw);
  std::vector<std::int32_t> X(((RB + rpw - 1) / rpw) * LDP, 0);
  std::fill(o, o + P * P, 0.0);
  #pragma omp parallel num_threads(threads)
  {
    auto tile = make();
    const std::size_t nc = (P + kGLine - 1) / kGLine;
    for (std::size_t r0 = 0; r0 < n; r0 += RB) {
      const std::size_t R = std::min(RB, n - r0), KW = (R + rpw - 1) / rpw;
      #pragma omp for schedule(static)
      for (std::ptrdiff_t cc = 0; cc < static_cast<std::ptrdiff_t>(nc); ++cc) {
        const std::size_t j0 = static_cast<std::size_t>(cc) * kGLine;
        decode_words(g, j0, std::min(kGLine, P - j0), r0, R, X.data(), LDP);
      }
      #pragma omp for schedule(dynamic, 1)
      for (std::ptrdiff_t tt = 0; tt < static_cast<std::ptrdiff_t>(tiles.size()); ++tt) {
        const std::size_t a0 = tiles[tt].first * TS, b0 = tiles[tt].second * TS;
        tile(X.data(), LDP, KW, a0, std::min(TS, P - a0), b0, std::min(TS, P - b0));
      }  // implicit barrier: the buffer is rewritten for the next block after every tile of this one
    }
  }
  for (std::size_t b = 0; b < P; ++b)  // mirror the lower triangle
    for (std::size_t a = b + 1; a < P; ++a) o[b + a * P] = o[a + b * P];
}

// The dense product loop of xty_grid_into, into o (Pa x Pb): dense_tiles_pair for two objects over the same rows,
// with a buffer of words for each, and all output tiles (tile(Xa, LDA, Xb, LDB, KW, a0, na, b0, nb)).
template <class Make>
void dense_tiles_pair_xy(const Geno& a, const Geno& b, std::size_t RB, std::size_t TS, double* o, int threads,
                         Make make) {
  const std::size_t n = a.n, Pa = a.p, Pb = b.p;
  const std::size_t LDA = Pa + plink4r::kIgemmPad + kGPad, LDB = Pb + plink4r::kIgemmPad + kGPad;
  const std::size_t na_t = (Pa + TS - 1) / TS, nb_t = (Pb + TS - 1) / TS;
  const std::size_t rpw = static_cast<std::size_t>(plink4r::la().igemm_rpw);
  std::vector<std::int32_t> Xa(((RB + rpw - 1) / rpw) * LDA, 0), Xb(((RB + rpw - 1) / rpw) * LDB, 0);
  std::fill(o, o + Pa * Pb, 0.0);
  #pragma omp parallel num_threads(threads)
  {
    auto tile = make();
    const std::size_t nca = (Pa + kGLine - 1) / kGLine, ncb = (Pb + kGLine - 1) / kGLine;
    for (std::size_t r0 = 0; r0 < n; r0 += RB) {
      const std::size_t R = std::min(RB, n - r0), KW = (R + rpw - 1) / rpw;
      #pragma omp for schedule(static)
      for (std::ptrdiff_t cc = 0; cc < static_cast<std::ptrdiff_t>(nca + ncb); ++cc) {
        const std::size_t c = static_cast<std::size_t>(cc);
        if (c < nca) decode_words(a, c * kGLine, std::min(kGLine, Pa - c * kGLine), r0, R, Xa.data(), LDA);
        else decode_words(b, (c - nca) * kGLine, std::min(kGLine, Pb - (c - nca) * kGLine), r0, R, Xb.data(), LDB);
      }
      #pragma omp for schedule(dynamic, 1)
      for (std::ptrdiff_t tt = 0; tt < static_cast<std::ptrdiff_t>(na_t * nb_t); ++tt) {
        const std::size_t a0 = (static_cast<std::size_t>(tt) % na_t) * TS, b0 = (static_cast<std::size_t>(tt) / na_t) * TS;
        tile(Xa.data(), LDA, Xb.data(), LDB, KW, a0, std::min(TS, Pa - a0), b0, std::min(TS, Pb - b0));
      }  // implicit barrier: the buffers are rewritten for the next block after every tile of this one
    }
  }
}

// X'X into o (p x p) for columns on the 0.01 grid (on_grid), exact, in int16 products with int32 sums
// (dense_tiles_pair, tiles of kGTile, blocks of kGRows rows). A column is decoded as the integer c = 100 x - 100 in
// -100..100, held as igemm words; a tile multiplies its row and column groups of the shared buffer by the run-time-dispatched serial
// igemm_tn (la_kernel.cpp: one copy per instruction set), exact within a block; the blocks are summed in double
// (integers below 2^53) and X'X = (C'C + 100 (s_a + s_b) - 1e4 n) / 1e4, s the column sums of 100 x.
void xtx_grid_into(const Geno& g, double* o, int threads) {
  const std::size_t P = g.p, RB = std::min(kGRows, g.n);
  const plink4r::LaFns& LA = plink4r::la();
  dense_tiles_pair(g, RB, kGTile, o, threads, [&] {
    return [&, Pt = std::vector<std::int32_t>(kGTile * kGTile)](const std::int32_t* X, std::size_t LDP, std::size_t KW,
                                                                std::size_t a0, std::size_t na, std::size_t b0,
                                                                std::size_t nb) mutable {
      LA.igemm_tn(&X[a0], static_cast<int>(KW), static_cast<int>(na), static_cast<int>(LDP), &X[b0],
                  static_cast<int>(nb), static_cast<int>(LDP), Pt.data(), static_cast<int>(kGTile));
      for (std::size_t y = 0; y < nb; ++y)
        for (std::size_t x = 0; x < na; ++x) o[(a0 + x) + (b0 + y) * P] += Pt[x + y * kGTile];
    };
  });
  std::vector<double> s(P);
  for (std::size_t a = 0; a < P; ++a) s[a] = static_cast<double>(step_sum_col(g, a, kDosSteps));
  const double k = kDosSteps, nk2 = k * k * static_cast<double>(g.n);
  #pragma omp parallel for num_threads(threads) schedule(static)
  for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(P); ++b)
    for (std::size_t a = 0; a < P; ++a) {
      double& v = o[a + static_cast<std::size_t>(b) * P];
      v = (v + k * (s[a] + s[static_cast<std::size_t>(b)]) - nk2) / (k * k);
    }
}


// A'B into o (p_a x p_b) for two objects over the same rows with every column on the 0.01 grid (on_grid), exact:
// xtx_grid_into for two objects (dense_tiles_pair_xy, tiles of kGTile, blocks of kGRows rows, igemm_tn), and
// A'B = (Ca'Cb + 100 (s_a + s_b) - 1e4 n) / 1e4, s the column sums of 100 x.
void xty_grid_into(const Geno& a, const Geno& b, double* o, int threads) {
  const std::size_t Pa = a.p, Pb = b.p, RB = std::min(kGRows, a.n);
  const plink4r::LaFns& LA = plink4r::la();
  dense_tiles_pair_xy(a, b, RB, kGTile, o, threads, [&] {
    return [&, Pt = std::vector<std::int32_t>(kGTile * kGTile)](const std::int32_t* Xa, std::size_t LDA,
                                                                const std::int32_t* Xb, std::size_t LDB, std::size_t KW,
                                                                std::size_t a0, std::size_t na, std::size_t b0,
                                                                std::size_t nb) mutable {
      LA.igemm_tn(&Xa[a0], static_cast<int>(KW), static_cast<int>(na), static_cast<int>(LDA), &Xb[b0],
                  static_cast<int>(nb), static_cast<int>(LDB), Pt.data(), static_cast<int>(kGTile));
      for (std::size_t y = 0; y < nb; ++y)
        for (std::size_t x = 0; x < na; ++x) o[(a0 + x) + (b0 + y) * Pa] += Pt[x + y * kGTile];
    };
  });
  std::vector<double> sa(Pa), sb(Pb);
  for (std::size_t i = 0; i < Pa; ++i) sa[i] = static_cast<double>(step_sum_col(a, i, kDosSteps));
  for (std::size_t j = 0; j < Pb; ++j) sb[j] = static_cast<double>(step_sum_col(b, j, kDosSteps));
  const double k = kDosSteps, nk2 = k * k * static_cast<double>(a.n);
  #pragma omp parallel for num_threads(threads) schedule(static)
  for (std::ptrdiff_t jj = 0; jj < static_cast<std::ptrdiff_t>(Pb); ++jj) {
    const std::size_t j = static_cast<std::size_t>(jj);
    for (std::size_t i = 0; i < Pa; ++i) {
      double& v = o[i + j * Pa];
      v = (v + k * (sa[i] + sb[j]) - nk2) / (k * k);
    }
  }
}

constexpr double kDDenseFracXtx = 0.07;  // D nonzero fraction (off the 0.01 grid) above which xtx_into uses xtx_dense_into

// Whether more than frac of the cells have a nonzero D.
bool d_dense(const Geno& g, double frac) {
  return static_cast<double>(g.dnnz()) > frac * static_cast<double>(g.n) * static_cast<double>(g.p);
}

// D nonzero fraction of g.
double d_frac(const Geno& g) {
  return static_cast<double>(g.dnnz()) / (static_cast<double>(g.n) * static_cast<double>(g.p));
}

// Whether a product is faster by the integer grid kernel than by popcounts plus the sparse D terms: both sides on
// the 0.01 grid and their D nonzero fractions summing to more than frac, the instruction set's crossing point
// (igemm_frac_xtx for X'X, a = b; igemm_frac_xty for A'B). The D terms cost that sum per output cell (X'X:
// S = D'(H + D / 2) over all p x p cells for half the cells of output, f + f per cell of the half).
bool grid_pays(const Geno& a, const Geno& b, double frac) {
  return d_frac(a) + d_frac(b) > frac && on_grid(a) && on_grid(b);
}

// X'X of the stored matrix into o (p x p): xtx_grid_into when grid_pays (igemm_frac_xtx); else exact popcounts of
// H'H plus add_d_xtx, or, when more than kDDenseFracXtx of the cells have a nonzero D off the 0.01 grid, the double
// xtx_dense_into.
void xtx_into(const Geno& g, double* o, int threads) {
  if (grid_pays(g, g, plink4r::la().igemm_frac_xtx)) {
    xtx_grid_into(g, o, threads);
    return;
  }
  if (d_dense(g, kDDenseFracXtx)) {
    xtx_dense_into(g, o, threads);
    return;
  }
  dot_block(g.G, 0, g.p, g.G, 0, g.p, true, o, g.p, threads, select_kernel());
  add_d_xtx(g, o, threads);
}

// A'B of the stored matrices of two objects over the same rows into o (p_a x p_b): xty_grid_into when
// grid_pays (igemm_frac_xty), else exact popcounts of Ha'Hb plus add_d_cross.
void xty_into(const Geno& a, const Geno& b, double* o, int threads) {
  if (grid_pays(a, b, plink4r::la().igemm_frac_xty)) {
    xty_grid_into(a, b, o, threads);
    return;
  }
  dot_block(a.G, 0, a.p, b.G, 0, b.p, false, o, a.p, threads, select_kernel());
  add_d_cross(a, b, o, threads);
}

constexpr std::size_t kBinRows = 64;     // rows per weight bin: one 64-bit word of the gathered planes
constexpr std::size_t kBinGroup = 384;   // bins per streamed group (24576 rows; a multiple of 4)
// X'W~X into o (p x p), W~ = diag(w binned): rows sorted by w (ties by row
// index), each run of kBinRows sorted rows takes the mean w of its rows. With the weight constant within a
// bin, H'W~H = sum_b wbar_b H_b'H_b by exact popcounts: per group of kBinGroup bins the rows of the group
// are gathered for every column (one bin per word), then the 64 x 64 tiles of the upper triangle are shared
// out by OpenMP (disjoint outputs). The D terms come from add_d_xtx with the binned per-row weights. When
// more than kDDenseFrac of the cells have a nonzero D (dosages), the popcounts do not pay:
// X'WX with w itself comes from xtwx_float_into, and W~ = W. w_bin (n, row order, may be null) receives the
// weights of the result.
void xtwx_bin_into(const Geno& g, const double* w, double* o, double* w_bin, int threads) {
  const std::size_t n = g.n, P = g.p;
  if (d_dense(g, kDDenseFrac)) {
    xtwx_float_into(g, w, o, threads);
    if (w_bin) std::copy(w, w + n, w_bin);
    return;
  }
  std::vector<std::uint32_t> ord(n);
  std::iota(ord.begin(), ord.end(), 0u);
  std::stable_sort(ord.begin(), ord.end(), [w](std::uint32_t a, std::uint32_t b) { return w[a] < w[b]; });
  const std::size_t nbin = (n + kBinRows - 1) / kBinRows, nbin4 = (nbin + 3) / 4 * 4;
  std::vector<double> wbar(nbin4, 0.0), wq(n);  // padding bins (no rows) weigh 0
  for (std::size_t b = 0; b < nbin; ++b) {
    const std::size_t r0 = b * kBinRows, r1 = std::min(n, r0 + kBinRows);
    double s = 0.0;
    for (std::size_t r = r0; r < r1; ++r) s += w[ord[r]];
    wbar[b] = s / static_cast<double>(r1 - r0);
    for (std::size_t r = r0; r < r1; ++r) wq[ord[r]] = wbar[b];
  }
  if (w_bin) std::copy(wq.begin(), wq.end(), w_bin);
  std::fill(o, o + P * P, 0.0);
  const WTileKernel kernel = select_wkernel();
  const std::size_t nt = (P + kTile - 1) / kTile, gw = std::min(kBinGroup, nbin4);
  std::vector<u64> store(2 * P * gw + 3);  // 3 spare words to start the buffer on 32 bytes
  void* start = store.data();
  std::size_t space = store.size() * sizeof(u64);
  u64* buf = static_cast<u64*>(std::align(32, 2 * P * gw * sizeof(u64), start, space));
  for (std::size_t b0 = 0; b0 < nbin4; b0 += kBinGroup) {
    const std::size_t W = std::min(kBinGroup, nbin4 - b0);  // words per plane of this group
    const std::size_t g0 = b0 * kBinRows, g1 = std::min(n, (b0 + W) * kBinRows);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (std::ptrdiff_t aa = 0; aa < static_cast<std::ptrdiff_t>(P); ++aa) {
      const std::size_t a = static_cast<std::size_t>(aa);
      const u64* lo = g.G.lo(a);
      const u64* hi = g.G.hi(a);
      u64* ol = buf + 2 * a * W;
      u64* oh = ol + W;
      for (std::size_t k = 0; k < W; ++k) {
        u64 l = 0, h = 0;
        const std::size_t r0 = g0 + kBinRows * k, r1 = std::min(g1, r0 + kBinRows);
        for (std::size_t r = r0; r < r1; ++r) {
          const std::uint32_t i = ord[r];
          l |= ((lo[i >> 6] >> (i & 63u)) & 1u) << (r - r0);
          h |= ((hi[i >> 6] >> (i & 63u)) & 1u) << (r - r0);
        }
        ol[k] = l;
        oh[k] = h;
      }
    }
    #pragma omp parallel num_threads(threads)
    {
      std::vector<double> acc(kTile * kTile);
      #pragma omp for schedule(dynamic, 1)
      for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(nt * nt); ++t) {
        const std::size_t ti = static_cast<std::size_t>(t) / nt, tj = static_cast<std::size_t>(t) % nt;
        if (ti > tj) continue;
        const std::size_t i0 = ti * kTile, j0 = tj * kTile, ni = std::min(kTile, P - i0), nj = std::min(kTile, P - j0);
        std::fill(acc.begin(), acc.end(), 0.0);
        kernel(buf, W, i0, ni, j0, nj, wbar.data() + b0, acc.data());
        for (std::size_t x = 0; x < ni; ++x)
          for (std::size_t y = 0; y < nj; ++y) o[(i0 + x) + (j0 + y) * P] += acc[x * kTile + y];
      }
    }
  }
  for (std::size_t b = 0; b < P; ++b)  // mirror the upper triangle
    for (std::size_t a = b + 1; a < P; ++a) o[a + b * P] = o[b + a * P];
  add_d_xtx(g, o, threads, wq.data());
}

// X'M into o (p x k) for a dense n x k matrix m.
void xtm_into(const Geno& g_, const double* m, std::size_t k, double* o, int threads) {
  const Geno* g = &g_;
  const std::size_t n = g->n, p = g->p, W = g->G.words;
  #pragma omp parallel for num_threads(threads) schedule(dynamic, 16)
  for (std::ptrdiff_t jj = 0; jj < static_cast<std::ptrdiff_t>(p); ++jj) {
    const std::size_t j = static_cast<std::size_t>(jj);
    std::vector<double> s1(k, 0.0), s2(k, 0.0), sd(k, 0.0);
    const u64* lo = g->G.lo(j);
    const u64* hi = g->G.hi(j);
    for (std::size_t w = 0; w < W; ++w) {
      for (u64 bits = lo[w]; bits; bits &= bits - 1) {
        const std::size_t i = 64 * w + __builtin_ctzll(bits);
        for (std::size_t c = 0; c < k; ++c) s1[c] += m[i + c * n];
      }
      for (u64 bits = hi[w]; bits; bits &= bits - 1) {
        const std::size_t i = 64 * w + __builtin_ctzll(bits);
        for (std::size_t c = 0; c < k; ++c) s2[c] += m[i + c * n];
      }
    }
    const DCol& dc = g->D[j];
    std::size_t e = 0;
    for (std::size_t w = 0; w < dc.mask.size(); ++w)
      for (u64 bits = dc.mask[w]; bits; bits &= bits - 1) {
        const double d = dc.q[e++] * dc.unit;
        const std::size_t i = 64 * w + __builtin_ctzll(bits);
        for (std::size_t c = 0; c < k; ++c) sd[c] += d * m[i + c * n];
      }
    for (std::size_t c = 0; c < k; ++c) o[j + c * p] = s1[c] + 2.0 * s2[c] + sd[c];
  }
}

// X B into o (n x k, overwritten) for a dense p x k matrix b; all-zero rows of b are skipped.
void mx_into(const Geno& g_, const double* b, std::size_t k, double* o, int threads) {
  const Geno* g = &g_;
  const std::size_t n = g->n, p = g->p;
  std::fill(o, o + n * k, 0.0);
  std::vector<char> nonzero(p, 0);
  for (std::size_t j = 0; j < p; ++j)
    for (std::size_t c = 0; c < k; ++c)
      if (b[j + c * p] != 0.0) { nonzero[j] = 1; break; }
  const std::size_t used_words = (n + 63) / 64;
  #pragma omp parallel num_threads(threads)
  {
    const int nt = plink4r::thread_team(), t = plink4r::thread_id();
    const std::size_t w0 = used_words * t / nt, w1 = used_words * (t + 1) / nt;
    std::vector<double> bj(k);
    for (std::size_t j = 0; j < p; ++j) {
      if (!nonzero[j]) continue;
      for (std::size_t c = 0; c < k; ++c) bj[c] = b[j + c * p];
      const u64* lo = g->G.lo(j);
      const u64* hi = g->G.hi(j);
      for (std::size_t w = w0; w < w1; ++w) {
        for (u64 bits = lo[w]; bits; bits &= bits - 1) {
          const std::size_t i = 64 * w + __builtin_ctzll(bits);
          for (std::size_t c = 0; c < k; ++c) o[i + c * n] += bj[c];
        }
        for (u64 bits = hi[w]; bits; bits &= bits - 1) {
          const std::size_t i = 64 * w + __builtin_ctzll(bits);
          for (std::size_t c = 0; c < k; ++c) o[i + c * n] += 2.0 * bj[c];
        }
      }
      const DCol& dc = g->D[j];
      if (!dc.mask.empty() && w0 < w1) {
        std::size_t e = d_rank(dc, w0);
        for (std::size_t w = w0; w < w1; ++w)
          for (u64 bits = dc.mask[w]; bits; bits &= bits - 1) {
            const double d = dc.q[e++] * dc.unit;
            const std::size_t i = 64 * w + __builtin_ctzll(bits);
            for (std::size_t c = 0; c < k; ++c) o[i + c * n] += d * bj[c];
          }
      }
    }
  }
}

// M B into o (n x k, overwritten) for a dense p x k matrix b, M the n x p indicator of the cells that were missing
// in the file: o[i, c] = sum of b[j, c] over the columns j with cell (i, j) missing. All-zero rows of b are skipped.
void miss_mx_into(const Geno& g_, const double* b, std::size_t k, double* o, int threads) {
  const Geno* g = &g_;
  const std::size_t n = g->n, p = g->p;
  std::fill(o, o + n * k, 0.0);
  #pragma omp parallel num_threads(threads)
  {
    const std::size_t nt = static_cast<std::size_t>(plink4r::thread_team()), t = static_cast<std::size_t>(plink4r::thread_id());
    const std::uint32_t r0 = static_cast<std::uint32_t>(n * t / nt), r1 = static_cast<std::uint32_t>(n * (t + 1) / nt);
    std::vector<double> bj(k);
    for (std::size_t j = 0; j < p; ++j) {
      const std::vector<std::uint32_t>& rows = g->M[j];
      if (rows.empty()) continue;
      bool any = false;
      for (std::size_t c = 0; c < k; ++c) { bj[c] = b[j + c * p]; any = any || bj[c] != 0.0; }
      if (!any) continue;
      for (auto it = std::lower_bound(rows.begin(), rows.end(), r0); it != rows.end() && *it < r1; ++it)
        for (std::size_t c = 0; c < k; ++c) o[*it + c * n] += bj[c];
    }
  }
}

// Dense block X[rows, cols] of the stored matrix (0-based) into o (nr x nc).
void dense_into(const Geno& g_, const int* rows, std::size_t nr, const int* cols, std::size_t nc, double* o,
                int threads) {
  const Geno* g = &g_;
  #pragma omp parallel for num_threads(threads) schedule(static)
  for (std::ptrdiff_t cc = 0; cc < static_cast<std::ptrdiff_t>(nc); ++cc) {
    const std::size_t j = static_cast<std::size_t>(cols[cc]);
    const u64* lo = g->G.lo(j);
    const u64* hi = g->G.hi(j);
    double* col = o + static_cast<std::size_t>(cc) * nr;
    for (std::size_t r = 0; r < nr; ++r) {
      const std::size_t i = static_cast<std::size_t>(rows[r]);
      const std::size_t w = i / 64;
      const u64 bit = u64(1) << (i % 64);
      col[r] = (lo[w] & bit) ? 1.0 : (hi[w] & bit) ? 2.0 : 0.0;
    }
    const DCol& dc = g->D[j];
    if (!dc.mask.empty())
      for (std::size_t r = 0; r < nr; ++r) {
        const double d = d_at(dc, static_cast<std::size_t>(rows[r]));
        if (d != 0.0) col[r] += d;
      }
  }
}

// Standardization: the units that turn a product of the stored matrix into that of the column-standardized one (mean 0, sd 1 with
// n - 1; a constant column is only centred), from the store's column means mu and sd.

// Column divisors of the standardized matrix: sd, or 1 for a constant column.
std::vector<double> col_div(const Geno& g) {
  std::vector<double> d(g.p);
  for (std::size_t j = 0; j < g.p; ++j) d[j] = g.sd[j] > 0 ? g.sd[j] : 1.0;
  return d;
}

// Column sums of an r x c column-major matrix, each accumulated in long double in row order (as R's colSums).
std::vector<double> col_sums(const double* x, std::size_t r, std::size_t c) {
  std::vector<double> out(c);
  for (std::size_t j = 0; j < c; ++j) {
    long double s = 0.0;
    for (std::size_t i = 0; i < r; ++i) s += x[i + j * r];
    out[j] = static_cast<double>(s);
  }
  return out;
}

// o = (k - s u v') / (da db'), elementwise (r x c); a null da or db is 1. o may be k (in place).
void std_into(const double* k, std::size_t r, std::size_t c, const double* u, const double* v, double s,
              const double* da, const double* db, double* o, int threads) {
  #pragma omp parallel for num_threads(threads) schedule(static)
  for (std::ptrdiff_t jj = 0; jj < static_cast<std::ptrdiff_t>(c); ++jj) {
    const std::size_t j = static_cast<std::size_t>(jj);
    const double vj = s * v[j], bj = db ? db[j] : 1.0;
    for (std::size_t i = 0; i < r; ++i) o[i + j * r] = (k[i + j * r] - u[i] * vj) / ((da ? da[i] : 1.0) * bj);
  }
}

// Standardizes a weighted cross product in place: o (p x p) = X'WX becomes (X'WX - mu s' - s mu' + (sum w) mu mu') / (d d'),
// s = X'w in double from the planes and D, d = col_div.
void xtwx_std(const Geno& g, const double* w, double* o, int threads) {
  const std::size_t n = g.n, P = g.p;
  const std::vector<double> d = col_div(g);
  const double* mu = g.mu.data();
  std::vector<double> sw(P, 0.0);
  double wsum = 0.0;
  for (std::size_t i = 0; i < n; ++i) wsum += w[i];
  #pragma omp parallel for num_threads(threads) schedule(dynamic, 16)
  for (std::ptrdiff_t aa = 0; aa < static_cast<std::ptrdiff_t>(P); ++aa) {
    const std::size_t a = static_cast<std::size_t>(aa);
    double acc = 0.0;
    const u64* lo = g.G.lo(a);
    const u64* hi = g.G.hi(a);
    for (std::size_t x = 0; x < g.G.words; ++x) {
      for (u64 bits = lo[x]; bits; bits &= bits - 1) acc += w[64 * x + __builtin_ctzll(bits)];
      for (u64 bits = hi[x]; bits; bits &= bits - 1) acc += 2.0 * w[64 * x + __builtin_ctzll(bits)];
    }
    const DCol& dc = g.D[a];
    std::size_t e = 0;
    for (std::size_t x = 0; x < dc.mask.size(); ++x)
      for (u64 bits = dc.mask[x]; bits; bits &= bits - 1) acc += dc.q[e++] * dc.unit * w[64 * x + __builtin_ctzll(bits)];
    sw[a] = acc;
  }
  #pragma omp parallel for num_threads(threads) schedule(static)
  for (std::ptrdiff_t bb = 0; bb < static_cast<std::ptrdiff_t>(P); ++bb) {
    const std::size_t b = static_cast<std::size_t>(bb);
    for (std::size_t a = 0; a < P; ++a) {
      double v = o[a + b * P] - mu[a] * sw[b] - sw[a] * mu[b] + wsum * mu[a] * mu[b];
      v /= d[a] * d[b];
      o[a + b * P] = v;
    }
  }
}

// The products of a geno object: each is that of the stored matrix, or (scale) of the column-standardized one, written into the
// caller's buffer; threads = 0 takes the thread count from the resources of the session. Every R function (geno_*_cpp below) and
// every C entry (api_geno_* at the end of the file) of a product is a wrapper of one of these: it checks its arguments and passes
// its buffers, so the two give the same numbers.

// out (p x p) = X'X.
void prod_xtx(const Geno& g, bool scale, double* out, int threads) {
  threads = resolve_threads(threads);
  xtx_into(g, out, threads);
  if (!scale) return;
  const std::vector<double> d = col_div(g);
  std_into(out, g.p, g.p, g.mu.data(), g.mu.data(), static_cast<double>(g.n), d.data(), d.data(), out, threads);
}

// out (p x k) = X'M for M (n x k).
void prod_xtm(const Geno& g, bool scale, const double* M, std::size_t k, double* out, int threads) {
  threads = resolve_threads(threads);
  xtm_into(g, M, k, out, threads);
  if (!scale) return;
  const std::vector<double> cs = col_sums(M, g.n, k), d = col_div(g);
  std_into(out, g.p, k, g.mu.data(), cs.data(), 1.0, d.data(), nullptr, out, threads);
}

// out (n x k) = X B for B (p x k; all-zero rows of B are skipped); with scale X (B / d) - 1 (mu' (B / d)).
void prod_mx(const Geno& g, bool scale, const double* B, std::size_t k, double* out, int threads) {
  threads = resolve_threads(threads);
  if (!scale) { mx_into(g, B, k, out, threads); return; }
  const std::size_t n = g.n, p = g.p;
  const std::vector<double> d = col_div(g);
  std::vector<double> Bs(p * k), Bc(p * k);
  for (std::size_t c = 0; c < k; ++c)
    for (std::size_t j = 0; j < p; ++j) {
      Bs[j + c * p] = B[j + c * p] / d[j];
      Bc[j + c * p] = Bs[j + c * p] * g.mu[j];
    }
  const std::vector<double> cs = col_sums(Bc.data(), p, k);
  mx_into(g, Bs.data(), k, out, threads);
  for (std::size_t c = 0; c < k; ++c)
    for (std::size_t i = 0; i < n; ++i) out[i + c * n] = out[i + c * n] - cs[c];
}

// out (nr x nc) = X[rows, cols] (0-based).
void prod_block(const Geno& g, bool scale, const int* rows, std::size_t nr, const int* cols, std::size_t nc, double* out,
                int threads) {
  dense_into(g, rows, nr, cols, nc, out, resolve_threads(threads));
  if (!scale) return;
  for (std::size_t c = 0; c < nc; ++c) {
    const std::size_t j = static_cast<std::size_t>(cols[c]);
    const double mu = g.mu[j], d = g.sd[j] > 0 ? g.sd[j] : 1.0;
    double* o = out + c * nr;
    for (std::size_t r = 0; r < nr; ++r) o[r] = (o[r] - mu) / d;
  }
}

// out (p x p) = X'WX, W = diag(w), any finite w (xtwx_float_into).
void prod_xtwx(const Geno& g, bool scale, const double* w, double* out, int threads) {
  threads = resolve_threads(threads);
  xtwx_float_into(g, w, out, threads);
  if (scale) xtwx_std(g, w, out, threads);
}

// out (p x p) = X'W~X, W~ = diag(w_bin): w binned in groups of 64 rows, or w itself when more than kDDenseFrac of the cells have a
// nonzero D (xtwx_bin_into). w_bin (n) receives the weights of the result; the standardization uses them.
void prod_xtwx_bin(const Geno& g, bool scale, const double* w, double* out, double* w_bin, int threads) {
  threads = resolve_threads(threads);
  xtwx_bin_into(g, w, out, w_bin, threads);
  if (scale) xtwx_std(g, w_bin, out, threads);
}

bool all_finite(const double* x, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) if (!std::isfinite(x[i])) return false;
  return true;
}

}  // namespace

// Per-column summaries of the store: mean, sd, missing calls, the sum of the observed cells (obs_sum) and the
// observed allele frequency af = obs_sum / (2 observed cells) (NA with no observed cell).
// [[Rcpp::export]]
Rcpp::List geno_info_cpp(SEXP ptr) {
  Rcpp::XPtr<Geno> g(ptr);
  const std::size_t p = g->p;
  Rcpp::NumericVector os(p), af(p);
  for (std::size_t j = 0; j < p; ++j) {
    os[j] = obs_sum_col(*g, j);
    const double obs = static_cast<double>(g->n) - g->nmiss[j];
    af[j] = obs <= 0 ? NA_REAL : os[j] / (2.0 * obs);
  }
  return Rcpp::List::create(Rcpp::Named("n") = static_cast<double>(g->n),
                            Rcpp::Named("p") = static_cast<double>(p),
                            Rcpp::Named("mean") = g->mu,
                            Rcpp::Named("sd") = g->sd,
                            Rcpp::Named("n_miss") = g->nmiss,
                            Rcpp::Named("obs_sum") = os,
                            Rcpp::Named("af") = af,
                            Rcpp::Named("dosage") = g->dosage,
                            Rcpp::Named("dosage_nnz") = static_cast<double>(g->dnnz()),
                            Rcpp::Named("bytes_H") = bytes_h(*g),
                            Rcpp::Named("bytes_D") = bytes_d(*g));
}

// The R functions of the products (prod_* above): the result is allocated here, scale is X$scale.

// X'X; the object keeps nothing of it.
// [[Rcpp::export]]
Rcpp::NumericMatrix geno_xtx_cpp(SEXP ptr, bool scale, int threads) {
  Rcpp::XPtr<Geno> g(ptr);
  Rcpp::NumericMatrix out(g->p, g->p);
  prod_xtx(*g, scale, out.begin(), threads);
  return out;
}

// X'M for a dense n x k matrix M.
// [[Rcpp::export]]
Rcpp::NumericMatrix geno_xtm_cpp(SEXP ptr, const Rcpp::NumericMatrix& M, bool scale, int threads) {
  Rcpp::XPtr<Geno> g(ptr);
  if (static_cast<std::size_t>(M.nrow()) != g->n) Rcpp::stop("M must have one row per sample.");
  Rcpp::NumericMatrix out(g->p, M.ncol());
  prod_xtm(*g, scale, M.begin(), M.ncol(), out.begin(), threads);
  return out;
}

// X B for a dense p x k matrix B.
// [[Rcpp::export]]
Rcpp::NumericMatrix geno_mx_cpp(SEXP ptr, const Rcpp::NumericMatrix& B, bool scale, int threads) {
  Rcpp::XPtr<Geno> g(ptr);
  if (static_cast<std::size_t>(B.nrow()) != g->p) Rcpp::stop("B must have one row per variant.");
  Rcpp::NumericMatrix out(g->n, B.ncol());
  prod_mx(*g, scale, B.begin(), B.ncol(), out.begin(), threads);
  return out;
}

// M B for a dense p x k matrix B, M the n x p indicator of the cells that were missing in the file (whatever they
// hold now): per sample, the sum of the rows of B over its missing cells.
// [[Rcpp::export]]
Rcpp::NumericMatrix geno_miss_mx_cpp(SEXP ptr, const Rcpp::NumericMatrix& B, int threads) {
  Rcpp::XPtr<Geno> g(ptr);
  if (static_cast<std::size_t>(B.nrow()) != g->p) Rcpp::stop("B must have one row per variant.");
  Rcpp::NumericMatrix out(g->n, B.ncol());
  miss_mx_into(*g, B.begin(), B.ncol(), out.begin(), resolve_threads(threads));
  return out;
}

// cor(A, B) of the columns of two geno objects over the same samples (B = A when ptr_b is NULL: from A's X'X),
// from the raw cross products: (K - n mu_a mu_b') / ((n - 1) sd_a sd_b'), NA for a constant column, clipped to
// [-1, 1].
// [[Rcpp::export]]
Rcpp::NumericMatrix geno_cor_cpp(SEXP ptr_a, SEXP ptr_b, int threads) {
  Rcpp::XPtr<Geno> a(ptr_a);
  threads = resolve_threads(threads);
  const bool self = Rf_isNull(ptr_b);
  Rcpp::XPtr<Geno> b(self ? ptr_a : ptr_b);
  if (a->n != b->n) Rcpp::stop("A and B must have the same samples.");
  const std::size_t pa = a->p, pb = b->p;
  Rcpp::NumericMatrix out(pa, pb);
  if (self) {
    xtx_into(*a, out.begin(), threads);
  } else {
    xty_into(*a, *b, out.begin(), threads);
  }
  const double n = static_cast<double>(a->n);
  std::vector<double> da(pa);
  for (std::size_t i = 0; i < pa; ++i) da[i] = (n - 1) * a->sd[i];
  std_into(out.begin(), pa, pb, a->mu.data(), b->mu.data(), n, da.data(), b->sd.data(), out.begin(), threads);
  double* o = out.begin();
  #pragma omp parallel for num_threads(threads) schedule(static)
  for (std::ptrdiff_t jj = 0; jj < static_cast<std::ptrdiff_t>(pb); ++jj) {
    const std::size_t j = static_cast<std::size_t>(jj);
    for (std::size_t i = 0; i < pa; ++i) {
      double& r = o[i + j * pa];
      r = (a->sd[i] == 0 || b->sd[j] == 0) ? NA_REAL : std::min(1.0, std::max(-1.0, r));
    }
  }
  return out;
}

// Dense block X[rows, cols] (0-based).
// [[Rcpp::export]]
Rcpp::NumericMatrix geno_dense_cpp(SEXP ptr, const Rcpp::IntegerVector& rows,
                                   const Rcpp::IntegerVector& cols, bool scale, int threads) {
  Rcpp::XPtr<Geno> g(ptr);
  Rcpp::NumericMatrix out(rows.size(), cols.size());
  prod_block(*g, scale, rows.begin(), rows.size(), cols.begin(), cols.size(), out.begin(), threads);
  return out;
}

// X'WX, W = diag(w), any finite w.
// [[Rcpp::export]]
Rcpp::NumericMatrix geno_xtwx_cpp(SEXP ptr, const Rcpp::NumericVector& w, bool scale, int threads) {
  Rcpp::XPtr<Geno> g(ptr);
  if (static_cast<std::size_t>(w.size()) != g->n) Rcpp::stop("w must have one value per sample.");
  if (!all_finite(w.begin(), g->n)) Rcpp::stop("w must be finite.");
  Rcpp::NumericMatrix out(g->p, g->p);
  prod_xtwx(*g, scale, w.begin(), out.begin(), threads);
  return out;
}

// X'W~X with w binned in groups of 64 rows (prod_xtwx_bin); w = the weights of the result in row order.
// [[Rcpp::export]]
Rcpp::List geno_xtwx_bin_cpp(SEXP ptr, const Rcpp::NumericVector& w, bool scale, int threads) {
  Rcpp::XPtr<Geno> g(ptr);
  if (static_cast<std::size_t>(w.size()) != g->n) Rcpp::stop("w must have one value per sample.");
  if (!all_finite(w.begin(), g->n)) Rcpp::stop("w must be finite.");
  Rcpp::NumericMatrix out(g->p, g->p);
  Rcpp::NumericVector wq(g->n);
  prod_xtwx_bin(*g, scale, w.begin(), out.begin(), wq.begin(), threads);
  return Rcpp::List::create(Rcpp::Named("XtWX") = out, Rcpp::Named("w") = wq);
}

// A new geno = rows x cols of ptr (0-based, any order; repeats allowed), each cell copied as stored (no
// refill); flip[c] (optional) stores 2 - x in output column c, exactly on (H, D): h -> 2 - h, q -> -q
// (q = +8192 -> h + 1, -8192). Missing-cell rows follow the selected rows. ptr is unchanged.
// [[Rcpp::export]]
SEXP geno_take_cpp(SEXP ptr, const Rcpp::IntegerVector& rows, const Rcpp::IntegerVector& cols,
                   const Rcpp::LogicalVector& flip, int threads) {
  Rcpp::XPtr<Geno> a(ptr);
  threads = resolve_threads(threads);
  const std::size_t n0 = a->n, n = rows.size(), p = cols.size();
  if (flip.size() && static_cast<std::size_t>(flip.size()) != p) Rcpp::stop("flip must have one value per column.");
  const std::vector<int> rw(rows.begin(), rows.end()), cl(cols.begin(), cols.end());
  std::vector<char> fl(p, 0);
  for (int r : rw) if (r < 0 || static_cast<std::size_t>(r) >= n0) Rcpp::stop("rows out of range.");
  for (std::size_t c = 0; c < p; ++c) {
    if (cl[c] < 0 || static_cast<std::size_t>(cl[c]) >= a->p) Rcpp::stop("cols out of range.");
    if (flip.size()) {
      if (flip[c] == NA_LOGICAL) Rcpp::stop("flip must not be NA.");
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
    Rcpp::stop("cols and rows must have one row per object.");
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
      if (i >= 0 && static_cast<std::size_t>(i) >= a[k]->n) Rcpp::stop("rows out of range.");
      if (i != static_cast<int>(r)) ident[k] = 0;
    }
  }
  for (std::size_t c = 0; c < p; ++c) {
    double unit = 0;
    bool first = true;
    for (std::size_t k = 0; k < K; ++k) {
      const int j = col(k, c);
      if (j < 0) continue;
      if (static_cast<std::size_t>(j) >= a[k]->p) Rcpp::stop("cols out of range.");
      const double u = a[k]->D[j].unit;
      if (!first && u != unit) Rcpp::stop("The objects hold column %d in different units (hard calls / dosages).", static_cast<int>(c) + 1);
      unit = u;
      first = false;
    }
    if (first) Rcpp::stop("A column comes from no object.");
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

namespace {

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

}  // namespace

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
    Rcpp::stop("af, fill_const and cols must be empty or have one value per variant.");
  if (hcell) {
    if (static_cast<std::size_t>(cell_ptr.size()) != p + 1) Rcpp::stop("cell_ptr must have p + 1 entries.");
    if (cell_i.size() != cell_g.size() || cell_ptr[p] != cell_i.size()) Rcpp::stop("cell_i / cell_g do not match cell_ptr.");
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
    if (!std::isnan(fill_c[j]) && !fill_value_ok(fill_c[j])) Rcpp::stop("fill values must be finite and within (-2, 4).");
  for (R_xlen_t k = 0; k < cell_g.size(); ++k)
    if (!fill_value_ok(cell_g[k])) Rcpp::stop("cell fill values must be finite and within (-2, 4).");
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
    Rcpp::stop("geno_write_cells: cols / off / rows / vals do not match.");
  for (int j : cols) if (j < 0 || static_cast<std::size_t>(j) >= g.p) Rcpp::stop("geno_write_cells: column out of range.");
  for (double v : vals) if (!fill_value_ok(v)) Rcpp::stop("cell fill values must be finite and within (-2, 4).");
  #pragma omp parallel for num_threads(threads) schedule(dynamic, 16)
  for (std::ptrdiff_t cc = 0; cc < static_cast<std::ptrdiff_t>(m); ++cc) {
    const std::size_t c = static_cast<std::size_t>(cc);
    fill_column(g, static_cast<std::size_t>(cols[c]), false, 0.0, rows.data(), vals.data(), off[c], off[c + 1]);
  }
}

void geno_genovec(SEXP ptr, const std::vector<int>& cols, double step, std::vector<unsigned char>& gs,
                  std::vector<double>& sum_obs, std::vector<long long>& dptr, std::vector<int>& di,
                  std::vector<std::int8_t>& dd, int& n_out, int threads) {
  Rcpp::XPtr<Geno> g(ptr);
  threads = resolve_threads(threads);
  const std::size_t n = g->n, sb = (n + 3) / 4, m = cols.size();
  for (int j : cols) if (j < 0 || static_cast<std::size_t>(j) >= g->p) Rcpp::stop("cols out of range.");
  // dosage part of the observed cells: D = q x unit (1/16384 or 0.01) on the step grid, d = round(D / step) != 0
  std::vector<std::vector<int>> li(m);
  std::vector<std::vector<std::int8_t>> ld(m);
  std::vector<double> dsum(m, 0.0);
  #pragma omp parallel for num_threads(threads) schedule(dynamic, 16)
  for (std::ptrdiff_t cc = 0; cc < static_cast<std::ptrdiff_t>(m); ++cc) {
    const std::size_t c = static_cast<std::size_t>(cc), j = static_cast<std::size_t>(cols[c]);
    const DCol& d = g->D[j];
    const std::vector<std::uint32_t>& Mj = g->M[j];
    std::size_t r = 0, e = 0;
    long long s = 0;
    for (std::size_t w = 0; w < d.mask.size(); ++w)
      for (u64 bits = d.mask[w]; bits; bits &= bits - 1, ++e) {
        const std::size_t i = 64 * w + __builtin_ctzll(bits);
        while (r < Mj.size() && Mj[r] < i) ++r;
        if (r < Mj.size() && Mj[r] == i) continue;  // a missing cell's fill
        const long q = std::lround(d.q[e] / (unit_steps(d.unit) * step));
        const int v = static_cast<int>(std::max(-127L, std::min(127L, q)));
        if (!v) continue;
        li[c].push_back(static_cast<int>(i)); ld[c].push_back(static_cast<std::int8_t>(v)); s += v;
      }
    dsum[c] = step * static_cast<double>(s);
  }
  dptr.assign(m + 1, 0);
  for (std::size_t c = 0; c < m; ++c) dptr[c + 1] = dptr[c] + static_cast<long long>(li[c].size());
  di.resize(dptr[m]); dd.resize(dptr[m]);
  for (std::size_t c = 0; c < m; ++c) {
    std::copy(li[c].begin(), li[c].end(), di.begin() + dptr[c]);
    std::copy(ld[c].begin(), ld[c].end(), dd.begin() + dptr[c]);
  }
  gs.assign(m * sb, 0);
  sum_obs.assign(m, 0.0);
  #pragma omp parallel for num_threads(threads) schedule(dynamic, 16)
  for (std::ptrdiff_t cc = 0; cc < static_cast<std::ptrdiff_t>(m); ++cc) {
    const std::size_t c = static_cast<std::size_t>(cc), j = static_cast<std::size_t>(cols[c]);
    unsigned char* dst = gs.data() + c * sb;
    // 64 rows per step: code = lo | hi << 1 (h_at: lo wins), i.e. the bits of lo and hi interleaved
    const u64* lo = g->G.lo(j);
    const u64* hi = g->G.hi(j);
    auto spread = [](u64 x) {  // bit t of the low 32 bits -> bit 2t
      x &= 0xFFFFFFFFull;
      x = (x | (x << 16)) & 0x0000FFFF0000FFFFull;
      x = (x | (x << 8)) & 0x00FF00FF00FF00FFull;
      x = (x | (x << 4)) & 0x0F0F0F0F0F0F0F0Full;
      x = (x | (x << 2)) & 0x3333333333333333ull;
      x = (x | (x << 1)) & 0x5555555555555555ull;
      return x;
    };
    const std::size_t nw = (n + 63) / 64;
    for (std::size_t w = 0; w < nw; ++w) {
      u64 l = lo[w], h = hi[w] & ~l;
      const std::size_t rows = std::min<std::size_t>(64, n - 64 * w);
      if (rows < 64) { const u64 keep = (u64(1) << rows) - 1; l &= keep; h &= keep; }
      const u64 out[2] = {spread(l) | (spread(h) << 1), spread(l >> 32) | (spread(h >> 32) << 1)};
      const std::size_t b0 = 16 * w, nbyt = std::min<std::size_t>(16, sb - b0);
      unsigned char tmp[16];
      for (int k = 0; k < 2; ++k)
        for (int b = 0; b < 8; ++b) tmp[8 * k + b] = static_cast<unsigned char>(out[k] >> (8 * b));
      std::memcpy(dst + b0, tmp, nbyt);
    }
    std::int64_t s = g->G.s[j];
    for (std::uint32_t i : g->M[j]) {
      s -= h_at(g->G, j, i);
      dst[i >> 2] |= static_cast<unsigned char>(3u << (2 * (i & 3u)));
    }
    sum_obs[c] = static_cast<double>(s) + dsum[c];
  }
  n_out = static_cast<int>(n);
}

GenoView geno_view(SEXP ptr) {
  Rcpp::XPtr<Geno> g(ptr);
  return GenoView{g.get(), g->n, g->p};
}

void geno_column(const GenoView& v, std::size_t j, double* dst) {
  const Geno& g = *static_cast<const Geno*>(v.g);
  decode_rows<double>(g, j, 0, g.n, dst);
}

const std::vector<std::uint32_t>& geno_missing_rows(const GenoView& v, std::size_t j) {
  return static_cast<const Geno*>(v.g)->M[j];
}

SEXP geno_encode(std::size_t n, const std::vector<GenoRecord>& rec, bool dosage, int threads) {
  threads = resolve_threads(threads);
  Rcpp::XPtr<Geno> g(new Geno, true);
  init_geno(*g, n, rec.size());
  g->dosage = dosage;
  const std::size_t W = g->G.words, p = g->p;
  std::vector<u64> missbuf(static_cast<std::size_t>(threads) * W);
  for (std::size_t g0 = 0; g0 < p; g0 += kGroup) {
    const std::size_t count = std::min(kGroup, p - g0);
    long long range = -1;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(count); ++k) {
      const std::size_t j = g0 + static_cast<std::size_t>(k);
      const GenoRecord& r = rec[j];
      u64* miss = missbuf.data() + static_cast<std::size_t>(thread_id()) * W;
      if (!encode_variant(*g, j, r.genovec, r.present, r.main, r.dosage_ct, miss)) {
        #pragma omp atomic write
        range = static_cast<long long>(j);
      }
    }
    if (range >= 0) Rcpp::stop("Dosage above 2 in the record of column " + std::to_string(range + 1) + ".");
    Rcpp::checkUserInterrupt();
  }
  finish_stats(*g);
  return g;
}

}  // namespace plink4r

// C-callable entry points for other packages' C / C++ code (inst/include/plink4r_api.h; LinkingTo: plink4r): the C functions of
// the products (prod_* above). Each takes the external pointer of a geno object (X$ptr) and raw column-major buffers, writes its
// result into the caller's buffer (no result is allocated here) and returns 0, or a PLINK4R_API_E* code without touching R: 1 not a
// live geno pointer, 2 bad argument (size / index / non-finite weight), 3 failure inside (e.g. memory). scale is X$scale.
namespace {

const Geno* api_geno(SEXP ptr) {
  if (TYPEOF(ptr) != EXTPTRSXP) return nullptr;
  return static_cast<const Geno*>(R_ExternalPtrAddr(ptr));
}

bool api_cols_ok(const Geno& g, const int* cols, int nc) {
  if (nc < 0 || (nc > 0 && !cols)) return false;
  for (int a = 0; a < nc; ++a)
    if (cols[a] < 0 || static_cast<std::size_t>(cols[a]) >= g.p) return false;
  return true;
}

template <class F>
int api_guard(F&& f) {
  try {
    f();
    return 0;
  } catch (...) {
    return 3;
  }
}

// n, p, storage (1 = dosage PGEN, 0 = hard calls) and per column mean, sd (n - 1) and missing count of the
// file; any pointer may be NULL (call with NULL arrays first to size them, p values each).
int api_geno_info(SEXP ptr, int* n, int* p, int* dosage, double* mean, double* sd, double* n_miss) {
  const Geno* g = api_geno(ptr);
  if (!g) return 1;
  if (n) *n = static_cast<int>(g->n);
  if (p) *p = static_cast<int>(g->p);
  if (dosage) *dosage = g->dosage ? 1 : 0;
  if (mean) std::copy(g->mu.begin(), g->mu.end(), mean);
  if (sd) std::copy(g->sd.begin(), g->sd.end(), sd);
  if (n_miss) std::copy(g->nmiss.begin(), g->nmiss.end(), n_miss);
  return 0;
}

// out (p x k) = X'M for M (n x k); geno_crossprod(X, M).
int api_geno_xtm(SEXP ptr, int scale, const double* M, int k, double* out, int threads) {
  const Geno* g = api_geno(ptr);
  if (!g) return 1;
  if (k < 0 || (k > 0 && (!M || !out))) return 2;
  return api_guard([&] { prod_xtm(*g, scale != 0, M, static_cast<std::size_t>(k), out, threads); });
}

// out (n x k) = X B for B (p x k); geno_multiply(X, B).
int api_geno_mx(SEXP ptr, int scale, const double* B, int k, double* out, int threads) {
  const Geno* g = api_geno(ptr);
  if (!g) return 1;
  if (k < 0 || (k > 0 && (!B || !out))) return 2;
  return api_guard([&] { prod_mx(*g, scale != 0, B, static_cast<std::size_t>(k), out, threads); });
}

// out (p x p) = X'X; geno_crossprod(X). Computed into out on every call: the object keeps nothing of it, and a caller that needs it
// more than once keeps its own copy.
int api_geno_xtx(SEXP ptr, int scale, double* out, int threads) {
  const Geno* g = api_geno(ptr);
  if (!g) return 1;
  if (!out) return 2;
  return api_guard([&] { prod_xtx(*g, scale != 0, out, threads); });
}

// out (p x p) = X'W~X with w (n) binned in groups of 64 rows; w_bin (n, may be NULL) receives the weights of the result.
// geno_wcrossprod_bin(X, w).
int api_geno_xtwx_bin(SEXP ptr, int scale, const double* w, double* out, double* w_bin, int threads) {
  const Geno* g = api_geno(ptr);
  if (!g) return 1;
  if (!out || !w || !all_finite(w, g->n)) return 2;
  return api_guard([&] {
    std::vector<double> own(w_bin ? 0 : g->n);
    prod_xtwx_bin(*g, scale != 0, w, out, w_bin ? w_bin : own.data(), threads);
  });
}

// out (n x nc) = X[, cols + 1] (cols 0-based).
int api_geno_cols(SEXP ptr, int scale, const int* cols, int nc, double* out, int threads) {
  const Geno* g = api_geno(ptr);
  if (!g) return 1;
  if (!api_cols_ok(*g, cols, nc) || (nc > 0 && !out)) return 2;
  return api_guard([&] {
    std::vector<int> rows(g->n);
    std::iota(rows.begin(), rows.end(), 0);
    prod_block(*g, scale != 0, rows.data(), g->n, cols, static_cast<std::size_t>(nc), out, threads);
  });
}

}  // namespace

// Called from R_init_plink4r (RcppExports.cpp).
// [[Rcpp::init]]
void plink4r_register_ccallables(DllInfo* dll) {
  (void) dll;
  R_RegisterCCallable("plink4r", "plink4r_geno_info", reinterpret_cast<DL_FUNC>(&api_geno_info));
  R_RegisterCCallable("plink4r", "plink4r_geno_xtm", reinterpret_cast<DL_FUNC>(&api_geno_xtm));
  R_RegisterCCallable("plink4r", "plink4r_geno_mx", reinterpret_cast<DL_FUNC>(&api_geno_mx));
  R_RegisterCCallable("plink4r", "plink4r_geno_xtx", reinterpret_cast<DL_FUNC>(&api_geno_xtx));
  R_RegisterCCallable("plink4r", "plink4r_geno_cols", reinterpret_cast<DL_FUNC>(&api_geno_cols));
  R_RegisterCCallable("plink4r", "plink4r_geno_xtwx_bin", reinterpret_cast<DL_FUNC>(&api_geno_xtwx_bin));
}

// Instruction set of the SIMD kernels picked at run time (avx512, avx2 or generic; PLINK4R_SIMD caps it).
// [[Rcpp::export]]
std::string simd_isa_cpp() { return plink4r::la().isa; }

// Read-only: the threads and memory budget a call with threads = 0 / mem_gb = 0 would use.
// [[Rcpp::export]]
Rcpp::List resources_cpp(int threads, double mem_gb) {
  const plink4r::Resources r = plink4r::detect_resources(threads, mem_gb);
  return Rcpp::List::create(Rcpp::Named("threads") = r.threads, Rcpp::Named("mem_gb") = r.mem_gb,
                            Rcpp::Named("threads_from") = r.threads_from, Rcpp::Named("mem_from") = r.mem_from);
}
