// geno_store.h: the in-memory geno object shared by geno_store.cpp (create / encode), geno_prod.cpp (products),
// geno_edit.cpp (take / merge / fill / grid), geno_construct.cpp (from a matrix) and geno_access.cpp (access for other units).
//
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
//     median (hard calls, D = 0) or its observed mean dosage (dosage PGEN, to 0.01); geno_fill writes any
//     other f, quantized to the variant's unit.
// Values are A1 (BED) / ALT (PGEN) dosages as in BEDMatrix. Centering and
// scaling are applied inside the products (prod_*) from mu and sd of the stored X.
// The rows of the cells that were missing in the file are kept per variant
// (M, ascending); a missing cell stores its current fill as H + D like any
// other cell. geno_fill rewrites those cells (the one fill routine),
// geno_take copies rows / columns with an optional exact flip x -> 2 - x.

#ifndef PLINK4R_GENO_STORE_H
#define PLINK4R_GENO_STORE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#include "geno_planes.h"
#include "geno_table.h"
#include "missing.h"
#include "pgen_reader.h"
#include "resources.h"
#include "view.h"

namespace geno_store {

using namespace geno_planes;

using plink4r::kMissingInt;
using plink4r::MatrixView;
using plink4r::missing_real;
using plink4r::PgenFile;
using plink4r::resolve_threads;
using plink4r::View;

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

// Sum of the stored values of column j over all cells, in int16 steps of the column's unit (k per allele).
inline std::int64_t step_sum_col(const Geno& g, std::size_t j, int k) {
  std::int64_t tot = k * static_cast<std::int64_t>(g.G.s[j]);
  for (std::int16_t q : g.D[j].q) tot += q;
  return tot;
}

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

// ---- Defined in geno_store.cpp: the store's column statistics.
// G.s[j] = sum h and G.v[j] = n sum h^2 - (sum h)^2 from the planes.
void plane_stats(Geno& g, std::size_t j);
void init_geno(Geno& g, std::size_t n, std::size_t p);
// mu[j] and sd[j] (n - 1) of X = H + D from the plane and D sums.
void col_stats(Geno& g, std::size_t j);
void finish_stats(Geno& g);
// Sum of the stored values of column j over its observed (not missing) cells (in the column's unit of allele counts).
double obs_sum_col(const Geno& g, std::size_t j);
// Bytes held by H (2-bit planes) and by D (masks, int16 values, prefix counts, per-variant headers and the three
// column sums).
double bytes_h(const Geno& g);
double bytes_d(const Geno& g);

// ---- Defined in geno_store.cpp: an object from an opened file. variants: 0-based variants of its table, the columns;
// samples: 0-based file rows, the rows.
std::unique_ptr<Geno> geno_open_bed(const plink4r::GenoTable& gt, const View<int>& variants, const View<int>& samples, int threads);
std::unique_ptr<Geno> geno_open_pgen(const plink4r::GenoTable& gt, const View<int>& variants, const View<int>& samples, int threads);
std::unique_ptr<Geno> geno_open_vcf(const plink4r::GenoTable& gt, const View<int>& variants, const View<int>& samples, int threads);

// ---- Defined in geno_construct.cpp: an object from a matrix. M: n x k counts of A1 (NaN = missing; the caller keeps them
// in [0, 2]); t: hard-call threshold of the records (plink2 --hard-call-threshold).
std::unique_ptr<Geno> geno_construct(const MatrixView<double>& M, double t, int threads);

// ---- Defined in geno_edit.cpp: new or rewritten objects from existing ones (described there).
std::unique_ptr<Geno> geno_take(const Geno& a, const View<int>& rows, const View<int>& cols, const View<int>& flip, int threads);
std::unique_ptr<Geno> geno_merge(const std::vector<const Geno*>& a, const MatrixView<int>& cols, const MatrixView<int>& rows,
                                 double* uncovered, int threads);
void geno_fill(Geno& g, bool use_mean, const View<double>& af, const View<double>& fill_const, const View<int>& cols,
               const View<int>& cell_ptr, const View<int>& cell_i, const View<double>& cell_g, int threads);
void geno_grid(Geno& g, int threads);
// The missing cells of every column, in column order: count of them, then 0-based row and the value the cell holds now.
std::size_t geno_miss_count(const Geno& g);
void geno_miss(const Geno& g, int* ptr, int* row, double* value);

// ---- Defined in geno_prod.cpp: the products into caller buffers (column-major), scale as X$scale.
bool on_grid(const Geno& g);
void prod_xtx(const Geno& g, bool scale, double* out, int threads);
void prod_xtm(const Geno& g, bool scale, const double* M, std::size_t k, double* out, int threads);
void prod_mx(const Geno& g, bool scale, const double* B, std::size_t k, double* out, int threads);
void prod_block(const Geno& g, bool scale, const int* rows, std::size_t nr, const int* cols, std::size_t nc, double* out,
                int threads);
void prod_xtwx(const Geno& g, bool scale, const double* w, double* out, int threads);
void prod_xtwx_bin(const Geno& g, bool scale, const double* w, double* out, double* w_bin, int threads);
// out (n x k) = M B for B (p x k), M the n x p indicator of the cells that were missing in the file.
void prod_miss_mx(const Geno& g, const double* B, std::size_t k, double* out, int threads);
// out (pa x pb) = cor(A, B) of the columns of two objects over the same samples (b = nullptr: B = A).
void prod_cor(const Geno& a, const Geno* b, double* out, int threads);
bool all_finite(const double* x, std::size_t n);

}  // namespace geno_store

#endif