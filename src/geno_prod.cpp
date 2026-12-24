// geno_prod.cpp: the products of a geno object (X'X, X'Y, X'M, X B, X'WX, dense blocks, cor) and their R entry points.

#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include "geno_kernel.h"
#include "geno_store.h"
#include "la_dispatch.h"

using namespace geno_store;

namespace geno_store {

constexpr std::size_t kDRows = 2048;  // rows per block of the D accumulation (a multiple of 64)
constexpr std::size_t kDCols = 256;   // D columns per work item of the D accumulation
constexpr std::size_t kDLine = 16;    // columns decoded together (one cache line of a row of Y)
constexpr std::size_t kDSpan = 1024;  // output rows per work item of the D accumulation

constexpr std::size_t kXtmRows = 2048;       // a 16-column tile of doubles fits in 256 KiB of L2
constexpr std::size_t kXtmVariants = 1024;   // reuse each tile across variants with at most 384 KiB of sums
constexpr std::size_t kXtmTranspose = 64;    // transpose short row strips to keep the destination hot
constexpr int kXtmChunk = 8;                 // balance uneven dosage work across OpenMP workers
constexpr std::size_t kXtmWordBits = std::numeric_limits<u64>::digits;  // samples per genotype plane word
static_assert(kXtmRows % kXtmWordBits == 0, "X'M row blocks must start on genotype word boundaries");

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

// The kernels of the products, writing into caller buffers (column-major); the R functions below and the
// C-callable entry points (geno_api.cpp) both call them.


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

// Accumulate K adjacent columns of X'M for one variant. Each row block starts
// on a word boundary. Keep the three running sums in their original sample order.
template <std::size_t K>
struct XtmSums {
  double s1[K], s2[K], sd[K];

  void add(const Geno& g, std::size_t j, const double* rows, std::size_t w0, std::size_t w1) {
    const u64* lo = g.G.lo(j);
    const u64* hi = g.G.hi(j);
    for (std::size_t w = w0; w < w1; ++w) {
      for (u64 bits = lo[w]; bits; bits &= bits - 1) {
        const std::size_t i = kXtmWordBits * (w - w0) + __builtin_ctzll(bits);
        for (std::size_t c = 0; c < K; ++c) s1[c] += rows[i * K + c];
      }
      for (u64 bits = hi[w]; bits; bits &= bits - 1) {
        const std::size_t i = kXtmWordBits * (w - w0) + __builtin_ctzll(bits);
        for (std::size_t c = 0; c < K; ++c) s2[c] += rows[i * K + c];
      }
    }
    const DCol& dc = g.D[j];
    if (dc.mask.empty()) return;
    std::size_t e = d_rank(dc, w0);
    for (std::size_t w = w0; w < w1; ++w)
      for (u64 bits = dc.mask[w]; bits; bits &= bits - 1) {
        const double d = dc.q[e++] * dc.unit;
        const std::size_t i = kXtmWordBits * (w - w0) + __builtin_ctzll(bits);
        for (std::size_t c = 0; c < K; ++c) sd[c] += d * rows[i * K + c];
      }
  }
};

// Pack one panel at a time. Its last columns may be padding. A single
// column is already contiguous. Shared scratch is at most 640 KiB
// (256 KiB for the row tile and 384 KiB for the three running sums).
template <std::size_t K>
static void xtm_panels(const Geno& g, const double* m, std::size_t k, double* o, int threads) {
  const std::size_t n = g.n, p = g.p;
  const std::size_t nr = K == 1 ? n : std::min(n, kXtmRows);
  const std::size_t nj = std::min(p, kXtmVariants);
  std::vector<double> packed(K == 1 ? 0 : nr * K);
  std::vector<XtmSums<K>> sums(n > nr ? nj : 0);
  #pragma omp parallel num_threads(threads)
  {
    for (std::size_t c0 = 0; c0 < k; c0 += K) {
      const std::size_t width = std::min(K, k - c0);
      for (std::size_t j0 = 0; j0 < p; j0 += nj) {
        const std::size_t j1 = std::min(p, j0 + nj);
        for (std::size_t a = 0; a < n; a += nr) {
          const std::size_t b = std::min(n, a + nr);
          const double* rows = m + c0 * n;
          if (K > 1) {
            #pragma omp for schedule(static)
            for (std::ptrdiff_t r = a; r < static_cast<std::ptrdiff_t>(b); r += kXtmTranspose)
              for (std::size_t c = 0; c < K; ++c)
                for (std::size_t i = r; i < std::min(b, std::size_t(r) + kXtmTranspose); ++i)
                  packed[(i - a) * K + c] = c < width ? rows[i + c * n] : 0.0;
            rows = packed.data();
          }
          #pragma omp for schedule(dynamic, kXtmChunk)
          for (std::ptrdiff_t jj = j0; jj < static_cast<std::ptrdiff_t>(j1); ++jj) {
            const std::size_t j = static_cast<std::size_t>(jj);
            XtmSums<K> s = a ? sums[j - j0] : XtmSums<K>{};
            s.add(g, j, rows, a / kXtmWordBits, (b - 1) / kXtmWordBits + 1);
            if (b < n) sums[j - j0] = s;
            else for (std::size_t c = 0; c < width; ++c)
              o[j + (c0 + c) * p] = s.s1[c] + 2.0 * s.s2[c] + s.sd[c];
          }
        }
      }
    }
  }
}

// X'M into o (p x k). Use the smallest fixed width covering the tail,
// so each group of up to 16 columns needs only one scan of the genotypes.
void xtm_into(const Geno& g, const double* m, std::size_t k, double* o, int threads) {
  const std::size_t tail = k % 16;
  if (tail == 0 || tail > 8) return xtm_panels<16>(g, m, k, o, threads);
  const std::size_t full = k - tail;
  if (full) xtm_panels<16>(g, m, full, o, threads);
  m += full * g.n;
  o += full * g.p;
  if (tail > 4) xtm_panels<8>(g, m, tail, o, threads);
  else if (tail > 2) xtm_panels<4>(g, m, tail, o, threads);
  else if (tail > 1) xtm_panels<2>(g, m, tail, o, threads);
  else xtm_panels<1>(g, m, tail, o, threads);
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

}  // namespace geno_store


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
