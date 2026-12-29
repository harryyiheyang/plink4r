// geno_store.cpp: a geno object from a BED, a PGEN, a VCF or PGEN records (encode_variant), and its column statistics.

#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include "host.h"
#include "geno_store.h"
#include "geno_access.h"
#include "geno_table.h"
#include "pgen_reader.h"
#include "resources.h"
#include "vcf_file.h"

using namespace geno_store;

namespace geno_store {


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
  if (n < 2) plink4r::stop("The genotype matrix needs at least two samples.");
  if (!p) plink4r::stop("No variants selected.");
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

}  // namespace geno_store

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
      if (!row) plink4r::stop("Could not read BED file: " + path);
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
    plink4r::check_interrupt();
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
    if (failed >= 0) plink4r::stop(file.failure(static_cast<std::size_t>(failed)));
    if (range) plink4r::stop("Dosage above 2 in PGEN file: " + path);
    plink4r::check_interrupt();
  }
  finish_stats(*g);
  return g;
}

// file: the genotype file as opened (geno_table.h), a VCF; variants: 0-based variants of its table, the columns
// wanted (each the count of one ALT allele of its line); samples: 0-based file rows, the rows wanted.
// [[Rcpp::export]]
SEXP geno_open_vcf_cpp(SEXP file, const Rcpp::IntegerVector& variants, const Rcpp::IntegerVector& samples,
                       int threads) {
  threads = resolve_threads(threads);
  const plink4r::GenoTable& gt = plink4r::geno_table(file);
  plink4r::VcfFile vf(gt.path, gt.samples.size(), gt.vcf_lines, gt.variants.line_alleles, gt.vcf_dosage, threads);
  Rcpp::XPtr<Geno> g(new Geno, true);
  const std::vector<int> rows = to_rows(samples);
  init_geno(*g, rows.size(), variants.size());
  g->dosage = vf.dosage();
  const bool identity = plink4r::identity_samples(rows.data(), static_cast<int>(rows.size()), static_cast<int>(vf.samples()));
  const std::size_t W = g->G.words, p = g->p, n = g->n;
  std::vector<u64> presbuf(g->dosage ? static_cast<std::size_t>(threads) * W : 0);
  std::vector<std::uint16_t> mainbuf(g->dosage ? static_cast<std::size_t>(threads) * n : 0);
  std::vector<u64> gvbuf(static_cast<std::size_t>(threads) * 2 * W), missbuf(static_cast<std::size_t>(threads) * W);
  for (std::size_t g0 = 0; g0 < p; g0 += kGroup) {
    const std::size_t count = std::min(kGroup, p - g0);
    int failed = -1;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(count); ++k) {
      const int t = plink4r::thread_id();
      const int v = variants[g0 + k];
      const std::size_t line = static_cast<std::size_t>(gt.variants.line[v]);
      const std::uint16_t* dos = g->dosage ? vf.read_dosage(line, gt.variants.alt[v], t) : nullptr;
      const unsigned char* row = g->dosage ? nullptr : vf.read(line, gt.variants.alt[v], t);
      if (!row && !dos) {
        #pragma omp atomic write
        failed = gt.variants.line[v];
        continue;
      }
      u64* gv = gvbuf.data() + static_cast<std::size_t>(t) * 2 * W;
      std::memset(gv, 0, 2 * W * sizeof(u64));
      u64* miss = missbuf.data() + static_cast<std::size_t>(t) * W;
      if (row) {
        plink4r::compact_genovec(row, rows.data(), static_cast<int>(n), identity, reinterpret_cast<unsigned char*>(gv));
        encode_variant(*g, g0 + k, gv, nullptr, nullptr, 0, miss);
        continue;
      }
      u64* pres = presbuf.data() + static_cast<std::size_t>(t) * W;
      std::uint16_t* mn = mainbuf.data() + static_cast<std::size_t>(t) * n;
      std::memset(pres, 0, W * sizeof(u64));
      std::uint32_t ct = 0;
      for (std::size_t i = 0; i < n; ++i) {  // a whole number as its code, any other dosage as such
        const std::uint16_t d = dos[rows[i]];
        if (d == PgenFile::kMissing) gv[i / 32] |= u64(3) << (2 * (i % 32));
        else if (d % 16384 == 0) gv[i / 32] |= static_cast<u64>(d / 16384) << (2 * (i % 32));
        else { pres[i / 64] |= u64(1) << (i % 64); mn[ct++] = d; }
      }
      encode_variant(*g, g0 + k, gv, pres, mn, ct, miss);
    }
    if (failed >= 0) plink4r::stop(vf.failure(static_cast<std::size_t>(failed)));
    plink4r::check_interrupt();
  }
  finish_stats(*g);
  return g;
}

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

namespace plink4r {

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
    if (range >= 0) plink4r::stop("Dosage above 2 in the record of column " + std::to_string(range + 1) + ".");
    plink4r::check_interrupt();
  }
  finish_stats(*g);
  return g;
}

}  // namespace plink4r
