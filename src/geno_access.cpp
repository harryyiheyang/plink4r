// geno_access.cpp: read access to a geno object for the other compilation units (geno_access.h): genovecs of
// columns, a read-only view, a column as stored, the rows of its missing cells.

#include <Rcpp.h>
#include <vector>
#include "host.h"
#include "geno_store.h"
#include "geno_access.h"

using namespace geno_store;

namespace plink4r {

void geno_genovec(SEXP ptr, const std::vector<int>& cols, double step, std::vector<unsigned char>& gs,
                  std::vector<double>& sum_obs, std::vector<long long>& dptr, std::vector<int>& di,
                  std::vector<std::int8_t>& dd, int& n_out, int threads) {
  Rcpp::XPtr<Geno> g(ptr);
  threads = resolve_threads(threads);
  const std::size_t n = g->n, sb = (n + 3) / 4, m = cols.size();
  for (int j : cols) if (j < 0 || static_cast<std::size_t>(j) >= g->p) plink4r::stop("cols out of range.");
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

}  // namespace plink4r
