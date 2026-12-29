// The loop of a scan over the variants of a file: rounds of one block per thread.
#ifndef PLINK4R_SCAN_RUN_H
#define PLINK4R_SCAN_RUN_H
#include <algorithm>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "host.h"
#include "la_dispatch.h"
#include "missing.h"
#include "resources.h"
#include "scan_block.h"
#include "variant_text.h"

namespace plink4r {

// wk: one worker (a ScanBlock) per thread, b variants each. A round covers the variants c0 .. c1 - 1: before(c0, c1), then
// in parallel block(W, th, t, j0, nb), W = wk[th], for its t-th block, the variants j0 .. j0 + nb - 1; then a
// variant that could not be read stops the scan; then after(c0, c1).
template <class Worker, class Before, class Block, class After>
void scan_rounds(const ScanFile& F, std::vector<Worker>& wk, int b, Before before, Block block, After after) {
  const int T = static_cast<int>(wk.size());
  const long long p = static_cast<long long>(F.vi.size()), step = static_cast<long long>(b) * T;
  for (long long c0 = 0; c0 < p; c0 += step) {
    const long long c1 = std::min(p, c0 + step);
    before(c0, c1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) num_threads(T)
#endif
    for (int t = 0; t < T; ++t) {
      const long long j0 = c0 + static_cast<long long>(t) * b;
      if (j0 >= c1) continue;
      const int th = thread_id();
      block(wk[th], th, t, j0, static_cast<int>(std::min<long long>(b, c1 - j0)));
    }
    for (const Worker& W : wk)
      if (W.failed >= 0) plink4r::stop(F.failure(W.failed));
    after(c0, c1);
    plink4r::check_interrupt();
  }
}

// What every scan reports of its run: the variants scanned; those without variation among the samples, with coefficients
// that are not identified, and projected explicitly; variants per thread at a time, threads, memory budget; whether the
// genotypes were dosages; the instruction set; the size of the file written.
struct ScanReport {
  int variants = 0, projected = 0, block = 0, threads = 0;
  double monomorphic = 0, singular = 0, mem_gb = 0, bytes = 0;
  bool dosage = false;
  std::string simd;
};
template <class Worker>
ScanReport scan_report(const ScanFile& F, const std::vector<Worker>& wk, int b, double mem_gb, double bytes) {
  ScanReport r;
  double expl = 0;
  for (const Worker& W : wk) { r.monomorphic += W.n_mono; r.singular += W.n_sing; expl += W.n_explicit; }
  r.variants = static_cast<int>(F.vi.size()); r.projected = static_cast<int>(expl); r.block = b;
  r.threads = static_cast<int>(wk.size()); r.mem_gb = mem_gb; r.dosage = F.dosage; r.simd = la().isa; r.bytes = bytes;
  return r;
}

// A scan that writes one row per variant to the text file `out` (ResultText of variant_text.h), columns `statistics`:
// A1Freq, N, then what stat puts into v (NA until then). compute(W, nb): the scores of the nb variants read into W.
// stat(W, s, v): the row of slot s; false when some of its coefficients are not identified. A variant without variation
// among the samples has no statistics. Returns scan_report().
template <class Worker, class Compute, class Stat>
ScanReport scan_to_text(ScanFile& F, const std::string& out, const std::vector<std::string>& statistics,
                        std::vector<Worker>& wk, int b, double mem_gb, Compute compute, Stat stat) {
  ResultText text(F.table.variants, out, statistics);
  std::vector<std::string> rows(wk.size());
  scan_rounds(
      F, wk, b, [&](long long, long long) { for (std::string& o : rows) o.clear(); },
      [&](Worker& W, int th, int t, long long j0, int nb) {
        W.read(F, j0, nb, th);
        compute(W, nb);
        std::vector<double> v(statistics.size() - 1);
        for (int s = 0; s < nb; ++s) {
          std::fill(v.begin(), v.end(), plink4r::missing_real());
          v[0] = W.a1_sum[s] / (2 * W.n_obs[s]);
          if (W.mono[s]) ++W.n_mono;
          else if (!stat(W, s, v.data() + 1)) ++W.n_sing;
          text.row(rows[t], static_cast<std::size_t>(F.vi[j0 + s]), static_cast<long long>(W.n_obs[s]), v.data());
        }
      },
      [&](long long, long long) { for (const std::string& o : rows) text.write(o); });
  text.finish();
  return scan_report(F, wk, b, mem_gb, text.bytes());
}

}  // namespace plink4r
#endif
