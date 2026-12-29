// The association scans of a genotype file. Each reads the file in blocks and writes its results to a file as it goes.
#ifndef PLINK4R_SCANS_H
#define PLINK4R_SCANS_H

#include <string>
#include <vector>
#include "geno_table.h"
#include "null_object.h"
#include "scan_run.h"
#include "view.h"

namespace plink4r {

// What gwas_scan() and gxe_scan() share. A BED counts A1 = .bim column 5, a PGEN or VCF the ALT allele of each variant.
struct AssocSettings {
  bool robust = false;    // also the sandwich standard errors
  double rank_tol = 0;    // what is left of a variant beside the covariates, below which it has no statistics (identified.h)
  double spa_p = 0;       // P values of at most this are computed by the saddlepoint approximation (0: none)
  double anchor = 0;      // samples of the anchor of a logistic model (anchor.h; < 0: the square root of the cases, 0: none)
  int threads = 0;        // 0: as resources.h finds them
  double mem_gb = 0;
  int block = 0;          // variants per thread (0: from mem_gb)
};

// gwas_stream.cpp. out: the text file to write: CHR, BP, A1, A2 of each variant, then gwas_columns() (assoc_table.h) with the
// name `statistic` (T or Z); NA for a variant without statistics (no variation among the samples, or a linear combination of
// the covariates). sample_idx: 0-based file rows of the samples of the null model, in its order.
ScanReport gwas_scan(const GenoTable& file, const std::string& out, const std::string& statistic, const View<int>& sample_idx,
                     const NullModel& null, const AssocSettings& set);

// gxe_stream.cpp. The columns after A2 are gxe_columns() (assoc_table.h), the interaction terms named `terms`, one per column
// of E. NA for a variant without statistics, and all but the marginal test for one whose coefficients are not all identified.
// E: n x (S - 1), the n_exp exposures first, then the interaction covariates, centred or not.
ScanReport gxe_scan(const GenoTable& file, const std::string& out, const View<int>& sample_idx, const NullModel& null,
                    const MatrixView<double>& E, const std::vector<std::string>& terms, int n_exp, const AssocSettings& set);

// xqtl_stream.cpp. A column of the table of traits as the caller holds it: doubles or integers (both null: not numeric), and
// its length.
struct TraitColumn {
  const double* d = nullptr;
  const int* i = nullptr;
  std::ptrdiff_t size = 0;
};
// The traits of a scan. table: the columns; row: for every analysed sample its 0-based row in table; col: for every trait its
// 0-based column (no missing value among the analysed samples); name, chr, start, end: name, chromosome code and the two ends
// of every trait, in any order.
struct Traits {
  std::vector<TraitColumn> table;
  View<int> row, col;
  std::vector<std::string> name;
  View<int> chr;
  View<double> start, end;
};
// rows: written; pairs: asked for; groups: row groups of the file; waiting_most: most pairs held at once; df: residual degrees
// of freedom; rank: of X; products: trait x variant products made; active: per block of the scan, the traits it met; tested: per
// trait, whether it had a variant in its window; traits: the number of those.
struct XqtlReport : ScanReport {
  double rows = 0, pairs = 0, groups = 0, waiting_most = 0, df = 0, products = 0;
  int rank = 0, traits = 0;
  std::vector<int> active;
  std::vector<char> tested;
};
// Every variant with a chromosome code and a position may be scanned. sample_idx: 0-based file rows of the analysed samples.
// X: n x kX covariates with the intercept, rows as sample_idx. window: base pairs added on both sides of a trait. out: the
// Parquet file to write. created_by: "<application> version <x.y.z>" for the file. block: variants per thread (0: from mem_gb).
XqtlReport xqtl_scan(const GenoTable& file, const View<int>& sample_idx, const MatrixView<double>& X, const Traits& traits,
                     double window, const std::string& out, const std::string& created_by, int threads, double mem_gb, int block);

}  // namespace plink4r
#endif
