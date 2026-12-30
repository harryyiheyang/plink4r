// R's entries to the genotype files and geno objects: geno_file(), geno_open(), geno_construct(), the edits and the products.
#include "r_types.h"

using namespace geno_store;
using plink4r::geno;
using plink4r::owned;
using plink4r::view;

// ---- the file (core/geno_table.h)

// [[Rcpp::export]]
SEXP geno_table_open_cpp(const std::string& path, bool bed, const std::string& variant_text,
                         const std::string& sample_text) {
  return owned(plink4r::open_geno_table(path, bed, variant_text, sample_text));
}

// [[Rcpp::export]]
SEXP geno_table_open_vcf_cpp(const std::string& path, const std::string& index, const std::vector<std::string>& labels,
                             const std::vector<double>& beg, const std::vector<double>& end,
                             const std::vector<std::string>& filter, bool dosage, int threads) {
  return owned(plink4r::open_vcf_table(path, index, labels, beg, end, filter, dosage, threads));
}

// The variants of an opened file as columns: CHR (chromosome code, NA without one), BP (NA when not a position),
// and A1, A2 as 1-based codes into `alleles`, the distinct allele texts of the file in upper case.
// [[Rcpp::export]]
Rcpp::List geno_table_variants_cpp(SEXP ptr) {
  const plink4r::VariantTable& v = plink4r::geno_table(ptr).variants;
  const R_xlen_t m = static_cast<R_xlen_t>(v.size());
  Rcpp::IntegerVector chr(m), bp(m), a1(m), a2(m);
  for (R_xlen_t r = 0; r < m; ++r) {
    const std::int32_t c = v.code(r);
    chr[r] = c < 0 ? NA_INTEGER : c;
    bp[r] = v.bp[r] < 0 ? NA_INTEGER : v.bp[r];
    a1[r] = v.a1[r] + 1; a2[r] = v.a2[r] + 1;
  }
  Rcpp::CharacterVector alleles(v.alleles.size());
  for (std::size_t k = 0; k < v.alleles.size(); ++k) {
    std::string u = v.alleles[k];
    for (char& ch : u) ch = plink4r::ascii_upper(ch);
    alleles[k] = u;
  }
  return Rcpp::List::create(Rcpp::Named("CHR") = chr, Rcpp::Named("BP") = bp, Rcpp::Named("A1") = a1,
                            Rcpp::Named("A2") = a2, Rcpp::Named("alleles") = alleles);
}

// The samples of an opened file: fid and iid, in file order.
// [[Rcpp::export]]
Rcpp::List geno_table_samples_cpp(SEXP ptr) {
  const plink4r::SampleTable& s = plink4r::geno_table(ptr).samples;
  return Rcpp::List::create(Rcpp::Named("fid") = Rcpp::wrap(s.fid), Rcpp::Named("iid") = Rcpp::wrap(s.iid));
}

// ---- the object (core/geno_store.h). file: the geno_file() pointer; variants, samples: 0-based

// [[Rcpp::export]]
SEXP geno_open_bed_cpp(SEXP file, const Rcpp::IntegerVector& variants, const Rcpp::IntegerVector& samples, int threads) {
  return owned(geno_open_bed(plink4r::geno_table(file), view(variants), view(samples), threads));
}

// [[Rcpp::export]]
SEXP geno_open_pgen_cpp(SEXP file, const Rcpp::IntegerVector& variants, const Rcpp::IntegerVector& samples, int threads) {
  return owned(geno_open_pgen(plink4r::geno_table(file), view(variants), view(samples), threads));
}

// [[Rcpp::export]]
SEXP geno_open_vcf_cpp(SEXP file, const Rcpp::IntegerVector& variants, const Rcpp::IntegerVector& samples, int threads) {
  return owned(geno_open_vcf(plink4r::geno_table(file), view(variants), view(samples), threads));
}

// [[Rcpp::export]]
SEXP geno_construct_cpp(const Rcpp::NumericMatrix& M, double t, int threads) {
  return owned(geno_construct(view(M), t, threads));
}

// Per-column summaries of the store: mean, sd, missing calls, the sum of the observed cells (obs_sum) and the
// observed allele frequency af = obs_sum / (2 observed cells) (NA with no observed cell).
// [[Rcpp::export]]
Rcpp::List geno_info_cpp(SEXP ptr) {
  const Geno& g = geno(ptr);
  Rcpp::NumericVector os(g.p), af(g.p);
  for (std::size_t j = 0; j < g.p; ++j) {
    os[j] = obs_sum_col(g, j);
    const double obs = static_cast<double>(g.n) - g.nmiss[j];
    af[j] = obs <= 0 ? NA_REAL : os[j] / (2.0 * obs);
  }
  return Rcpp::List::create(Rcpp::Named("n") = static_cast<double>(g.n), Rcpp::Named("p") = static_cast<double>(g.p),
                            Rcpp::Named("mean") = g.mu, Rcpp::Named("sd") = g.sd, Rcpp::Named("n_miss") = g.nmiss,
                            Rcpp::Named("obs_sum") = os, Rcpp::Named("af") = af, Rcpp::Named("dosage") = g.dosage,
                            Rcpp::Named("dosage_nnz") = static_cast<double>(g.dnnz()), Rcpp::Named("bytes_H") = bytes_h(g),
                            Rcpp::Named("bytes_D") = bytes_d(g));
}

// ---- edits (core/geno_edit.cpp)

// [[Rcpp::export]]
SEXP geno_take_cpp(SEXP ptr, const Rcpp::IntegerVector& rows, const Rcpp::IntegerVector& cols,
                   const Rcpp::LogicalVector& flip, int threads) {
  return owned(geno_take(geno(ptr), view(rows), view(cols), view(flip), threads));
}

// [[Rcpp::export]]
Rcpp::List geno_merge_cpp(Rcpp::List ptrs, const Rcpp::IntegerMatrix& cols, const Rcpp::IntegerMatrix& rows,
                          int threads) {
  std::vector<const Geno*> a;
  for (R_xlen_t k = 0; k < ptrs.size(); ++k) a.push_back(&geno(ptrs[k]));
  Rcpp::NumericVector uncovered(cols.ncol());
  const Rcpp::XPtr<Geno> g = owned(geno_merge(a, view(cols), view(rows), uncovered.begin(), threads));
  return Rcpp::List::create(Rcpp::Named("ptr") = g, Rcpp::Named("uncovered") = uncovered);
}

// inplace = TRUE changes ptr itself (only for an object nobody else references yet); otherwise a modified copy is returned
// and ptr is unchanged.
static Rcpp::XPtr<Geno> to_change(SEXP ptr, bool inplace) {
  return inplace ? Rcpp::XPtr<Geno>(ptr) : owned(std::unique_ptr<Geno>(new Geno(geno(ptr))));
}

// [[Rcpp::export]]
SEXP geno_fill_cpp(SEXP ptr, bool use_mean, const Rcpp::NumericVector& af, const Rcpp::NumericVector& fill_const,
                   const Rcpp::LogicalVector& cols, const Rcpp::IntegerVector& cell_ptr,
                   const Rcpp::IntegerVector& cell_i, const Rcpp::NumericVector& cell_g, bool inplace, int threads) {
  Rcpp::XPtr<Geno> g = to_change(ptr, inplace);
  geno_fill(*g, use_mean, view(af), view(fill_const), view(cols), view(cell_ptr), view(cell_i), view(cell_g), threads);
  return g;
}

// [[Rcpp::export]]
SEXP geno_grid_cpp(SEXP ptr, bool inplace, int threads) {
  Rcpp::XPtr<Geno> g = to_change(ptr, inplace);
  geno_grid(*g, threads);
  return g;
}

// Missing cells of every column: CSR ptr (p + 1), 0-based row i and the value g the cell holds now.
// [[Rcpp::export]]
Rcpp::List geno_miss_cpp(SEXP ptr) {
  const Geno& g = geno(ptr);
  const std::size_t m = geno_miss_count(g);
  Rcpp::IntegerVector cp(g.p + 1), row(m);
  Rcpp::NumericVector value(m);
  geno_miss(g, cp.begin(), row.begin(), value.begin());
  return Rcpp::List::create(Rcpp::Named("ptr") = cp, Rcpp::Named("i") = row, Rcpp::Named("g") = value);
}

// ---- products (prod_* of core/geno_prod.cpp): the result is allocated here, scale is X$scale

// X'X; the object keeps nothing of it.
// [[Rcpp::export]]
Rcpp::NumericMatrix geno_xtx_cpp(SEXP ptr, bool scale, int threads) {
  const Geno& g = geno(ptr);
  Rcpp::NumericMatrix out(g.p, g.p);
  prod_xtx(g, scale, out.begin(), threads);
  return out;
}

// X'M for a dense n x k matrix M.
// [[Rcpp::export]]
Rcpp::NumericMatrix geno_xtm_cpp(SEXP ptr, const Rcpp::NumericMatrix& M, bool scale, int threads) {
  const Geno& g = geno(ptr);
  if (static_cast<std::size_t>(M.nrow()) != g.n) plink4r::stop("M must have one row per sample.");
  Rcpp::NumericMatrix out(g.p, M.ncol());
  prod_xtm(g, scale, M.begin(), M.ncol(), out.begin(), threads);
  return out;
}

// X B for a dense p x k matrix B.
// [[Rcpp::export]]
Rcpp::NumericMatrix geno_mx_cpp(SEXP ptr, const Rcpp::NumericMatrix& B, bool scale, int threads) {
  const Geno& g = geno(ptr);
  if (static_cast<std::size_t>(B.nrow()) != g.p) plink4r::stop("B must have one row per variant.");
  Rcpp::NumericMatrix out(g.n, B.ncol());
  prod_mx(g, scale, B.begin(), B.ncol(), out.begin(), threads);
  return out;
}

// M B for a dense p x k matrix B, M the indicator of the cells that were missing in the file.
// [[Rcpp::export]]
Rcpp::NumericMatrix geno_miss_mx_cpp(SEXP ptr, const Rcpp::NumericMatrix& B, int threads) {
  const Geno& g = geno(ptr);
  if (static_cast<std::size_t>(B.nrow()) != g.p) plink4r::stop("B must have one row per variant.");
  Rcpp::NumericMatrix out(g.n, B.ncol());
  prod_miss_mx(g, B.begin(), B.ncol(), out.begin(), threads);
  return out;
}

// cor(A, B) of the columns of two objects over the same samples; ptr_b NULL: B = A.
// [[Rcpp::export]]
Rcpp::NumericMatrix geno_cor_cpp(SEXP ptr_a, SEXP ptr_b, int threads) {
  const Geno& a = geno(ptr_a);
  const Geno* b = Rf_isNull(ptr_b) ? nullptr : &geno(ptr_b);
  Rcpp::NumericMatrix out(a.p, b ? b->p : a.p);
  prod_cor(a, b, out.begin(), threads);
  return out;
}

// Dense block X[rows, cols] (0-based).
// [[Rcpp::export]]
Rcpp::NumericMatrix geno_dense_cpp(SEXP ptr, const Rcpp::IntegerVector& rows,
                                   const Rcpp::IntegerVector& cols, bool scale, int threads) {
  const Geno& g = geno(ptr);
  Rcpp::NumericMatrix out(rows.size(), cols.size());
  prod_block(g, scale, rows.begin(), rows.size(), cols.begin(), cols.size(), out.begin(), threads);
  return out;
}

static void check_weights(const Geno& g, const Rcpp::NumericVector& w) {
  if (static_cast<std::size_t>(w.size()) != g.n) plink4r::stop("w must have one value per sample.");
  if (!all_finite(w.begin(), g.n)) plink4r::stop("w must be finite.");
}

// X'WX, W = diag(w), any finite w.
// [[Rcpp::export]]
Rcpp::NumericMatrix geno_xtwx_cpp(SEXP ptr, const Rcpp::NumericVector& w, bool scale, int threads) {
  const Geno& g = geno(ptr);
  check_weights(g, w);
  Rcpp::NumericMatrix out(g.p, g.p);
  prod_xtwx(g, scale, w.begin(), out.begin(), threads);
  return out;
}

// X'W~X with w binned in groups of 64 rows (prod_xtwx_bin); w = the weights of the result in row order.
// [[Rcpp::export]]
Rcpp::List geno_xtwx_bin_cpp(SEXP ptr, const Rcpp::NumericVector& w, bool scale, int threads) {
  const Geno& g = geno(ptr);
  check_weights(g, w);
  Rcpp::NumericMatrix out(g.p, g.p);
  Rcpp::NumericVector wq(g.n);
  prod_xtwx_bin(g, scale, w.begin(), out.begin(), wq.begin(), threads);
  return Rcpp::List::create(Rcpp::Named("XtWX") = out, Rcpp::Named("w") = wq);
}
