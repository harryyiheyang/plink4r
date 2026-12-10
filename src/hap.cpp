// Layer 2 of the hap module: the hap object of hap_open() (the bits of the haplotypes of a phased PGEN behind an
// external pointer) and its tables, from R (hap_open_cpp, hap_table2_cpp, hap_table3_cpp) and from other packages'
// compiled code (the C entries plink4r_hap_info / plink4r_hap_table2 / plink4r_hap_table3 of plink4r_api.h,
// registered here). The R and the C entries call the same hap_tables2 / hap_tables3, so they give identical values.
#include <Rcpp.h>
#include <R_ext/Rdynload.h>
#include "hap_store.h"

namespace {
const char* kHapInvalid = "This hap object is not valid in this R session (it holds a pointer, which is neither saved "
                          "nor sent to another process): call hap_open() again.";
const plink4r::HapStore& hap_or_stop(SEXP ptr) {
  const plink4r::HapStore* S = plink4r::hap_store(ptr);
  if (!S) Rcpp::stop(kHapInvalid);
  return *S;
}
}  // namespace

// file: a geno_file() pointer of a PGEN; variants: 0-based rows of its variant table; samples: 0-based file rows.
// [[Rcpp::export]]
Rcpp::List hap_open_cpp(SEXP file, const Rcpp::IntegerVector& variants, const Rcpp::IntegerVector& samples,
                        int threads) {
  const plink4r::GenoTable& gt = plink4r::geno_table(file);
  plink4r::HapStore* S = new plink4r::HapStore(
      plink4r::hap_build(gt, variants.begin(), variants.size(), samples.begin(), samples.size(), threads));
  Rcpp::XPtr<plink4r::HapStore> ptr(S, true, plink4r::hap_tag());
  return Rcpp::List::create(Rcpp::Named("ptr") = ptr, Rcpp::Named("n_hap") = S->nh, Rcpp::Named("p") = S->p,
                            Rcpp::Named("n_unphased") = Rcpp::wrap(S->n_unphased),
                            Rcpp::Named("n_missing") = Rcpp::wrap(S->n_missing));
}

// j, k (, l): 0-based variants of equal length m. Value: m x 4 (m x 8), row i = the table of tuple i.
// [[Rcpp::export]]
Rcpp::IntegerMatrix hap_table2_cpp(SEXP ptr, const Rcpp::IntegerVector& j, const Rcpp::IntegerVector& k) {
  const plink4r::HapStore& S = hap_or_stop(ptr);
  const int m = j.size();
  if (k.size() != m) Rcpp::stop("hap_table2_cpp: j and k differ in length");
  std::vector<int> t(4 * static_cast<std::size_t>(m));
  if (plink4r::hap_tables2(S, j.begin(), k.begin(), m, t.data())) Rcpp::stop("hap_table: a variant index is out of range");
  Rcpp::IntegerMatrix out(m, 4);
  for (int i = 0; i < m; ++i) for (int c = 0; c < 4; ++c) out(i, c) = t[4 * static_cast<std::size_t>(i) + c];
  return out;
}
// [[Rcpp::export]]
Rcpp::IntegerMatrix hap_table3_cpp(SEXP ptr, const Rcpp::IntegerVector& j, const Rcpp::IntegerVector& k,
                                   const Rcpp::IntegerVector& l) {
  const plink4r::HapStore& S = hap_or_stop(ptr);
  const int m = j.size();
  if (k.size() != m || l.size() != m) Rcpp::stop("hap_table3_cpp: j, k and l differ in length");
  std::vector<int> t(8 * static_cast<std::size_t>(m));
  if (plink4r::hap_tables3(S, j.begin(), k.begin(), l.begin(), m, t.data()))
    Rcpp::stop("hap_table: a variant index is out of range");
  Rcpp::IntegerMatrix out(m, 8);
  for (int i = 0; i < m; ++i) for (int c = 0; c < 8; ++c) out(i, c) = t[8 * static_cast<std::size_t>(i) + c];
  return out;
}

// C entries (plink4r_api.h). Return codes: 0 OK, 1 not a live hap pointer, 2 bad argument. Nothing of R is called.
static int api_hap_info(SEXP ptr, int* n_hap, int* p) {
  const plink4r::HapStore* S = plink4r::hap_store(ptr);
  if (!S) return 1;
  if (n_hap) *n_hap = S->nh;
  if (p) *p = S->p;
  return 0;
}
static int api_hap_table2(SEXP ptr, const int* j, const int* k, int m, int* out) {
  if (m == 0) return 0;
  const plink4r::HapStore* S = plink4r::hap_store(ptr);
  if (!S) return 1;
  return plink4r::hap_tables2(*S, j, k, m, out);
}
static int api_hap_table3(SEXP ptr, const int* j, const int* k, const int* l, int m, int* out) {
  if (m == 0) return 0;
  const plink4r::HapStore* S = plink4r::hap_store(ptr);
  if (!S) return 1;
  return plink4r::hap_tables3(*S, j, k, l, m, out);
}

// Called from R_init_plink4r (RcppExports.cpp): the tag symbol, then the C entries of the hap module.
// [[Rcpp::init]]
void plink4r_register_hap(DllInfo* dll) {
  (void) dll;
  plink4r::hap_tag() = Rf_install("plink4r_hap");
  R_RegisterCCallable("plink4r", "plink4r_hap_info", reinterpret_cast<DL_FUNC>(&api_hap_info));
  R_RegisterCCallable("plink4r", "plink4r_hap_table2", reinterpret_cast<DL_FUNC>(&api_hap_table2));
  R_RegisterCCallable("plink4r", "plink4r_hap_table3", reinterpret_cast<DL_FUNC>(&api_hap_table3));
}
