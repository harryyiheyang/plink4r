// Layer 2 of the hap module: the hap object of hap_open() (the bits of the haplotypes of a phased PGEN or VCF behind an
// external pointer) and its tables of k variants, from R (hap_open_cpp, hap_table_cpp) and from other packages'
// compiled code (the C entries plink4r_hap_info / plink4r_hap_table of plink4r_api.h, registered here). The R and the
// C entries call the same hap_tables, so they give identical values.
#include <Rcpp.h>
#include <R_ext/Rdynload.h>
#include "host.h"
#include "hap_store.h"

namespace {
const char* kHapInvalid = "This hap object is not valid in this R session (it holds a pointer, which is neither saved "
                          "nor sent to another process): call hap_open() again.";
const plink4r::HapStore& hap_or_stop(SEXP ptr) {
  const plink4r::HapStore* S = plink4r::hap_store(ptr);
  if (!S) plink4r::stop(kHapInvalid);
  return *S;
}
}  // namespace

// file: a geno_file() pointer of a PGEN or VCF; variants: 0-based rows of its variant table; samples: 0-based file rows.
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

// idx: m x k integer matrix of 0-based variants, one tuple per row. Value: m x 2^k, row i = the table of tuple i.
// [[Rcpp::export]]
Rcpp::IntegerMatrix hap_table_cpp(SEXP ptr, const Rcpp::IntegerMatrix& idx) {
  const plink4r::HapStore& S = hap_or_stop(ptr);
  const int m = idx.nrow(), k = idx.ncol();
  if (k < 1 || k > plink4r::kHapMaxK) plink4r::stop("hap_table: a tuple must have 1 to %d variants", plink4r::kHapMaxK);
  const std::size_t nc = std::size_t(1) << k;
  std::vector<int> t(nc * static_cast<std::size_t>(m));
  if (plink4r::hap_tables(S, k, idx.begin(), m, t.data())) plink4r::stop("hap_table: a variant index is out of range");
  Rcpp::IntegerMatrix out(m, static_cast<int>(nc));
  for (int i = 0; i < m; ++i) for (std::size_t c = 0; c < nc; ++c) out(i, static_cast<int>(c)) = t[nc * i + c];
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
static int api_hap_table(SEXP ptr, int k, const int* idx, int m, int* out) {
  if (m == 0) return 0;
  const plink4r::HapStore* S = plink4r::hap_store(ptr);
  if (!S) return 1;
  return plink4r::hap_tables(*S, k, idx, m, out);
}

// Called from R_init_plink4r (RcppExports.cpp): the tag symbol, then the C entries of the hap module.
// [[Rcpp::init]]
void plink4r_register_hap(DllInfo* dll) {
  (void) dll;
  plink4r::hap_tag() = Rf_install("plink4r_hap");
  R_RegisterCCallable("plink4r", "plink4r_hap_info", reinterpret_cast<DL_FUNC>(&api_hap_info));
  R_RegisterCCallable("plink4r", "plink4r_hap_table", reinterpret_cast<DL_FUNC>(&api_hap_table));
}
