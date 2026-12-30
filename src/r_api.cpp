// The C-callable entry points of the products (inst/include/plink4r_api.h), their registration, the
// hooks of the core (core/host.h), the resource queries and the allele test of the package.

#include <Rcpp.h>
#include <string>
#include "geno_store.h"
#include "host.h"
#include "la_dispatch.h"
#include "resources.h"
#include "variant_class.h"
#include <R_ext/Rdynload.h>

using namespace geno_store;

// C-callable entry points for other packages' C / C++ code (inst/include/plink4r_api.h; LinkingTo: plink4r): the C functions of
// the products (prod_*, geno_prod.cpp). Each takes the external pointer of a geno object (X$ptr) and raw column-major buffers, writes its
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

// The core's errors and interrupts in R (host.h): an error without the call it came from.
[[noreturn]] void raise_in_r(const std::string& message) { throw Rcpp::exception(message.c_str(), false); }
void check_interrupt_in_r() { Rcpp::checkUserInterrupt(); }

}  // namespace

// Called from R_init_plink4r (RcppExports.cpp).
// [[Rcpp::init]]
void plink4r_register_ccallables(DllInfo* dll) {
  (void) dll;
  plink4r::host_hooks().raise = raise_in_r;
  plink4r::host_hooks().check_interrupt = check_interrupt_in_r;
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

// TRUE for the rows whose A1 and A2 are each one base A, C, G or T (a SNV); FALSE otherwise, NA alleles included.
// [[Rcpp::export]]
Rcpp::LogicalVector variant_is_snv_cpp(Rcpp::CharacterVector A1, Rcpp::CharacterVector A2) {
  const R_xlen_t n = A1.size();
  if (A2.size() != n) plink4r::stop("A1 and A2 must have the same length");
  Rcpp::LogicalVector out(n);
  for (R_xlen_t i = 0; i < n; ++i)
    out[i] = A1[i] != NA_STRING && A2[i] != NA_STRING &&
             plink4r::is_snv(Rcpp::as<std::string>(A1[i]), Rcpp::as<std::string>(A2[i]));
  return out;
}
