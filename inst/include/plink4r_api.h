/* C / C++ interface to the genotype kernels of plink4r, for other packages' compiled code.
 *
 * In the dependent package: DESCRIPTION `LinkingTo: plink4r` and `Imports: plink4r`, NAMESPACE
 * `importFrom(plink4r, geno_crossprod)` (any import, so that plink4r is loaded), then in C / C++
 *   #include <Rcpp.h>            // or <Rinternals.h>; before this header
 *   #include <plink4r_api.h>
 * and pass the geno object's external pointer X$ptr and scale flag X$scale from R. The functions are
 * fetched from plink4r with R_GetCCallable on first use (do that first call on the R main thread); the
 * dependent package is built against this header and must be rebuilt when plink4r changes it.
 *
 * Conventions: all matrices are column-major double; column indices are 0-based; every function writes its
 * result into the caller's buffer (nothing is allocated for the result) and returns PLINK4R_API_OK or an
 * error code (no R error is raised); threads is the OpenMP thread count of plink4r's kernels (0 = from
 * plink4r_resources()). With scale != 0 the result is that of the column-standardized matrix (mean 0, sd 1
 * with n - 1; constant columns only centered). Each function and the R function named with it are wrappers
 * of one kernel, so the two give identical values. The functions only read the geno object and keep nothing
 * between calls, so they may be called from several threads at once, also on one object; a caller that
 * needs a result more than once keeps it itself.
 *
 * Every entry below has its own function pointer, fetched on its own first call: call each entry that will run
 * inside a parallel region once on the R main thread first (the table entries accept m = 0 with NULL buffers for
 * that). A registered name never changes its signature: a changed function gets a new name and the old one is
 * removed, so a package built against an older header gets "function ... not provided" instead of wrong values.
 */
#ifndef PLINK4R_API_H
#define PLINK4R_API_H

#include <Rinternals.h>
#include <R_ext/Rdynload.h>

#define PLINK4R_API_OK 0
#define PLINK4R_API_EPTR 1   /* not a live geno / hap external pointer */
#define PLINK4R_API_EARG 2   /* bad size, NULL buffer, column index out of range or non-finite weight */
#define PLINK4R_API_EFAIL 3  /* failure inside plink4r (e.g. out of memory) */

#ifdef __cplusplus
extern "C" {
#endif

/* n samples, p columns, dosage (1 = dosage PGEN, 0 = hard calls), and per column mean, sd (n - 1) and
 * number of missing calls in the file (p values each; = X$center, X$sd, X$n_miss). Any pointer may be
 * NULL: call with NULL arrays first to get n and p. */
static inline int plink4r_geno_info(SEXP ptr, int* n, int* p, int* dosage, double* mean, double* sd,
                                    double* n_miss) {
  typedef int (*fn_t)(SEXP, int*, int*, int*, double*, double*, double*);
  static fn_t fn = NULL;
  if (!fn) fn = (fn_t) R_GetCCallable("plink4r", "plink4r_geno_info");
  return fn(ptr, n, p, dosage, mean, sd, n_miss);
}

/* out (p x k) = X'M for M (n x k); geno_crossprod(X, M). */
static inline int plink4r_geno_xtm(SEXP ptr, int scale, const double* M, int k, double* out, int threads) {
  typedef int (*fn_t)(SEXP, int, const double*, int, double*, int);
  static fn_t fn = NULL;
  if (!fn) fn = (fn_t) R_GetCCallable("plink4r", "plink4r_geno_xtm");
  return fn(ptr, scale, M, k, out, threads);
}

/* out (n x k) = X B for B (p x k); geno_multiply(X, B). */
static inline int plink4r_geno_mx(SEXP ptr, int scale, const double* B, int k, double* out, int threads) {
  typedef int (*fn_t)(SEXP, int, const double*, int, double*, int);
  static fn_t fn = NULL;
  if (!fn) fn = (fn_t) R_GetCCallable("plink4r", "plink4r_geno_mx");
  return fn(ptr, scale, B, k, out, threads);
}

/* out (p x p) = X'X; geno_crossprod(X). Computed on every call. */
static inline int plink4r_geno_xtx(SEXP ptr, int scale, double* out, int threads) {
  typedef int (*fn_t)(SEXP, int, double*, int);
  static fn_t fn = NULL;
  if (!fn) fn = (fn_t) R_GetCCallable("plink4r", "plink4r_geno_xtx");
  return fn(ptr, scale, out, threads);
}

/* out (n x nc) = the columns cols as double; X[, cols + 1]. */
static inline int plink4r_geno_cols(SEXP ptr, int scale, const int* cols, int nc, double* out, int threads) {
  typedef int (*fn_t)(SEXP, int, const int*, int, double*, int);
  static fn_t fn = NULL;
  if (!fn) fn = (fn_t) R_GetCCallable("plink4r", "plink4r_geno_cols");
  return fn(ptr, scale, cols, nc, out, threads);
}

/* out (p x p) = X'W~X with W~ = diag(w binned): rows sorted by w, each run of 64 sorted rows takes the mean
 * of its w (n values); when more than 1% of the cells are stored off the 0/1/2 grid (dosages, mean-filled
 * missing calls), W~ = diag(w) instead (float products, double sums). Standardized in place in out with the
 * weights of the result; w_bin (n values, may be NULL) receives those weights.
 * geno_wcrossprod_bin(X, w)$XtWX and $w. */
static inline int plink4r_geno_xtwx_bin(SEXP ptr, int scale, const double* w, double* out, double* w_bin,
                                        int threads) {
  typedef int (*fn_t)(SEXP, int, const double*, double*, double*, int);
  static fn_t fn = NULL;
  if (!fn) fn = (fn_t) R_GetCCallable("plink4r", "plink4r_geno_xtwx_bin");
  return fn(ptr, scale, w, out, w_bin, threads);
}

/* hap objects (H$ptr of hap_open()): the bits of the haplotypes of a phased PGEN. A table counts the haplotypes
 * whose allele is known at every variant of its tuple, by cell x_j + 2 x_k (+ 4 x_l), x = 1 when the haplotype
 * carries A1 of the variant, 0 when it carries another allele. Indices are 0-based. These entries run in the calling
 * thread (no threads argument), call nothing of R, and write nothing on an error. m = 0 returns OK and does nothing. */

/* n_hap haplotypes and p variants. Either pointer may be NULL. */
static inline int plink4r_hap_info(SEXP ptr, int* n_hap, int* p) {
  typedef int (*fn_t)(SEXP, int*, int*);
  static fn_t fn = NULL;
  if (!fn) fn = (fn_t) R_GetCCallable("plink4r", "plink4r_hap_info");
  return fn(ptr, n_hap, p);
}

/* out[4 m]: table i (variants j[i], k[i]) at out[4 i .. 4 i + 3]; hap_table(H, cbind(j, k) + 1)[i + 1, ]. */
static inline int plink4r_hap_table2(SEXP ptr, const int* j, const int* k, int m, int* out) {
  typedef int (*fn_t)(SEXP, const int*, const int*, int, int*);
  static fn_t fn = NULL;
  if (!fn) fn = (fn_t) R_GetCCallable("plink4r", "plink4r_hap_table2");
  return fn(ptr, j, k, m, out);
}

/* out[8 m]: table i (variants j[i], k[i], l[i]) at out[8 i .. 8 i + 7]; hap_table(H, cbind(j, k, l) + 1)[i + 1, ]. */
static inline int plink4r_hap_table3(SEXP ptr, const int* j, const int* k, const int* l, int m, int* out) {
  typedef int (*fn_t)(SEXP, const int*, const int*, const int*, int, int*);
  static fn_t fn = NULL;
  if (!fn) fn = (fn_t) R_GetCCallable("plink4r", "plink4r_hap_table3");
  return fn(ptr, j, k, l, m, out);
}

#ifdef __cplusplus
}
#endif

#endif
