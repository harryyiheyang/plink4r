// How R's objects reach the core and its results reach R: views of R's vectors and matrices, and the objects of the core
// behind external pointers. Everything in src/ beside core/ is this conversion; the computations are in core/.
#ifndef PLINK4R_R_TYPES_H
#define PLINK4R_R_TYPES_H

#include <Rcpp.h>
#include <memory>
#include <string>
#include <vector>
#include "geno_store.h"
#include "geno_table.h"
#include "host.h"
#include "null_object.h"
#include "view.h"

namespace plink4r {

inline View<int> view(const Rcpp::IntegerVector& x) { return {x.begin(), x.size()}; }
inline View<int> view(const Rcpp::LogicalVector& x) { return {x.begin(), x.size()}; }
inline View<double> view(const Rcpp::NumericVector& x) { return {x.begin(), x.size()}; }
inline MatrixView<double> view(const Rcpp::NumericMatrix& x) { return {x.begin(), x.nrow(), x.ncol()}; }
inline MatrixView<int> view(const Rcpp::IntegerMatrix& x) { return {x.begin(), x.nrow(), x.ncol()}; }

inline std::vector<int> ints(const Rcpp::IntegerVector& x) { return {x.begin(), x.end()}; }
inline std::vector<std::string> strings(const Rcpp::CharacterVector& x) { return Rcpp::as<std::vector<std::string>>(x); }

inline Rcpp::NumericVector numeric(const std::vector<double>& x) { return Rcpp::NumericVector(x.begin(), x.end()); }
inline Rcpp::LogicalVector logical(const std::vector<char>& x) { return Rcpp::LogicalVector(x.begin(), x.end()); }
inline Rcpp::NumericMatrix matrix(const std::vector<double>& x, int nrow, int ncol) {
  return Rcpp::NumericMatrix(nrow, ncol, x.begin());
}
// 0-based columns as R counts them.
inline Rcpp::IntegerVector one_based(const std::vector<int>& x) { return Rcpp::IntegerVector(x.begin(), x.end()) + 1; }

// A new object of the core handed to R, which deletes it with its external pointer.
template <class T>
Rcpp::XPtr<T> owned(std::unique_ptr<T> x) { return Rcpp::XPtr<T>(x.release(), true); }

inline geno_store::Geno& geno(SEXP ptr) { return *Rcpp::XPtr<geno_store::Geno>(ptr); }

// The table behind the external pointer of a geno_file() result.
inline const GenoTable& geno_table(SEXP ptr) {
  if (TYPEOF(ptr) != EXTPTRSXP || !R_ExternalPtrAddr(ptr))
    stop("This geno_file() result is not valid in this R session (it holds a pointer, which is neither saved "
         "nor sent to another process): call geno_file() again.");
  return *Rcpp::XPtr<GenoTable>(ptr);
}

// The null model a scan is given. It lives in memory only: one read back by readRDS() or load() is empty.
inline const NullModel& null_model(SEXP null) {
  if (TYPEOF(null) != EXTPTRSXP || !R_ExternalPtrAddr(null))
    stop("The null model is not in memory: it does not survive saving. Make it again with null_model() or null_fit().");
  return *Rcpp::XPtr<NullModel>(null);
}

}  // namespace plink4r

#endif
