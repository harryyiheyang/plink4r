// R's entries to the association scans gwas(), gxe() and xqtl() (core/scans.h).
#include "r_types.h"
#include "scans.h"

using plink4r::view;

namespace {

Rcpp::List report(const plink4r::ScanReport& r) {
  return Rcpp::List::create(Rcpp::Named("variants") = r.variants, Rcpp::Named("monomorphic") = r.monomorphic,
                            Rcpp::Named("singular") = r.singular, Rcpp::Named("explicit") = r.projected,
                            Rcpp::Named("block") = r.block, Rcpp::Named("threads") = r.threads, Rcpp::Named("mem_gb") = r.mem_gb,
                            Rcpp::Named("dosage") = r.dosage, Rcpp::Named("simd") = r.simd);
}

plink4r::AssocSettings settings(bool robust, double rank_tol, double spa_p, double anchor, int threads, double mem_gb, int block) {
  plink4r::AssocSettings s;
  s.robust = robust; s.rank_tol = rank_tol; s.spa_p = spa_p; s.anchor = anchor;
  s.threads = threads; s.mem_gb = mem_gb; s.block = block;
  return s;
}

}  // namespace

// file: the external pointer of geno_file(); null: that of a null model.
// [[Rcpp::export]]
Rcpp::List gwas_stream_cpp(SEXP file, const std::string& out, const std::string& statistic,
                           Rcpp::IntegerVector sample_idx, SEXP null, bool robust, double rank_tol, double spa_p,
                           double anchor, int threads, double mem_gb, int block) {
  const plink4r::ScanReport r =
      plink4r::gwas_scan(plink4r::geno_table(file), out, statistic, view(sample_idx), plink4r::null_model(null),
                         settings(robust, rank_tol, spa_p, anchor, threads, mem_gb, block));
  Rcpp::List res = report(r);
  res["bytes"] = r.bytes;
  return res;
}

// E: the exposures and interaction covariates; the names of its columns name the interaction terms.
// [[Rcpp::export]]
Rcpp::List gxe_stream_cpp(SEXP file, const std::string& out, Rcpp::IntegerVector sample_idx, SEXP null,
                          Rcpp::NumericMatrix E, int n_exp, bool robust, double rank_tol, double spa_p, double anchor,
                          int threads, double mem_gb, int block) {
  const Rcpp::List dn = E.attr("dimnames");
  if (dn.size() != 2 || Rf_isNull(dn[1])) plink4r::stop("E has no column names");
  const plink4r::ScanReport r =
      plink4r::gxe_scan(plink4r::geno_table(file), out, view(sample_idx), plink4r::null_model(null), view(E),
                        plink4r::strings(dn[1]), n_exp, settings(robust, rank_tol, spa_p, anchor, threads, mem_gb, block));
  Rcpp::List res = report(r);
  res["bytes"] = r.bytes;
  return res;
}

// table: the table of traits (a list of columns), read in place; row, col: 0-based (plink4r::Traits).
// [[Rcpp::export]]
Rcpp::List xqtl_stream_cpp(SEXP file, Rcpp::IntegerVector sample_idx, Rcpp::NumericMatrix X, Rcpp::List table,
                           Rcpp::IntegerVector row, Rcpp::IntegerVector col, Rcpp::CharacterVector outcome,
                           Rcpp::IntegerVector o_chr, Rcpp::NumericVector o_start, Rcpp::NumericVector o_end,
                           double window, const std::string& out, const std::string& created_by, int threads,
                           double mem_gb, int block) {
  plink4r::Traits traits;
  traits.table.resize(table.size());
  for (R_xlen_t c = 0; c < table.size(); ++c) {
    const SEXP x = VECTOR_ELT(table, c);
    plink4r::TraitColumn& t = traits.table[c];
    if (TYPEOF(x) == REALSXP) t.d = REAL(x);
    else if (TYPEOF(x) == INTSXP) t.i = INTEGER(x);
    t.size = Rf_xlength(x);
  }
  traits.row = view(row); traits.col = view(col);
  traits.name = plink4r::strings(outcome);
  traits.chr = view(o_chr); traits.start = view(o_start); traits.end = view(o_end);
  const plink4r::XqtlReport r = plink4r::xqtl_scan(plink4r::geno_table(file), view(sample_idx), view(X), traits, window, out,
                                                  created_by, threads, mem_gb, block);
  Rcpp::List res = report(r);
  res["rows"] = r.rows; res["pairs"] = r.pairs; res["bytes"] = r.bytes; res["row_groups"] = r.groups;
  res["waiting_most"] = r.waiting_most; res["df"] = r.df; res["rank"] = r.rank; res["active"] = r.active;
  res["products"] = r.products; res["tested"] = plink4r::logical(r.tested); res["outcomes"] = r.traits;
  return res;
}
