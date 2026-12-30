// R's entry to sbayesrc() (core/sbayesrc.h).
#include "la_dispatch.h"
#include "r_types.h"
#include "sbayesrc.h"

using plink4r::matrix;
using plink4r::numeric;
using plink4r::strings;
using plink4r::view;

namespace {

plink4r::SbayesrcControl read_control(const Rcpp::List& x) {
  const auto num = [&](const char* n) { return Rcpp::as<double>(x[n]); };
  const auto whole = [&](const char* n) { return Rcpp::as<int>(x[n]); };
  const auto vec = [&](const char* n) { return Rcpp::as<std::vector<double>>(x[n]); };
  plink4r::SbayesrcControl c;
  c.cutoffs = vec("cutoffs"); c.gamma = vec("gamma"); c.pi0 = vec("pi0");
  c.tune_iter = whole("tune_iter"); c.tune_burn = whole("tune_burn"); c.niter = whole("niter"); c.burn = whole("burn");
  c.thin = whole("thin"); c.qc_every = whole("qc_every");
  c.vg_scale = num("vg_scale"); c.h2_start = num("h2_start"); c.resam_thresh = num("resam_thresh"); c.nue = num("nue");
  c.ve_keep = num("ve_keep"); c.ve_eps = num("ve_eps"); c.train_frac = num("train_frac"); c.rel_r_min = num("rel_r_min");
  c.qc_quantile = num("qc_quantile"); c.anno_scale = num("anno_scale"); c.anno_df = num("anno_df");
  c.anno_empty = num("anno_empty"); c.seed = static_cast<std::uint64_t>(num("seed"));
  const Rcpp::NumericMatrix q = x["qc_rate"];
  for (int i = 0; i < q.nrow(); ++i) { c.qc_until.push_back(q(i, 0)); c.qc_same.push_back(q(i, 1)); c.qc_opposite.push_back(q(i, 2)); }
  return c;
}

}  // namespace

// files, m: the eigen.bin and SNP number of every block; Z, N: SNPs x traits; anno: a list of numeric columns (one value per
// SNP); control: sbayesrc_para().
// [[Rcpp::export]]
Rcpp::List sbayesrc_cpp(Rcpp::CharacterVector files, Rcpp::IntegerVector m, Rcpp::NumericMatrix Z, Rcpp::NumericMatrix N,
                        Rcpp::List anno, Rcpp::List control, int threads, bool verbose) {
  const plink4r::SbayesrcControl c = read_control(control);
  const plink4r::SbayesrcOut r = plink4r::sbayesrc(
      strings(files), plink4r::ints(m), view(Z), view(N), anno.size(),
      [&](int a, float* x) {
        const Rcpp::NumericVector v = anno[a];
        if (v.size() != Z.nrow()) plink4r::stop("annotation %d has %d values for %d SNPs", a + 1, v.size(), Z.nrow());
        for (R_xlen_t j = 0; j < v.size(); ++j) x[j] = static_cast<float>(v[j]);
      },
      c, threads, [&](const std::string& s) { if (verbose) Rcpp::Rcout << s << std::endl; });
  const int K = c.gamma.size(), p = anno.size() + 1;
  Rcpp::List fits(r.fit.size());
  for (std::size_t t = 0; t < r.fit.size(); ++t) {
    const plink4r::SbayesrcFit& f = r.fit[t];
    Rcpp::List x;
    if (!r.tune.empty()) {
      x["tune_r"] = numeric(r.tune[t].r); x["tune_rel_r"] = numeric(r.tune[t].rel_r); x["error"] = r.tune[t].error;
    }
    x["cutoff"] = c.cutoffs[r.tune.empty() ? 0 : r.tune[t].chosen];
    if (!f.beta.empty()) {
      x["beta"] = numeric(f.beta); x["sd"] = numeric(f.sd); x["last"] = numeric(f.last); x["pip"] = numeric(f.pip);
      x["removed"] = plink4r::one_based(f.removed);
      x["trace"] = Rcpp::DataFrame::create(Rcpp::_["hsq"] = f.hsq, Rcpp::_["ssq"] = f.ssq, Rcpp::_["nnz"] = f.nnz,
                                           Rcpp::_["ve"] = f.ve);
      x["pi"] = matrix(f.pi, c.niter, K); x["n_class"] = matrix(f.n_class, c.niter, K);
      x["vg_class"] = matrix(f.vg_class, c.niter, K);
      x["block"] = Rcpp::DataFrame::create(Rcpp::_["ve"] = f.b_ve, Rcpp::_["ve_drawn"] = f.b_drawn, Rcpp::_["vg"] = f.b_vg,
                                           Rcpp::_["ssq"] = f.b_ssq);
      if (anno.size()) {
        x["enrich"] = numeric(f.anno_enrich); x["enrich_sd"] = numeric(f.anno_enrich_sd);
        x["effect"] = matrix(f.anno_effect, p, K - 1); x["effect_sd"] = matrix(f.anno_effect_sd, p, K - 1);
        x["prob"] = matrix(f.anno_prob, p, K);
      }
    }
    fits[t] = x;
  }
  return Rcpp::List::create(Rcpp::_["fit"] = fits,
                            Rcpp::_["seconds"] = Rcpp::NumericVector::create(Rcpp::_["read"] = r.read_seconds,
                                                                            Rcpp::_["tune"] = r.tune_seconds,
                                                                            Rcpp::_["fit"] = r.fit_seconds),
                            Rcpp::_["isa"] = plink4r::la().isa);
}
