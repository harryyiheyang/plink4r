// R's entries to what reads the LD blocks of a panel: genotype_fill() (core/genotype_fill.h), the summary-statistics steps
// (core/sumstat.h) and weight_condition() (core/weight_condition.h).
#include "genotype_fill.h"
#include "la_dispatch.h"
#include "r_types.h"
#include "sumstat.h"
#include "weight_condition.h"

using plink4r::geno;
using plink4r::ints;
using plink4r::strings;

namespace {

plink4r::FillRows fill_rows(const Rcpp::IntegerVector& block, const Rcpp::IntegerVector& rows, const Rcpp::IntegerVector& var_idx,
                            const Rcpp::NumericVector& af, const Rcpp::IntegerVector& sign, const Rcpp::LogicalVector& keep_row) {
  plink4r::FillRows r;
  r.block = ints(block); r.row = ints(rows); r.var = ints(var_idx); r.sign = ints(sign);
  r.af.assign(af.begin(), af.end());
  for (int k : keep_row) r.keep.push_back(k ? 1 : 0);
  return r;
}

plink4r::FillSettings fill_settings(double thresh, double delta, double anchor_min_miss, int nb_people, double mem_gb,
                                    double dosage_step, int threads) {
  plink4r::FillSettings s;
  s.thresh = thresh; s.delta = delta; s.anchor_min_miss = anchor_min_miss; s.nb_people = nb_people; s.mem_gb = mem_gb;
  s.dosage_step = dosage_step; s.threads = threads;
  return s;
}

plink4r::SumstatBlocks sumstat_blocks(const Rcpp::CharacterVector& files, const Rcpp::IntegerVector& blocks,
                                      const Rcpp::List& typed_index, const Rcpp::List& z) {
  plink4r::SumstatBlocks B;
  B.files = strings(files); B.blocks = ints(blocks);
  for (R_xlen_t i = 0; i < typed_index.size(); ++i) B.typed.push_back(Rcpp::as<std::vector<int>>(typed_index[i]));
  for (R_xlen_t i = 0; i < z.size(); ++i) B.z.push_back(Rcpp::as<std::vector<float>>(z[i]));
  return B;
}

std::vector<int> typed_count(const plink4r::SumstatBlocks& B) {
  std::vector<int> n;
  for (const std::vector<int>& t : B.typed) n.push_back(static_cast<int>(t.size()));
  return n;
}
std::vector<int> dropped_count(const plink4r::FlipOut& f) {
  std::vector<int> n;
  for (const std::vector<int>& t : f.index) n.push_back(static_cast<int>(t.size()));
  return n;
}

// Block i's dropped SNPs: index (0-based eigen rows), z, zhat, t, order (rank among the dropped).
Rcpp::List flip_rows(const plink4r::FlipOut& f, int i) {
  return Rcpp::List::create(Rcpp::_["index"] = f.index[i], Rcpp::_["z"] = f.z[i], Rcpp::_["zhat"] = f.zhat[i],
                            Rcpp::_["t"] = f.t[i], Rcpp::_["order"] = f.order[i]);
}
// Block i by eigen row: z and INFO.
Rcpp::List impute_rows(const plink4r::SumstatBlocks& B, const plink4r::ImputeOut& out, int i) {
  Rcpp::NumericVector z(B.m[i]), info(B.m[i]);
  plink4r::impute_rows(B.m[i], B.typed[i], B.z[i], out, i, z.begin(), info.begin());
  return Rcpp::List::create(Rcpp::_["z"] = z, Rcpp::_["INFO"] = info);
}

}  // namespace

// ptr is filled in place: give a fresh copy nobody else references.
// [[Rcpp::export]]
void genotype_fill_ld_cpp(SEXP ptr, Rcpp::IntegerVector var_idx, const std::string& eigen_file, Rcpp::NumericVector af,
                          Rcpp::IntegerVector sign, double thresh, double delta, double anchor_min_miss,
                          Rcpp::LogicalVector keep_row, int threads, int nb_people, double mem_gb, Rcpp::IntegerVector rows,
                          double dosage_step) {
  plink4r::genotype_fill_ld(geno(ptr), fill_rows(Rcpp::IntegerVector(0), rows, var_idx, af, sign, keep_row), eigen_file,
                            fill_settings(thresh, delta, anchor_min_miss, nb_people, mem_gb, dosage_step, threads));
}

// [[Rcpp::export]]
void genotype_fill_chainD_cpp(SEXP ptr, Rcpp::IntegerVector var_idx, Rcpp::CharacterVector eigen_files,
                              Rcpp::CharacterVector h_files, Rcpp::NumericVector af, Rcpp::IntegerVector sign, double thresh,
                              double delta, double anchor_min_miss, Rcpp::LogicalVector keep_row, int threads, int nb_people,
                              double mem_gb, Rcpp::IntegerVector block, Rcpp::IntegerVector rows, double dosage_step) {
  plink4r::genotype_fill_chainD(geno(ptr), fill_rows(block, rows, var_idx, af, sign, keep_row), strings(eigen_files), strings(h_files),
                                fill_settings(thresh, delta, anchor_min_miss, nb_people, mem_gb, dosage_step, threads));
}

// [[Rcpp::export]]
void genotype_fill_chainL_cpp(SEXP ptr, Rcpp::IntegerVector var_idx, Rcpp::CharacterVector eigen_files,
                              Rcpp::CharacterVector h_files, Rcpp::NumericVector af, Rcpp::IntegerVector sign, double thresh,
                              double delta, double anchor_min_miss, Rcpp::LogicalVector keep_row, int threads, int nb_people,
                              double mem_gb, Rcpp::IntegerVector block, Rcpp::IntegerVector rows, double dosage_step) {
  plink4r::genotype_fill_chainL(geno(ptr), fill_rows(block, rows, var_idx, af, sign, keep_row), strings(eigen_files), strings(h_files),
                                fill_settings(thresh, delta, anchor_min_miss, nb_people, mem_gb, dosage_step, threads));
}

// Per eigen.bin file: k = eigenpairs kept under thresh, i16 = whether route L can read it.
// [[Rcpp::export]]
Rcpp::List ld_block_k_cpp(Rcpp::CharacterVector files, double thresh) {
  const int n = files.size();
  Rcpp::IntegerVector k(n);
  Rcpp::LogicalVector i16(n);
  for (int t = 0; t < n; ++t) {
    const plink4r::BlockSize b = plink4r::ld_block_size(Rcpp::as<std::string>(files[t]), thresh);
    k[t] = b.k;
    i16[t] = b.i16;
  }
  return Rcpp::List::create(Rcpp::Named("k") = k, Rcpp::Named("i16") = i16);
}

// files: the eigen.bin of each block; blocks: their numbers; typed_index: 0-based strictly increasing eigen rows per block; z:
// their z-scores. Per block list(z, INFO) of length m by eigen row, the typed rows with their z and INFO = 1; attr block_log.
// [[Rcpp::export]]
Rcpp::List sumstat_impute_cpp(Rcpp::CharacterVector files, Rcpp::IntegerVector blocks, Rcpp::List typed_index,
                              Rcpp::List z, double thresh, double delta, int threads) {
  plink4r::SumstatBlocks B = sumstat_blocks(files, blocks, typed_index, z);
  const plink4r::ImputeOut imp = plink4r::sumstat_impute(B, thresh, delta, threads);
  Rcpp::List out(B.size());
  for (int i = 0; i < B.size(); ++i) out[i] = impute_rows(B, imp, i);
  out.attr("block_log") = Rcpp::DataFrame::create(Rcpp::_["block"] = B.blocks, Rcpp::_["m"] = B.m, Rcpp::_["k"] = B.k,
                                                  Rcpp::_["n_typed"] = typed_count(B), Rcpp::_["method"] = imp.method,
                                                  Rcpp::_["seconds"] = B.seconds, Rcpp::_["isa"] = plink4r::la().isa);
  return out;
}

// Per block, list(index, z, zhat, t, order) of its dropped SNPs; attr block_log.
// [[Rcpp::export]]
Rcpp::List sumstat_flip_cpp(Rcpp::CharacterVector files, Rcpp::IntegerVector blocks, Rcpp::List typed_index,
                            Rcpp::List z, double thresh, double delta, double t_min, double z_min, double max_frac,
                            int threads) {
  plink4r::SumstatBlocks B = sumstat_blocks(files, blocks, typed_index, z);
  const std::vector<int> ntyped = typed_count(B);
  const plink4r::FlipOut flip = plink4r::sumstat_flip(B, thresh, plink4r::FlipRule{delta, t_min, z_min, max_frac}, threads);
  Rcpp::List out(B.size());
  for (int i = 0; i < B.size(); ++i) out[i] = flip_rows(flip, i);
  out.attr("block_log") = Rcpp::DataFrame::create(Rcpp::_["block"] = B.blocks, Rcpp::_["m"] = B.m, Rcpp::_["k"] = B.k,
                                                  Rcpp::_["n_typed"] = ntyped, Rcpp::_["n_drop"] = dropped_count(flip),
                                                  Rcpp::_["capped"] = Rcpp::LogicalVector(flip.capped.begin(), flip.capped.end()),
                                                  Rcpp::_["seconds"] = B.seconds, Rcpp::_["isa"] = plink4r::la().isa);
  return out;
}

// flip_delta: the ridge of the flip check, delta that of the imputation. Per block, list(z, INFO, flip); attr block_log.
// [[Rcpp::export]]
Rcpp::List sumstat_flip_impute_cpp(Rcpp::CharacterVector files, Rcpp::IntegerVector blocks, Rcpp::List typed_index,
                                   Rcpp::List z, double thresh, double delta, double flip_delta, double t_min,
                                   double z_min, double max_frac, int threads) {
  plink4r::SumstatBlocks B = sumstat_blocks(files, blocks, typed_index, z);
  plink4r::FlipOut flip(0);
  const plink4r::ImputeOut imp =
      plink4r::sumstat_flip_impute(B, thresh, delta, plink4r::FlipRule{flip_delta, t_min, z_min, max_frac}, threads, flip);
  Rcpp::List out(B.size());
  for (int i = 0; i < B.size(); ++i) {
    Rcpp::List rows = impute_rows(B, imp, i);
    rows["flip"] = flip_rows(flip, i);
    out[i] = rows;
  }
  out.attr("block_log") = Rcpp::DataFrame::create(Rcpp::_["block"] = B.blocks, Rcpp::_["m"] = B.m, Rcpp::_["k"] = B.k,
                                                  Rcpp::_["n_typed"] = typed_count(B), Rcpp::_["n_flip"] = dropped_count(flip),
                                                  Rcpp::_["capped"] = Rcpp::LogicalVector(flip.capped.begin(), flip.capped.end()),
                                                  Rcpp::_["method"] = imp.method, Rcpp::_["seconds"] = B.seconds,
                                                  Rcpp::_["isa"] = plink4r::la().isa);
  return out;
}

// Panel columns p_* (CHR code, BP37, BP38 with NA where absent, A1, A2, A1Freq, Block, Index); target t_*, weights w_* (CHR
// code, BP, A1, A2) and W (one column per score). The value: plink4r::ConditionedWeights.
// [[Rcpp::export]]
Rcpp::List weight_condition_cpp(Rcpp::IntegerVector p_chr, Rcpp::IntegerVector p_bp37, Rcpp::IntegerVector p_bp38,
                                Rcpp::CharacterVector p_a1, Rcpp::CharacterVector p_a2, Rcpp::NumericVector p_freq,
                                Rcpp::IntegerVector p_block, Rcpp::IntegerVector p_index, Rcpp::IntegerVector blocks,
                                Rcpp::CharacterVector files, Rcpp::IntegerVector t_chr, Rcpp::IntegerVector t_bp,
                                Rcpp::CharacterVector t_a1, Rcpp::CharacterVector t_a2, Rcpp::IntegerVector w_chr,
                                Rcpp::IntegerVector w_bp, Rcpp::CharacterVector w_a1, Rcpp::CharacterVector w_a2,
                                Rcpp::NumericMatrix W, double thresh, double delta, int slice, int dup, int threads) {
  const plink4r::PanelColumns panel{ints(p_chr), ints(p_bp37), ints(p_bp38), strings(p_a1), strings(p_a2),
                                    std::vector<double>(p_freq.begin(), p_freq.end()), ints(p_block), ints(p_index), ints(blocks),
                                    strings(files)};
  const plink4r::VariantColumns target{ints(t_chr), ints(t_bp), strings(t_a1), strings(t_a2)},
      weight{ints(w_chr), ints(w_bp), strings(w_a1), strings(w_a2)};
  const plink4r::ConditionedWeights r =
      plink4r::weight_condition(panel, target, weight, plink4r::view(W), thresh, delta, slice, dup, threads);
  const int nt = t_chr.size(), nb = static_cast<int>(r.block.size()), q = W.ncol();
  Rcpp::DataFrame log = Rcpp::DataFrame::create(
      Rcpp::_["block"] = r.block, Rcpp::_["m"] = r.m, Rcpp::_["k"] = r.k, Rcpp::_["n_obs"] = r.n_obs, Rcpp::_["n_miss"] = r.n_miss,
      Rcpp::_["n_miss_weighted"] = r.n_miss_weighted, Rcpp::_["method"] = r.method, Rcpp::_["seconds"] = r.seconds);
  return Rcpp::List::create(
      Rcpp::_["w"] = plink4r::matrix(r.w, nt, q), Rcpp::_["beta"] = plink4r::matrix(r.beta, nt, q),
      Rcpp::_["delta"] = plink4r::matrix(r.delta, nt, q), Rcpp::_["target_panel"] = plink4r::logical(r.target_panel),
      Rcpp::_["target_weight"] = plink4r::logical(r.target_weight), Rcpp::_["weight_status"] = r.weight_status,
      Rcpp::_["target_dup"] = plink4r::logical(r.target_dup), Rcpp::_["build_target"] = r.build_target,
      Rcpp::_["build_weight"] = r.build_weight, Rcpp::_["n_target_panel"] = r.n_target_panel,
      Rcpp::_["n_weight_panel"] = r.n_weight_panel, Rcpp::_["block_log"] = log, Rcpp::_["kept"] = plink4r::matrix(r.kept, nb, q),
      Rcpp::_["kept_drop"] = plink4r::matrix(r.kept_drop, nb, q), Rcpp::_["isa"] = plink4r::la().isa);
}
