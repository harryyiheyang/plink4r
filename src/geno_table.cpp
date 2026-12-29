// The entry of geno_file(): a genotype file opened once (geno_table.h), and its two tables as R shows them.
#include <Rcpp.h>
#include <string>
#include <vector>
#include "host.h"
#include "geno_table.h"
#include "resources.h"

// path: the .bed / .pgen; bed: whether a BED; variant_text: its .bim / .pvar (plain text); sample_text: its .fam /
// .psam. Reads the two texts and returns the table behind an external pointer.
// [[Rcpp::export]]
SEXP geno_table_open_cpp(const std::string& path, bool bed, const std::string& variant_text,
                         const std::string& sample_text) {
  Rcpp::XPtr<plink4r::GenoTable> t(new plink4r::GenoTable, true);
  t->path = path;
  t->bed = bed;
  t->variants = plink4r::read_variant_table(variant_text, bed);
  t->samples = plink4r::read_sample_table(sample_text, bed);
  if (t->variants.size() == 0) plink4r::stop("No variant in " + variant_text);
  if (t->samples.size() == 0) plink4r::stop("No sample in " + sample_text);
  return t;
}

// path: a bgzip VCF; index: its .tbi / .csi, or "" (one thread then reads the file from end to end); labels, beg, end:
// the regions to take (positions 1-based, both ends included), none for the whole file; filter: the values of FILTER to
// take, none for every line; dosage: whether the genotypes to read are DS instead of GT. Reads the samples and the sites,
// not the genotypes, and returns the table behind an external pointer; the lines of the table are the lines taken.
// [[Rcpp::export]]
SEXP geno_table_open_vcf_cpp(const std::string& path, const std::string& index, const std::vector<std::string>& labels,
                             const std::vector<double>& beg, const std::vector<double>& end,
                             const std::vector<std::string>& filter, bool dosage, int threads) {
  threads = plink4r::resolve_threads(threads);
  plink4r::VcfSelect sel;
  sel.filter = filter;
  std::vector<plink4r::VcfRegion>& regions = sel.regions;
  regions.resize(labels.size());
  for (std::size_t k = 0; k < labels.size(); ++k) {
    regions[k].label = labels[k];
    regions[k].code = plink4r::chr_code(labels[k].data(), labels[k].size());
    regions[k].beg = static_cast<std::int64_t>(beg[k]);
    regions[k].end = static_cast<std::int64_t>(end[k]);
  }
  Rcpp::XPtr<plink4r::GenoTable> t(new plink4r::GenoTable, true);
  t->path = path;
  t->vcf = true;
  t->vcf_dosage = dosage;
  plink4r::VcfHeader h;
  {
    plink4r::BgzfCursor c(path);
    h = plink4r::vcf_header(c, path);
  }
  if (h.samples.empty()) plink4r::stop("No sample in " + path);
  std::vector<plink4r::VcfSites> part = plink4r::vcf_scan(path, index, h, sel, threads);
  plink4r::VariantTableBuilder b;
  plink4r::VariantFields f;
  for (plink4r::VcfSites& p : part) {
    for (std::size_t i = 0; i < p.pvar.size();) {
      const std::size_t e = p.pvar.find('\n', i);
      plink4r::variant_fields(p.pvar.data() + i, e - i, false, f);
      b.add(f, false);
      i = e + 1;
    }
    t->vcf_lines.insert(t->vcf_lines.end(), p.line.begin(), p.line.end());
    p = plink4r::VcfSites();
  }
  t->variants = b.finish();
  if (t->variants.size() == 0) plink4r::stop("No variant in " + path + (labels.empty() ? "" : " in the region asked for") +
                                           (filter.empty() ? "" : " with the FILTER asked for"));
  bool any_ds = false;
  for (const plink4r::VcfLine& L : t->vcf_lines) {
    any_ds = any_ds || L.ds_field >= 0;
    if (!dosage && L.gt_field < 0) plink4r::stop("A line of " + path + " holds no GT.");
  }
  if (dosage && !any_ds) plink4r::stop("No line taken from " + path + " holds DS: open it with field = \"GT\".");
  t->samples.fid.assign(h.samples.size(), "0");
  t->samples.iid = std::move(h.samples);
  return t;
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
