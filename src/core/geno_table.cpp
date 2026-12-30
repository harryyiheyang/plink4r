// A genotype file opened once (geno_table.h).
#include <string>
#include <vector>
#include "host.h"
#include "geno_table.h"
#include "resources.h"

namespace plink4r {

std::unique_ptr<GenoTable> open_geno_table(const std::string& path, bool bed, const std::string& variant_text,
                                           const std::string& sample_text) {
  std::unique_ptr<GenoTable> t(new GenoTable);
  t->path = path;
  t->bed = bed;
  t->variants = read_variant_table(variant_text, bed);
  t->samples = read_sample_table(sample_text, bed);
  if (t->variants.size() == 0) stop("No variant in " + variant_text);
  if (t->samples.size() == 0) stop("No sample in " + sample_text);
  return t;
}

std::unique_ptr<GenoTable> open_vcf_table(const std::string& path, const std::string& index,
                                          const std::vector<std::string>& labels, const std::vector<double>& beg,
                                          const std::vector<double>& end, const std::vector<std::string>& filter,
                                          bool dosage, int threads) {
  threads = resolve_threads(threads);
  VcfSelect sel;
  sel.filter = filter;
  std::vector<VcfRegion>& regions = sel.regions;
  regions.resize(labels.size());
  for (std::size_t k = 0; k < labels.size(); ++k) {
    regions[k].label = labels[k];
    regions[k].code = chr_code(labels[k].data(), labels[k].size());
    regions[k].beg = static_cast<std::int64_t>(beg[k]);
    regions[k].end = static_cast<std::int64_t>(end[k]);
  }
  std::unique_ptr<GenoTable> t(new GenoTable);
  t->path = path;
  t->vcf = true;
  t->vcf_dosage = dosage;
  VcfHeader h;
  {
    BgzfCursor c(path);
    h = vcf_header(c, path);
  }
  if (h.samples.empty()) stop("No sample in " + path);
  std::vector<VcfSites> part = vcf_scan(path, index, h, sel, threads);
  VariantTableBuilder b;
  VariantFields f;
  for (VcfSites& p : part) {
    for (std::size_t i = 0; i < p.pvar.size();) {
      const std::size_t e = p.pvar.find('\n', i);
      variant_fields(p.pvar.data() + i, e - i, false, f);
      b.add(f, false);
      i = e + 1;
    }
    t->vcf_lines.insert(t->vcf_lines.end(), p.line.begin(), p.line.end());
    p = VcfSites();
  }
  t->variants = b.finish();
  if (t->variants.size() == 0) stop("No variant in " + path + (labels.empty() ? "" : " in the region asked for") +
                                    (filter.empty() ? "" : " with the FILTER asked for"));
  bool any_ds = false;
  for (const VcfLine& L : t->vcf_lines) {
    any_ds = any_ds || L.ds_field >= 0;
    if (!dosage && L.gt_field < 0) stop("A line of " + path + " holds no GT.");
  }
  if (dosage && !any_ds) stop("No line taken from " + path + " holds DS: open it with field = \"GT\".");
  t->samples.fid.assign(h.samples.size(), "0");
  t->samples.iid = std::move(h.samples);
  return t;
}

}  // namespace plink4r
