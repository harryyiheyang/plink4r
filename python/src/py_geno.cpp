// Python's entries to the genotype files (core/geno_table.h) and the genotype matrices held in memory (core/geno_store.h).
#include <algorithm>
#include <memory>
#include <numeric>
#include "geno_store.h"
#include "geno_table.h"
#include "py_types.h"

using namespace geno_store;
using plink4r::GenoTable;

namespace {

// The variants of a file as columns: CHR (-1 without a code), BP (-1 when not a position), A1 and A2 as codes into
// `alleles`, the distinct allele texts of the file in upper case.
py::dict variants(const GenoTable& t) {
  const plink4r::VariantTable& v = t.variants;
  std::vector<std::int32_t> chr(v.size());
  for (std::size_t r = 0; r < v.size(); ++r) chr[r] = v.code(r);
  std::vector<std::string> alleles = v.alleles;
  for (std::string& a : alleles) for (char& ch : a) ch = plink4r::ascii_upper(ch);
  return py::dict(py::arg("CHR") = array(chr), py::arg("BP") = array(v.bp), py::arg("A1") = array(v.a1),
                  py::arg("A2") = array(v.a2), py::arg("alleles") = alleles);
}

std::unique_ptr<Geno> open(const GenoTable& t, const Array<int>& variants, const Array<int>& samples, int threads) {
  const auto v = view(variants), s = view(samples);
  Unlocked u;
  return t.vcf ? geno_open_vcf(t, v, s, threads) : t.bed ? geno_open_bed(t, v, s, threads) : geno_open_pgen(t, v, s, threads);
}

py::dict info(const Geno& g) {
  std::vector<double> af(g.p);
  for (std::size_t j = 0; j < g.p; ++j) {
    const double obs = static_cast<double>(g.n) - g.nmiss[j];
    af[j] = obs <= 0 ? plink4r::missing_real() : obs_sum_col(g, j) / (2.0 * obs);
  }
  return py::dict(py::arg("n") = g.n, py::arg("p") = g.p, py::arg("mean") = array(g.mu), py::arg("sd") = array(g.sd),
                  py::arg("n_miss") = array(g.nmiss), py::arg("af") = array(af), py::arg("dosage") = g.dosage,
                  py::arg("bytes") = bytes_h(g) + bytes_d(g));
}

Array<double> dense(const Geno& g, const Array<int>& rows, const Array<int>& cols, bool scale, int threads) {
  const auto r = view(rows), c = view(cols);
  Array<double> out = new_matrix<double>(r.size(), c.size());
  double* o = out.mutable_data();
  Unlocked u;
  prod_block(g, scale, r.begin(), r.size(), c.begin(), c.size(), o, threads);
  return out;
}

Array<double> xtx(const Geno& g, bool scale, int threads) {
  Array<double> out = new_matrix<double>(g.p, g.p);
  double* o = out.mutable_data();
  Unlocked u;
  prod_xtx(g, scale, o, threads);
  return out;
}

Array<double> xtm(const Geno& g, const Array<double>& M, bool scale, int threads) {
  const auto m = matrix_view(M);
  if (static_cast<std::size_t>(m.nrow()) != g.n) plink4r::stop("M must have one row per sample.");
  Array<double> out = new_matrix<double>(g.p, m.ncol());
  double* o = out.mutable_data();
  Unlocked u;
  prod_xtm(g, scale, m.begin(), m.ncol(), o, threads);
  return out;
}

Array<double> mx(const Geno& g, const Array<double>& B, bool scale, int threads) {
  const auto b = matrix_view(B);
  if (static_cast<std::size_t>(b.nrow()) != g.p) plink4r::stop("B must have one row per variant.");
  Array<double> out = new_matrix<double>(g.n, b.ncol());
  double* o = out.mutable_data();
  Unlocked u;
  prod_mx(g, scale, b.begin(), b.ncol(), o, threads);
  return out;
}

plink4r::View<double> weights(const Geno& g, const Array<double>& w) {
  const auto v = view(w);
  if (static_cast<std::size_t>(v.size()) != g.n) plink4r::stop("w must have one value per sample.");
  if (!all_finite(v.begin(), g.n)) plink4r::stop("w must be finite.");
  return v;
}

Array<double> xtwx(const Geno& g, const Array<double>& w, bool scale, int threads) {
  const auto v = weights(g, w);
  Array<double> out = new_matrix<double>(g.p, g.p);
  double* o = out.mutable_data();
  Unlocked u;
  prod_xtwx(g, scale, v.begin(), o, threads);
  return out;
}

py::tuple xtwx_bin(const Geno& g, const Array<double>& w, bool scale, int threads) {
  const auto v = weights(g, w);
  Array<double> out = new_matrix<double>(g.p, g.p);
  py::array_t<double> used(static_cast<py::ssize_t>(g.n));
  double *o = out.mutable_data(), *q = used.mutable_data();
  {
    Unlocked u;
    prod_xtwx_bin(g, scale, v.begin(), o, q, threads);
  }
  return py::make_tuple(out, used);
}

Array<double> cor(const Geno& a, const Geno* b, int threads) {
  Array<double> out = new_matrix<double>(a.p, b ? b->p : a.p);
  double* o = out.mutable_data();
  Unlocked u;
  prod_cor(a, b, o, threads);
  return out;
}

}  // namespace

void bind_geno(py::module_& m) {
  py::class_<GenoTable>(m, "GenoTable")
      .def("variants", &variants)
      .def("samples", [](const GenoTable& t) { return py::make_tuple(t.samples.fid, t.samples.iid); });
  m.def("open_geno_table", &plink4r::open_geno_table, py::call_guard<Unlocked>());
  m.def("open_vcf_table", &plink4r::open_vcf_table, py::call_guard<Unlocked>());
  py::class_<Geno>(m, "Geno").def("info", &info);
  m.def("geno_open", &open);
  m.def("geno_dense", &dense);
  m.def("geno_xtx", &xtx);
  m.def("geno_xtm", &xtm);
  m.def("geno_mx", &mx);
  m.def("geno_xtwx", &xtwx);
  m.def("geno_xtwx_bin", &xtwx_bin);
  m.def("geno_cor", &cor);
}
