// Python's entries to phased genotypes: the haplotypes as matrices (core/haplotype.h), and as bits with the tables of k
// variants (core/hap_store.h).
#include <algorithm>
#include <memory>
#include "hap_store.h"
#include "haplotype.h"
#include "missing.h"
#include "py_types.h"

using plink4r::GenoTable;
using plink4r::HapStore;

namespace {

// h1, h2: samples x variants, 0 / 1, -1 where unknown.
py::tuple haplotypes(const GenoTable& t, const Array<int>& variants, const Array<int>& samples, int threads) {
  const auto v = view(variants), s = view(samples);
  Array<int> h1 = new_matrix<int>(s.size(), v.size()), h2 = new_matrix<int>(s.size(), v.size());
  py::array_t<int> n_unphased(v.size()), n_missing(v.size());
  int* const h[2] = {h1.mutable_data(), h2.mutable_data()};
  int *nu = n_unphased.mutable_data(), *nm = n_missing.mutable_data();
  {
    Unlocked u;
    plink4r::haplotype_matrices(t, v, s, h[0], h[1], nu, nm, threads);
    for (int* x : h) std::replace(x, x + s.size() * v.size(), plink4r::kMissingInt, -1);
  }
  return py::make_tuple(h1, h2, n_unphased, n_missing);
}

std::unique_ptr<HapStore> open(const GenoTable& t, const Array<int>& variants, const Array<int>& samples, int threads) {
  const auto v = view(variants), s = view(samples);
  Unlocked u;
  return std::make_unique<HapStore>(plink4r::hap_build(t, v.begin(), v.size(), s.begin(), s.size(), threads));
}

// idx: m x k, one tuple per row; m x 2^k, row i the table of tuple i.
py::array_t<int> table(const HapStore& S, const Array<int>& idx) {
  const auto x = matrix_view(idx);
  if (x.ncol() < 1 || x.ncol() > plink4r::kHapMaxK) plink4r::stop("a tuple must have 1 to %d variants", plink4r::kHapMaxK);
  py::array_t<int> out({static_cast<py::ssize_t>(x.nrow()), py::ssize_t(1) << x.ncol()});
  int* o = out.mutable_data();
  Unlocked u;
  if (plink4r::hap_tables(S, x.ncol(), x.begin(), x.nrow(), o)) plink4r::stop("a variant index is out of range");
  return out;
}

}  // namespace

void bind_hap(py::module_& m) {
  m.def("haplotypes", &haplotypes);
  py::class_<HapStore>(m, "HapStore")
      .def_readonly("n_hap", &HapStore::nh)
      .def_readonly("p", &HapStore::p)
      .def_property_readonly("n_unphased", [](const HapStore& S) { return array(S.n_unphased); })
      .def_property_readonly("n_missing", [](const HapStore& S) { return array(S.n_missing); });
  m.def("hap_open", &open);
  m.def("hap_table", &table);
}
