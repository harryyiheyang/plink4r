// Python's entries to the association scans gwas() and gxe() (core/scans.h).
#include "null_models.h"
#include "py_types.h"
#include "scans.h"

using plink4r::AssocSettings;
using plink4r::GenoTable;
using plink4r::NullModel;
using plink4r::ScanReport;

void bind_scan(py::module_& m) {
  py::class_<AssocSettings>(m, "AssocSettings")
      .def(py::init([](bool robust, double rank_tol, double spa_p, double anchor, int threads, double mem_gb, int block) {
        AssocSettings s;
        s.robust = robust; s.rank_tol = rank_tol; s.spa_p = spa_p; s.anchor = anchor;
        s.threads = threads; s.mem_gb = mem_gb; s.block = block;
        return s;
      }));
  py::class_<ScanReport>(m, "ScanReport")
      .def_readonly("variants", &ScanReport::variants)
      .def_readonly("monomorphic", &ScanReport::monomorphic)
      .def_readonly("singular", &ScanReport::singular)
      .def_readonly("block", &ScanReport::block)
      .def_readonly("threads", &ScanReport::threads)
      .def_readonly("mem_gb", &ScanReport::mem_gb)
      .def_readonly("bytes", &ScanReport::bytes)
      .def_readonly("dosage", &ScanReport::dosage)
      .def_readonly("simd", &ScanReport::simd);
  m.def("gwas_scan", [](const GenoTable& file, const std::string& out, const std::string& statistic, const Array<int>& samples,
                        const NullModel& null, const AssocSettings& set) {
    const auto s = view(samples);
    Unlocked u;
    return plink4r::gwas_scan(file, out, statistic, s, null, set);
  });
  m.def("gxe_scan", [](const GenoTable& file, const std::string& out, const Array<int>& samples, const NullModel& null,
                       const Array<double>& E, const std::vector<std::string>& terms, int n_exp, const AssocSettings& set) {
    const auto s = view(samples);
    const auto e = matrix_view(E);
    Unlocked u;
    return plink4r::gxe_scan(file, out, s, null, e, terms, n_exp, set);
  });
}
