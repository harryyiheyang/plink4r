// The compiled module plink4py._core: the hooks of the core, the resource query and the entries of the py_*.cpp files.
#include "la_dispatch.h"
#include "py_types.h"
#include "resources.h"

// Ctrl-C during a scan (host.h); called from the thread that made the call, without the interpreter lock.
static void check_interrupt_in_python() {
  py::gil_scoped_acquire lock;
  if (PyErr_CheckSignals() != 0) throw py::error_already_set();
}

PYBIND11_MODULE(_core, m) {
  plink4r::host_hooks().check_interrupt = check_interrupt_in_python;
  m.def("simd_isa", [] { return std::string(plink4r::la().isa); });
  m.def("resources", [](int threads, double mem_gb) {
    const plink4r::Resources r = plink4r::detect_resources(threads, mem_gb);
    return py::dict(py::arg("threads") = r.threads, py::arg("mem_gb") = r.mem_gb, py::arg("threads_from") = r.threads_from,
                    py::arg("mem_from") = r.mem_from);
  });
  bind_geno(m);
  bind_hap(m);
  bind_null(m);
  bind_scan(m);
}
