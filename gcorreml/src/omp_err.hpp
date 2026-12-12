// Bottom layer: an exception thrown inside an OpenMP loop cannot leave the parallel region (the program aborts with
// no message). OmpErr keeps the first one; the loop body runs through run(), and rethrow() after the loop raises it
// on the calling thread, so the error text (e.g. which file could not be read) reaches the log.
#ifndef GCORREML_OMP_ERR_HPP
#define GCORREML_OMP_ERR_HPP

#include <exception>

namespace gcorreml {

struct OmpErr {
  std::exception_ptr e;
  template <class F>
  void run(F&& f) {
    try {
      f();
    } catch (...) {
#pragma omp critical(gcorreml_omp_err)
      if (!e) e = std::current_exception();
    }
  }
  void rethrow() const {
    if (e) std::rethrow_exception(e);
  }
};

}  // namespace gcorreml
#endif
