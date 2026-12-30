// How NumPy arrays reach the core and its results reach Python. Everything in python/src is this conversion; the
// computations are in src/core.
#ifndef PLINK4PY_PY_TYPES_H
#define PLINK4PY_PY_TYPES_H

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include "host.h"
#include "view.h"

namespace py = pybind11;

// An argument is column-major (a matrix that is not is copied); the core reads it in place.
template <class T>
using Array = py::array_t<T, py::array::f_style | py::array::forcecast>;

template <class T>
plink4r::View<T> view(const Array<T>& x) {
  if (x.ndim() != 1) plink4r::stop("a one-dimensional array is expected");
  return {x.data(), x.size()};
}
template <class T>
plink4r::MatrixView<T> matrix_view(const Array<T>& x) {
  if (x.ndim() != 2) plink4r::stop("a two-dimensional array is expected");
  return {x.data(), static_cast<int>(x.shape(0)), static_cast<int>(x.shape(1))};
}
template <class T>
Array<T> new_matrix(std::size_t nrow, std::size_t ncol) {
  return Array<T>({static_cast<py::ssize_t>(nrow), static_cast<py::ssize_t>(ncol)});
}
template <class T>
py::array_t<T> array(const std::vector<T>& x) { return py::array_t<T>(static_cast<py::ssize_t>(x.size()), x.data()); }

// The core runs without the interpreter lock, so other Python threads go on meanwhile.
using Unlocked = py::gil_scoped_release;

void bind_geno(py::module_& m);
void bind_hap(py::module_& m);
void bind_null(py::module_& m);
void bind_scan(py::module_& m);

#endif
