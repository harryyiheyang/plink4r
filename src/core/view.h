// Read-only views of arrays that the caller owns: how every binding hands its vectors and column-major matrices to the core.
#ifndef PLINK4R_VIEW_H
#define PLINK4R_VIEW_H

#include <cstddef>
#include <vector>

namespace plink4r {

template <class T>
class View {
 public:
  View() = default;
  View(const T* data, std::ptrdiff_t size) : x_(data), n_(size) {}
  View(const std::vector<T>& v) : x_(v.data()), n_(static_cast<std::ptrdiff_t>(v.size())) {}
  const T* begin() const { return x_; }
  const T* end() const { return x_ + n_; }
  std::ptrdiff_t size() const { return n_; }
  const T& operator[](std::ptrdiff_t i) const { return x_[i]; }
  std::vector<T> copy() const { return std::vector<T>(begin(), end()); }

 private:
  const T* x_ = nullptr;
  std::ptrdiff_t n_ = 0;
};

template <class T>
class MatrixView {
 public:
  MatrixView() = default;
  MatrixView(const T* data, int nrow, int ncol) : x_(data), n_(nrow), p_(ncol) {}
  const T* begin() const { return x_; }
  int nrow() const { return n_; }
  int ncol() const { return p_; }
  const T& operator()(std::ptrdiff_t i, std::ptrdiff_t j) const { return x_[i + j * n_]; }

 private:
  const T* x_ = nullptr;
  int n_ = 0, p_ = 0;
};

}  // namespace plink4r
#endif
