// The missing values that the core hands out. They are those of R (NA_real_ and NA_integer_), so an R program sees NA; to any
// other program they are a NaN and the smallest int.
#ifndef PLINK4R_MISSING_H
#define PLINK4R_MISSING_H

#include <climits>
#include <cstdint>
#include <cstring>

namespace plink4r {

inline double missing_real() {
  const std::uint64_t bits = 0x7FF00000000007A2ull;
  double x;
  std::memcpy(&x, &bits, sizeof x);
  return x;
}
constexpr int kMissingInt = INT_MIN;

}  // namespace plink4r
#endif
