#ifndef GCORREML_OFFSET_FILE_H
#define GCORREML_OFFSET_FILE_H
// The projection of one trait and its offset, computed once and read by every fit. Layout: char[8] "GCOFFS01"; int32 B; int64 K;
// float64 n, m, e, slope; int32 start[B + 1]; float64 trace[B]; float32 lambda[K], w[K], offset[K].
#include <Eigen/Dense>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gcorreml {

struct Projection {
  double n = 0, m = 0, e = 1, slope = 0;      // sample size, SNPs, LD score intercept and slope
  std::vector<std::int32_t> start;            // B + 1
  std::vector<double> trace;                  // B: sum of all eigenvalues of the block
  Eigen::ArrayXf lambda, w, offset;           // K
};

inline void write_projection(const Projection& p, const std::string& path) {
  const std::string part = path + ".part";
  {
    std::ofstream o(part.c_str(), std::ios::binary);
    if (!o) throw std::runtime_error("cannot write " + part);
    const std::int32_t B = p.trace.size(); const std::int64_t K = p.lambda.size(); const double hd[4] = {p.n, p.m, p.e, p.slope};
    auto put = [&](const void* x, std::size_t n) { o.write(static_cast<const char*>(x), n); };
    put("GCOFFS01", 8); put(&B, 4); put(&K, 8); put(hd, 32); put(p.start.data(), 4 * (B + 1)); put(p.trace.data(), 8 * B);
    put(p.lambda.data(), 4 * K); put(p.w.data(), 4 * K); put(p.offset.data(), 4 * K);
    o.close();
    if (!o) throw std::runtime_error("short write: " + part);
  }
  if (std::rename(part.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename " + part);
}

inline Projection read_projection(const std::string& path) {
  std::ifstream in(path.c_str(), std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  auto get = [&](void* x, std::size_t n) { in.read(static_cast<char*>(x), n); if (!in) throw std::runtime_error("short read: " + path); };
  char tag[8]; get(tag, 8);
  if (std::memcmp(tag, "GCOFFS01", 8) != 0) throw std::runtime_error("not an offset file: " + path);
  std::int32_t B; std::int64_t K; double hd[4]; get(&B, 4); get(&K, 8); get(hd, 32);
  if (B < 1 || K < 1) throw std::runtime_error("bad dimensions: " + path);
  Projection p; p.n = hd[0]; p.m = hd[1]; p.e = hd[2]; p.slope = hd[3];
  p.start.resize(B + 1); p.trace.resize(B); p.lambda.resize(K); p.w.resize(K); p.offset.resize(K);
  get(p.start.data(), 4 * (B + 1)); get(p.trace.data(), 8 * B); get(p.lambda.data(), 4 * K); get(p.w.data(), 4 * K); get(p.offset.data(), 4 * K);
  if (p.start[0] != 0 || p.start[B] != K) throw std::runtime_error("bad block starts: " + path);
  return p;
}

}  // namespace gcorreml
#endif
