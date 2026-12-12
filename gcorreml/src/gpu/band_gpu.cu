// Basic functions (GPU): see band_gpu.cuh. Same recursions as band_chol.hpp.
#include <algorithm>
#include <cmath>
#include "band_gpu.cuh"

namespace gcorreml {
namespace gpu {

void BandGpu::shape(const std::vector<int>& ks) {
  k = ks;
  const int nb = static_cast<int>(k.size());
  off.assign(nb + 1, 0);
  for (int i = 0; i < nb; ++i) off[i + 1] = off[i] + k[i];
  D.clear(); L1.clear();
  D.resize(nb);
  L1.resize(std::max(nb - 1, 0));
  for (int i = 0; i < nb; ++i) D[i].resize((std::size_t)k[i] * k[i]);
  for (int i = 0; i + 1 < nb; ++i) L1[i].resize((std::size_t)k[i + 1] * k[i]);
}

namespace {
void up(Ctx& c, const Mat16& M16, Buf<float>& b) {
  const MatrixXf M = M16.to_float();
  check_cuda(cudaMemcpyAsync(b.p, M.data(), sizeof(float) * M.size(), cudaMemcpyHostToDevice, c.stream), "upload");
  c.sync();  // M is released on return
}
MatrixXf down(Ctx& c, const Buf<float>& b, int r, int cc) {
  MatrixXf M(r, cc);
  check_cuda(cudaMemcpyAsync(M.data(), b.p, sizeof(float) * M.size(), cudaMemcpyDeviceToHost, c.stream), "download");
  c.sync();
  return M;
}
void dcopy(Ctx& c, const Buf<float>& a, Buf<float>& b, std::size_t n) {
  check_cuda(cudaMemcpyAsync(b.p, a.p, sizeof(float) * n, cudaMemcpyDeviceToDevice, c.stream), "d2d");
}
}  // namespace

void BandGpu::upload(Ctx& c, const Factor16& F) {
  // Omega = Phi' Phi formed on the device from the 16-bit factor (gemm16), block by block of the band:
  //   D[i] = P0[i]'P0[i] + P1[i+1]'P1[i+1],  L1[i] = P0[i+1]'P1[i+1]
  // Only the factor blocks of i and i+1 are on the device at a time.
  shape(F.k);
  const int nb = n();
  Buf<float> P0, P0n, P1n;   // P0[i]; P0[i+1], P1[i+1]
  if (nb > 0) {
    P0.resize((std::size_t)k[0] * k[0]);
    up(c, F.P0[0], P0);
  }
  for (int i = 0; i < nb; ++i) {
    const int ki = k[i];
    gemm16(c, true, false, ki, ki, ki, 1.f, P0.p, ki, P0.p, ki, 0.f, D[i].p, ki);
    if (i + 1 < nb) {
      const int k1 = k[i + 1];
      P0n.resize((std::size_t)k1 * k1);
      P1n.resize((std::size_t)k1 * ki);
      up(c, F.P0[i + 1], P0n);
      up(c, F.P1[i + 1], P1n);
      gemm16(c, true, false, ki, ki, k1, 1.f, P1n.p, k1, P1n.p, k1, 1.f, D[i].p, ki);
      gemm16(c, true, false, k1, ki, k1, 1.f, P0n.p, k1, P1n.p, k1, 0.f, L1[i].p, k1);
      c.sync();
      std::swap(P0, P0n);
    }
  }
  c.sync();
}

void BandGpu::copy_from(Ctx& c, const BandGpu& A) {
  if (k != A.k) shape(A.k);
  for (int i = 0; i < n(); ++i) dcopy(c, A.D[i], D[i], (std::size_t)k[i] * k[i]);
  for (int i = 0; i + 1 < n(); ++i) dcopy(c, A.L1[i], L1[i], (std::size_t)k[i + 1] * k[i]);
}

BandMat BandGpu::download(Ctx& c) const {
  BandMat A;
  A.resize(k);
  for (int i = 0; i < n(); ++i) A.D[i] = down(c, D[i], k[i], k[i]);
  for (int i = 0; i + 1 < n(); ++i) A.L1[i] = down(c, L1[i], k[i + 1], k[i]);
  return A;
}

bool band_chol(Ctx& c, BandGpu& A) {
  const int nb = A.n();
  for (int i = 0; i < nb; ++i) {
    const int ki = A.k[i];
    float* S = A.D[i].p;
    if (i >= 1) gemm16(c, false, true, ki, ki, A.k[i - 1], -1.f, A.L1[i - 1].p, ki, A.L1[i - 1].p, ki, 1.f, S, ki);
    // numerical fallback, no decision logic: on a rounding failure, retry with a diagonal jitter (x10 per retry)
    Buf<float> keep((std::size_t)ki * ki);
    check_cuda(cudaMemcpyAsync(keep.p, S, sizeof(float) * ki * ki, cudaMemcpyDeviceToDevice, c.stream), "d2d");
    double eps = 1e-6 * std::abs(diag_sum(c, ki, S, ki)) / ki;
    while (!potrf(c, ki, S, ki)) {
      check_cuda(cudaMemcpyAsync(S, keep.p, sizeof(float) * ki * ki, cudaMemcpyDeviceToDevice, c.stream), "d2d");
      add_scalar_diag(c, ki, S, ki, static_cast<float>(eps));
      check_cuda(cudaMemcpyAsync(keep.p, S, sizeof(float) * ki * ki, cudaMemcpyDeviceToDevice, c.stream), "d2d");
      eps *= 10;
    }
    // L1[i] = A(i+1,i) L_ii^{-T}
    if (i + 1 < nb) trsm_right_lt(c, A.k[i + 1], ki, S, ki, A.L1[i].p, A.k[i + 1]);
  }
  return true;
}

double band_logdet(Ctx& c, const BandGpu& L) {
  double s = 0;
  for (int i = 0; i < L.n(); ++i) s += 2.0 * sum_log_diag(c, L.k[i], L.D[i].p, L.k[i]);
  return s;
}

void band_solve(Ctx& c, const BandGpu& L, float* X, int r) {
  const int nb = L.n(), ld = L.dim();
  auto xb = [&](int i) { return X + L.off[i]; };
  for (int i = 0; i < nb; ++i) {  // forward: L y = x
    if (i >= 1) gemm32(c, false, false, L.k[i], r, L.k[i - 1], -1.f, L.L1[i - 1].p, L.k[i], xb(i - 1), ld, 1.f, xb(i), ld);
    trsm_left(c, false, L.k[i], r, L.D[i].p, L.k[i], xb(i), ld);
  }
  for (int i = nb - 1; i >= 0; --i) {  // backward: L' x = y
    if (i + 1 < nb) gemm32(c, true, false, L.k[i], r, L.k[i + 1], -1.f, L.L1[i].p, L.k[i + 1], xb(i + 1), ld, 1.f, xb(i), ld);
    trsm_left(c, true, L.k[i], r, L.D[i].p, L.k[i], xb(i), ld);
  }
}

double band_selinv_trace(Ctx& c, const BandGpu& L, const float* v) {
  const int nb = L.n();
  Buf<float> Zn, Zi, Z1;   // Z(i+1,i+1); Z(i,i); Z(i+1,i)
  double tr = 0;
  for (int i = nb - 1; i >= 0; --i) {
    const int ki = L.k[i];
    const float* Li = L.D[i].p;
    // Z(i,i) = (L_ii^{-T} - Z(i+1,i)' L(i+1,i)) L_ii^{-1},  Z(i+1,i) = -Z(i+1,i+1) L(i+1,i) L_ii^{-1}
    Zi.resize((std::size_t)ki * ki);
    set_identity(c, ki, Zi.p, ki);
    trsm_left(c, true, ki, ki, Li, ki, Zi.p, ki);
    if (i + 1 < nb) {
      const int k1 = L.k[i + 1];
      Z1.resize((std::size_t)k1 * ki);
      gemm16(c, false, false, k1, ki, k1, -1.f, Zn.p, k1, L.L1[i].p, k1, 0.f, Z1.p, k1);
      trsm_right_ln(c, k1, ki, Li, ki, Z1.p, k1);
      gemm16(c, true, false, ki, ki, k1, -1.f, Z1.p, k1, L.L1[i].p, k1, 1.f, Zi.p, ki);
    }
    trsm_right_ln(c, ki, ki, Li, ki, Zi.p, ki);
    tr += dot_diag(c, ki, Zi.p, ki, v + L.off[i]);
    c.sync();
    std::swap(Zn, Zi);   // step i-1 reads Z(i,i) only
  }
  return tr;
}

}  // namespace gpu
}  // namespace gcorreml
