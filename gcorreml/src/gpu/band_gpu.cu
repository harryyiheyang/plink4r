// Basic functions (GPU): see band_gpu.cuh. Same recursions as band_chol.hpp.
#include <algorithm>
#include "band_gpu.cuh"

namespace gcorreml {
namespace gpu {

void BandGpu::shape(const std::vector<int>& ks) {
  k = ks;
  const int nb = static_cast<int>(k.size());
  off.assign(nb + 1, 0);
  for (int i = 0; i < nb; ++i) off[i + 1] = off[i] + k[i];
  D.clear(); L1.clear(); L2.clear();
  D.resize(nb);
  L1.resize(std::max(nb - 1, 0));
  L2.resize(std::max(nb - 2, 0));
  for (int i = 0; i < nb; ++i) D[i].resize((std::size_t)k[i] * k[i]);
  for (int i = 0; i + 1 < nb; ++i) L1[i].resize((std::size_t)k[i + 1] * k[i]);
  for (int i = 0; i + 2 < nb; ++i) L2[i].resize((std::size_t)k[i + 2] * k[i]);
}

namespace {
void up(Ctx& c, const MatrixXd& M, Buf<float>& b) {
  std::vector<float> h(M.size());
  for (Eigen::Index t = 0; t < M.size(); ++t) h[t] = static_cast<float>(M.data()[t]);
  check_cuda(cudaMemcpyAsync(b.p, h.data(), sizeof(float) * h.size(), cudaMemcpyHostToDevice, c.stream), "upload");
  c.sync();  // h is released on return
}
MatrixXd down(Ctx& c, const Buf<float>& b, int r, int cc) {
  std::vector<float> h((std::size_t)r * cc);
  check_cuda(cudaMemcpyAsync(h.data(), b.p, sizeof(float) * h.size(), cudaMemcpyDeviceToHost, c.stream), "download");
  c.sync();
  MatrixXd M(r, cc);
  for (std::size_t t = 0; t < h.size(); ++t) M.data()[t] = h[t];
  return M;
}
void dcopy(Ctx& c, const Buf<float>& a, Buf<float>& b, std::size_t n) {
  check_cuda(cudaMemcpyAsync(b.p, a.p, sizeof(float) * n, cudaMemcpyDeviceToDevice, c.stream), "d2d");
}
}  // namespace

void BandGpu::upload(Ctx& c, const BandMat& A) {
  shape(A.k);
  for (int i = 0; i < n(); ++i) up(c, A.D[i], D[i]);
  for (int i = 0; i + 1 < n(); ++i) up(c, A.L1[i], L1[i]);
  for (int i = 0; i + 2 < n(); ++i) up(c, A.L2[i], L2[i]);
}

void BandGpu::copy_from(Ctx& c, const BandGpu& A) {
  if (k != A.k) shape(A.k);
  for (int i = 0; i < n(); ++i) dcopy(c, A.D[i], D[i], (std::size_t)k[i] * k[i]);
  for (int i = 0; i + 1 < n(); ++i) dcopy(c, A.L1[i], L1[i], (std::size_t)k[i + 1] * k[i]);
  for (int i = 0; i + 2 < n(); ++i) dcopy(c, A.L2[i], L2[i], (std::size_t)k[i + 2] * k[i]);
}

BandMat BandGpu::download(Ctx& c) const {
  BandMat A;
  A.resize(k);
  for (int i = 0; i < n(); ++i) A.D[i] = down(c, D[i], k[i], k[i]);
  for (int i = 0; i + 1 < n(); ++i) A.L1[i] = down(c, L1[i], k[i + 1], k[i]);
  for (int i = 0; i + 2 < n(); ++i) A.L2[i] = down(c, L2[i], k[i + 2], k[i]);
  return A;
}

bool band_chol(Ctx& c, BandGpu& A) {
  const int nb = A.n();
  for (int i = 0; i < nb; ++i) {
    const int ki = A.k[i];
    float* S = A.D[i].p;
    if (i >= 1) gemm16(c, false, true, ki, ki, A.k[i - 1], -1.f, A.L1[i - 1].p, ki, A.L1[i - 1].p, ki, 1.f, S, ki);
    if (i >= 2) gemm16(c, false, true, ki, ki, A.k[i - 2], -1.f, A.L2[i - 2].p, ki, A.L2[i - 2].p, ki, 1.f, S, ki);
    if (!potrf(c, ki, S, ki)) return false;
    if (i + 1 < nb) {
      const int k1 = A.k[i + 1];
      // L1[i] = (A(i+1,i) - L(i+1,i-1) L(i,i-1)') L_ii^{-T}
      if (i >= 1) gemm16(c, false, true, k1, ki, A.k[i - 1], -1.f, A.L2[i - 1].p, k1, A.L1[i - 1].p, ki, 1.f, A.L1[i].p, k1);
      trsm_right_lt(c, k1, ki, S, ki, A.L1[i].p, k1);
    }
    if (i + 2 < nb) trsm_right_lt(c, A.k[i + 2], ki, S, ki, A.L2[i].p, A.k[i + 2]);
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
    if (i >= 2) gemm32(c, false, false, L.k[i], r, L.k[i - 2], -1.f, L.L2[i - 2].p, L.k[i], xb(i - 2), ld, 1.f, xb(i), ld);
    trsm_left(c, false, L.k[i], r, L.D[i].p, L.k[i], xb(i), ld);
  }
  for (int i = nb - 1; i >= 0; --i) {  // backward: L' x = y
    if (i + 1 < nb) gemm32(c, true, false, L.k[i], r, L.k[i + 1], -1.f, L.L1[i].p, L.k[i + 1], xb(i + 1), ld, 1.f, xb(i), ld);
    if (i + 2 < nb) gemm32(c, true, false, L.k[i], r, L.k[i + 2], -1.f, L.L2[i].p, L.k[i + 2], xb(i + 2), ld, 1.f, xb(i), ld);
    trsm_left(c, true, L.k[i], r, L.D[i].p, L.k[i], xb(i), ld);
  }
}

double band_selinv_trace(Ctx& c, const BandGpu& L, const float* v) {
  const int nb = L.n();
  std::vector<Buf<float>> ZD(nb), Z1(std::max(nb - 1, 0)), Z2(std::max(nb - 2, 0));
  double tr = 0;
  // acc (kj x ki) -= Z(j, m) Lm, Lm = L(m, i) (km x ki), Z(j, m) a band block of the inverse
  auto sub_zl = [&](int j, int m, const float* Lm, float* acc, int ki) {
    const int kj = L.k[j], km = L.k[m];
    if (j == m) gemm16(c, false, false, kj, ki, km, -1.f, ZD[j].p, kj, Lm, km, 1.f, acc, kj);
    else if (j > m) gemm16(c, false, false, kj, ki, km, -1.f, (j - m == 1 ? Z1[m] : Z2[m]).p, kj, Lm, km, 1.f, acc, kj);
    else gemm16(c, true, false, kj, ki, km, -1.f, (m - j == 1 ? Z1[j] : Z2[j]).p, km, Lm, km, 1.f, acc, kj);
  };
  for (int i = nb - 1; i >= 0; --i) {
    const int ki = L.k[i];
    const float* Li = L.D[i].p;
    for (int j = std::min(i + 2, nb - 1); j > i; --j) {  // Z(j,i) = (- sum_m Z(j,m) L(m,i)) L_ii^{-1}
      Buf<float>& Zji = (j - i == 1) ? Z1[i] : Z2[i];
      const int kj = L.k[j];
      Zji.resize((std::size_t)kj * ki);
      check_cuda(cudaMemsetAsync(Zji.p, 0, sizeof(float) * kj * ki, c.stream), "memset");
      if (i + 1 < nb) sub_zl(j, i + 1, L.L1[i].p, Zji.p, ki);
      if (i + 2 < nb) sub_zl(j, i + 2, L.L2[i].p, Zji.p, ki);
      trsm_right_ln(c, kj, ki, Li, ki, Zji.p, kj);
    }
    // Z(i,i) = (L_ii^{-T} - sum_m Z(m,i)' L(m,i)) L_ii^{-1}
    ZD[i].resize((std::size_t)ki * ki);
    set_identity(c, ki, ZD[i].p, ki);
    trsm_left(c, true, ki, ki, Li, ki, ZD[i].p, ki);
    if (i + 1 < nb) gemm16(c, true, false, ki, ki, L.k[i + 1], -1.f, Z1[i].p, L.k[i + 1], L.L1[i].p, L.k[i + 1], 1.f, ZD[i].p, ki);
    if (i + 2 < nb) gemm16(c, true, false, ki, ki, L.k[i + 2], -1.f, Z2[i].p, L.k[i + 2], L.L2[i].p, L.k[i + 2], 1.f, ZD[i].p, ki);
    trsm_right_ln(c, ki, ki, Li, ki, ZD[i].p, ki);
    tr += dot_diag(c, ki, ZD[i].p, ki, v + L.off[i]);
    // blocks no later step reads (step i-1 needs Z(i,i), Z(i+1,i+1) and Z(i+1,i) only)
    if (i + 2 < nb) { ZD[i + 2].release(); Z2[i].release(); Z1[i + 1].release(); }
  }
  return tr;
}

}  // namespace gpu
}  // namespace gcorreml
