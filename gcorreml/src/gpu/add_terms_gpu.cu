// Middle layer (GPU): see add_terms_gpu.cuh.
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <omp.h>
#include "add_terms_gpu.cuh"
#include "gpu_core.cuh"

namespace gcorreml {

namespace {

void ck(cudaError_t e, const char* w) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(w) + ": " + cudaGetErrorString(e));
}
void ck(cublasStatus_t e, const char* w) {
  if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(w) + ": cuBLAS status " + std::to_string((int)e));
}
void ck(cusolverStatus_t e, const char* w) {
  if (e != CUSOLVER_STATUS_SUCCESS) throw std::runtime_error(std::string(w) + ": cuSOLVER status " + std::to_string((int)e));
}

template <typename T>
T* dalloc(std::size_t n) {
  T* p = nullptr;
  if (n) ck(cudaMalloc(reinterpret_cast<void**>(&p), sizeof(T) * n), "cudaMalloc");
  return p;
}

constexpr int TPB = 256;
constexpr int MAXX = 64;  // dense kernels in one V build (baseline + annotations)
constexpr int MAXT = 16;  // dense kernels per fused trace launch (more are done in further launches)
constexpr int TS = 32, TY = 8;  // tiles of TS x TS entries, TS x TY threads (each thread TS / TY columns)
inline int nblk(int n) { return std::max(1, std::min((n + TPB - 1) / TPB, 65535)); }

struct DenseList {
  const std::int16_t* q[MAXX];
  const float* g[MAXX];
  float a[MAXX];
  int n;
};
struct TraceList {
  const std::int16_t* q[MAXT];
  const float* g[MAXT];
  double* tr[MAXT];   // += tr(V^{-1} F_x)
  double* tq[MAXT];   // += t'F_x t
  float* y[MAXT];     // += F_x t (zeroed before)
  int n;
};

// packed lower triangle by columns: column j holds rows j..k-1 from offset j k - j (j - 1) / 2 (32-bit: k <= 40000)
__device__ __forceinline__ int poff(int k, int l, int j) { return j * k - (j * (j - 1)) / 2 + (l - j); }

// the sum over the 256 threads of a block (2D or 1D) of v, added to *out by one atomicAdd
__device__ inline void block_add_double(double v, double* out) {
  __shared__ double sh[TPB];
  const int tid = threadIdx.x + blockDim.x * threadIdx.y;
  sh[tid] = v;
  __syncthreads();
  for (int s = TPB / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, sh[0]);
  __syncthreads();
}

// Tiled elementwise kernels over the lower triangle: grid (ceil(k/TS), ceil(k/TS)), block (TS, TY); tile (I, J) =
// (blockIdx.x, blockIdx.y), skipped when I < J (entirely above the diagonal); thread (tx, ty) does row l = I TS + tx
// and columns j = J TS + ty + TY m.
// lower triangle of V (column-major, ld k) = sum_x a_x F_x, F_lj = r_l r_j g_j q_lj
__global__ void k_build_v(int k, DenseList L, const float* r, float* V) {
  if (blockIdx.x < blockIdx.y) return;
  const int l = blockIdx.x * TS + threadIdx.x;
  if (l >= k) return;
  const float rl = r[l];
#pragma unroll
  for (int m = 0; m < TS / TY; ++m) {
    const int j = blockIdx.y * TS + threadIdx.y + TY * m;
    if (j > l) continue;
    const int o = poff(k, l, j);
    const float rr = rl * r[j];
    float v = 0.f;
    for (int x = 0; x < L.n; ++x) v += L.a[x] * L.g[x][j] * rr * static_cast<float>(L.q[x][o]);
    V[l + j * k] = v;
  }
}

// One read of every dense kernel of the list gives tr(V^{-1} F_x), t'F_x t and F_x t (from the lower triangles; the
// symmetric sums count an off-diagonal entry twice, F_x t adds it to row l and to row j). F_x t: shared-memory sums per
// tile, then one atomicAdd per row and kernel.
__global__ void k_traces_ft(int k, TraceList L, const float* r, const float* Vi, const float* t) {
  if (blockIdx.x < blockIdx.y) return;  // tiles above the diagonal (the whole thread block)
  constexpr int NM = TS / TY;
  __shared__ float srow[TS], scol[TS];
  const int tid = threadIdx.x + TS * threadIdx.y;
  const int l = blockIdx.x * TS + threadIdx.x;
  const bool lin = l < k;
  const float rl = lin ? r[l] : 0.f, tl = lin ? t[l] : 0.f;
  int jj[NM], oo[NM];
  float rr[NM], tj[NM];
  double wv[NM], wt[NM];
#pragma unroll
  for (int m = 0; m < NM; ++m) {
    const int j = blockIdx.y * TS + threadIdx.y + TY * m;
    jj[m] = (lin && j <= l) ? j : -1;
    oo[m] = 0; rr[m] = 0.f; tj[m] = 0.f; wv[m] = 0; wt[m] = 0;
    if (jj[m] >= 0) {
      oo[m] = poff(k, l, j);
      rr[m] = rl * r[j];
      tj[m] = t[j];
      const double f2 = l == j ? 1.0 : 2.0;
      wv[m] = f2 * static_cast<double>(Vi[l + j * k]) * static_cast<double>(rr[m]);
      wt[m] = f2 * static_cast<double>(rr[m]) * static_cast<double>(tl) * static_cast<double>(tj[m]);
    }
  }
  double at[MAXT], aq[MAXT];
#pragma unroll
  for (int x = 0; x < MAXT; ++x) { at[x] = 0; aq[x] = 0; }
#pragma unroll
  for (int x = 0; x < MAXT; ++x) {
    if (x >= L.n) break;  // the same for the whole thread block
    if (tid < TS) { srow[tid] = 0.f; scol[tid] = 0.f; }
    __syncthreads();
    float rowp = 0.f;
#pragma unroll
    for (int m = 0; m < NM; ++m) {
      if (jj[m] < 0) continue;
      const float gq = L.g[x][jj[m]] * static_cast<float>(L.q[x][oo[m]]);
      at[x] += wv[m] * gq;
      aq[x] += wt[m] * gq;
      const float f = gq * rr[m];
      rowp += f * tj[m];
      if (jj[m] != l) atomicAdd(&scol[jj[m] - blockIdx.y * TS], f * tl);
    }
    if (rowp != 0.f) atomicAdd(&srow[threadIdx.x], rowp);
    __syncthreads();
    if (tid < TS) {
      const int i0 = blockIdx.x * TS + tid, j0 = blockIdx.y * TS + tid;
      if (i0 < k && srow[tid] != 0.f) atomicAdd(&L.y[x][i0], srow[tid]);
      if (j0 < k && scol[tid] != 0.f) atomicAdd(&L.y[x][j0], scol[tid]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int x = 0; x < MAXT; ++x) {
    if (x >= L.n) break;
    block_add_double(at[x], L.tr[x]);
    block_add_double(aq[x], L.tq[x]);
  }
}

// The factor annotations of a block used in a pass, side by side (columns start[x] .. start[x] + n[x] - 1 of Z and u).
// Each factor is resident in FP16, converted once at upload from the file's int16 q and column scales s:
// H(l, t) = q(l, t) s_t / fs with one power of two fs per kernel, so G = fs H (column-major, k x n[x]).
struct FacList {
  const __half* h[MAXX];
  float fs[MAXX];     // G = fs H
  int start[MAXX], n[MAXX];
  double* tr[MAXX];   // += tr(V^{-1} G G')
  double* tq[MAXX];   // += t'G G't = |G't|^2
  int par[MAXX];      // its parameter index
  int nf, ncol;
};
__device__ __forceinline__ int fac_of(const FacList& L, int col) {
  int x = 0;
  while (x + 1 < L.nf && col >= L.start[x + 1]) ++x;
  return x;
}
// one thread block per column col of factor x: tr[x] += fs^2 H(:, col) . Z(:, col) (Z = V^{-1} H);
// u(col) = fs H(:, col)' t, tq[x] += u(col)^2
__global__ void k_fac_cols(int k, FacList L, const float* Z, const float* t, float* u) {
  const int col = blockIdx.x, x = fac_of(L, col);
  const __half* h = L.h[x] + static_cast<std::size_t>(col - L.start[x]) * k;
  const float* z = Z + static_cast<std::size_t>(col) * k;
  double sz = 0, st = 0;
  for (int l = threadIdx.x; l < k; l += blockDim.x) {
    const double hv = static_cast<double>(__half2float(h[l]));
    sz += hv * static_cast<double>(z[l]);
    st += hv * static_cast<double>(t[l]);
  }
  const double fs = L.fs[x];
  block_add_double(fs * fs * sz, L.tr[x]);
  __shared__ double uu;
  if (threadIdx.x + blockDim.x * threadIdx.y == 0) uu = 0;
  __syncthreads();
  block_add_double(fs * st, &uu);
  if (threadIdx.x == 0) {
    u[col] = static_cast<float>(uu);
    atomicAdd(L.tq[x], uu * uu);
  }
}
// F_x t = G_x u_x = fs H_x u_x into column par[x] of M (one thread per row, every factor of the list)
__global__ void k_fac_ft(int k, FacList L, const float* u, float* M) {
  for (int l = blockIdx.x * blockDim.x + threadIdx.x; l < k; l += gridDim.x * blockDim.x)
    for (int x = 0; x < L.nf; ++x) {
      const __half* h = L.h[x];
      float acc = 0.f;
      for (int c = 0; c < L.n[x]; ++c) acc += __half2float(h[l + static_cast<std::size_t>(c) * k]) * u[L.start[x] + c];
      M[l + static_cast<std::size_t>(L.par[x]) * k] = L.fs[x] * acc;
    }
}
// X = I (k x k)
__global__ void k_identity(int k, float* X) {
  if (blockIdx.x < blockIdx.y) {  // tiles above the diagonal: zero
    const int l = blockIdx.x * TS + threadIdx.x;
    if (l >= k) return;
#pragma unroll
    for (int m = 0; m < TS / TY; ++m) {
      const int j = blockIdx.y * TS + threadIdx.y + TY * m;
      if (j < k) X[l + j * k] = 0.f;
    }
    return;
  }
  const int l = blockIdx.x * TS + threadIdx.x;
  if (l >= k) return;
#pragma unroll
  for (int m = 0; m < TS / TY; ++m) {
    const int j = blockIdx.y * TS + threadIdx.y + TY * m;
    if (j < k) X[l + j * k] = l == j ? 1.f : 0.f;
  }
}

// out += sum_i 2 log A_ii
__global__ void k_logdet(int k, const float* A, double* out) {
  double s = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < k; i += gridDim.x * blockDim.x)
    s += 2.0 * log(static_cast<double>(A[i + i * k]));
  block_add_double(s, out);
}
// diagonal component D: V_ll += th D_l
__global__ void k_add_diag(int k, const float* D, float th, float* V) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < k; i += gridDim.x * blockDim.x) V[i + i * k] += th * D[i];
}
// out += tr(Vi D) = sum_l Vi_ll D_l
__global__ void k_diag_trace(int k, const float* Vi, const float* D, double* out) {
  double s = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < k; i += gridDim.x * blockDim.x)
    s += static_cast<double>(Vi[i + i * k]) * static_cast<double>(D[i]);
  block_add_double(s, out);
}
// y = D o t
__global__ void k_diag_mul(int k, const float* D, const float* t, float* y) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < k; i += gridDim.x * blockDim.x) y[i] = D[i] * t[i];
}
// out += x . y (n entries)
__global__ void k_dot(int n, const float* x, const float* y, double* out) {
  double s = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    s += static_cast<double>(x[i]) * static_cast<double>(y[i]);
  block_add_double(s, out);
}
// I = M'W / 2 (M, W k x np, ld k; W = V^{-1} M): one thread block per entry (x, y), y >= x, both halves written
__global__ void k_gram(int k, int np, const float* M, const float* W, double* I) {
  const int x = blockIdx.x, y = blockIdx.y;
  if (y < x) return;
  double s = 0;
  for (int l = threadIdx.x; l < k; l += blockDim.x)
    s += static_cast<double>(M[x * k + l]) * static_cast<double>(W[y * k + l]);
  __shared__ double sh[TPB];
  sh[threadIdx.x] = s;
  __syncthreads();
  for (int st = blockDim.x / 2; st > 0; st >>= 1) {
    if (threadIdx.x < st) sh[threadIdx.x] += sh[threadIdx.x + st];
    __syncthreads();
  }
  if (threadIdx.x == 0) { I[x * np + y] = 0.5 * sh[0]; I[y * np + x] = 0.5 * sh[0]; }
}

// seconds per stage of the pass (profile)
constexpr int NSTAGE = 9;
const char* const STAGE[NSTAGE] = {"build V", "potrf+logdet", "trsm identity", "X'X+V^-1 to FP16", "t+quad", "dense traces+Ft",
                                   "factor kernels", "AI", "download+host"};

// what a block holds, as offsets into its 2-byte and float arenas (2-byte: the dense kernels int16, the factors FP16)
struct BlockLayout {
  int k = 0;
  std::size_t n16 = 0, n32 = 0;           // arena sizes (entries)
  std::size_t f0q = 0, f0g = 0, r = 0;    // F_0: q (int16), g (float); r (float)
  std::vector<int> kind;                  // per annotation: 0 none, 1 dense, 2 factor
  std::vector<std::size_t> q, f;          // per annotation: 2-byte offset; float offset (dense: g)
  std::vector<int> cols;                  // factor columns
  std::vector<float> fs;                  // factor: G = fs H (H the FP16 copy)
  std::vector<std::size_t> hoff;          // factor: offset of H in the block's host FP16 array
  std::size_t bytes() const { return 2 * n16 + 4 * n32; }
};

}  // namespace

struct AddTermsGpu::Impl {
  const std::vector<AddBlock>& blocks;
  int B = 0, K = 0, J = 0, np = 0, kmax = 0, colsum = 0, stride = 0;
  GpuPassOpts o;
  std::vector<BlockLayout> lay;
  std::vector<int> order;                       // largest first
  std::vector<char> resident;
  std::vector<std::int16_t*> d16;               // resident arenas (nullptr otherwise)
  std::vector<std::vector<__half>> hfac;        // per block: its factors in FP16 (host, converted once)
  std::vector<float*> d32;
  std::vector<std::size_t> woff;                // offset of block b's w in dw
  float* dw = nullptr;
  std::vector<float*> ddiag;                    // per diagonal component: all blocks, at the offsets woff
  double* dres = nullptr;                       // B x stride
  int* dinfo = nullptr;                         // B: potrf info
  std::size_t kbytes = 0, wsbytes = 0;
  int nres = 0;
  struct Stream {
    std::unique_ptr<gpu::Ctx> c;                // stream, cuBLAS and cuSOLVER handles, FP16 buffers (gpu_core.cuh)
    // V: V, then L; X: L^{-1}; Vi: V^{-1} (hVi its FP16 copy); Z: V^{-1} H for the factors; u: G' t by column;
    // M, W: [C_x t] and V^{-1} M; sc: FP16 scales on the device (V^{-1}, M, and 1 for the resident factors)
    float *V = nullptr, *Vi = nullptr, *X = nullptr, *Z = nullptr, *M = nullptr, *W = nullptr, *u = nullptr, *t = nullptr,
          *work = nullptr, *sc = nullptr;
    __half* hVi = nullptr;
    int lwork = 0;
    std::int16_t* st16 = nullptr;               // staging for blocks not resident
    float* st32 = nullptr;
  };
  std::vector<Stream> S;

  Impl(const std::vector<AddBlock>& bl, int K_, const DiagComponents& diag, const GpuPassOpts& o_)
      : blocks(bl), B((int)bl.size()), K(K_), J((int)diag.size()), np(K_ + 1 + (int)diag.size()), o(o_) {
    if (K + 1 > MAXX) throw std::runtime_error("add_terms_gpu: more than " + std::to_string(MAXX - 1) + " annotations");
    ck(cudaSetDevice(o.device), "cudaSetDevice");
    // host threads waiting on the device sleep instead of spinning (more streams than cores); set before the context
    // exists (a second instance in the same process finds it set)
    const cudaError_t fe = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    if (fe == cudaErrorSetOnActiveProcess) cudaGetLastError();
    else ck(fe, "cudaSetDeviceFlags");
    stride = 2 + 2 * np + np * np;
    lay.resize(B);
    std::size_t stage16 = 0, stage32 = 0;
    for (int b = 0; b < B; ++b) {
      const AddBlock& bd = blocks[b];
      BlockLayout& L = lay[b];
      const int k = (int)bd.w.size();
      if ((int)bd.Fdr.size() != K || (int)bd.Gc.size() != K) throw std::runtime_error("add_terms_gpu: block kernels do not match K");
      L.k = k;
      const std::size_t pk = static_cast<std::size_t>(k) * (k + 1) / 2;
      L.f0q = 0; L.n16 = pk;
      L.f0g = 0; L.r = k; L.n32 = 2 * static_cast<std::size_t>(k);
      L.kind.assign(K, 0); L.q.assign(K, 0); L.f.assign(K, 0); L.cols.assign(K, 0); L.fs.assign(K, 0.f); L.hoff.assign(K, 0);
      std::size_t nh = 0;
      for (int c = 0; c < K; ++c) {
        if (bd.Fdr[c].k > 0) {
          L.kind[c] = 1; L.q[c] = L.n16; L.n16 += pk; L.f[c] = L.n32; L.n32 += k;
        } else if (bd.Gc[c].cols() > 0) {
          L.kind[c] = 2; L.cols[c] = bd.Gc[c].cols();
          L.q[c] = L.n16; L.n16 += static_cast<std::size_t>(k) * L.cols[c];
          L.hoff[c] = nh; nh += static_cast<std::size_t>(k) * L.cols[c];
        }
      }
      int cs = 0;
      for (int c = 0; c < K; ++c) cs += L.cols[c];
      colsum = std::max(colsum, cs);
      kmax = std::max(kmax, k);
      if (k > 40000) throw std::runtime_error("add_terms_gpu: block with k > 40000 (32-bit indices)");
      stage16 = std::max(stage16, L.n16);
      stage32 = std::max(stage32, L.n32);
    }
    // the factors to FP16 once: H = q s / fs, fs the power of two that brings the largest possible |q s| (|q| <= 32767,
    // the file's int16 range) to 2^f16_exp; no scan of q
    hfac.resize(B);
#pragma omp parallel for schedule(dynamic)
    for (int b = 0; b < B; ++b) {
      BlockLayout& L = lay[b];
      const AddBlock& bd = blocks[b];
      const int k = L.k;
      std::size_t nh = 0;
      for (int c = 0; c < K; ++c) if (L.kind[c] == 2) nh += static_cast<std::size_t>(k) * L.cols[c];
      hfac[b].resize(nh);
      for (int c = 0; c < K; ++c) {
        if (L.kind[c] != 2) continue;
        float smax = 0.f;
        for (int t = 0; t < L.cols[c]; ++t) smax = std::max(smax, std::abs(bd.Gc[c].s[t]));
        const float up = smax > 0 ? std::ldexp(1.0f, o.f16_exp - static_cast<int>(std::ceil(std::log2(smax * 32767.0f)))) : 1.0f;
        L.fs[c] = 1.0f / up;
        __half* h = hfac[b].data() + L.hoff[c];
        for (int t = 0; t < L.cols[c]; ++t) {
          const float sc = bd.Gc[c].s[t] * up;
          const std::int16_t* q = bd.Gc[c].q.data() + static_cast<std::size_t>(t) * k;
          for (int l = 0; l < k; ++l) h[l + static_cast<std::size_t>(t) * k] = __float2half_rn(static_cast<float>(q[l]) * sc);
        }
      }
    }
    order.resize(B);
    for (int b = 0; b < B; ++b) order[b] = b;
    std::sort(order.begin(), order.end(), [&](int x, int y) { return lay[x].k > lay[y].k; });
    // streams and workspace
    const int ns = std::max(1, o.n_streams);
    S.resize(ns);
    const std::size_t kk = static_cast<std::size_t>(kmax) * kmax, kc = static_cast<std::size_t>(kmax) * std::max(colsum, 1),
                      kn = static_cast<std::size_t>(kmax) * np;
    for (auto& st : S) {
      st.c.reset(new gpu::Ctx(o.device));
      st.c->f16_exp = o.f16_exp;
      const std::size_t nh = std::max(kk, kn);
      st.c->ha.resize(kk); st.c->hb.resize(nh); st.c->g16.resize(4);  // FP16 copies of X (X'X) and of M
      st.hVi = dalloc<__half>(kk); st.sc = dalloc<float>(3);
      const float one_h[3] = {1.f, 1.f, 1.f};  // sc[2] = 1: the scale of the resident FP16 factors
      ck(cudaMemcpy(st.sc, one_h, sizeof one_h, cudaMemcpyHostToDevice), "upload one");
      st.V = dalloc<float>(kk); st.Vi = dalloc<float>(kk); st.X = dalloc<float>(kk);
      st.Z = dalloc<float>(kc);
      st.M = dalloc<float>(kn); st.W = dalloc<float>(kn);
      st.u = dalloc<float>(std::max(colsum, 1)); st.t = dalloc<float>(kmax);
      int lw = 0;  // potrf workspace of the largest block (it grows with k)
      ck(cusolverDnSpotrf_bufferSize(st.c->solver, CUBLAS_FILL_MODE_LOWER, kmax, st.V, kmax, &lw), "potrf_bufferSize");
      st.lwork = lw;
      st.work = dalloc<float>(std::max(lw, 1));
      wsbytes += 2 * (2 * kk + nh) + 4 * (3 * kk + kc + 2 * kn + std::max(colsum, 1) + kmax + std::max(lw, 1));
    }
    // w, results, info
    woff.resize(B);
    std::size_t nw = 0;
    for (int b = 0; b < B; ++b) { woff[b] = nw; nw += lay[b].k; }
    dw = dalloc<float>(nw);
    for (int j = 0; j < J; ++j) {  // the diagonal components, as w
      if ((int)diag[j].size() != B) throw std::runtime_error("add_terms_gpu: diagonal component without every block");
      std::vector<float> h;
      for (int b = 0; b < B; ++b) {
        if ((int)diag[j][b].size() != lay[b].k) throw std::runtime_error("add_terms_gpu: diagonal component of wrong length");
        h.insert(h.end(), diag[j][b].begin(), diag[j][b].end());
      }
      ddiag.push_back(dalloc<float>(nw));
      ck(cudaMemcpy(ddiag.back(), h.data(), 4 * h.size(), cudaMemcpyHostToDevice), "upload diagonal component");
      wsbytes += 4 * nw;
    }
    dres = dalloc<double>(static_cast<std::size_t>(B) * stride);
    dinfo = dalloc<int>(static_cast<std::size_t>(B));
    wsbytes += 4 * nw + 8 * static_cast<std::size_t>(B) * stride + 4 * static_cast<std::size_t>(B);
    set_w();
    // resident kernels within the budget, largest blocks first; staging for the others
    const double budget = o.gpu_mem_gb * 1073741824.0 - static_cast<double>(wsbytes);
    d16.assign(B, nullptr); d32.assign(B, nullptr); resident.assign(B, 0);
    double used = 0;
    bool any_out = false;
    for (int q = 0; q < B; ++q) {
      const int b = order[q];
      const double by = static_cast<double>(lay[b].bytes());
      if (used + by <= budget) {
        used += by;
        resident[b] = 1;
        d16[b] = dalloc<std::int16_t>(lay[b].n16);
        d32[b] = dalloc<float>(lay[b].n32);
        upload(b, d16[b], d32[b], nullptr);
        ++nres;
      } else {
        any_out = true;
      }
    }
    kbytes = static_cast<std::size_t>(used);
    if (any_out)
      for (auto& st : S) { st.st16 = dalloc<std::int16_t>(stage16); st.st32 = dalloc<float>(stage32); }
    ck(cudaDeviceSynchronize(), "upload");
  }

  ~Impl() {
    for (auto& st : S) {
      for (float* p : {st.V, st.Vi, st.X, st.Z, st.M, st.W, st.u, st.t, st.work, st.sc, st.st32}) if (p) cudaFree(p);
      if (st.st16) cudaFree(st.st16);
      if (st.hVi) cudaFree(st.hVi);
      st.c.reset();
    }
    for (auto p : d16) if (p) cudaFree(p);
    for (auto p : d32) if (p) cudaFree(p);
    if (dw) cudaFree(dw);
    for (auto p : ddiag) if (p) cudaFree(p);
    if (dres) cudaFree(dres);
    if (dinfo) cudaFree(dinfo);
  }

  // block b's kernels into the arenas (stream s, or the default stream when s is null)
  void upload(int b, std::int16_t* q16, float* f32, cudaStream_t s) {
    const AddBlock& bd = blocks[b];
    const BlockLayout& L = lay[b];
    const int k = L.k;
    const std::size_t pk = static_cast<std::size_t>(k) * (k + 1) / 2;
    auto cp = [&](void* dst, const void* src, std::size_t by) {
      if (by) ck(cudaMemcpyAsync(dst, src, by, cudaMemcpyHostToDevice, s), "upload");
    };
    cp(q16 + L.f0q, bd.F0r.q.data(), 2 * pk);
    cp(f32 + L.f0g, bd.F0r.g.data(), 4 * static_cast<std::size_t>(k));
    cp(f32 + L.r, bd.r.data(), 4 * static_cast<std::size_t>(k));
    for (int c = 0; c < K; ++c) {
      if (L.kind[c] == 1) {
        cp(q16 + L.q[c], bd.Fdr[c].q.data(), 2 * pk);
        cp(f32 + L.f[c], bd.Fdr[c].g.data(), 4 * static_cast<std::size_t>(k));
      } else if (L.kind[c] == 2) {
        cp(q16 + L.q[c], hfac[b].data() + L.hoff[c], 2 * static_cast<std::size_t>(k) * L.cols[c]);  // FP16
      }
    }
  }

  void set_w() {
    std::vector<float> h;
    for (int b = 0; b < B; ++b)
      for (int i = 0; i < lay[b].k; ++i) h.push_back(static_cast<float>(blocks[b].w[i]));
    ck(cudaMemcpy(dw, h.data(), 4 * h.size(), cudaMemcpyHostToDevice), "upload w");
  }

  // the device work of block b on stream st (results into dres + b * stride); prof: seconds per stage (synchronised
  // after each stage) when o.profile
  void block(int b, Stream& st, const VectorXd& th, const std::vector<char>* active, std::array<double, NSTAGE>& prof) {
    const BlockLayout& L = lay[b];
    const int k = L.k;
    gpu::Ctx& cx = *st.c;
    const cudaStream_t s = cx.stream;
    using clk = std::chrono::steady_clock;
    auto t_mark = clk::now();
    auto stage = [&](int i) {
      if (!o.profile) return;
      ck(cudaStreamSynchronize(s), "profile sync");
      const auto now = clk::now();
      prof[i] += std::chrono::duration<double>(now - t_mark).count();
      t_mark = now;
    };
    auto on = [&](int x) { return !active || (*active)[x]; };
    const std::int16_t* q16 = d16[b];
    const float* f32 = d32[b];
    if (!resident[b]) {
      upload(b, st.st16, st.st32, s);
      q16 = st.st16; f32 = st.st32;
    }
    const float* r = f32 + L.r;
    const float* w = dw + woff[b];
    double* res = dres + static_cast<std::size_t>(b) * stride;
    double *logdet = res, *quad = res + 1, *tr = res + 2, *tf = res + 2 + np, *I = res + 2 + 2 * np;
    const float one = 1.f, zero = 0.f;
    const int nt = (k + TS - 1) / TS;
    const dim3 tg(nt, nt), tb(TS, TY);
    // V: the dense kernels with v != 0 in one sweep
    DenseList DL;
    DL.q[0] = q16 + L.f0q; DL.g[0] = f32 + L.f0g; DL.a[0] = static_cast<float>(th[0]); DL.n = 1;
    for (int c = 0; c < K; ++c) {
      const float vc = static_cast<float>(th[1 + c]);
      if (vc == 0.f || L.kind[c] != 1) continue;
      DL.q[DL.n] = q16 + L.q[c]; DL.g[DL.n] = f32 + L.f[c]; DL.a[DL.n] = vc; ++DL.n;
    }
    k_build_v<<<tg, tb, 0, s>>>(k, DL, r, st.V);
    // the factor kernels with v != 0 or active (resident FP16, G = fs H); V += v fs^2 H H' straight on the tensor cores
    FacList FL;
    FL.nf = 0; FL.ncol = 0;
    for (int c = 0; c < K; ++c) {
      const float vc = static_cast<float>(th[1 + c]);
      if (L.kind[c] != 2 || (vc == 0.f && !on(1 + c))) continue;
      const int x = FL.nf++;
      FL.h[x] = reinterpret_cast<const __half*>(q16 + L.q[c]); FL.fs[x] = L.fs[c];
      FL.start[x] = FL.ncol; FL.n[x] = L.cols[c];
      FL.tr[x] = tr + 1 + c; FL.tq[x] = tf + 1 + c; FL.par[x] = 1 + c;
      FL.ncol += L.cols[c];
      if (vc != 0.f)
        gpu::gemm16h_async(cx, false, true, k, k, L.cols[c], vc * L.fs[c] * L.fs[c], FL.h[x], st.sc + 2, FL.h[x], st.sc + 2,
                           1.0f, st.V, k);
    }
    const int nc = FL.ncol;
    for (int jd = 0; jd < J; ++jd) {  // diagonal components
      const float tj = static_cast<float>(th[K + 1 + jd]);
      if (tj != 0.f) k_add_diag<<<nblk(k), TPB, 0, s>>>(k, ddiag[jd] + woff[b], tj, st.V);
    }
    stage(0);
    // L, log det
    ck(cusolverDnSpotrf(cx.solver, CUBLAS_FILL_MODE_LOWER, k, st.V, k, st.work, st.lwork, dinfo + b), "potrf");
    k_logdet<<<nblk(k), TPB, 0, s>>>(k, st.V, logdet);
    stage(1);
    // X = L^{-1} (trsm on the identity)
    k_identity<<<tg, tb, 0, s>>>(k, st.X);
    ck(cublasStrsm(cx.blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, k, k, &one, st.V, k,
                   st.X, k), "trsm");
    stage(2);
    // V^{-1} = X'X (one FP16 copy of X); V^{-1} to FP16 once, for V^{-1} G_all and V^{-1} M
    gpu::gemm16_async(cx, true, false, k, k, k, 1.0f, st.X, k, st.X, k, 0.0f, st.Vi, k);
    gpu::to_half_async(cx, st.Vi, k, k, k, st.hVi, st.sc);
    stage(3);
    // a = X w = L^{-1} w, quad = a'a, t = X' a = V^{-1} w (FP32: the likelihood)
    float* a = st.W;  // scratch until the AI
    ck(cublasSgemv(cx.blas, CUBLAS_OP_N, k, k, &one, st.X, k, w, 1, &zero, a, 1), "gemv");
    k_dot<<<nblk(k), TPB, 0, s>>>(k, a, a, quad);
    ck(cublasSgemv(cx.blas, CUBLAS_OP_T, k, k, &one, st.X, k, a, 1, &zero, st.t, 1), "gemv");
    stage(4);
    // M = [C_x t], zero for the parameters not computed; dense kernels (F_0 and the active dense annotations): one read
    // of each gives tr, t'F t and F t
    ck(cudaMemsetAsync(st.M, 0, 4 * static_cast<std::size_t>(k) * np, s), "zero M");
    {
      TraceList TL;
      TL.n = 0;
      auto flush = [&]() { if (TL.n) k_traces_ft<<<tg, tb, 0, s>>>(k, TL, r, st.Vi, st.t); TL.n = 0; };
      auto add = [&](int x, const std::int16_t* q, const float* g) {
        TL.q[TL.n] = q; TL.g[TL.n] = g; TL.tr[TL.n] = tr + x; TL.tq[TL.n] = tf + x;
        TL.y[TL.n] = st.M + static_cast<std::size_t>(x) * k;
        if (++TL.n == MAXT) flush();
      };
      add(0, q16 + L.f0q, f32 + L.f0g);
      for (int c = 0; c < K; ++c) if (L.kind[c] == 1 && on(1 + c)) add(1 + c, q16 + L.q[c], f32 + L.f[c]);
      flush();
    }
    stage(5);
    // factor kernels: Z = V^{-1} H per kernel (FP16 V^{-1} and resident H); per column tr, u = G't, |u|^2; F t = G u
    if (nc > 0) {
      for (int x = 0; x < FL.nf; ++x)
        gpu::gemm16h_async(cx, false, false, k, FL.n[x], k, 1.0f, st.hVi, st.sc, FL.h[x], st.sc + 2, 0.0f,
                           st.Z + static_cast<std::size_t>(FL.start[x]) * k, k);
      k_fac_cols<<<nc, TPB, 0, s>>>(k, FL, st.Z, st.t, st.u);
      k_fac_ft<<<nblk(k), TPB, 0, s>>>(k, FL, st.u, st.M);
    }
    stage(6);
    // diagonal components: tr(V^{-1} D) = sum_l (V^{-1})_ll D_l, D t into M; then AI = M' V^{-1} M / 2
    for (int jd = 0; jd < J; ++jd) {
      const int x = K + 1 + jd;
      if (!on(x)) continue;
      float* y = st.M + static_cast<std::size_t>(x) * k;
      const float* D = ddiag[jd] + woff[b];
      k_diag_trace<<<nblk(k), TPB, 0, s>>>(k, st.Vi, D, tr + x);
      k_diag_mul<<<nblk(k), TPB, 0, s>>>(k, D, st.t, y);
      k_dot<<<nblk(k), TPB, 0, s>>>(k, st.t, y, tf + x);
    }
    gpu::to_half_async(cx, st.M, k, np, k, cx.hb.p, st.sc + 1);
    gpu::gemm16h_async(cx, false, false, k, np, k, 1.0f, st.hVi, st.sc, cx.hb.p, st.sc + 1, 0.0f, st.W, k);
    k_gram<<<dim3(np, np), TPB, 0, s>>>(k, np, st.M, st.W, I);
    ck(cudaGetLastError(), "kernel launch");
    stage(7);
  }

  void pass(const VectorXd& th, const std::vector<char>* active, std::vector<detail::AddTerms>& out) {
    const cudaStream_t s0 = S[0].c->stream;
    ck(cudaMemsetAsync(dres, 0, 8 * static_cast<std::size_t>(B) * stride, s0), "zero results");
    ck(cudaMemsetAsync(dinfo, 0, 4 * static_cast<std::size_t>(B), s0), "zero info");
    ck(cudaStreamSynchronize(s0), "zero");
    // one host thread per stream, each walking its share of the largest-first list on its own stream and handles
    // (cuSOLVER may block the calling thread on its stream)
    const int ns = static_cast<int>(S.size());
    std::vector<std::string> err(ns);
    std::vector<std::array<double, NSTAGE>> prof(ns);
    for (auto& p : prof) p.fill(0.0);
    const auto t_pass = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(ns)
    {
      const int s = omp_get_thread_num();
      try {
        ck(cudaSetDevice(o.device), "cudaSetDevice");
        for (int q = s; q < B; q += ns) block(order[q], S[s], th, active, prof[s]);
      } catch (const std::exception& e) {
        err[s] = e.what();
      }
    }
    for (const std::string& e : err) if (!e.empty()) throw std::runtime_error(e);
    ck(cudaDeviceSynchronize(), "pass");
    const auto t_dev = std::chrono::steady_clock::now();
    std::vector<double> h(static_cast<std::size_t>(B) * stride);
    std::vector<int> info(static_cast<std::size_t>(B));
    ck(cudaMemcpy(h.data(), dres, 8 * h.size(), cudaMemcpyDeviceToHost), "download");
    ck(cudaMemcpy(info.data(), dinfo, 4 * info.size(), cudaMemcpyDeviceToHost), "download info");
    out.resize(B);
    for (int b = 0; b < B; ++b) {
      detail::AddTerms& r = out[b];
      const double* x = h.data() + static_cast<std::size_t>(b) * stride;
      r.sc = VectorXd::Zero(np);
      r.I = MatrixXd::Zero(np, np);
      r.t_fac = r.t_all = 0;
      if (info[b] != 0) { r.ll = -std::numeric_limits<double>::infinity(); continue; }
      r.ll = -0.5 * (x[0] + x[1]);
      for (int i = 0; i < np; ++i) r.sc[i] = -0.5 * (x[2 + i] - x[2 + np + i]);
      for (int i = 0; i < np; ++i) for (int j = 0; j < np; ++j) r.I(i, j) = x[2 + 2 * np + i * np + j];
    }
    if (o.profile) {
      std::array<double, NSTAGE> tot;
      tot.fill(0.0);
      for (const auto& p : prof) for (int i = 0; i < NSTAGE; ++i) tot[i] += p[i];
      const auto t_end = std::chrono::steady_clock::now();
      tot[NSTAGE - 1] = std::chrono::duration<double>(t_end - t_dev).count();
      double sum = 0;
      for (double v : tot) sum += v;
      std::cerr << "pass profile (" << ns << " streams; seconds summed over streams, synchronised per stage): wall "
                << std::chrono::duration<double>(t_end - t_pass).count() << " s;";
      for (int i = 0; i < NSTAGE; ++i) std::cerr << " " << STAGE[i] << " " << tot[i] << " (" << 100.0 * tot[i] / sum << "%)";
      std::cerr << "\n";
    }
  }
};

AddTermsGpu::AddTermsGpu(const std::vector<AddBlock>& blocks, int K, const DiagComponents& diag, const GpuPassOpts& o)
    : p_(new Impl(blocks, K, diag, o)) {}
int AddTermsGpu::n_params() const { return p_->np; }
AddTermsGpu::~AddTermsGpu() = default;
void AddTermsGpu::set_w(const std::vector<AddBlock>&) { p_->set_w(); }
void AddTermsGpu::set_diag(int j, const std::vector<std::vector<float>>& d) {
  Impl& q = *p_;
  if (j < 0 || j >= q.J) throw std::runtime_error("add_terms_gpu: set_diag of a component that does not exist");
  if ((int)d.size() != q.B) throw std::runtime_error("add_terms_gpu: set_diag without every block");
  std::vector<float> h;
  for (int b = 0; b < q.B; ++b) {
    if ((int)d[b].size() != q.lay[b].k) throw std::runtime_error("add_terms_gpu: set_diag of wrong length");
    h.insert(h.end(), d[b].begin(), d[b].end());
  }
  ck(cudaMemcpy(q.ddiag[j], h.data(), 4 * h.size(), cudaMemcpyHostToDevice), "upload diagonal component");
}
void AddTermsGpu::pass(const VectorXd& th, const std::vector<char>* active, std::vector<detail::AddTerms>& out) {
  p_->pass(th, active, out);
}
int AddTermsGpu::n_resident() const { return p_->nres; }
double AddTermsGpu::kernel_gb() const { return p_->kbytes / 1073741824.0; }
double AddTermsGpu::workspace_gb() const { return p_->wsbytes / 1073741824.0; }

}  // namespace gcorreml
