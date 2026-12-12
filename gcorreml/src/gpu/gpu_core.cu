// Bottom layer (GPU): see gpu_core.cuh.
#include <algorithm>
#include <cmath>
#include <vector>
#include "gpu_core.cuh"

namespace gcorreml {
namespace gpu {

void check_cuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check_blas(cublasStatus_t e, const char* what) {
  if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string((int)e));
}
void check_solver(cusolverStatus_t e, const char* what) {
  if (e != CUSOLVER_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + ": cuSOLVER status " + std::to_string((int)e));
}

Ctx::Ctx(int device) {
  check_cuda(cudaSetDevice(device), "cudaSetDevice");
  check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");
  check_blas(cublasCreate(&blas), "cublasCreate");
  check_blas(cublasSetStream(blas, stream), "cublasSetStream");
  check_solver(cusolverDnCreate(&solver), "cusolverDnCreate");
  check_solver(cusolverDnSetStream(solver, stream), "cusolverDnSetStream");
  info.resize(1);
}
Ctx::~Ctx() {
  if (solver) cusolverDnDestroy(solver);
  if (blas) cublasDestroy(blas);
  if (stream) cudaStreamDestroy(stream);
}
void Ctx::sync() { check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize"); }

namespace {

constexpr int TPB = 256;
inline int nblk(std::size_t n) { return static_cast<int>(std::min<std::size_t>((n + TPB - 1) / TPB, 65535 * 8)); }

__global__ void k_amax(const float* A, int rows, int cols, int ld, float* out) {
  __shared__ float sh[TPB];
  float m = 0.f;
  const std::size_t n = static_cast<std::size_t>(rows) * cols;
  for (std::size_t t = blockIdx.x * (std::size_t)blockDim.x + threadIdx.x; t < n; t += (std::size_t)gridDim.x * blockDim.x) {
    const int i = static_cast<int>(t % rows), j = static_cast<int>(t / rows);
    m = fmaxf(m, fabsf(A[i + (std::size_t)j * ld]));
  }
  sh[threadIdx.x] = m;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicMax(reinterpret_cast<int*>(out), __float_as_int(sh[0]));  // values >= 0
}

__global__ void k_to_half(const float* A, int rows, int cols, int ld, float s, __half* H) {
  const std::size_t n = static_cast<std::size_t>(rows) * cols;
  for (std::size_t t = blockIdx.x * (std::size_t)blockDim.x + threadIdx.x; t < n; t += (std::size_t)gridDim.x * blockDim.x) {
    const int i = static_cast<int>(t % rows), j = static_cast<int>(t / rows);
    H[t] = __float2half_rn(A[i + (std::size_t)j * ld] * s);
  }
}

// FP16 copy with the scale read on the device
__global__ void k_to_half_dev(const float* A, int rows, int cols, int ld, const float* s, __half* H) {
  const std::size_t n = static_cast<std::size_t>(rows) * cols;
  const float sc = *s;
  for (std::size_t t = blockIdx.x * (std::size_t)blockDim.x + threadIdx.x; t < n; t += (std::size_t)gridDim.x * blockDim.x) {
    const int i = static_cast<int>(t % rows), j = static_cast<int>(t / rows);
    H[t] = __float2half_rn(A[i + (std::size_t)j * ld] * sc);
  }
}
// *s: the amax of a matrix -> its scale (as scale_for)
__global__ void k_scale_of(float* s, int e) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const float mx = *s;
  *s = mx > 0 ? ldexpf(1.0f, e - static_cast<int>(ceilf(log2f(mx)))) : 1.0f;
}
// g[0] = alpha / (sa sb), g[1] = beta
__global__ void k_alpha(const float* sa, const float* sb, float alpha, float beta, float* g) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  g[0] = alpha / (*sa * *sb);
  g[1] = beta;
}

__global__ void k_add_diag(int n, float* A, int lda, const float* v, float g) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) A[i + (std::size_t)i * lda] += g * v[i];
}
__global__ void k_add_scalar_diag(int n, float* A, int lda, float e) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) A[i + (std::size_t)i * lda] += e;
}
__global__ void k_set_identity(int n, float* A, int lda) {
  const std::size_t N = (std::size_t)n * n;
  for (std::size_t t = blockIdx.x * (std::size_t)blockDim.x + threadIdx.x; t < N; t += (std::size_t)gridDim.x * blockDim.x) {
    const int i = static_cast<int>(t % n), j = static_cast<int>(t / n);
    A[i + (std::size_t)j * lda] = (i == j) ? 1.f : 0.f;
  }
}
__global__ void k_copy2d(int rows, int cols, const float* A, int lda, float* B, int ldb) {
  const std::size_t N = (std::size_t)rows * cols;
  for (std::size_t t = blockIdx.x * (std::size_t)blockDim.x + threadIdx.x; t < N; t += (std::size_t)gridDim.x * blockDim.x) {
    const int i = static_cast<int>(t % rows), j = static_cast<int>(t / rows);
    B[i + (std::size_t)j * ldb] = A[i + (std::size_t)j * lda];
  }
}
__global__ void k_symmetrize(int n, float* A, int lda) {
  const std::size_t N = (std::size_t)n * n;
  for (std::size_t t = blockIdx.x * (std::size_t)blockDim.x + threadIdx.x; t < N; t += (std::size_t)gridDim.x * blockDim.x) {
    const int i = static_cast<int>(t % n), j = static_cast<int>(t / n);
    if (i > j) {
      const float v = 0.5f * (A[i + (std::size_t)j * lda] + A[j + (std::size_t)i * lda]);
      A[i + (std::size_t)j * lda] = v;
      A[j + (std::size_t)i * lda] = v;
    }
  }
}
__global__ void k_diag(int n, const float* A, int lda, float* d) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) d[i] = A[i + (std::size_t)i * lda];
}

float scale_for(float mx, int e) { return mx > 0 ? std::ldexp(1.0f, e - static_cast<int>(std::ceil(std::log2(mx)))) : 1.0f; }

}  // namespace

float amax(Ctx& c, const float* A, int rows, int cols, int ld) {
  Buf<float> out(1);
  check_cuda(cudaMemsetAsync(out.p, 0, sizeof(float), c.stream), "memset");
  k_amax<<<nblk((std::size_t)rows * cols), TPB, 0, c.stream>>>(A, rows, cols, ld, out.p);
  float h = 0;
  check_cuda(cudaMemcpyAsync(&h, out.p, sizeof(float), cudaMemcpyDeviceToHost, c.stream), "memcpy");
  c.sync();
  return h;
}

void gemm16(Ctx& c, bool ta, bool tb, int m, int n, int k, float alpha, const float* A, int lda,
            const float* B, int ldb, float beta, float* C, int ldc) {
  if (m == 0 || n == 0) return;
  const int ar = ta ? k : m, ac = ta ? m : k, br = tb ? n : k, bc = tb ? k : n;
  if (k == 0) throw std::runtime_error("gemm16: inner dimension 0");
  const float sa = scale_for(amax(c, A, ar, ac, lda), c.f16_exp);
  const float sb = scale_for(amax(c, B, br, bc, ldb), c.f16_exp);
  c.ha.resize((std::size_t)ar * ac);
  c.hb.resize((std::size_t)br * bc);
  k_to_half<<<nblk((std::size_t)ar * ac), TPB, 0, c.stream>>>(A, ar, ac, lda, sa, c.ha.p);
  k_to_half<<<nblk((std::size_t)br * bc), TPB, 0, c.stream>>>(B, br, bc, ldb, sb, c.hb.p);
  const float al = alpha / (sa * sb);
  check_blas(cublasGemmEx(c.blas, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &al,
                          c.ha.p, CUDA_R_16F, ar, c.hb.p, CUDA_R_16F, br, &beta, C, CUDA_R_32F, ldc,
                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
             "cublasGemmEx");
}

void to_half_async(Ctx& c, const float* A, int rows, int cols, int ld, __half* H, float* s) {
  if (rows == 0 || cols == 0) return;
  const std::size_t n = (std::size_t)rows * cols;
  check_cuda(cudaMemsetAsync(s, 0, sizeof(float), c.stream), "memset");
  k_amax<<<nblk(n), TPB, 0, c.stream>>>(A, rows, cols, ld, s);
  k_scale_of<<<1, 1, 0, c.stream>>>(s, c.f16_exp);
  k_to_half_dev<<<nblk(n), TPB, 0, c.stream>>>(A, rows, cols, ld, s, H);
}

void gemm16h_async(Ctx& c, bool ta, bool tb, int m, int n, int k, float alpha, const __half* A, const float* sa,
                   const __half* B, const float* sb, float beta, float* C, int ldc) {
  if (m == 0 || n == 0) return;
  if (k == 0) throw std::runtime_error("gemm16h_async: inner dimension 0");
  c.g16.resize(4);
  k_alpha<<<1, 1, 0, c.stream>>>(sa, sb, alpha, beta, c.g16.p + 2);
  check_blas(cublasSetPointerMode(c.blas, CUBLAS_POINTER_MODE_DEVICE), "pointer mode");
  const cublasStatus_t st = cublasGemmEx(c.blas, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k,
                                         c.g16.p + 2, A, CUDA_R_16F, ta ? k : m, B, CUDA_R_16F, tb ? n : k, c.g16.p + 3, C,
                                         CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  check_blas(cublasSetPointerMode(c.blas, CUBLAS_POINTER_MODE_HOST), "pointer mode");
  check_blas(st, "cublasGemmEx");
}

void gemm16_async(Ctx& c, bool ta, bool tb, int m, int n, int k, float alpha, const float* A, int lda,
                  const float* B, int ldb, float beta, float* C, int ldc) {
  if (m == 0 || n == 0) return;
  const int ar = ta ? k : m, ac = ta ? m : k, br = tb ? n : k, bc = tb ? k : n;
  c.g16.resize(4);
  c.ha.resize((std::size_t)ar * ac);
  to_half_async(c, A, ar, ac, lda, c.ha.p, c.g16.p);
  const bool same = A == B && lda == ldb && ar == br && ac == bc;  // e.g. X'X: one FP16 copy
  if (!same) {
    c.hb.resize((std::size_t)br * bc);
    to_half_async(c, B, br, bc, ldb, c.hb.p, c.g16.p + 1);
  }
  gemm16h_async(c, ta, tb, m, n, k, alpha, c.ha.p, c.g16.p, same ? c.ha.p : c.hb.p, same ? c.g16.p : c.g16.p + 1, beta, C,
                ldc);
}

void gemm32(Ctx& c, bool ta, bool tb, int m, int n, int k, float alpha, const float* A, int lda,
            const float* B, int ldb, float beta, float* C, int ldc) {
  if (m == 0 || n == 0) return;
  check_blas(cublasSgemm(c.blas, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &alpha, A, lda,
                         B, ldb, &beta, C, ldc),
             "cublasSgemm");
}

bool potrf(Ctx& c, int n, float* A, int lda) {
  int lw = 0;
  check_solver(cusolverDnSpotrf_bufferSize(c.solver, CUBLAS_FILL_MODE_LOWER, n, A, lda, &lw), "potrf_bufferSize");
  c.work.resize(std::max(lw, 1));
  check_solver(cusolverDnSpotrf(c.solver, CUBLAS_FILL_MODE_LOWER, n, A, lda, c.work.p, lw, c.info.p), "potrf");
  int h = 0;
  check_cuda(cudaMemcpyAsync(&h, c.info.p, sizeof(int), cudaMemcpyDeviceToHost, c.stream), "memcpy");
  c.sync();
  return h == 0;
}

void trsm_right_lt(Ctx& c, int m, int n, const float* L, int ldl, float* B, int ldb) {
  if (m == 0 || n == 0) return;
  const float one = 1.f;
  check_blas(cublasStrsm(c.blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, m, n,
                         &one, L, ldl, B, ldb),
             "trsm_right_lt");
}
void trsm_right_ln(Ctx& c, int m, int n, const float* L, int ldl, float* B, int ldb) {
  if (m == 0 || n == 0) return;
  const float one = 1.f;
  check_blas(cublasStrsm(c.blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, m, n,
                         &one, L, ldl, B, ldb),
             "trsm_right_ln");
}
void trsm_left(Ctx& c, bool trans, int m, int n, const float* L, int ldl, float* B, int ldb) {
  if (m == 0 || n == 0) return;
  const float one = 1.f;
  check_blas(cublasStrsm(c.blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, trans ? CUBLAS_OP_T : CUBLAS_OP_N,
                         CUBLAS_DIAG_NON_UNIT, m, n, &one, L, ldl, B, ldb),
             "trsm_left");
}

void add_diag(Ctx& c, int n, float* A, int lda, const float* v, float gamma) {
  k_add_diag<<<nblk(n), TPB, 0, c.stream>>>(n, A, lda, v, gamma);
}
void add_scalar_diag(Ctx& c, int n, float* A, int lda, float eps) {
  k_add_scalar_diag<<<nblk(n), TPB, 0, c.stream>>>(n, A, lda, eps);
}
double diag_sum(Ctx& c, int n, const float* A, int lda) {
  Buf<float> d(n);
  k_diag<<<nblk(n), TPB, 0, c.stream>>>(n, A, lda, d.p);
  std::vector<float> h(n);
  check_cuda(cudaMemcpyAsync(h.data(), d.p, sizeof(float) * n, cudaMemcpyDeviceToHost, c.stream), "memcpy");
  c.sync();
  double s = 0;
  for (float x : h) s += x;
  return s;
}
void set_identity(Ctx& c, int n, float* A, int lda) {
  k_set_identity<<<nblk((std::size_t)n * n), TPB, 0, c.stream>>>(n, A, lda);
}
void copy2d(Ctx& c, int rows, int cols, const float* A, int lda, float* B, int ldb) {
  k_copy2d<<<nblk((std::size_t)rows * cols), TPB, 0, c.stream>>>(rows, cols, A, lda, B, ldb);
}
void symmetrize_lower(Ctx& c, int n, float* A, int lda) {
  k_symmetrize<<<nblk((std::size_t)n * n), TPB, 0, c.stream>>>(n, A, lda);
}
double sum_log_diag(Ctx& c, int n, const float* A, int lda) {
  Buf<float> d(n);
  k_diag<<<nblk(n), TPB, 0, c.stream>>>(n, A, lda, d.p);
  std::vector<float> h(n);
  check_cuda(cudaMemcpyAsync(h.data(), d.p, sizeof(float) * n, cudaMemcpyDeviceToHost, c.stream), "memcpy");
  c.sync();
  double s = 0;
  for (float x : h) s += std::log(static_cast<double>(x));
  return s;
}
double dot_diag(Ctx& c, int n, const float* A, int lda, const float* v) {
  Buf<float> d(n);
  k_diag<<<nblk(n), TPB, 0, c.stream>>>(n, A, lda, d.p);
  std::vector<float> h(n), hv(n);
  check_cuda(cudaMemcpyAsync(h.data(), d.p, sizeof(float) * n, cudaMemcpyDeviceToHost, c.stream), "memcpy");
  check_cuda(cudaMemcpyAsync(hv.data(), v, sizeof(float) * n, cudaMemcpyDeviceToHost, c.stream), "memcpy");
  c.sync();
  double s = 0;
  for (int i = 0; i < n; ++i) s += static_cast<double>(h[i]) * hv[i];
  return s;
}

}  // namespace gpu
}  // namespace gcorreml
