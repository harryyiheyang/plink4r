// Bottom layer (GPU): device buffers, library handles and the dense kernels every GPU path builds on.
// Precision [PI's call: "全部用你说的FP16计算，FP32累加"]: matrix products take FP16 inputs and accumulate
// in FP32 on the tensor cores (gemm16); the Cholesky factorization and the triangular solves are FP32.
// FP16 inputs are scaled by a power of two per matrix (largest |entry| -> 2^f16_exp) so that neither
// overflow nor underflow occurs; the scale is undone in alpha.
#ifndef GCORREML_GPU_CORE_CUH
#define GCORREML_GPU_CORE_CUH

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace gcorreml {
namespace gpu {

void check_cuda(cudaError_t e, const char* what);
void check_blas(cublasStatus_t e, const char* what);
void check_solver(cusolverStatus_t e, const char* what);

template <typename T>
struct Buf {
  T* p = nullptr;
  std::size_t n = 0;
  Buf() = default;
  explicit Buf(std::size_t n_) { resize(n_); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  Buf(Buf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
  Buf& operator=(Buf&& o) noexcept { release(); p = o.p; n = o.n; o.p = nullptr; o.n = 0; return *this; }
  ~Buf() { release(); }
  // grows only: a buffer used as scratch keeps its largest size
  void resize(std::size_t n_) {
    if (n_ <= n) return;
    release();
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&p), sizeof(T) * n_), "cudaMalloc");
    n = n_;
  }
  void release() {
    if (p) cudaFree(p);
    p = nullptr;
    n = 0;
  }
};

struct Ctx {
  cublasHandle_t blas = nullptr;
  cusolverDnHandle_t solver = nullptr;
  cudaStream_t stream = nullptr;
  int f16_exp = 14;        // FP16 inputs scaled so that the largest |entry| is about 2^f16_exp
  Buf<__half> ha, hb;      // FP16 copies of the gemm16 inputs
  Buf<float> work;         // cuSOLVER workspace
  Buf<int> info;
  Buf<float> g16;          // gemm16_async: the two scales; gemm16h_async: alpha and beta (device)
  explicit Ctx(int device = 0);
  ~Ctx();
  Ctx(const Ctx&) = delete;
  Ctx& operator=(const Ctx&) = delete;
  void sync();
};

// Largest |entry| of a column-major rows x cols block with leading dimension ld.
float amax(Ctx& c, const float* A, int rows, int cols, int ld);

// C = alpha op(A) op(B) + beta C; op(A) m x k, op(B) k x n; FP16 inputs, FP32 accumulation.
void gemm16(Ctx& c, bool ta, bool tb, int m, int n, int k, float alpha, const float* A, int lda,
            const float* B, int ldb, float beta, float* C, int ldc);

// gemm16 without a host synchronisation (for many products per stream in flight): the same power-of-two scaling rule
// (largest |entry| -> 2^f16_exp per matrix), computed on the device; alpha and beta are passed to cuBLAS by device
// pointer for this call only (the handle's pointer mode is restored). A and B the same matrix: one FP16 copy.
void gemm16_async(Ctx& c, bool ta, bool tb, int m, int n, int k, float alpha, const float* A, int lda,
                  const float* B, int ldb, float beta, float* C, int ldc);
// its two parts, for an FP16 copy used in several products: H (rows x cols, ld rows) = A scaled, the scale into *s
// (device); then C = alpha op(A) op(B) + beta C from such copies and their scales.
void to_half_async(Ctx& c, const float* A, int rows, int cols, int ld, __half* H, float* s);
void gemm16h_async(Ctx& c, bool ta, bool tb, int m, int n, int k, float alpha, const __half* A, const float* sa,
                   const __half* B, const float* sb, float beta, float* C, int ldc);

// The same in FP32 throughout (thin products, e.g. solves with a few right-hand sides).
void gemm32(Ctx& c, bool ta, bool tb, int m, int n, int k, float alpha, const float* A, int lda,
            const float* B, int ldb, float beta, float* C, int ldc);

// In place lower Cholesky factor of the n x n FP32 matrix A (lower triangle used); false when not PD.
bool potrf(Ctx& c, int n, float* A, int lda);

// B <- B L^{-T} (B m x n, L n x n lower).
void trsm_right_lt(Ctx& c, int m, int n, const float* L, int ldl, float* B, int ldb);
// B <- B L^{-1} (B m x n, L n x n lower).
void trsm_right_ln(Ctx& c, int m, int n, const float* L, int ldl, float* B, int ldb);
// B <- L^{-1} B or L^{-T} B (L m x m lower, B m x n).
void trsm_left(Ctx& c, bool trans, int m, int n, const float* L, int ldl, float* B, int ldb);

// Element kernels.
void add_diag(Ctx& c, int n, float* A, int lda, const float* v, float gamma);   // A_ii += gamma v_i
void add_scalar_diag(Ctx& c, int n, float* A, int lda, float eps);              // A_ii += eps
double diag_sum(Ctx& c, int n, const float* A, int lda);                        // sum_i A_ii
void set_identity(Ctx& c, int n, float* A, int lda);
void copy2d(Ctx& c, int rows, int cols, const float* A, int lda, float* B, int ldb);
void symmetrize_lower(Ctx& c, int n, float* A, int lda);                       // A <- (A + A')/2 from both triangles
double sum_log_diag(Ctx& c, int n, const float* A, int lda);                   // sum_i log A_ii, double
double dot_diag(Ctx& c, int n, const float* A, int lda, const float* v);       // sum_i A_ii v_i, double

}  // namespace gpu
}  // namespace gcorreml
#endif
