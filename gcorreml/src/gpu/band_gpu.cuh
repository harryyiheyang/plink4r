// Basic functions (GPU): block-banded symmetric matrices of block bandwidth 2 on the device, the same
// storage as band_chol.hpp (D[i] = A(i,i), L1[i] = A(i+1,i), L2[i] = A(i+2,i)), in FP32, and their
// Cholesky factor, log-determinant, solves and the trace of the selected inverse against a diagonal.
// Large block products use gemm16 (FP16 inputs, FP32 accumulation); thin products of the solves use
// gemm32 [my call: a few right-hand sides, no gain from FP16]; potrf and the triangular solves are FP32.
#ifndef GCORREML_BAND_GPU_CUH
#define GCORREML_BAND_GPU_CUH

#include <vector>
#include "../band16.hpp"
#include "gpu_core.cuh"

namespace gcorreml {
namespace gpu {

struct BandGpu {
  std::vector<int> k, off;
  std::vector<Buf<float>> D, L1, L2;
  int n() const { return static_cast<int>(k.size()); }
  int dim() const { return off.back(); }
  void shape(const std::vector<int>& ks);                  // allocate (contents undefined)
  void upload(Ctx& c, const Factor16& F);                    // Omega = Phi' Phi from the host FP16 factor (formed on the device)
  void copy_from(Ctx& c, const BandGpu& A);                  // device copy, same shape
  BandMat download(Ctx& c) const;                            // device -> host FP32 (checks)
};

// A -> its lower Cholesky factor (in place); false when A is not positive definite.
bool band_chol(Ctx& c, BandGpu& A);
// log det A from its factor (double sum).
double band_logdet(Ctx& c, const BandGpu& L);
// X <- A^{-1} X, X device dim x r column-major (ld = dim).
void band_solve(Ctx& c, const BandGpu& L, float* X, int r);
// sum_i diag((A^{-1})_ii) . v_i from the factor, v device (dim), by the block Takahashi recursion;
// the band of A^{-1} is kept only as far as the recursion needs it.
double band_selinv_trace(Ctx& c, const BandGpu& L, const float* v);

}  // namespace gpu
}  // namespace gcorreml
#endif
