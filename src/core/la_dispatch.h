// Run-time choice of the SIMD kernels in la_kernel.cpp (dense linear algebra and the LD plane dot; compiled for
// generic, AVX2+FMA, AVX-512 and AVX-512 VNNI by src/Makevars). la() returns the best table the CPU supports, chosen once per
// process; PLINK4R_SIMD=avx512vnni|avx512|avx2|scalar caps the choice. This is the package's only SIMD dispatch.
#ifndef PLINK4R_LA_DISPATCH_H
#define PLINK4R_LA_DISPATCH_H

#include <cstdint>
#include <cstdlib>
#include <string>

namespace plink4r {

constexpr int kIgemmPad = 32;  // columns igemm_tn may read past M and N (above every ISA's tile width less one)

struct LaFns {
  int (*build_C)(const float* U, int ld_m, int k, const float* lambda, double delta, const int* rows, int nrows,
                 float* C, int threads, char* err);
  // route D of a window over >= 2 blocks (la_kernel.cpp: build_C_chainD): C = I - delta (R + delta I)^{-1} from a dense R
  // (m x m, column-major; overwritten: delta is added to its diagonal)
  int (*build_C_chainD)(float* R, int m, double delta, float* C, int threads, char* err);
  // route L of a window over nb >= 2 blocks in its K = sum k latents (la_kernel.cpp: build_C_chainL): Q[t] the int16 of U_t
  // on its n[t] working rows (k[t] x n[t] row-major), d[t] = scale sqrt(lambda) (k[t]), H[t] = H_{t,t+1} (k[t] x k[t+1],
  // column-major). Returns 0, or 1 on error (also when M is not positive definite). nullptr without SSE2.
  int (*build_C_chainL)(int nb, const int* k, const int* n, const std::int16_t* const* Q, const float* const* d,
                        const double* const* H, double delta, float* C, int threads, char* err);
  void (*sgemm_nn)(const float* A, int M, int K, int lda, const float* B, int N, int ldb, float* Out, int ldo);
  int (*sumstat_block)(const float* U, int m, int k, const float* lambda, const int* typed, int nt, const float* z,
                       const int* miss, int nm, float delta, float* zout, float* info, char* err);
  // flip check of one block (la_kernel.cpp: flip_block); returns the number of typed SNPs dropped, -1 on error
  int (*flip_block)(const float* U, int m, int k, const float* lambda, const int* typed, int nt, const float* z,
                    float delta, float t_min, float z_min, int max_drop, int* order, float* zhat, float* t, char* err);
  // conditional weights of one block (la_kernel.cpp: cond_weight_block); doubles, column-major; returns the method
  int (*cond_weight_block)(const float* U, int m, int k, const float* lambda, const int* obs, int no, const int* miss,
                           int nm, const double* B, const double* Bk, int q, double delta, int slice, double* dout,
                           double* lost, double* lost0, double* total, char* err);
  // sum_l col[l] * (het_l + 2 hom_l) over one person's bit-planes (nbyte even: rows padded to 16 with zeros)
  float (*plane_dot)(const float* col, const unsigned char* het, const unsigned char* hom, int nbyte);
  // Out (M x N, ldo) = A' B (beta = 0) or Out += A' B (beta = 1); A is K x M (lda), B is K x N (ldb), column-major
  // doubles, one serial call (the association stream runs one per thread).
  void (*dgemm_tn)(const double* A, int K, int M, int lda, const double* B, int N, int ldb, double* Out, int ldo,
                   int beta);
  // Exact products of small integers (la_kernel.cpp): a column of K values (|value| <= 127) is held as
  // ceil(K / igemm_rpw) int32 words of igemm_rpw values each (int8 quads with AVX-512 VNNI, int16 pairs
  // otherwise), a buffer
  // row-major over the columns (word (w, m) at X[w * ld + m]). igemm_pack writes the words of nj columns of rows
  // values (V: column t at V + t * ldv) into X; igemm_tn: Out (M x N, ldo) = A' B over KW word rows, one serial
  // call. The caller bounds K * 255 * max|B| below 2^31; A and B must be readable kIgemmPad columns past M and N
  // (the values there are not used).
  void (*igemm_pack)(const std::int16_t* V, int ldv, int nj, int rows, std::int32_t* X, int ld);
  void (*igemm_tn)(const std::int32_t* A, int KW, int M, int lda, const std::int32_t* B, int N, int ldb,
                   std::int32_t* Out, int ldo);
  int igemm_rpw;
  // Sum of the D nonzero fractions of the two sides above which the integer grid kernel (igemm_tn) beats popcounts
  // plus the sparse D terms (geno_prod.cpp: grid_pays), for X'X and for A'B; measured per instruction set (la_kernel.cpp).
  double igemm_frac_xtx, igemm_frac_xty;
  // The inner loops of the SBayesRC sampler (sbayesrc_kernel.h); sb_lanes: chains per instruction.
  void (*sb_anno_eta)(const std::int16_t* x, const float* A, int n_anno, int nc, float* out);
  void (*sb_anno_add)(const std::int16_t* x, int n_anno, const double* l, int nl, double* acc);
  void (*sb_floats)(const std::int16_t* q, float* qf, int n);
  void (*sb_scale)(const float* qf, const float* c2, float* cq, int n);
  void (*sb_dot)(const float* qf, const float* W, int k, float* out);
  void (*sb_update)(const float* cq, float* W, int i0, int i1, const float* D);
  int sb_lanes;
  const char* isa;
};

}  // namespace plink4r

extern const plink4r::LaFns plink4r_la_generic;
#if defined(PLINK4R_LA_X86)
extern const plink4r::LaFns plink4r_la_avx2;
extern const plink4r::LaFns plink4r_la_avx512;
extern const plink4r::LaFns plink4r_la_avx512vnni;
#endif

namespace plink4r {

inline const LaFns& pick_la() {
  const char* env = std::getenv("PLINK4R_SIMD");
  const std::string want = env ? env : "";
#if defined(PLINK4R_LA_X86) && (defined(__GNUC__) || defined(__clang__))
  __builtin_cpu_init();
  const bool a512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
                    __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512bw");
  const bool vnni = a512 && __builtin_cpu_supports("avx512vnni");
  const bool a2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  if (vnni && (want.empty() || want == "avx512vnni")) return plink4r_la_avx512vnni;
  if (a512 && (want.empty() || want == "avx512vnni" || want == "avx512")) return plink4r_la_avx512;
  if (a2 && (want.empty() || want == "avx512vnni" || want == "avx512" || want == "avx2")) return plink4r_la_avx2;
#endif
  return plink4r_la_generic;
}
inline const LaFns& la() { static const LaFns& t = pick_la(); return t; }

// The table whose sb_dot / sb_update serve n chains: up to 8 chains take the 8-lane kernels also on AVX-512, where half of a
// 16-lane residual would be empty lanes to load. Same results.
inline const LaFns& la_lanes(int n) {
#if defined(PLINK4R_LA_X86)
  if (n <= 8 && la().sb_lanes > 8) return plink4r_la_avx2;
#endif
  return la();
}

}  // namespace plink4r
#endif
