// Bottom layer (GPU): the gradient and second-order terms of the single-trait Gaussian model over all blocks on one
// device, for a list of variance components [PI: "把梯度函数+二阶函数独立出来"]. Per block, w ~ N(0, V),
//   V = sum_x theta_x C_x,   C_x one of: the block's kernels F_0, F_1..F_K (dense or factor, int16, add_terms.hpp), then
//   the diagonal components D_1..D_J (a length-k vector per block: V += theta_j diag(D_j); the identity e I is the
//   diagonal component of ones, tau2 / lambda the one of 1 / lambda).
// Parameter order: [F_0, F_1..F_K, D_1..D_J]. Every component gives the same three operations on the device: its share
// of V; tr(V^{-1} C_x); C_x t. From them, per block,
//   log L = -1/2 (log det V + w'V^{-1}w),  score_x = -1/2 [tr(V^{-1} C_x) - t'C_x t],
//   AI_xy = 1/2 (C_x t)' V^{-1} (C_y t),   t = V^{-1} w,
// for any model built from these components (the model and its parameter table: fit_mcp_gpu.cuh and the entries).
// Precision [PI's call: "GPU的标准方案是FP16乘法，FP32累加"; gpu_core.cuh "全部用你说的FP16计算，FP32累加"]: the large
// products run on the tensor cores with FP16 inputs and FP32 accumulation (gpu_core's gemm16, power-of-two scaling per
// matrix, here without a host synchronisation): V^{-1} = X'X, V += v_c G G' (factor kernels), Z = V^{-1} G, V^{-1} M.
// The factor kernels are resident in FP16 (converted once at upload from the file's int16 and column scales, one power
// of two per kernel carried in alpha); FP16 copies of FP32-born matrices once per block: X for X'X, V^{-1} for both of
// its products, M.
// FP32: the Cholesky (cuSOLVER), X = L^{-1} (trsm), a = X w, w'V^{-1}w = a'a, t = X'a (the likelihood), the thin
// G_all U. Elementwise work in FP32 in 32 x 32 tiles of the lower triangle; sums in double, across blocks on the host.
// Solver core: Cholesky L and log det; X = L^{-1} (one trsm on the identity), V^{-1} = X'X; a = X w,
// w'V^{-1}w = a'a, t = X'a. Dense kernels: one read of each (int16) gives tr(V^{-1}F), t'F t and F t (never expanded).
// Factor kernels (FP16 H, G = fs H): V += v fs^2 H H', Z = V^{-1} H, one read of H per column for tr = fs^2 H o Z and
// u = fs H't (t'G G't = |u|^2), F t = fs H u.
// A parameter whose component is not computed (inactive, value 0) has score 0 and a zero column of M.
// The int16 kernels stay resident up to gpu_mem_gb; blocks largest first over n_streams streams, one host thread per
// stream, blocking sync; the per-block numbers are downloaded once per pass.
// This header has no CUDA types: the entries and the fit include it as plain C++.
#ifndef GCORREML_ADD_TERMS_GPU_CUH
#define GCORREML_ADD_TERMS_GPU_CUH

#include <memory>
#include <vector>
#include "../add_terms.hpp"

namespace gcorreml {

struct GpuPassOpts {
  int device = 0;
  int n_streams = 3;        // concurrent blocks (3 best or near best on a V100: 2.3 / 2.7 s per pass on 6M)
  double gpu_mem_gb = 24;   // device memory for resident kernels and workspace
  bool profile = false;     // synchronise after each stage and print the seconds per stage once per pass
  int f16_exp = 14;         // FP16 inputs of the large products scaled so that the largest |entry| is about 2^f16_exp
};

// the diagonal components of a model: diag[j][b] is D_j of block b (length k_b)
using DiagComponents = std::vector<std::vector<std::vector<float>>>;

class AddTermsGpu {
 public:
  // blocks: kernels built (make_packr done), K annotations; diag: the diagonal components; w is taken from blocks
  AddTermsGpu(const std::vector<AddBlock>& blocks, int K, const DiagComponents& diag, const GpuPassOpts& o);
  ~AddTermsGpu();
  AddTermsGpu(const AddTermsGpu&) = delete;
  AddTermsGpu& operator=(const AddTermsGpu&) = delete;
  // uploads the blocks' current w (a new trait)
  void set_w(const std::vector<AddBlock>& blocks);
  // replaces diagonal component j (d[b]: block b's D_j, length k_b, every block of this device)
  void set_diag(int j, const std::vector<std::vector<float>>& d);
  // one pass at theta (K + 1 + J values): out[b] holds ll, score and AI of every parameter; active (one flag per
  // parameter, optional): a parameter not flagged gets a zero score and a zero AI row and column
  void pass(const VectorXd& th, const std::vector<char>* active, std::vector<detail::AddTerms>& out);
  int n_params() const;
  int n_resident() const;
  double kernel_gb() const;
  double workspace_gb() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace gcorreml
#endif
