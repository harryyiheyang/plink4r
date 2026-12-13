# gcorreml

Joint REML of the genetic covariance matrix (gcov), the estimation-error covariance matrix
(ecov: LDSC-type inflation intercepts on the diagonal, sample-overlap error covariance off it)
and shared annotation enrichment, from GWAS summary statistics of T traits and blockwise eigen
LD (`block<N>.eigen.bin`, SBayesRC or plink4r layout). Pure C++ command line tool; the model is
`/mnt/project-files/gcorreml/gcorreml_model.md` (SNP-space model, eigenspace as the numerical
device).

## Build

Needs a C++17 compiler, OpenMP, BLAS/LAPACK and the Eigen headers:

```
make                       # EIGEN=/path/to/eigen3 CXX=g++ as needed
```

## Run

```
gcorreml --eigen DIR --snps snp_table.tsv --sumstats t1.ma,t2.ma[,...]
         [--annot-cols coding,...] [--out prefix] [--threads n] [--thresh x]
         [--no-shrink] [--mix-v 1,10,100] [--mix-share 45,35,20]
         [--maxit 60] [--tol 1e-8]
```

- `--eigen`: folder of `block<N>.eigen.bin` (both layouts auto-detected; `--thresh` keeps the
  smallest eigenpair set reaching that share of the eigenvalue sum).
- `--snps`: TSV with `SNP`, `Block`, `A1`, `A2` (+ annotation columns); row order within a block
  is the eigen row order.
- `--sumstats`: one file per trait, TSV with `SNP`, `A1`, `A2`, `N` and `Z` (or `b` and `se`).
  Alleles are matched to the panel (flips handled); unmatched SNPs enter with z = 0.
  z is used as read, never clipped: clipping truncates exactly the strongest signals and pushes their
  variance into the intercept.
- `--annot-cols`: columns of `--snps` used as annotations -> stratified fit (shared enrichment
  profile d_j = 1 + sum_c tau_c (a_jc - abar_c)); without it only the flat fit runs.
- Shrinkage of tau (on by default): three-component normal scale mixture, variance grid
  `--mix-v` 1:10:100 with total-variance shares `--mix-share` 45:35:20, so the prior weights are
  pi_k proportional to share_k / V_k = (0.924, 0.072, 0.004); EM responsibilities give an adaptive
  ridge on the Fisher step and the global scale phi has a closed-form EB update.

## Two LD paths: `gcorreml_block` and `gcorreml_full`

`gcorreml` picks the model from the LD folder (`--eigen`) and prints which one and why:

- the folder holds off-diagonal blocks `H_<i>_<j>.bin` (plink4r reduced panels, e.g.
  PanUKB_EUR_ld_reduced) -> `gcorreml_full`, the cross-block LD fit;
- otherwise -> `gcorreml_block`, the fit above with LD blocks independent.

Both are also built as their own programs (`make gcorreml_block gcorreml_full`).

`H_<i>_<j>.bin` (j = i+1 within a chromosome; only adjacent blocks are stored and used [PI: "只有2x2没3x3"])
stores H_ij = Lam_i^{-1/2} U_i' R_ij U_j Lam_j^{-1/2},
the cross-covariance of the whitened projections w_i, w_j under the null (int32 i, j, k_i, k_j;
float32 scale[k_j]; int16 column-major, H(r,c) = q * scale[c]). Filling the LD beyond the adjacent block with
zeros is not positive definite in general; `gcorreml_full` uses the Markov (maximum-determinant)
completion, which reproduces every stored block, is positive definite whenever every 2-block window
is, and whose precision Omega is block-tridiagonal:
Omega = sum of the inverted 2-block windows - sum of the inverted single blocks they share.
With x = Omega w per chromosome, Cov(x) = E (x) Omega + G (x) Lam: the block fit with I replaced by
Omega. Rotating the traits (E -> I, G -> diag(gamma)) leaves one block-banded S_t = Omega + gamma_t Lam
per trait: block-banded Cholesky for the likelihood and solves, its selected inverse for the score
traces, average information for the step; SEs from AI^{-1}. Starting values: the block flat fit.

```
gcorreml_full --eigen DIR --snps snp_table.tsv --sumstats t1.ma,t2.ma[,...]
        [--out prefix] [--thresh x] [--threads n] [--ridge 0] [--maxit 60] [--tol 1e-8]
```

`--ridge` is added to every LD window before inversion (0: the stored LD as is). The stratified fit
(`--annot-cols`) with cross-block LD is not implemented yet; `gcorreml_full` stops with a message.

Checks: `tests/band_check.cpp` (`make band_check`) compares Omega, the window identity
logdet(completion) = sum logdet(3-windows) - sum logdet(2-overlaps), the banded Cholesky, solves and
selected inverse with dense algebra. `sim/simz_band.cpp` simulates with the Markov-completed LD,
`sim/band_compare.cpp` fits replicates with `gcorreml_block` (blocks only) and with `gcorreml_full`.
On chr22 blocks 1271-1276 (28,930 SNPs, 2 replicates, 10 traits) the block fit gives h2 +11.4% and
intercepts +0.24 too high, the full fit -0.3% and +0.001.

## Single trait: `gcorreml_single`

```
gcorreml_single --eigen DIR --snps snp_table.tsv --sumstats trait.ma --annot-cols c1,c2,...
         [--out prefix] [--threads n] [--thresh x]
         [--mix-v 1,10,100] [--mix-share 45,35,20]
         [--phi-grid 1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1] [--cv-folds 5] [--cv-patience 2]
         [--maxit 60] [--tol 1e-6]
```

The stratified model with one trait, in its own module (`src/fit_strat_single.hpp`) and entry
(`make -f Makefile.mk gcorreml_single`). Same model and same tau prior as the multi-trait fit; what differs
is the computation and how the shrinkage is set.

- One Cholesky factorization of V = g Y diag(d) Y' + e I per block per pass, no eigendecomposition. With
  Yt = L^{-1} Y, H = Yt' Yt and u = Y' V^{-1} w, every annotation gets its score from diag(H) and u and the
  whole information matrix is X' (H o H) X / 2, so the cost of a pass hardly depends on the number of
  annotations. Unshrunk fits agree with `gcorreml --no-shrink` (40 blocks, 30 annotations: tau and jackknife
  SE identical to the 6 printed digits; 299 s there, 11 s here).
- A trial point of the line search is evaluated in full (likelihood, score, information), so an accepted
  step needs no second pass, and a trial point with a non-positive d_j is rejected before any pass.
- The global scale phi of the mixture prior is not estimated by EB here. It runs over `--phi-grid` from
  strong to weak shrinkage, each value warm-started at the previous solution, and is chosen by K-fold
  cross-validation over LD blocks (`--cv-folds`, blocks assigned in turn). A fold fit is one penalized
  Fisher step from the full-data solution at that phi, from the per-block scores and informations that the
  pass already produced, so cross-validation costs no extra pass and any number of folds costs the same.
  `--cv-patience` stops the path after that many values in a row below the best one (0 = whole grid).
  `test/cv_check_single.cpp` compares the one-step values with full refits.
- Outputs: `<out>_summary.tsv` (h2, intercept, their jackknife SEs, selected phi), `<out>_tau.tsv`,
  `<out>_sigma2.tsv` (per-SNP effect variance of the baseline and of each annotation:
  var_j = s_0 + sum_c a_jc s_c with s_c = h2 tau_c / m and s_0 = h2 (1 - sum_c tau_c abar_c) / m),
  `<out>_cv.tsv` (the path: phi, held-out log-likelihood, log-likelihood, passes).

## Single trait with MCP on one GPU: `gcorreml_single_mcp*_gpu`

```
gcorreml_single_mcp_gpu           --eigen DIR --snps snp_table.tsv --sumstats t1.ma[,t2.ma,...] --kernels XK_DIR
gcorreml_single_mcp_fixe_gpu      --annot-cols c1,c2,... [all options of gcorreml_single_mcp]
gcorreml_single_mcp_fixe_tau_gpu  [--streams 3] [--gpu-mem-gb 24] [--device 0] [--f16-exp 14] [--profile-pass]
gcorreml_single_mcp_tau_gpu       (fixe: [--intercept 1]; tau: [--tau2 x], default estimated)
```

`gcorreml_single_mcp` (same kernels from `gcorreml_xkernel`, options, MCP algorithm and output files) with the passes
over the blocks on one GPU, built in three layers so that a model is a small file [PI: "把梯度函数+二阶函数独立出来 ...
不至于整个重写核心"]:

- Components and their operations (`src/gpu/add_terms_gpu.cuh/.cu`): per block w ~ N(0, V), V = sum_x theta_x C_x,
  C_x the kernels F_0 (baseline), F_1..F_K (annotations; dense or factor, int16) and the model's diagonal components
  D_j (a length-k vector per block, D_l = d(lambda_l) of the block's kept eigenvalues, d given by the model file:
  lambda -> 1, the identity, parameter the intercept e; lambda -> 1 / lambda, parameter tau2, the isotropic noise of z
  after whitening). Every component gives its share of V,
  tr(V^-1 C_x) and C_x t, so for any model: log L = -1/2 (log det V + w'V^-1 w), score_x = -1/2 [tr(V^-1 C_x) - t'C_x t],
  AI_xy = 1/2 (C_x t)'V^-1 (C_y t). Solver: Cholesky L, X = L^-1 (trsm on the identity), V^-1 = X'X, a = X w, t = X'a.
  No repeated work per block: one read of each dense int16 kernel gives tr(V^-1 F), t'F t and F t (never expanded);
  the factor kernels are resident in FP16 (int16 q times the file's column scales, converted once at upload, one power
  of two per kernel kept in alpha) and go straight into V += v H H' and V^-1 H; t'G G't = |G't|^2.
- Driver (`src/gpu/fit_mcp_gpu.cuh`): the Newton + MCP fit of `fit_strat_mcp.hpp` for any parameter table (ParamSpec:
  role baseline / annotation / noise, free or fixed, penalised, lower bound; no position is assumed, the baseline
  allocation included); optional start Newton on given parameters
  with the annotations at 0 (a noise parameter at its lower bound with a negative score is held; one below it is set to
  it), then the MCP constants at that start.
- Models (`src/gpu/main_single_mcp*_gpu.cu`, each ~30 lines: diagonal components, table rows, start; reading and
  outputs in `src/gpu/single_mcp_run.cuh`):

  | program | V | start |
  |---|---|---|
  | `gcorreml_single_mcp_gpu` | F + e I, e free | the flat fit |
  | `gcorreml_single_mcp_fixe_gpu` | F + e I, e fixed (`--intercept`, 1) | v_0 by moments at e, Newton on v_0 |
  | `gcorreml_single_mcp_fixe_tau_gpu` | F + e I + tau2 Lambda^-1, e fixed, tau2 >= 0 | moments, Newton on (v_0, tau2) |
  | `gcorreml_single_mcp_tau_gpu` | F + e I + tau2 Lambda^-1, e free, tau2 >= 0 | flat fit, Newton on (v_0, e, tau2) |

  Flat start: when the flat fit gives v_0 <= 0, v_0 starts at `--start-h2` (default 0.15, in h2 units) [PI: "起点当然是给0.15"].
  Summary columns as `gcorreml_single_mcp`, plus `tau2`, `tau2_se` for the tau models; a fixed parameter has SE NA.
- Precision [PI's call: "GPU的标准方案是FP16乘法，FP32累加" (2026-12-09); gpu_core.cuh "全部用你说的FP16计算，FP32累加"]: the large
  products run on the tensor cores with FP16 inputs and FP32 accumulation (`gpu::gemm16_async` in `src/gpu/gpu_core.cu`:
  gemm16's power-of-two scaling per matrix, `--f16-exp` 14, without a host synchronisation): V^-1 = X'X,
  V += v G G' and V^-1 G (factor kernels, resident FP16), V^-1 M; one FP16 copy each of X, V^-1 and M per block. In
  FP32: Cholesky and X = L^-1 (cuSOLVER / cuBLAS have no FP16 versions), a = Xw, w'V^-1 w = a'a and t = X'a (the
  likelihood), the thin G u; element-wise kernels (dense F t accumulated in FP32) in FP32; sums in double.
- Ranks (`src/gpu/rank_pass.cuh`, as `gcorreml_full_mpi`): the four programs are MPI programs, one code path for one
  rank or many (`srun -n R`, one GPU per rank: node-local rank mod GPUs on the node). Blocks are dealt by cost (sum of
  k^3, largest first, to the least loaded rank); a rank reads, projects and holds only its blocks' kernels. Per pass the
  per-block (ll, score, AI) of all blocks go into one flat buffer (zeros for other ranks' blocks), summed on rank 0 and
  broadcast, so every rank takes the same step; (lambda, w) and tr F_0 are summed once after reading; theta0 is
  broadcast from rank 0; rank 0 writes. Each rank prints its blocks, cost share, device use and memory.
- Multi-trait leakage model (`gcorreml_multi_leak_gpu`, `src/gpu/fit_multi_leak_gpu.cuh`, `src/gpu/multi_leak_run.cuh`)
  [PI 2026-12-11]: one cohort's traits on one panel, composite likelihood over traits with the dense per-block pass;
  V_s = sum_k v_sk F_k + (1 + a + kappa sigma_s) I + (nu0 + nu1 sigma_s) Lambda^-1, sigma_s = N_s h2_s / M, with
  (a, kappa, nu0, nu1) shared by the cohort; fixed annotations (no MCP); AI-Newton through the Jacobian of the component
  coefficients (the pass unchanged); block-clustered sandwich pooling the traits' scores; `--fix-kappa/--fix-nu0/--fix-nu1`
  for nested checks. Outputs `_cohort.tsv`, `_traits.tsv` (with h2 (1 + kappa / mean LD score) as a separate column),
  `_annot.tsv`.
- Block mixture of the intercept (`gcorreml_single_mcp_emix_gpu`; `src/gpu/mix_pass.cuh`, `src/gpu/single_mcp_mix_run.cuh`)
  [PI 2026-12-13: scales "1/1.3/1.8/2.5/5", prior weights guessed beforehand, "prior weights不能看数据"]: the tau model with
  each block's intercept from a fixed grid, w_b ~ sum_k pi_k N(0, F(v) + s_k I + tau2 Lambda^-1), `--e-grid 1,1.3,1.8,2.5,5`,
  `--e-prior 0.40,0.30,0.17,0.10,0.03` (fixed, never estimated). MixPass runs the model's pass once per class with the
  intercept component scaled by s_k (`set_diag`) and returns per block the mixture ll, the exact score sum_k r_bk sc_bk and
  the information sum_k r_bk AI_bk minus the between-class spread of the scores (Louis; r_bk the block's posterior class
  probabilities); the driver, MCP and sandwich are
  unchanged. Cost: one pass per class (5). Outputs as the tau model plus `<out>_mix.tsv` and `<out>_block_post.tsv` (per
  block: ll per class, posterior per class, posterior mean intercept). Checks: `tests/mix_pass_check.cpp` (host, mock pass:
  score against differences, recovery, posterior classes), the set_diag case of `tests/add_terms_gpu_check.cu`.
- Device: the int16 kernels stay resident up to `--gpu-mem-gb` (6M panel, 10 annotations, band 1: 22 GB on a 32 GB
  V100); `--streams` blocks at once, one host thread per stream; `--profile-pass` prints seconds per stage per pass.
  `--sumstats` takes a comma list (kernels read and uploaded once; each trait writes `<out>_<file stem>_*.tsv`).
- Checks (2026-12-08/09, V100, 6M, PanUKB HDL): `tests/add_terms_gpu_check.cu` (device pass against a double-precision
  reference on real blocks, k 166 to 3262; with the identity: ll <= 3e-8, score <= 7.5e-5, AI <= 1e-5 of their scales,
  CPU vs double score up to 2.8e-3 from its int16 trace; thetas 4 and 5 add tau2 / lambda); whole fit GPU vs CPU
  (band 0 and band 1): the same annotations and passes, estimates within 1e-4 SE. `tests/pass_bench.cu`: 2.2-2.7 s per
  pass (3 streams) against 25.7 s for the CPU pass with 4 threads.

## Outputs

- `<out>_summary.tsv`: per trait pair gcov (diagonal = h2), rg, ecov, with leave-one-block-out
  jackknife SEs (one Fisher step per left-out block, no refitting).
- `<out>_gcov.tsv`, `<out>_ecov.tsv`: the matrices.
- `<out>_tau.tsv` (stratified): tau, SE and mixture responsibilities per annotation.

## Structure (bottom layer up)

- `src/linalg.hpp` LAPACK dsyevd + vech helpers; `src/eigen_bin.hpp` the eigen.bin reader;
  `src/io.hpp` TSV inputs.
- `src/kernel.hpp` the per-eigenpair Gaussian unit (likelihood, score, expected information).
- `src/fit_flat.hpp` the flat model; `src/fit_strat.hpp` the stratified model (one k x k
  eigendecomposition per block per iteration; genome-scale memory: Y = Lam^{1/2} U' is kept in
  16 bits per block (the eigen.bin payload) and F(tau), A_c are rebuilt on the fly, nothing k x k is stored across blocks).
- `src/run_block.hpp` the block command line (`src/main_block.cpp`), `src/run_full.hpp` the full
  one (`src/main_full.cpp`), `src/main.cpp` the dispatcher.
- Cross-block LD: `src/hblock_bin.hpp` the H reader, `src/band_chol.hpp` block-banded matrices
  (Cholesky, solves, log-det, selected inverse), `src/band_omega.hpp` the Markov precision,
  `src/band_panel.hpp` the panel's chains, `src/fit_flat_full.hpp` the flat model with full LD.
- `src/fit_strat_single.hpp` the single-trait stratified model, `src/single_data.hpp` its inputs,
  `src/main_single.cpp` its command line, `test/cv_check_single.cpp` the cross-validation check.
- `sim/` the genome-wide simulation: `make_snp_table.py` (synthetic annotations on snp.info),
  `simz.cpp` (`make simz`; SNP-space truth through the blockwise eigen LD -> .ma files),
  `run_genome_sim.sh` (replicate driver), `summarize_sim.py` (bias and SE calibration vs truth).

Missing-SNP imputation to the panel set (plink4r `sumstat_impute`) and the large-C information
approximation are the known next steps.
