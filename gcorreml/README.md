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
