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
         [--clip-chi2-min 80] [--clip-n-div 1000]
         [--no-shrink] [--mix-v 1,10,100] [--mix-share 45,35,20]
         [--maxit 60] [--tol 1e-8]
```

- `--eigen`: folder of `block<N>.eigen.bin` (both layouts auto-detected; `--thresh` keeps the
  smallest eigenpair set reaching that share of the eigenvalue sum).
- `--snps`: TSV with `SNP`, `Block`, `A1`, `A2` (+ annotation columns); row order within a block
  is the eigen row order.
- `--sumstats`: one file per trait, TSV with `SNP`, `A1`, `A2`, `N` and `Z` (or `b` and `se`).
  Alleles are matched to the panel (flips handled); unmatched SNPs enter with z = 0.
  |z| is winsorized at sqrt(max(80, N/1000)) before projection (LDSC removes such SNPs; removal
  would break the block projection, clipping does not).
- `--annot-cols`: columns of `--snps` used as annotations -> stratified fit (shared enrichment
  profile d_j = 1 + sum_c tau_c (a_jc - abar_c)); without it only the flat fit runs.
- Shrinkage of tau (on by default): three-component normal scale mixture, variance grid
  `--mix-v` 1:10:100 with total-variance shares `--mix-share` 45:35:20, so the prior weights are
  pi_k proportional to share_k / V_k = (0.924, 0.072, 0.004); EM responsibilities give an adaptive
  ridge on the Fisher step and the global scale phi has a closed-form EB update.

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
  float per block and F(tau), A_c are rebuilt on the fly, nothing k x k is stored across blocks).
- `src/main.cpp` the command line.
- `sim/` the genome-wide simulation: `make_snp_table.py` (synthetic annotations on snp.info),
  `simz.cpp` (`make simz`; SNP-space truth through the blockwise eigen LD -> .ma files),
  `run_genome_sim.sh` (replicate driver), `summarize_sim.py` (bias and SE calibration vs truth).

Missing-SNP imputation to the panel set (plink4r `sumstat_impute`) and the large-C information
approximation are the known next steps.
