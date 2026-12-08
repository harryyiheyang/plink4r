# epr: Eigenspace Projection Regression (single trait, CPU)

gcorreml's single-trait additive model with MCP selection (`../gcorreml`, commit ba8a9cc), copied and edited so that
the noise of the z scores need not be exactly proportional to the panel's LD. Blocks are independent (stage one).

Per block, with `w = Lambda^{-1/2} U' z` (INFO corrected) and `K(v) = v_0 F_0 + sum_c v_c F_c` (gcorreml's kernels,
`v_0 > 0`, `v_c >= 0`):

    w ~ N(0, K(v) + e I + tau2 Lambda^{-1})

`tau2` is a variance of z that is independent across SNPs (not proportional to the LD); after whitening it is
`tau2 / lambda_l` on component l. It is one number for the whole genome, `>= 0`, not penalised, estimated with the
other parameters. `tau2 = 0` is gcorreml's model; `--tau2 x` fixes it. The signal part is gcorreml's, unchanged.

Files: `src/epr_terms.hpp` (the block law: log-likelihood, score, average information), `src/fit_epr_mcp.hpp` (MCP fit
and the baseline-only fit), `src/epr_data.hpp` (summary statistics with INFO, INFO-corrected projection),
`src/main_epr.cpp` (entry `epr`).

    make build/avx512/epr EIGEN=...            # or avx2, generic
    ../gcorreml/build/<isa>/gcorreml_xkernel --eigen PANEL --snps snp_table.tsv --annot-cols c1,... --out XK --band 0
    build/<isa>/epr --eigen PANEL --snps snp_table.tsv --sumstats trait.tsv --kernels XK --annot-cols c1,... --out prefix

Outputs: `prefix_summary.tsv` (h2, intercept, tau2, log-likelihoods: MCP fit, baseline-only with tau2 and at
tau2 = 0, and the baseline-only intercept and h2 at tau2 = 0), `prefix_components.tsv` (per component, as gcorreml).

Checks: `make tests && build/test/epr_check` (one block: tau2 = 0 equals gcorreml's add_terms; tau2 > 0 against a
direct computation); `tests/run_checks.sh WORK NREP` (synthetic panels: `epr --tau2 0` equals `gcorreml_single_mcp`;
recovery of tau2, h2, the intercept and the baseline with and without the extra variance).

## epr_spectrum: the panel's spectrum ahead of any GWAS

For each `block<N>.eigen.bin` (eigenvalues only), with the block taken as low rank (the `r` eigenvalues kept at
`--thresh`; the dropped ones are zeros) and `c = r / n_ref`:

    delta(lambda) = lambda / { [pi c lambda f(lambda)]^2 + [1 - c - pi c lambda Hf(lambda)]^2 }

`delta_l` is the population variance along the l-th sample eigenvector (Ledoit & Peche 2011); `f` and its Hilbert
transform `Hf` come from the Epanechnikov kernel on the kept eigenvalues, bandwidth `lambda_j n_ref^(-bw)` (Ledoit &
Wolf 2020), so nothing is iterated. `rho_l = delta_l / lambda_l` is 1 when the panel has no sampling error.

    build/<isa>/epr_spectrum --eigen PANEL --n-ref N --out prefix [--thresh 0.995] [--bw 0.3333] [--shares ...] [--threads T]

Outputs: `prefix_blocks.tsv` (per block: m, r, c, rho at the first and last kept direction and at the cumulative
shares) and `prefix_profile.tsv` (rho by cumulative share of the trace, all blocks pooled). Files: `src/spectrum.hpp`
(kernel, its Hilbert transform, `lw_spectrum`), `src/main_epr_spectrum.cpp` (entry). Check: `build/test/spectrum_check`
(the closed-form Hilbert transform against the integral; a rank-r population in dimension p against `u' Sigma u`).

## epr_panel_delta, epr_panel_h2: a corrected copy of the panel for gcorreml's unchanged programs

`epr_panel_delta --eigen PANEL --out-dir DIR --n-ref N [--thresh 0.995]` writes `block<N>.eigen.bin` with the kept
eigenvalues replaced by `delta_l` (eigenvectors as stored) and `H_<i>_<j>.bin` rescaled to the corrected whitening
(row r by `rho_i[r]^(-1/2)`, column c by `rho_j[c]^(-1/2)`). Read the copy with `--thresh 0`.

`epr_panel_h2 --eigen DIR --out-dir DIR [--thresh 0.995]` writes the missing `H_<i>_<i+2>.bin = H_{i,i+1} H_{i+1,i+2}`
(first-order Markov chain of blocks) for panels that store adjacent blocks only, so that `gcorreml_omega` and
`gcorreml_full(_gpu)` run on them; the fit must use the same `--thresh`.

Check: `tests/panel_delta_check.py EPR_BUILD WORK [GCORREML_BUILD]` (files against an independent numpy computation;
with gcorreml's build directory, `gcorreml_omega` and `gcorreml_full` end to end on the panel as is and corrected).
