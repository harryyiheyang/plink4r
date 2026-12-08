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
