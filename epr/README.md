# epr: Eigenspace Projection Regression (single trait, CPU)

gcorreml's single-trait additive model with MCP selection (`../gcorreml`, commit ba8a9cc), copied and edited for LD
mismatch between the GWAS and the reference panel. Blocks are independent (stage one).

Per block, with `w = Lambda^{-1/2} U' z` (INFO corrected), `K(v) = v_0 F_0 + sum_c v_c F_c` (gcorreml's kernels,
`v_0 > 0`, `v_c >= 0`) and one `gamma` for the whole genome:

    w ~ N(0, P K(v) P + e P),   P = diag(rho_l)
    rho_l = 1 before the tail,  (lambda_0 / lambda_l)^(1 - gamma) in the tail

The tail of a block starts where the cumulative share of its trace reaches `--tail-start` (0.95); `lambda_0` is the
eigenvalue there. `gamma = 1` is gcorreml's model. `gamma` is chosen by an outer profile (baseline-only fits,
golden-section search on `[--gamma-lo, --gamma-hi]`, `gamma = 1` always evaluated); the MCP fit runs once at that
`gamma`. `--gamma x` fixes it.

Files: `src/epr_terms.hpp` (the block law: log-likelihood, score, average information), `src/fit_epr_mcp.hpp` (MCP fit
and the baseline-only fit), `src/epr_data.hpp` (summary statistics with INFO, INFO-corrected projection),
`src/main_epr.cpp` (entry `epr`).

    make build/avx512/epr EIGEN=...            # or avx2, generic
    ../gcorreml/build/<isa>/gcorreml_xkernel --eigen PANEL --snps snp_table.tsv --annot-cols c1,... --out XK --band 0
    build/<isa>/epr --eigen PANEL --snps snp_table.tsv --sumstats trait.tsv --kernels XK --annot-cols c1,... --out prefix

Outputs: `prefix_summary.tsv` (h2, intercept, gamma, tail_start, log-likelihoods: MCP fit, baseline-only at the chosen
gamma and at gamma = 1), `prefix_components.tsv` (per component, as gcorreml), `prefix_gamma_profile.tsv` (the
profile's points).

Checks: `make tests && build/test/epr_check` (one block: gamma = 1 equals gcorreml's add_terms; gamma < 1 against a
direct computation); `tests/run_checks.sh WORK NREP` (synthetic panels: `epr --gamma 1` equals `gcorreml_single_mcp`;
recovery of gamma, h2 and the intercept with and without LD mismatch).
