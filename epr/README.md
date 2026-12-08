# epr: Eigenspace Projection Regression (single trait, CPU)

gcorreml's single-trait additive model with MCP selection (`../gcorreml`, commit ba8a9cc), copied and edited for LD
mismatch between the GWAS and the reference panel. Blocks are independent (stage one).

Per block, with `w = Lambda^{-1/2} U' z` (INFO corrected), `K(v) = v_0 F_0 + sum_c v_c F_c` (gcorreml's kernels,
`v_0 > 0`, `v_c >= 0`) and `nu = 1 / n_eff`:

    w ~ N(0, P K(v) P + e_t P),   P = diag(rho_l)
    rho_l = 1 before the tail,  (lambda_0 / lambda_l)^(1 - gamma_t) in the tail,  gamma_t = 1 - 2 nu k_t / (-log(1 - thresh))
    e_t = a + nu (v_0 m_t + sum_c v_c n_tc)

`nu = 0` is gcorreml's model. `nu` is chosen by an outer profile (baseline-only fits, golden-section search on
`log nu`); the MCP fit runs once at that `nu`.

Files: `src/epr_terms.hpp` (the block law: log-likelihood, score, average information), `src/fit_epr_mcp.hpp` (MCP fit
and the baseline-only fit), `src/epr_data.hpp` (summary statistics with INFO, INFO-corrected projection),
`src/main_epr.cpp` (entry `epr`).

    make build/avx512/epr EIGEN=...            # or avx2, generic
    ../gcorreml/build/<isa>/gcorreml_xkernel --eigen PANEL --snps snp_table.tsv --annot-cols c1,... --out XK --band 0
    build/<isa>/epr --eigen PANEL --snps snp_table.tsv --sumstats trait.tsv --kernels XK --annot-cols c1,... --out prefix

Outputs: `prefix_summary.tsv` (h2, intercept a, nu, n_eff, gamma_t range, log-likelihoods), `prefix_components.tsv`
(per component, as gcorreml), `prefix_nu_profile.tsv` (the profile's points).

Checks: `make tests && build/test/epr_check` (one block: nu = 0 equals gcorreml's add_terms; nu > 0 against a direct
computation); `tests/run_checks.sh WORK NREP` (synthetic panels: `epr --nu 0` equals `gcorreml_single_mcp`; recovery of
n_eff, h2 and a with and without LD mismatch).
