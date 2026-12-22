\name{ldsc_strat_cs}
\alias{ldsc_strat_cs}
\alias{ldsc_cs_control}
\alias{ldsc_cs_prepare}
\alias{ldsc_cs_refit}
\title{Shared annotation effects in stratified LD score regression}
\description{Fits a single global vector of annotation coefficients, shared between tagged genetic variance and a block-dependent intercept. Fits the Gaussian working model by profile REML and updates the local continuous-shrinkage factors by a mean-field approximation.}
\usage{
ldsc_strat_cs(gwas, ldscore, z_max = Inf, h2_init = 0.1,
              n_reweight = 3L, control = ldsc_cs_control(), jackknife = FALSE,
              ld_dir = NULL, thresh = 0, sparsity = 3, gamma_fixed = NULL)

ldsc_cs_prepare(gwas, ldscore, ld_dir, z_max = Inf, h2_init = 0.1,
                n_reweight = 3L, control = ldsc_cs_control(), thresh = 0)

ldsc_cs_refit(cache, sparsity = 3, control = NULL, jackknife = FALSE,
              gamma_fixed = NULL)

ldsc_cs_control(a_cs = 1, b_cs = 0.5, max_iter = 300L, tol = 1e-5,
                opt_tol = 1e-7, rank_tol = 1e-12, relax = 1,
                angle_grid = 17L, log_grid = 25L, log_range = 28,
                gamma_limit = 1e4, weight_intercept = 1, chunk = 4096L,
                local_convergence = FALSE)
}
\arguments{
  \item{gwas}{Table with finite Z, positive N, Block, Index. Invalid Z and N are removed.}
  \item{ldscore}{Full reference table with Block, Index, L2, A_name and L2_name pairs.
    Both inputs accept data frames, locally stored text tables, gzipped text, or Parquet with arrow installed.
    Each pair of Block and Index must identify a unique row. A1 and A2 are checked if provided by both inputs.}
  \item{ld_dir}{Directory containing blockN.eigen.bin for each represented block N.
    Supplying a directory activates one local genetic slope per represented block.
    NULL in ldsc_strat_cs retains the legacy global-only fit.}
  \item{thresh}{Fraction of eigenvalue mass to retain. Use the same setting as for
    LD scores. Nonpositive values retain all stored pairs.}
  \item{sparsity}{Positive prior scale parameter smaller than the number of
    represented blocks. This does not fix a number of nonzero slopes.}
  \item{cache}{An intact object returned by ldsc_cs_prepare. A refit uses the stored
    controls unless overridden. Recompute the cache to change working weights.}
  \item{z_max}{Absolute Z cap. Default is no truncation.}
  \item{h2_init}{Nonnegative starting heritability in the working weights.}
  \item{n_reweight}{Number of unpenalized pilot reweighting steps before freezing weights. Zero keeps h2_init.}
  \item{control}{A named list, with defaults from ldsc_cs_control.}
  \item{jackknife}{If TRUE, add full hyperparameter refits omitting each represented LD block in turn. Reference quantities and working weights remain fixed.}
  \item{a_cs,b_cs}{Positive shapes of the gamma-gamma prior.}
  \item{max_iter}{Maximum number of variational updates.}
  \item{tol}{Convergence tolerance. Since 0.2.1 the default rule stops when
    max(|dlog Vg|, |dlog sigma2|) < tol between sweeps; the zero-variance boundary
    stops the iteration separately with status "zero_variance". The largest log change of the
    local CS scales is still recorded in history$change and returned as local_change.}
  \item{local_convergence}{If TRUE, restore the 0.2.0 rule, which also requires every
    annotation and block scale, lambda and the gamma angle to change by less than tol.}
  \item{gamma_fixed}{NULL profiles gamma jointly with lambda by REML. A finite number pins
    gamma at that value and the REML search is one-dimensional in lambda; 0 removes the
    intercept coupling. The kernel, prior, weights and cache are shared.}
  \item{opt_tol}{Absolute tolerance on the rescaled optimization coordinates.}
  \item{rank_tol}{Scaled rank and alias checks.}
  \item{relax}{Proportion in (0,1] of the proposed log-moment update to use.}
  \item{angle_grid,log_grid}{Coarse grid sizes for the coupling angle and log precision.}
  \item{log_range}{Symmetric range of the normalized log precision search.}
  \item{gamma_limit}{Largest allowed absolute gamma divided by the internal gamma scale. Hitting it flags a boundary.}
  \item{weight_intercept}{Positive constant in the frozen working weights. It does not constrain the fitted intercept.}
  \item{chunk}{Rows per cross-product chunk.}
}
\details{
With ld_dir, the additional column in block b is the squared LD column
of its largest absolute untruncated Z among matched rows. Ties use the lowest
zero-based panel Index. The panel table must have all indices from zero
to block size minus one. Each represented eigen file is read once, after the pilot.
The SNP-level design is fixed throughout fitting and optional deletion refits.
The local coefficient has conditional variance
\eqn{\sigma^2 \kappa^2 \psi_b / (d_b' W_b d_b)}, with
\eqn{\kappa=s/(B-s)} for sparsity s and B represented blocks. The block
factors have the same gamma-gamma family as the global annotations.
The solver uses unit initial local precision even for large peaks.
Local contributions use the selected SNP's annotation memberships.
The fit is exploratory. Selection in the same GWAS can bias estimates.
Neither the conditional sandwich nor deletion SEs correct for lead selection.
The jackknife fixes the original prior odds and removes the deleted local effect.

The design is on the squared-effect scale. The row for SNP j has fixed columns
\eqn{(1/N_j,L_{j0})} and random columns \eqn{L_j+\gamma Q_b/N_j}.
The response is \eqn{Z_j^2/N_j}. Q is block mean annotation minus reference mean annotation.
Both intercept and baseline slope are unpenalized. A single coefficient vector is shared by all blocks.
The conditional variance of coefficient c is \eqn{V_g\psi_c/v_c} where v is the reference population variance of the annotation.
The prior is gamma(shape a_cs, rate delta) with delta distributed as gamma(shape b_cs, rate 1).
At fixed local moments the algorithm profiles the residual scale and optimizes
\eqn{\lambda=\sigma^2/V_g} and signed gamma. The first update uses unit local precisions.
The Gaussian working errors have covariance \eqn{\sigma^2 W^{-1}}.
SNPs in LD can have correlated squared statistics. The diagonal working likelihood and
the variational approximation should be assessed with simulations for the target setting.
The reported working log likelihood conditions on the final local moments.
}
\value{
ldsc_cs_prepare returns a serializable cache including lead indices, absolute Z
values and packed block cross-products. ldsc_cs_refit returns the same
results as ldsc_strat_cs with ld_dir. The added fields are background_h2,
local_h2, total_h2 and kappa. Block_summary adds Lead_index, Lead_absZ, Local_h2,
Local_posterior_SD, Fraction and E_inv_psi. Fraction is a conditional shrinkage
multiplier. Annotation_summary adds Background_h2, Local_h2 and
Background_enrichment. H2_summary adds a Block_deviation row.
ldsc_cs_control returns a list of controls. ldsc_strat_cs returns a list with
Parameter_summary, H2_summary, Annotation_summary, Block_summary, gamma, lambda,
Vg, sigma2, status, converged, iter, change, history, qc, n_truncated, SE_method,
jackknife, joint_min_eigen, vcov, post_cov, Q, pilot_h2, working_logREML,
gamma_scale, lambda_scale and settings.
H2_summary contains additive contributions. Category_h2 and Enrichment use overlapping
memberships and are defined for binary annotations only. The Q term contributes to
the intercept only. The summary SE columns use a conditional block sandwich.
Posterior_SD conditions on the fitted scales under the Gaussian working model.
Optional jackknife SEs are separate in jackknife$se, with one row per deletion
in jackknife$estimates. Failed deletions are flagged and invalidate the jackknife SEs.
}
\examples{
source(system.file("synthetic.R", package = "sldscCS"))
d <- synth()
fit <- ldsc_strat_cs(d$g, d$ld)
fit$status
fit$Parameter_summary
}
