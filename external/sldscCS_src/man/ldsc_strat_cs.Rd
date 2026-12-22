\name{ldsc_strat_cs}
\alias{ldsc_strat_cs}
\alias{ldsc_cs_control}
\alias{ldsc_cs_prepare}
\alias{ldsc_cs_refit}
\title{Stratified LD score regression with continuous-shrinkage annotation effects and max-|Z| block slopes}
\description{Fits  Z^2/N = a/N + tau0 L2 + X'tau + d_b u_b + e  by profile REML with mean-field
continuous-shrinkage (CS) scales. With \code{ld_dir} every LD block carries one shrunken slope on the squared
signed LD with its max-|Z| SNP; without it the model is the plain stratified regression.}
\usage{
ldsc_strat_cs(gwas, ldscore, z_max = Inf, h2_init = 0.1, n_reweight = 3L,
              control = ldsc_cs_control(), jackknife = FALSE,
              ld_dir = NULL, thresh = 0, sparsity = 3)

ldsc_cs_prepare(gwas, ldscore, ld_dir = NULL, z_max = Inf, h2_init = 0.1,
                n_reweight = 3L, control = ldsc_cs_control(), thresh = 0)

ldsc_cs_refit(cache, sparsity = 3, control = NULL, jackknife = FALSE)

ldsc_cs_control(a_cs = 1, b_cs = 0.5, min_iter = 30L, max_iter = 2000L,
                tol = 1e-5, tol_local = 1e-5,
                opt_tol = 1e-7, rank_tol = 1e-12, relax = 1,
                log_grid = 25L, log_range = 28, weight_intercept = 1,
                chunk = 4096L, ld_floor = 0.01, threads = 0L,
                n_start = 13L, p_start = 5e-8, open_start = 1e-3,
                max_pass = 30L, tol_pass = 1e-3, quad_grid = 400L,
                max_signals = 3L, p_signal = 5e-8, min_cond_var = 0.1,
                init_lambda = 0.5, init_cap = 30)
}
\arguments{
  \item{gwas}{Table with finite Z, positive N, Block, Index. Invalid Z and N are removed.}
  \item{ldscore}{Full reference table with Block, Index, L2 and A_name / L2_name pairs. Data frames,
    text, gzipped text or Parquet (with arrow). Block and Index identify a unique row; A1 and A2 are
    checked when both tables have them.}
  \item{ld_dir}{Directory holding blockN.eigen.bin for every block N, or NULL for the plain regression.}
  \item{thresh}{Fraction of eigenvalue mass to retain, as used for the LD scores. Nonpositive keeps all stored pairs.}
  \item{sparsity}{Positive prior scale of the block slopes, kappa = sparsity/(B - sparsity); not a count of nonzero slopes.}
  \item{cache}{Object from \code{ldsc_cs_prepare}. Changing \code{weight_intercept} or \code{ld_floor} needs a new cache.}
  \item{z_max}{Absolute Z cap for the response; the lead SNP is chosen on the raw |Z|.}
  \item{h2_init, n_reweight}{Start and number of unpenalised pilot reweighting steps of the S-LDSC weights.}
  \item{control}{Named list from \code{ldsc_cs_control}.}
  \item{jackknife}{Refit with each represented block deleted (weights, reference and prior scale fixed).}
  \item{a_cs, b_cs}{Shapes of the gamma-gamma CS prior.}
  \item{min_iter, max_iter}{Smallest and largest number of sweeps.}
  \item{tol, tol_local}{The fit stops when max(|dlog Vg|, |dlog sigma2|) < tol and the largest |dlog| over all local CS scales < tol_local.}
  \item{opt_tol, log_grid, log_range}{One-dimensional search over log(lambda).}
  \item{rank_tol, relax, chunk}{Numerical safeguards, damping of the local updates, streaming chunk.}
  \item{weight_intercept}{Intercept inside the S-LDSC weights.}
  \item{ld_floor}{Smallest r^2 with the lead SNP for a SNP to enter the central SE statistic.}
  \item{max_signals, p_signal, min_cond_var}{SNPs that build the LD shape of a block: the largest |Z|, then up to
    \code{max_signals} in total by conditional |Z|. Conditional and marginal Z must both pass \code{p_signal} beyond the
    background, no joint effect may oppose its marginal Z, and the variance given the chosen SNPs must reach
    \code{min_cond_var}. Changing them needs a new cache.}
  \item{init_lambda, init_cap}{Ridge parameter and cap on Z^2 of the quick S-LDSC fit that supplies this background.
    It is not used in the final model. Changing them needs a new cache.}
  \item{n_start, p_start, open_start}{Blocks that may start unshrunk: the \code{n_start} largest lead |Z| that are also
    significant at \code{p_start} beyond the fitted intercept and background, and the relative prior precision of that start.}
  \item{max_pass, tol_pass}{Passes that re-estimate the block residual scales and starts, and the tolerance on their log change.
    \code{max_pass = 1} is the plain fit with one residual variance.}
  \item{quad_grid}{Quadrature points of the CS posterior mean of a block residual scale.}
  \item{threads}{OpenMP threads for the LD pass; 0 uses all available.}
}
\details{
Internally the genetic coefficients are tau~ = M tau with X~ = X/M (M = reference SNP count), so
\code{Vg} and \code{lambda} are reported as M^2 Vg and lambda/M^2. \code{Parameter_summary}
returns tau and its SE in the original per-SNP units.

Standard errors: the coefficient functionals use an LD-block CR0 sandwich; the direct part of the block
slopes and its covariance with the coefficients use the Gaussian second-moment identity with the signed
LD profile, from statistics computed once in \code{ldsc_cs_prepare}. See inst/SE_NOTE.md.
The SE of the local heritability (Block_deviation, Local_SE) is only partly calibrated: accurate in
simulations with 1 or 3 loci, about 1.6 times too small with 8 moderate loci. Treat it as indicative only.
}
\value{A list with Parameter_summary, H2_summary (Total, Background, Baseline, annotations, Block_deviation),
Annotation_summary, Block_summary (Lead_index, Lead_absZ, Local_h2, Local_SE, Fraction), lambda, Vg, sigma2,
total_h2, background_h2, local_h2, status, iter, history, qc, se_decomposition, timing and settings.
\code{ldsc_cs_prepare} returns an object of class sldsc_cs_cache with a timing list.}
