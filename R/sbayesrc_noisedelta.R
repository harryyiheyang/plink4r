#' SBayesRC with SuSiE outliers and a delta-mixture noise
#'
#' [PI 2026-12-20] As [sbayesrc_outlier()] with the noise of whitened direction t of block b
#' (`noise_e` + `noise_tau2` / lambda_t (lambda_1b / lambda_t)^delta_b) / n: one global e and tau2, delta_b drawn per block
#' from `delta_grid` with prior `delta_weights` (lambda_1b the block's largest kept eigenvalue). Attribute `noise`:
#' block_e has columns block, e, delta (posterior mean of delta_b).
#' Below, the description of [sbayesrc_outlier()]:
#'
#' [PI 2026-12-19] Before the chain, SuSiE (`susie_L` single effects, V by Brent) on non-overlapping windows of
#' `susie_width` SNPs around the top |z| SNPs, in the whitened coordinates with noise `susie_e` / n (the gcorreml
#' intercept: SE scaled by sqrt(e)). Pure credible sets (purity >= `purity_min`) form composites X (alpha * sign(mu));
#' those with Pratt index gamma * w'bhat > `pratt_min` (gamma from the joint OLS of the block's pure composites, and
#' |gamma| <= `gamma_ratio_max` |w'bhat / w'Rw|) are outliers, at most `outlier_max`: their joint OLS fit is taken off
#' the data, their weights are added to BETA and are not part of sigma2. The other pure CS start the chain.
#' Attributes `outliers` (one row per SuSiE effect with a CS: block, window, V, CS size, purity, top SNP, alpha / mu
#' of the top SNP, w'bhat, w'Rw, gamma, Pratt, outlier flag), `fixed` (per-SNP weights of the outliers),
#' `h2_outliers`. Below, the description of [sbayesrc_noiseadapt()]:
#'
#' [sbayesrc_noisechain()] with the zero-class share of `pi0` fixed and, in the main fit, the shares of the non-zero
#' classes (variances `gam` fixed) and the weights of the e levels replaced once, at the end of burn-in, by their posterior
#' weights averaged over iterations (`adapt_from` * burn, burn]; both held afterwards. sigma2 starts at
#' `h2_start` / (M sum_k pi_k gam_k) and is drawn as usual. Attribute `adapt`: list(pi = adjusted shares, e_weights =
#' adjusted e weights, class_mass = mean posterior count of SNPs per class after burn-in).
#' Below, the description of [sbayesrc_noisechain()]:
#'
#' [sbayesrc_noisegrid()] with consecutive panel blocks joined by their cross factors `H_<a>_<a+1>.bin` (the panel's
#' chain): Cov of the whitened coordinates of blocks s < t is H_s ... H_t-1, and every Gibbs sweep runs along each chain
#' with the contribution of all other blocks taken off the data of the block being updated. Blocks without an H file to
#' the next one end a chain. The noise of eigen direction t of block b is (e_b + tau2_b / lambda_t) / n with the pair
#' (e_k, tau2_m) from `e_grid` x `tau2_grid`, prior weights `weights`_k x `tau2_weights`_m (fixed).
#' The beta prior is estimated as in [sbayesrc()] (`pi0` its start).
#'
#' @inheritParams sbayesrc
#' @param control [sbayesrc_noisedelta_control()].
#' @return as [sbayesrc()]; attribute `noise`: list(components = data.table(component, intercept (e), tau2, pi),
#'   block_prob (blocks x components: mean posterior probability after burn-in), block_e = data.table(block, e, tau2:
#'   posterior means per block)).
#' @export
sbayesrc_noisedelta <- function(sumstat, ld_dir, ref = NULL, annot = NULL, bin_file = NULL,
                              control = sbayesrc_noisedelta_control(), threads = 4L, output = NULL) {
  threads <- .threads(threads)
  d <- .prs_inputs(sumstat, ref, ld_dir)
  ctl <- do.call(sbayesrc_noisedelta_control, control)
  A <- matrix(0, nrow(d$x), 0)
  if (!is.null(annot)) {
    A <- .prs_annot(annot, d$x)
  }
  if (is.null(annot)) bin_file <- "" else {
    if (is.null(bin_file)) bin_file <- file.path(ld_dir, paste0("ldbin", ctl$bin_r2, ".bin"))
    if (!file.exists(bin_file)) stop("LD-bin list not found: ", bin_file, call. = FALSE)
  }
  t0 <- Sys.time()
  nb <- length(d$blocks)
  hf <- .ld_cross_file(ld_dir, d$blocks[-nb], d$blocks[-nb] + 1L)
  cross <- c(ifelse(diff(d$blocks) == 1L & file.exists(hf), hf, ""), "")
  res <- sbayesrc_noisedelta_cpp(.ld_block_file(ld_dir, d$blocks), cross, d$blocks, d$keep, d$x$Z, d$x$N, d$x$A1Freq, A, bin_file,
                               d$start, d$n_panel, control = ctl, replay = ctl$replay, threads = threads)
  n_sup <- sum(res$suppressed)
  nc <- length(res$comp_e)
  comp <- data.table::data.table(component = seq_len(nc) - 1L, intercept = res$comp_e, tau2 = res$comp_tau2,
                                 pi = res$comp_pi)
  message(sprintf("sbayesrc_noisedelta: %d SNPs, cutoff %g, sigma2 %.3g, %.0f nonzero effects, %.1f s",
                  nrow(d$x), res$cutoff, res$sigma2, res$nnz,
                  as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  out <- d$x[, .(CHR, BP37, BP38, A1, A2, A1Freq, Block, Index)]
  out[, `:=`(BETA = res$BETA, BETA_STD = res$BETA_STD, PIP = res$PIP,
             SUPPRESSED = if (length(res$suppressed)) res$suppressed else FALSE)]
  th <- res$theta
  dimnames(th) <- list(paste0("level", seq_len(nrow(th))), c("intercept", colnames(A)))
  bp <- res$block_prob
  dimnames(bp) <- list(d$blocks, paste0("k", seq_len(nc) - 1L))
  attr(out, "chain") <- data.table::as.data.table(res$chain)
  attr(out, "cutoff") <- res$cutoff
  attr(out, "theta") <- th
  attr(out, "sigma2") <- res$sigma2
  attr(out, "sigma_eig") <- res$sigma_eig
  attr(out, "noise") <- list(components = comp, block_prob = bp,
                             block_e = data.table::data.table(block = d$blocks, e = res$block_e, delta = res$block_tau2),
                             resid = data.table::rbindlist(lapply(res$resid, data.table::as.data.table)))
  attr(out, "nnz") <- res$nnz
  attr(out, "outliers") <- data.table::as.data.table(res$outliers)
  attr(out, "fixed") <- res$fixed
  attr(out, "h2_outliers") <- res$h2_outliers
  attr(out, "adapt") <- list(pi = stats::setNames(res$pi_adapt, paste0("gam", ctl$gam)),
                             e_weights = stats::setNames(res$e_weights_adapt, ctl$e_grid),
                             class_mass = stats::setNames(res$class_mass, paste0("gam", ctl$gam)))
  attr(out, "vg_beta") <- res$vg_beta  # beta' R beta of the posterior-mean beta (the PRS variance), not the mean vg
  if (length(res$class_prob)) { cp <- res$class_prob; colnames(cp) <- paste0("gam", ctl$gam); attr(out, "class_prob") <- cp }
  attr(out, "trace") <- data.table::as.data.table(res$trace)
  attr(out, "record") <- res$record
  attr(out, "n_bins") <- res$n_bins
  attr(out, "n_suppressed") <- n_sup
  .prs_write(out, output)
  out[]
}

#' Control settings of [sbayesrc_noisedelta()]
#'
#' [sbayesrc_control()] (`ve` is not used; `gam` and `pi0` set the classes of the beta prior) plus the noise model.
#' @param ... arguments of [sbayesrc_control()].
#' @param noise_e,e_weights the e levels of the noise and their prior weights (one level: a global e; several: e_b drawn
#'   per block with delta_b, [PI 12-20 07:02] 8 x 4).
#' @param noise_tau2 the global tau2 of the noise.
#' @param delta_grid,delta_weights the grid of delta_b and its prior weights (normalised).
#' @param class_prob record the posterior probability of every class of the beta prior per SNP (mean after burn-in;
#'   attribute `class_prob`, SNPs x classes).
#' @param susie_L,susie_width,susie_e,susie_z,susie_maxit,susie_tol,susie_V_lo,susie_V_hi SuSiE scan: effects per
#'   window, window SNPs, noise scale (gcorreml intercept), |z| of the top SNPs, IBSS sweeps and tolerance, range of V.
#' @param cs_cover,purity_min credible-set coverage and the smallest purity kept.
#' @param pratt_min,gamma_ratio_max,outlier_max outlier rule (Pratt index, joint / marginal coefficient bound, count).
#' @param vg_start_mult sigma2 starts at vg_start_mult * (h2_start - h2 of the outliers) / (M sum pi0 gam).
#' @param miss_floor panel SNPs without a row in `sumstat` leave the model, and the LD of their block is decomposed again on
#'   the SNPs left (the likelihood of their z-scores stays exact, nothing is imputed); directions with an eigenvalue below
#'   `miss_floor` x the smallest one the panel stores for the block are dropped.
#' @param h2_start heritability giving the start of sigma2, h2_start / (M sum_k pi0_k gam_k); <= 0: start from the data.
#' @param adapt_from the one-step adjustment averages over iterations (adapt_from * main_burn, main_burn] of the main fit.
#' @param noise_every update the noise every this many iterations (0: never).
#' @param e_floor lower bound of e.
#' @param noise_seed seed of the draws of z (every fit restarts it).
#' @param resid_blocks block ids whose standardised squared residual per kept eigen direction is recorded.
#' @return a list.
#' @export
sbayesrc_noisedelta_control <- function(..., noise_e = 1, e_weights = rep(1, length(noise_e)), noise_tau2 = 0,
                                       delta_grid = c(0, 0.07 * (1.2 / 0.07)^((0:8) / 8)), delta_weights = c(0.3, rep(0.7 / 9, 9)),
                                       class_prob = FALSE, e_grid = NULL, weights = NULL, tau2_grid = NULL, tau2_weights = NULL,
                                       noise_every = 1L, e_floor = 1e-3, noise_seed = 11, resid_blocks = integer(0),
                                       h2_start = 0, adapt_from = 0.5, susie_L = 5L, susie_width = 3000L, susie_e = 1,
                                       susie_z = 5.45, susie_maxit = 100L, susie_tol = 1e-4, susie_V_lo = 1e-8, susie_V_hi = 1,
                                       cs_cover = 0.95, purity_min = 0.5, pratt_min = 0.005, gamma_ratio_max = 2,
                                       outlier_max = 10L, vg_start_mult = 1, miss_floor = 1) {
  # a list made by this function passed again (sbayesrc_noisedelta calls it on its control): its internal names win
  if (!is.null(e_grid)) noise_e <- e_grid
  if (!is.null(weights)) e_weights <- weights
  if (!is.null(tau2_grid)) delta_grid <- tau2_grid
  if (!is.null(tau2_weights)) delta_weights <- tau2_weights
  c(sbayesrc_control(...), list(e_grid = as.numeric(noise_e), weights = as.numeric(e_weights), noise_tau2 = as.numeric(noise_tau2),
                                tau2_grid = as.numeric(delta_grid), tau2_weights = as.numeric(delta_weights),
                                class_prob = isTRUE(class_prob),
                                noise_every = as.integer(noise_every), e_floor = as.numeric(e_floor),
                                noise_seed = as.numeric(noise_seed), resid_blocks = as.integer(resid_blocks),
                                h2_start = as.numeric(h2_start), adapt_from = as.numeric(adapt_from),
                                susie_L = as.integer(susie_L), susie_width = as.integer(susie_width), susie_e = as.numeric(susie_e),
                                susie_z = as.numeric(susie_z), susie_maxit = as.integer(susie_maxit), susie_tol = as.numeric(susie_tol),
                                susie_V_lo = as.numeric(susie_V_lo), susie_V_hi = as.numeric(susie_V_hi), cs_cover = as.numeric(cs_cover),
                                purity_min = as.numeric(purity_min), pratt_min = as.numeric(pratt_min),
                                gamma_ratio_max = as.numeric(gamma_ratio_max), outlier_max = as.integer(outlier_max),
                                vg_start_mult = as.numeric(vg_start_mult),
                                miss_floor = as.numeric(miss_floor)))
}
