#' SBayesRC with block-level noise and the LD between blocks by Markov completion
#'
#' [sbayesrc_noisegrid()] with consecutive panel blocks joined by their cross factors `H_<a>_<a+1>.bin` (the panel's
#' chain). The completed LD factor for blocks s < t is H_s ... H_t-1, and every Gibbs sweep runs along each chain
#' with the contribution of all other blocks taken off the data of the block being updated. Blocks without an H file to
#' the next one end a chain. The noise of eigen direction t of block b is (e_b + tau2_b / lambda_t) / n with the pair
#' (e_k, tau2_m) from `e_grid` x `tau2_grid`, prior weights `weights`_k x `tau2_weights`_m (fixed).
#' The diffuse mixture probabilities are fixed at `pi0`. Annotations are unsupported.
#'
#' @inheritParams sbayesrc
#' @param control [sbayesrc_noisechain_control()].
#' @details Block-local proposals include a Metropolis correction for all other linked blocks.
#'   `block_accept` reports the mean diffuse acceptance probability. `record$beta` and `record$rb`
#'   are totals. Their diffuse counterparts have suffix `_diffuse`. `PIP` and `nnz` are diffuse.
#' @return as [sbayesrc()]; attribute `noise`: list(components = data.table(component, intercept (e), tau2, pi),
#'   block_prob (blocks x components: mean posterior probability after burn-in), block_e = data.table(block, e, tau2:
#'   posterior means per block)).
#' @export
sbayesrc_noisechain <- function(sumstat, ld_dir, ref = NULL, annot = NULL, bin_file = NULL,
                              control = sbayesrc_noisechain_control(), threads = 4L, output = NULL) {
  threads <- .threads(threads)
  d <- .prs_inputs(sumstat, ref, ld_dir)
  ctl <- do.call(sbayesrc_noisechain_control, control)
  if (!is.null(annot) || !is.null(bin_file)) stop("Fixed prior does not support annotations or bins.", call. = FALSE)
  A <- matrix(0, nrow(d$x), 0)
  bin_file <- ""
  t0 <- Sys.time()
  cross <- .prs_chain_links(d, ld_dir)
  res <- sbayesrc_noisechain_cpp(.ld_block_file(ld_dir, d$blocks), cross, d$blocks, d$keep, d$x$Z, d$x$N, d$x$A1Freq, A, bin_file,
                               d$start, d$n_panel, control = ctl, replay = ctl$replay, threads = threads)
  nc <- length(res$comp_e)
  comp <- data.table::data.table(component = seq_len(nc) - 1L, intercept = res$comp_e, tau2 = res$comp_tau2,
                                 pi = res$comp_pi)
  message(sprintf("sbayesrc_noisechain: %d SNPs, cutoff %g, sigma2 %.3g, %.0f nonzero effects, %.1f s",
                  nrow(d$x), res$cutoff, res$sigma2, res$nnz,
                  as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  out <- d$x[, .(CHR, BP37, BP38, A1, A2, A1Freq, Block, Index)]
  out[, `:=`(BETA = res$BETA, BETA_STD = res$BETA_STD, PIP = res$PIP,
             SUPPRESSED = FALSE)]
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
                             block_e = data.table::data.table(block = d$blocks, e = res$block_e, tau2 = res$block_tau2),
                             resid = data.table::rbindlist(lapply(res$resid, data.table::as.data.table)))
  attr(out, "block_accept") <- res$accept
  attr(out, "nnz") <- res$nnz
  attr(out, "vg_beta") <- res$vg_beta  # beta' R beta of the posterior-mean beta (the PRS variance), not the mean vg
  if (length(res$class_prob)) { cp <- res$class_prob; colnames(cp) <- paste0("gam", ctl$gam); attr(out, "class_prob") <- cp }
  attr(out, "trace") <- data.table::as.data.table(res$trace)
  attr(out, "record") <- res$record
  attr(out, "n_bins") <- 0L
  attr(out, "n_suppressed") <- 0L
  .prs_write(out, output)
  out[]
}

#' Control settings of [sbayesrc_noisechain()]
#'
#' [sbayesrc_control()] (`ve` is not used; `gam` and `pi0` set the classes of the beta prior) plus the noise model.
#' @param ... arguments of [sbayesrc_control()]. With NULL chain_burn, warm_burn_fraction
#'   (default 0.5) sets the burn-in fraction. When pi0 is NULL, spike_share (default 0.99)
#'   sets the spike probability, with equal mass across the remaining classes.
#' @param e_grid block noise scales; `weights` their prior weights (normalised).
#' @param tau2_grid block tau2 values; `tau2_weights` their prior weights (normalised).
#' @param class_prob record the posterior probability of every class of the beta prior per SNP (mean after burn-in;
#'   attribute `class_prob`, SNPs x classes).
#' @param sigma2_scale Fixed scaled-inverse-chi-square prior scale for diffuse variance. `nu` is its degrees of freedom.
#' @param sigma2_start Initial diffuse variance. Zero estimates it from the projected summaries.
#' @param pseudo_e,pseudo_tau2 Assumed eigen noise for the pseudo split.
#' @param linked_exact Number of leading SNPs per linked block to update using the full
#'   conditional directly. Other linked SNPs use Metropolis-corrected block proposals.
#' @param noise_every update the noise every this many iterations (0: never).
#' @param e_floor lower bound of e.
#' @param noise_seed seed of the block noise stream across fits.
#' @param resid_blocks block ids whose standardised squared residual per kept eigen direction is recorded.
#' @return a list.
#' @export
sbayesrc_noisechain_control <- function(..., e_grid = c(1, 1.2, 1.6, 2, 4, 8, 16, 32), weights = c(rep(15, 6), 9, 1),
                                       tau2_grid = c(0, 0.0375, 0.07), tau2_weights = c(45, 45, 10), class_prob = FALSE,
                                       noise_every = 1L, e_floor = 1e-3, noise_seed = 11, resid_blocks = integer(0),
                                    sigma2_scale = 1e-5, sigma2_start = 0, pseudo_e = 1, pseudo_tau2 = 0, linked_exact = 1L) {
  c(.prs_chain_control(...),
    list(linked_exact = linked_exact, sigma2_scale = as.numeric(sigma2_scale), sigma2_start = as.numeric(sigma2_start),
         pseudo_e = as.numeric(pseudo_e), pseudo_tau2 = as.numeric(pseudo_tau2),
         e_grid = as.numeric(e_grid), weights = as.numeric(weights),
         tau2_grid = as.numeric(tau2_grid), tau2_weights = as.numeric(tau2_weights),
         class_prob = isTRUE(class_prob),
         noise_every = noise_every, e_floor = as.numeric(e_floor),
         noise_seed = as.numeric(noise_seed), resid_blocks = as.integer(resid_blocks)))
}
