#' SBayesRC with block-level noise, Markov-completed LD and a one-step adjustment of the prior weights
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
#' @param control [sbayesrc_noiseadapt_control()].
#' @return as [sbayesrc()]; attribute `noise`: list(components = data.table(component, intercept (e), tau2, pi),
#'   block_prob (blocks x components: mean posterior probability after burn-in), block_e = data.table(block, e, tau2:
#'   posterior means per block)).
#' @export
sbayesrc_noiseadapt <- function(sumstat, ld_dir, ref = NULL, annot = NULL, bin_file = NULL,
                              control = sbayesrc_noiseadapt_control(), threads = 4L, output = NULL) {
  threads <- .threads(threads)
  d <- .prs_inputs(sumstat, ref, ld_dir)
  ctl <- do.call(sbayesrc_noiseadapt_control, control)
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
  res <- sbayesrc_noiseadapt_cpp(.ld_block_file(ld_dir, d$blocks), cross, d$blocks, d$keep, d$x$Z, d$x$N, d$x$A1Freq, A, bin_file,
                               d$start, d$n_panel, control = ctl, replay = ctl$replay, threads = threads)
  n_sup <- sum(res$suppressed)
  nc <- length(res$comp_e)
  comp <- data.table::data.table(component = seq_len(nc) - 1L, intercept = res$comp_e, tau2 = res$comp_tau2,
                                 pi = res$comp_pi)
  message(sprintf("sbayesrc_noiseadapt: %d SNPs, cutoff %g, sigma2 %.3g, %.0f nonzero effects, %.1f s",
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
                             block_e = data.table::data.table(block = d$blocks, e = res$block_e, tau2 = res$block_tau2),
                             resid = data.table::rbindlist(lapply(res$resid, data.table::as.data.table)))
  attr(out, "nnz") <- res$nnz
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

#' Control settings of [sbayesrc_noiseadapt()]
#'
#' [sbayesrc_control()] (`ve` is not used; `gam` and `pi0` set the classes of the beta prior) plus the noise model.
#' @param ... arguments of [sbayesrc_control()].
#' @param e_grid block noise scales; `weights` their prior weights (normalised).
#' @param tau2_grid block tau2 values; `tau2_weights` their prior weights (normalised).
#' @param class_prob record the posterior probability of every class of the beta prior per SNP (mean after burn-in;
#'   attribute `class_prob`, SNPs x classes).
#' @param h2_start heritability giving the start of sigma2, h2_start / (M sum_k pi0_k gam_k); <= 0: start from the data.
#' @param adapt_from the one-step adjustment averages over iterations (adapt_from * main_burn, main_burn] of the main fit.
#' @param noise_every update the noise every this many iterations (0: never).
#' @param e_floor lower bound of e.
#' @param noise_seed seed of the draws of z (every fit restarts it).
#' @param resid_blocks block ids whose standardised squared residual per kept eigen direction is recorded.
#' @return a list.
#' @export
sbayesrc_noiseadapt_control <- function(..., e_grid = c(1, 1.2, 1.6, 2, 4, 8, 16, 32), weights = c(rep(15, 6), 9, 1),
                                       tau2_grid = c(0, 0.0375, 0.07), tau2_weights = c(45, 45, 10), class_prob = FALSE,
                                       noise_every = 1L, e_floor = 1e-3, noise_seed = 11, resid_blocks = integer(0),
                                       h2_start = 0, adapt_from = 0.5) {
  c(sbayesrc_control(...), list(e_grid = as.numeric(e_grid), weights = as.numeric(weights),
                                tau2_grid = as.numeric(tau2_grid), tau2_weights = as.numeric(tau2_weights),
                                class_prob = isTRUE(class_prob),
                                noise_every = as.integer(noise_every), e_floor = as.numeric(e_floor),
                                noise_seed = as.numeric(noise_seed), resid_blocks = as.integer(resid_blocks),
                                h2_start = as.numeric(h2_start), adapt_from = as.numeric(adapt_from)))
}
