#' SBayesRC with a block-level noise scale and one genome-wide tau2
#'
#' [sbayesrc_noise()] with the noise of eigen direction t of block b equal to (e_{z_b} + tau2 / lambda_t) / n: each LD
#' block takes one e_k from `e_grid` (prior weights `weights`, fixed; z_b drawn from its posterior every `noise_every`
#' iterations given the residual of the current draw of beta) or, in the free component (prior weight `free_weight`),
#' its own e_b with the scaled-inverse-chi2(`free_nu`, `free_s2`) prior of SBayesRC's allMixVe truncated to
#' (`free_lo`, `free_hi`), drawn from its posterior; tau2 is one parameter for the genome, estimated by
#' stochastic approximation (SAEM; step 1 in the burn-in, 1 / (it - burn + 1) after it). The beta prior is estimated as in [sbayesrc()] (`pi0` its start).
#'
#' @inheritParams sbayesrc
#' @param control [sbayesrc_noisescale_control()].
#' @return as [sbayesrc()]; attribute `noise`: list(components = data.table(component, fixed, intercept, tau2, pi;
#'   free components at the end of the SAEM, pi as given), block_prob (blocks x components: mean P(z_b = k | r) after burn-in),
#'   trace_pi (iterations x components, constant), trace_free (list(intercept, tau2): iterations x free components)).
#' @export
sbayesrc_noisescale <- function(sumstat, ld_dir, ref = NULL, annot = NULL, bin_file = NULL,
                              control = sbayesrc_noisescale_control(), threads = 4L, output = NULL) {
  threads <- .threads(threads)
  d <- .prs_inputs(sumstat, ref, ld_dir)
  ctl <- do.call(sbayesrc_noisescale_control, control)
  A <- matrix(0, nrow(d$x), 0)
  if (!is.null(annot)) {
    A <- .prs_annot(annot, d$x)
  }
  if (is.null(annot)) bin_file <- "" else {
    if (is.null(bin_file)) bin_file <- file.path(ld_dir, paste0("ldbin", ctl$bin_r2, ".bin"))
    if (!file.exists(bin_file)) stop("LD-bin list not found: ", bin_file, call. = FALSE)
  }
  t0 <- Sys.time()
  res <- sbayesrc_noisescale_cpp(.ld_block_file(ld_dir, d$blocks), d$blocks, d$keep, d$x$Z, d$x$N, d$x$A1Freq, A, bin_file,
                               d$start, d$n_panel, control = ctl, replay = ctl$replay, threads = threads)
  n_sup <- sum(res$suppressed)
  nc <- length(res$comp_e)
  comp <- data.table::data.table(component = seq_len(nc) - 1L, intercept = res$comp_e, tau2 = res$comp_tau2,
                                 pi = res$comp_pi)
  message(sprintf("sbayesrc_noisescale: %d SNPs, cutoff %g, sigma2 %.3g, %.0f nonzero effects, tau2 %.4g, %.1f s",
                  nrow(d$x), res$cutoff, res$sigma2, res$nnz, res$tau2,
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
  attr(out, "noise") <- list(components = comp, tau2 = res$tau2, block_prob = bp, trace_tau2 = res$trace_tau2,
                             block_e = data.table::data.table(block = d$blocks, e = res$block_e),
                             resid = data.table::rbindlist(lapply(res$resid, data.table::as.data.table)))
  attr(out, "nnz") <- res$nnz
  attr(out, "vg_beta") <- res$vg_beta  # beta' R beta of the posterior-mean beta (the PRS variance), not the mean vg
  if (length(res$class_prob)) { cp <- res$class_prob; colnames(cp) <- paste0("gam", ctl$gam); attr(out, "class_prob") <- cp }
  attr(out, "trace") <- data.table::as.data.table(res$trace)
  attr(out, "record") <- res$record
  attr(out, "n_bins") <- res$n_bins
  attr(out, "n_suppressed") <- n_sup
  .prs_write(out, output)
  out[]
}

#' Control settings of [sbayesrc_noisescale()]
#'
#' [sbayesrc_control()] (`ve` is not used; `gam` and `pi0` set the classes of the beta prior) plus the noise model.
#' @param ... arguments of [sbayesrc_control()].
#' @param e_grid block noise scales; `weights` their prior weights (normalised).
#' @param free_weight prior weight of the free component (same scale as `weights`; 0: none).
#' @param free_lo,free_hi range of e in the free component.
#' @param free_nu,free_s2 scaled-inverse-chi2 prior of e in the free component (SBayesRC allMixVe: 4, 0.5).
#' @param free_grid points on log e for the marginal likelihood and the draw of the free component.
#' @param class_prob record the posterior probability of every class of the beta prior per SNP (mean after burn-in;
#'   attribute `class_prob`, SNPs x classes).
#' @param tau2_start starting genome-wide tau2.
#' @param noise_every update the noise every this many iterations (0: never).
#' @param e_floor lower bound of e.
#' @param noise_seed seed of the draws of z (every fit restarts it).
#' @param resid_blocks block ids whose standardised squared residual per kept eigen direction is recorded.
#' @return a list.
#' @export
sbayesrc_noisescale_control <- function(..., e_grid = c(1, 1.2, 1.6, 2, 4, 8, 16, 32), weights = c(rep(15, 6), 9, 1),
                                        free_weight = 0,
                                        free_lo = 8, free_hi = 1000, free_nu = 4, free_s2 = 0.5, free_grid = 100L,
                                        tau2_start = 0.05, class_prob = FALSE,
                                        noise_every = 1L, e_floor = 1e-3, noise_seed = 11, resid_blocks = integer(0)) {
  c(sbayesrc_control(...), list(e_grid = as.numeric(e_grid), weights = as.numeric(weights),
                                free_weight = as.numeric(free_weight), free_lo = as.numeric(free_lo),
                                free_hi = as.numeric(free_hi), free_nu = as.numeric(free_nu),
                                free_s2 = as.numeric(free_s2), free_grid = as.integer(free_grid),
                                tau2_start = as.numeric(tau2_start),
                                class_prob = isTRUE(class_prob),
                                noise_every = as.integer(noise_every), e_floor = as.numeric(e_floor),
                                noise_seed = as.numeric(noise_seed), resid_blocks = as.integer(resid_blocks)))
}
