#' SBayesRC with a mixture of noise levels over the LD blocks
#'
#' [sbayesrc_noise()] with the noise of each LD block drawn from a mixture shared by the genome: per block b and kept
#' eigen direction t the noise of w_t is (e_{z_b} + tau2_{z_b} / lambda_t) / n, z_b one component for the whole block,
#' P(z_b = k) = pi_k with the weights pi fixed (`weights`, normalised; not sampled). The components are fixed ones (`fix_e`, `fix_tau2`; the first should be (1, 0), no inflation)
#' and free ones (started at `free_e`, `free_tau2`, estimated). Every `noise_every` iterations, given the residual r of
#' the current draw of beta: z_b | r with P(z_b = k) proportional to pi_k exp(l_b(e_k, tau2_k)), l_b the noise
#' log-likelihood -1/2 sum_{t in b} [log v_t + n r_t^2 / v_t]; each free
#' component by one stochastic-approximation (SAEM) step theta += a I(theta)^{-1} score(theta) on the directions of its
#' blocks, a = 1 in the burn-in and 1 / (it - burn + 1) after it: a point estimate at the maximum of the marginal
#' likelihood (beta integrated out by the sampler), not a draw (unchanged when no block is in it); the free components
#' ordered by e; then every block rescaled to its
#' component. The cutoff chain and the main fit both run it; the main fit starts from the state of the chosen level.
#'
#' @inheritParams sbayesrc
#' @param control [sbayesrc_noisemix_control()].
#' @return as [sbayesrc()]; attribute `noise`: list(components = data.table(component, fixed, intercept, tau2, pi;
#'   free components at the end of the SAEM, pi as given), block_prob (blocks x components: mean P(z_b = k | r) after burn-in),
#'   trace_pi (iterations x components, constant), trace_free (list(intercept, tau2): iterations x free components)).
#' @export
sbayesrc_noisemix <- function(sumstat, ld_dir, ref = NULL, annot = NULL, bin_file = NULL,
                              control = sbayesrc_noisemix_control(), threads = 4L, output = NULL) {
  threads <- .threads(threads)
  d <- .prs_inputs(sumstat, ref, ld_dir)
  ctl <- do.call(sbayesrc_noisemix_control, control)
  A <- matrix(0, nrow(d$x), 0)
  if (!is.null(annot)) {
    A <- .prs_annot(annot, d$x)
  }
  if (is.null(annot)) bin_file <- "" else {
    if (is.null(bin_file)) bin_file <- file.path(ld_dir, paste0("ldbin", ctl$bin_r2, ".bin"))
    if (!file.exists(bin_file)) stop("LD-bin list not found: ", bin_file, call. = FALSE)
  }
  t0 <- Sys.time()
  res <- sbayesrc_noisemix_cpp(.ld_block_file(ld_dir, d$blocks), d$blocks, d$keep, d$x$Z, d$x$N, d$x$A1Freq, A, bin_file,
                               d$start, d$n_panel, control = ctl, replay = ctl$replay, threads = threads)
  n_sup <- sum(res$suppressed)
  nc <- length(res$comp_e)
  comp <- data.table::data.table(component = seq_len(nc) - 1L, fixed = seq_len(nc) <= res$n_fixed,
                                 intercept = res$comp_e, tau2 = res$comp_tau2, pi = res$comp_pi)
  message(sprintf("sbayesrc_noisemix: %d SNPs, cutoff %g, sigma2 %.3g, %.0f nonzero effects, pi %s, %.1f s",
                  nrow(d$x), res$cutoff, res$sigma2, res$nnz, paste(sprintf("%.3f", res$comp_pi), collapse = "/"),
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
  attr(out, "noise") <- list(components = comp, block_prob = bp, trace_pi = res$trace_pi, trace_free = res$trace_free,
                             resid = data.table::rbindlist(lapply(res$resid, data.table::as.data.table)))
  attr(out, "nnz") <- res$nnz
  attr(out, "trace") <- data.table::as.data.table(res$trace)
  attr(out, "record") <- res$record
  attr(out, "n_bins") <- res$n_bins
  attr(out, "n_suppressed") <- n_sup
  .prs_write(out, output)
  out[]
}

#' Control settings of [sbayesrc_noisemix()]
#'
#' [sbayesrc_control()] (`ve` is not used) plus the noise mixture.
#' @param ... arguments of [sbayesrc_control()].
#' @param fix_e,fix_tau2 fixed components (the first (1, 0): no inflation).
#' @param free_e,free_tau2 starting values of the free components (estimated).
#' @param weights mixture weights pi, one value per component (fixed first, then free), normalised to sum 1.
#' @param noise_every update the mixture every this many iterations (0: never).
#' @param e_floor lower bound of e.
#' @param noise_seed seed of the draws of z (every fit restarts it).
#' @param resid_blocks block ids whose standardised squared residual n r_t^2 / v_t per kept eigen direction is recorded
#'   (mean after burn-in of the main fit; attribute noise$resid).
#' @return a list.
#' @export
sbayesrc_noisemix_control <- function(..., fix_e = c(1, 1.3, 1.8, 2.5), fix_tau2 = c(0, 0.02, 0.05, 0.10),
                                      free_e = 2, free_tau2 = 0.05, weights = rep(1, 5), noise_every = 1L,
                                      e_floor = 1e-3, noise_seed = 11, resid_blocks = integer(0)) {
  c(sbayesrc_control(...), list(fix_e = as.numeric(fix_e), fix_tau2 = as.numeric(fix_tau2),
                                free_e = as.numeric(free_e), free_tau2 = as.numeric(free_tau2),
                                weights = as.numeric(weights), noise_every = as.integer(noise_every),
                                e_floor = as.numeric(e_floor), resid_blocks = as.integer(resid_blocks),
                                noise_seed = as.numeric(noise_seed)))
}
