#' SBayesRC with the noise of the eigen data estimated
#'
#' [sbayesrc()] with gcorreml's noise model inside the sampler: per eigen direction t the noise of w_t is
#' (e + tau2 / lambda_t) / n, and (e, tau2) are drawn in every iteration given the residual of the current draw of beta
#' (independence Metropolis-Hastings under a flat prior on e >= `e_floor`, tau2 >= 0; proposal a bivariate t with
#' `noise_t_df` degrees of freedom at the maximum of the noise likelihood -1/2 sum_t [log v_t + n r_t^2 / v_t], scale
#' the inverse Fisher information); after each draw,
#' direction t of w and of X is scaled by 1 / sqrt(e + tau2 / lambda_t). The cutoff chain and the main fit estimate
#' the noise; the main fit starts from the noise of the chosen chain level. Everything else as [sbayesrc()].
#'
#' @inheritParams sbayesrc
#' @param control [sbayesrc_noise_control()].
#' @return as [sbayesrc()]; attribute `noise` holds the posterior means of intercept (e) and tau2 after burn-in, their
#'   starting values and the MH acceptance rate; `trace` adds intercept and tau2 per iteration of the main fit.
#' @export
sbayesrc_noise <- function(sumstat, ld_dir, ref = NULL, annot = NULL, bin_file = NULL,
                           control = sbayesrc_noise_control(), threads = 4L, output = NULL) {
  threads <- .threads(threads)
  d <- .prs_inputs(sumstat, ref, ld_dir)
  ctl <- do.call(sbayesrc_noise_control, control)
  A <- matrix(0, nrow(d$x), 0)
  if (!is.null(annot)) {
    A <- .prs_annot(annot, d$x)
  }
  if (is.null(annot)) bin_file <- "" else {
    if (is.null(bin_file)) bin_file <- file.path(ld_dir, paste0("ldbin", ctl$bin_r2, ".bin"))
    if (!file.exists(bin_file)) stop("LD-bin list not found: ", bin_file, call. = FALSE)
  }
  t0 <- Sys.time()
  res <- sbayesrc_noise_cpp(.ld_block_file(ld_dir, d$blocks), d$blocks, d$keep, d$x$Z, d$x$N, d$x$A1Freq, A, bin_file,
                            d$start, d$n_panel, control = ctl, replay = ctl$replay, threads = threads)
  n_sup <- sum(res$suppressed)
  message(sprintf(paste("sbayesrc_noise: %d SNPs (%d suppressed in %.0f LD bins), cutoff %g, sigma2 %.3g, %.0f nonzero",
                        "effects, intercept %.4g, tau2 %.4g, %.1f s"),
                  nrow(d$x), n_sup, res$n_bins, res$cutoff, res$sigma2, res$nnz, res$intercept, res$tau2,
                  as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  out <- d$x[, .(CHR, BP37, BP38, A1, A2, A1Freq, Block, Index)]
  out[, `:=`(BETA = res$BETA, BETA_STD = res$BETA_STD, PIP = res$PIP,
             SUPPRESSED = if (length(res$suppressed)) res$suppressed else FALSE)]
  th <- res$theta
  dimnames(th) <- list(paste0("level", seq_len(nrow(th))), c("intercept", colnames(A)))
  attr(out, "chain") <- data.table::as.data.table(res$chain)
  attr(out, "cutoff") <- res$cutoff
  attr(out, "theta") <- th
  attr(out, "sigma2") <- res$sigma2
  attr(out, "sigma_eig") <- res$sigma_eig
  attr(out, "noise") <- c(intercept = res$intercept, tau2 = res$tau2, intercept_start = res$intercept_start,
                          tau2_start = res$tau2_start, mh_accept = res$noise_mh_accept)
  attr(out, "nnz") <- res$nnz
  attr(out, "trace") <- data.table::as.data.table(res$trace)
  attr(out, "record") <- res$record
  attr(out, "n_bins") <- res$n_bins
  attr(out, "n_suppressed") <- n_sup
  .prs_write(out, output)
  out[]
}

#' Control settings of [sbayesrc_noise()]
#'
#' [sbayesrc_control()] (`ve` is not used) plus the starting noise and the noise step.
#' @param ... arguments of [sbayesrc_control()].
#' @param intercept,tau2 starting (e, tau2).
#' @param noise_every draw (e, tau2) every this many iterations (0: never, the noise stays at its start).
#' @param noise_maxit,noise_tol Fisher-scoring iterations and relative tolerance of the maximum of the noise likelihood
#'   (centre of the MH proposal).
#' @param e_floor lower bound of e.
#' @param noise_t_df degrees of freedom of the t proposal (heavier tails than the likelihood: a start many standard
#'   errors from the maximum is left at once).
#' @param noise_seed seed of the noise step (every fit restarts it).
#' @return a list.
#' @export
sbayesrc_noise_control <- function(..., intercept = 1, tau2 = 0, noise_every = 1L, noise_maxit = 50L, noise_tol = 1e-10, e_floor = 1e-3,
                                   noise_t_df = 4, noise_seed = 11) {
  c(sbayesrc_control(...), list(intercept = as.numeric(intercept), tau2 = as.numeric(tau2),
                                noise_every = as.integer(noise_every), noise_maxit = as.integer(noise_maxit),
                                noise_tol = as.numeric(noise_tol), e_floor = as.numeric(e_floor),
                                noise_t_df = as.numeric(noise_t_df), noise_seed = as.numeric(noise_seed)))
}
