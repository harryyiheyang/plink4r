#' VIPRS with the noise of the eigen data estimated
#'
#' [viprs()] with gcorreml's noise model estimated by nested variational EM: per eigen direction t the noise of w_t is
#' (e + tau2 / lambda_t) / n, direction t of V and w is scaled by 1 / sqrt(e + tau2 / lambda_t) and sigma is held at 1.
#' (1) The pi path of [viprs()] at the starting (e, tau2) (`intercept`, `tau2` of the control). (2) Outer loop at the refitted state: y2_t = n E_q[r_t^2] on the unscaled data, with the posterior-variance
#' term sum_j V_tj^2 Var_q(beta_j); (e, tau2) = argmax -1/2 sum_t [log v_t + y2_t / v_t], v_t = e + tau2 / lambda_t
#' (Fisher scoring, tau2 >= 0); the panel rescaled; refit at the chosen pi; until the relative change of (e, tau2) is
#' below `noise_tol`. (3) The pi path again at the final (e, tau2). The estimates maximise the ELBO, which leaves out
#' the posterior correlations of beta (mean field), not the marginal likelihood. V is held in float32.
#'
#' @inheritParams viprs
#' @param control [viprs_noise_control()].
#' @return as [viprs()]; `hyp` holds the final intercept (e) and tau2 and their starting values; attributes
#'   `noise_path` (per outer iteration: intercept, tau2, the noise log-likelihood, refit and Fisher-scoring iterations,
#'   seconds) and `grid_start` (the pi path at the starting noise).
#' @export
viprs_noise <- function(sumstat, ld_dir, ref = NULL, thresh = 0, control = viprs_noise_control(), threads = 4L,
                        output = NULL) {
  threads <- .threads(threads)
  d <- .prs_inputs(sumstat, ref, ld_dir)
  ctl <- do.call(viprs_noise_control, control)
  t0 <- Sys.time()
  res <- viprs_noise_cpp(.ld_block_file(ld_dir, d$blocks), d$blocks, d$keep, d$x$Z, d$x$N, d$x$A1Freq,
                         thresh = thresh, control = ctl, threads = threads)
  hyp <- res$hyp
  message(sprintf("viprs_noise: %d SNPs, sum k %d; pi %.4g, intercept %.4g, tau2 %.4g, vg %.4f, sigma_eig %.4f, %d outer iterations, %.1f s",
                  as.integer(hyp$n_snps), as.integer(hyp$sum_k), hyp$pi, hyp$intercept, hyp$tau2, hyp$vg,
                  hyp$sigma_eig, nrow(res$extra$noise_path), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  out <- d$x[, .(CHR, BP37, BP38, A1, A2, A1Freq, Block, Index)]
  out[, `:=`(BETA = res$BETA, BETA_STD = res$BETA_STD, PIP = res$PIP)]
  attr(out, "hyp") <- hyp
  attr(out, "grid") <- data.table::as.data.table(res$extra$grid)
  attr(out, "grid_start") <- data.table::as.data.table(res$extra$grid_start)
  attr(out, "noise_path") <- data.table::as.data.table(res$extra$noise_path)
  attr(out, "best_pseudo_r2") <- res$extra$best_pseudo_r2
  attr(out, "pumas_xi") <- res$extra$pumas_xi
  .prs_write(out, output)
  out[]
}

#' Control settings of [viprs_noise()]
#'
#' [viprs_control()] plus the starting noise and the outer noise loop.
#' @param ... arguments of [viprs_control()].
#' @param intercept,tau2 starting (e, tau2).
#' @param noise_maxit,noise_tol outer iterations and the relative change of (e, tau2) that stops them.
#' @param noise_newton_maxit,noise_newton_tol Fisher-scoring iterations and relative tolerance of each M-step.
#' @param e_floor lower bound of e.
#' @param lam_eps eigenvalues at or below are left out of the noise likelihood (w = 0 there).
#' @return a list.
#' @export
viprs_noise_control <- function(..., intercept = 1, tau2 = 0, noise_maxit = 20L, noise_tol = 1e-3, noise_newton_maxit = 50L,
                                noise_newton_tol = 1e-10, e_floor = 1e-3, lam_eps = 1e-8) {
  c(viprs_control(...), list(intercept = as.numeric(intercept), tau2 = as.numeric(tau2),
                             noise_maxit = as.integer(noise_maxit), noise_tol = as.numeric(noise_tol),
                             noise_newton_maxit = as.integer(noise_newton_maxit),
                             noise_newton_tol = as.numeric(noise_newton_tol), e_floor = as.numeric(e_floor),
                             lam_eps = as.numeric(lam_eps)))
}
