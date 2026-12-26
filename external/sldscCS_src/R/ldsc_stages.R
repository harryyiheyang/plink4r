#' Initial S-LDSC on its own
#'
#' Part 1 of the package: ridge S-LDSC with capped Z^2. It reads no LD file and gives no
#' standard errors. The values are those that ldsc_cs_prepare() uses.
#' @inheritParams ldsc_cs_prepare
#' @return A list: coef (Intercept, Baseline and annotations, per SNP), h2, h2_path (the h2
#'   used in the weights of every step, then the final one), and expected, a table with
#'   Block, Index and the expected Z^2 from noise and polygenic background.
#' @export
ldsc_cs_initial <- function(gwas, ldscore, h2_init = 0.1, n_reweight = 1L,
                            control = ldsc_cs_control()) {
  control <- .scs_check(control)
  .scs_start(h2_init,n_reweight)
  x <- .scs_match(gwas,ldscore)
  fit <- ldsc_initial_cpp(x$z,x$N,x$L,x$A,x$block,x$row,length(x$ids),h2_init,
                          as.integer(n_reweight),control)
  list(coef=stats::setNames(fit$coef,c("Intercept","Baseline",x$annotations)),
       h2=fit$h2[length(fit$h2)],h2_path=fit$h2,
       expected=data.frame(Block=x$ids[x$block[x$row]+1L],Index=x$index[x$row],Expected=fit$expected),
       qc=x$qc)
}

#' Signals and LD shape of one block
#'
#' ldsc_cs_signals() chooses the anchors as ldsc_cs_prepare() does, ldsc_cs_signals_susie() as
#' ldsc_cs_prepare_susie() does.
#' @param z,N Z scores and sample sizes of the SNPs of the block.
#' @param R signed LD matrix of the block.
#' @param expected expected Z^2 of every SNP from noise and background, for example from
#'   ldsc_cs_initial(); a single value is recycled.
#' @param pos row of R of every z, increasing; needed when some SNPs of R have no z.
#' @param control settings from ldsc_cs_control(); max_signals (stepwise search) or the
#'   susie_ settings, p_signal and min_cond_var are used.
#' @return A list: signals (rows of R, in the order chosen; largest
#'   marginal Z^2 first for SuSiE), share (their shares of the
#'   joint h2), r (signed shape) and d = r^2 (the local design column).
#' @export
ldsc_cs_signals <- function(z, N, R, expected = 1, pos = seq_along(z), control = ldsc_cs_control()) {
  ldsc_signals_cpp(z,rep_len(N,length(z)),rep_len(expected,length(z)),as.matrix(R),pos,.scs_check(control))
}

#' @rdname ldsc_cs_signals
#' @export
ldsc_cs_signals_susie <- function(z, N, R, expected = 1, pos = seq_along(z), control = ldsc_cs_control()) {
  ldsc_signals_susie_cpp(z,rep_len(N,length(z)),rep_len(expected,length(z)),as.matrix(R),pos,.scs_check(control))
}

#' Blocks that get their own slope
#'
#' @inheritParams ldsc_cs_refit
#' @return A table with Block, Lead_absZ and Open.
#' @export
ldsc_cs_open <- function(cache, control = NULL) {
  settings <- .scs_settings(cache,control)
  data.frame(Block=cache$ids,Lead_absZ=cache$stats$absZ,Open=ldsc_open_cpp(cache$stats,settings$control))
}

#' Residual scales that down-weight badly fitting blocks
#'
#' @param rss mean weighted squared residual of every block.
#' @param count number of regression SNPs of every block; blocks with 0 get scale 1.
#' @param sigma2 residual variance.
#' @param control settings from ldsc_cs_control(); a_cs, b_cs, phi_sparsity, quad_grid and
#'   quad_range are used.
#' @return The scale of every block; its weight is divided by this value.
#' @export
ldsc_cs_residual_scale <- function(rss, count, sigma2, control = ldsc_cs_control()) {
  ldsc_residual_scale_cpp(rss,count,sigma2,.scs_check(control))
}
