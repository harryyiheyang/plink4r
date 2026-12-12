#' Stratified LD score regression of several traits jointly
#'
#' With \eqn{b_j = (Z_{j1} / \sqrt{N_1}, \dots, Z_{jT} / \sqrt{N_T})},
#' \deqn{E[b_j b_j^\top] = E + \sum_c \ell_{jc} \Omega_c,}
#' \eqn{\Omega_c} the per-SNP genetic covariance of annotation c, \eqn{E} the intercept matrix
#' (\eqn{a_{st} = E_{st} \sqrt{N_s N_t}}: the LDSC intercepts on the diagonal, the cross-trait intercepts (ecov)
#' off it), totals \eqn{\Omega = \sum_c \Omega_c \sum_k A_{kc}} (h2, gcov). Estimated by generalized least squares
#' of all trait pairs at once: under the working covariance \eqn{V_j = E + (\ell_{j0} / M) \Omega} the rotation
#' \eqn{Q} with \eqn{Q^\top E Q = I}, \eqn{Q^\top \Omega Q} diagonal makes the products of the rotated
#' \eqn{Q^\top b_j} uncorrelated, so the joint GLS is exactly \eqn{T(T+1)/2} scalar weighted regressions with the
#' same LD-score regressors, rotated back afterwards. \eqn{E, \Omega} start at \eqn{a = 1}, no ecov, `h2_init`,
#' are updated `n_reweight` times, then fixed. Ridge, \eqn{\lambda} and jackknife as [sldsc_univ()], one
#' \eqn{\lambda} for all rotated regressions (their LOBO errors summed). rg and the intercept correlation
#' \eqn{a_{st} / \sqrt{a_{ss} a_{tt}}} get their SEs from the same jackknife. Only SNPs present in every trait
#' enter; each trait's sample size is the median of its `N`. With one trait it is [sldsc_univ()]. All numerical
#' work is in `src/sldsc_kernel.h`.
#' @param gwas named list of summary statistics (as in [sldsc_univ()]), one per trait.
#' @inheritParams sldsc_univ
#' @return list: `pairs` (trait1, trait2, intercept, total = h2 or gcov, rg, rho_e = intercept correlation, with
#'   SEs), `tau` and `tau_se` (annotations x pairs), `lambda`, `cv`, `jk_total` and `jk_intercept` (LD blocks x
#'   pairs, leave-one-block-out estimates), `E` and `Omega` (final working matrices), `B`, `M`, `M_ref`.
#' @export
sldsc_multi <- function(gwas, ldscore, intercept = TRUE, penalize_base = FALSE, z_max = 50, ld_floor = 1,
                        h2_init = 0.1, eig_floor = 1e-6, n_reweight = 3L, lambda = NULL,
                        lambda_grid = 10^seq(-8, 2, length.out = 100), tol = 1e-12, threads = 0L, pair_chunk = 64L) {
  if (!is.list(gwas) || is.data.frame(gwas) || length(gwas) < 1) stop("gwas: a list of summary statistics", call. = FALSE)
  tr <- if (is.null(names(gwas))) paste0("trait", seq_along(gwas)) else names(gwas)
  gs <- lapply(seq_along(gwas), function(k) .ldsc_gwas(gwas[[k]], tr[k]))
  s <- .sldsc_ld(ldscore)
  key <- s$ld[, intersect(c("Block", "Index", "A1", "A2"), names(s$ld)), with = FALSE]
  Z <- matrix(NA_real_, nrow(key), length(gs))
  N <- numeric(length(gs))
  for (k in seq_along(gs)) {
    i <- .ldsc_at(gs[[k]], key, tr[k])
    Z[, k] <- gs[[k]]$Z[i]
    N[k] <- stats::median(as.numeric(gs[[k]]$N))
  }
  L <- as.matrix(s$ld[, s$L, with = FALSE])
  storage.mode(L) <- "double"
  ok <- rowSums(!is.finite(Z)) == 0 & rowSums(!is.finite(L)) == 0
  if (!any(ok)) stop("no SNP is present in every trait", call. = FALSE)
  o <- which(ok)[order(key$Block[ok], key$Index[ok])]
  ctl <- .sldsc_control(intercept, penalize_base, z_max, ld_floor, h2_init, eig_floor, n_reweight, lambda,
                        lambda_grid, tol, threads, pair_chunk)
  res <- sldsc_multi_cpp(Z[o, , drop = FALSE], N, L[o, , drop = FALSE], match(key$Block[o], unique(key$Block[o])) - 1L,
                         as.numeric(s$acov), as.numeric(s$M), ctl)
  pn <- paste(tr[res$trait1], tr[res$trait2], sep = ":")
  an <- c("base", s$annot)
  list(pairs = data.frame(trait1 = tr[res$trait1], trait2 = tr[res$trait2], intercept = res$intercept,
                          intercept.se = res$intercept.se, total = res$total, total.se = res$total.se,
                          rg = res$rg, rg.se = res$rg.se, rho_e = res$rho_e, rho_e.se = res$rho_e.se),
       tau = matrix(res$tau, length(an), dimnames = list(an, pn)),
       tau_se = matrix(res$tau.se, length(an), dimnames = list(an, pn)),
       lambda = res$lambda, cv = if (is.null(lambda)) data.frame(lambda = lambda_grid, cv = res$cv),
       jk_total = matrix(res$jk_total, res$B, dimnames = list(NULL, pn)),
       jk_intercept = matrix(res$jk_intercept, res$B, dimnames = list(NULL, pn)),
       E = matrix(res$E, length(tr), dimnames = list(tr, tr)), Omega = matrix(res$Omega, length(tr), dimnames = list(tr, tr)),
       B = res$B, M = res$M, M_ref = s$M)
}
