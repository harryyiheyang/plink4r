#' Stratified LD score regression of one trait with a universal ridge
#'
#' With \eqn{b_j = Z_j / \sqrt{N}},
#' \deqn{E[b_j^2] = a / N + \sum_c \tau_c \ell_{jc},}
#' \eqn{\ell_{jc}} the LD score of annotation c (`L2` the all-ones annotation, then `L2_<name>`), \eqn{\tau_c} the
#' per-SNP variance of annotation c and \eqn{a} the LDSC intercept; \eqn{h^2 = \sum_c \tau_c \sum_k A_{kc}} over
#' the reference SNPs (the rows of `ldscore`). Z is truncated to `[-z_max, z_max]`. Weights
#' \eqn{1 / \max(\code{ld\_floor}, \ell_{j0}) / (2 (a/N + h^2 \ell_{j0} / M)^2)}, first at `h2_init` and
#' \eqn{a = 1}, then `n_reweight` times at the current unpenalized fit, then fixed. Ridge as polyfun: every
#' \eqn{\tau_c} except the base (unless `penalize_base`) gets \eqn{\lambda d_c \tau_c^2}, \eqn{d_c} the squared
#' norm of its weighted column after projecting out the intercept; \eqn{\lambda} from `lambda_grid` by
#' leave-one-LD-block-out held-out weighted squared error (`lambda = NULL`), or given (`lambda = 0`: no ridge).
#' Standard errors: leave-one-LD-block-out jackknife at the chosen \eqn{\lambda}. It is [sldsc_multi()] with one
#' trait. The sample size is the median of `N`. All numerical work is in `src/sldsc_kernel.h`.
#' @param gwas summary statistics with Z, N, Block, Index (output of summarystat_tidy() or sumstat_impute()).
#' @param ldscore LD scores of the reference SNPs: Block, Index, L2, and L2_<name>, A_<name> per annotation.
#' @param intercept TRUE: \eqn{a} estimated; FALSE: fixed at 1.
#' @param penalize_base TRUE: the base \eqn{\tau} is penalized as well.
#' @param z_max Z-scores are truncated to `[-z_max, z_max]`.
#' @param ld_floor the weights use \eqn{1 / \max(\code{ld\_floor}, \ell_{j0})}.
#' @param h2_init heritability in the first weights.
#' @param eig_floor (multi-trait) smallest eigenvalue of the working intercept matrix, relative to its largest.
#' @param n_reweight weight updates before the final fit.
#' @param lambda ridge parameter; `NULL` chooses it from `lambda_grid`.
#' @param lambda_grid candidate \eqn{\lambda} (polyfun's grid by default).
#' @param tol annotation columns with \eqn{d_c \le} `tol` times the largest are dropped (\eqn{\tau_c} NA).
#' @param threads OpenMP threads; 0 takes them from [plink4r_resources()].
#' @param pair_chunk (multi-trait) rotated trait pairs whose block sums are held in memory at once.
#' @return list: `summary` (Intercept, h2 and their SEs), `tau` (Annotation, tau, SE), `lambda`, `cv`
#'   (LOBO error minus its minimum along `lambda_grid`, `lambda = NULL` only), `jk_h2` (leave-one-block-out h2),
#'   `B` (LD blocks), `M` (regression SNPs), `M_ref`.
#' @export
sldsc_univ <- function(gwas, ldscore, intercept = TRUE, penalize_base = FALSE, z_max = 50, ld_floor = 1,
                       h2_init = 0.1, eig_floor = 1e-6, n_reweight = 3L, lambda = NULL,
                       lambda_grid = 10^seq(-8, 2, length.out = 100), tol = 1e-12, threads = 0L, pair_chunk = 64L) {
  g <- .ldsc_gwas(gwas)
  s <- .sldsc_ld(ldscore)
  i <- .ldsc_at(s$ld, g, "ldscore")
  g <- g[!is.na(i)]; i <- i[!is.na(i)]
  L <- as.matrix(s$ld[i, s$L, with = FALSE])
  storage.mode(L) <- "double"
  ok <- rowSums(!is.finite(L)) == 0
  g <- g[ok]; L <- L[ok, , drop = FALSE]
  o <- order(g$Block, g$Index)
  g <- g[o]; L <- L[o, , drop = FALSE]
  ctl <- .sldsc_control(intercept, penalize_base, z_max, ld_floor, h2_init, eig_floor, n_reweight, lambda,
                        lambda_grid, tol, threads, pair_chunk)
  res <- sldsc_univ_cpp(g$Z, stats::median(as.numeric(g$N)), L, match(g$Block, unique(g$Block)) - 1L,
                        as.numeric(s$acov), as.numeric(s$M), ctl)
  list(summary = data.frame(Parameter = c("Intercept", "h2"), Estimate = c(res$intercept, res$h2),
                            SE = c(res$intercept.se, res$h2.se)),
       tau = data.frame(Annotation = c("base", s$annot), tau = res$tau, SE = res$tau.se),
       lambda = res$lambda, cv = if (is.null(lambda)) data.frame(lambda = lambda_grid, cv = res$cv),
       jk_h2 = res$jk_h2, B = res$B, M = res$M, M_ref = s$M)
}
