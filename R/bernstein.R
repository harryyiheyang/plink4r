#' Null model with an estimated transformation of the phenotype
#'
#' Fits `h(y) = X beta + e`, `e ~ N(0, 1)`, where `h` is an unknown increasing function estimated together with `beta`
#' by maximum likelihood (a "most likely transformation"; Hothorn, Moest and Buehlmann 2018, Scandinavian Journal of
#' Statistics 45:110-134). It is the null model of [gwas()] and [gxe()] with `family = "bernstein"`.
#'
#' `h` is a polynomial of degree `order` in Bernstein form between the `tail` and `1 - tail` quantiles of `y`, `a` and
#' `b`, and outside them the straight line that continues its value and slope at `a` or `b`:
#' `h(y) = sum_j delta_j C_j((y - a) / (b - a))`, `C_j` the sum of the Bernstein polynomials `j, ..., order`. `h`
#' increases because every `delta_j >= 0`; an increment may be 0 except the first and the last, which are the slopes in
#' the two tails and are positive at the fit. The constant of `h` is the intercept of `X`, and its scale is fixed by the residual
#' variance 1, so `h` has `order` free parameters. With all `delta_j` equal, `h` is a straight line and the model is the
#' ordinary linear model. The likelihood contains the Jacobian `sum log h'(y)`, and the fit is a convex problem in `delta`.
#'
#' The model is one of the distribution of `y` given the covariates, not of its marginal distribution. `y` may have any sign; a
#' phenotype usually analysed as its logarithm can be given as `log(y) ~ ...`.
#'
#' @param formula The null model, `phenotype ~ covariates`, as in [gwas()].
#' @param data data.frame with one row per sample: `id_col` and the columns named in `formula`.
#' @param kinship `NULL`, or the related pairs as in [reml_tau()]. Then `h(y) = X beta + b + e` with
#'   `Var(b + e) = (1 - h2) I + h2 K`: a Gaussian mixed model of the transformed phenotype. The transformation and `h2` are
#'   the joint maximiser of its one restricted likelihood; for a given `h2` the transformation is again a convex problem.
#'   The scale of `h` is that of the variance 1 of `b + e` (for a diagonal of `K` of 1).
#' @param id_col Column of `data` with the sample IDs.
#' @param para Named list overriding [bernstein_para()].
#' @return list(delta, support = c(a, b), loglik = log-likelihood of the phenotype, beta, converged, iterations, n,
#'   h = data.frame(id, y, h): the transformed phenotype of the analysed samples, without a constant); with a related pair also h2, lrt (the
#'   restricted likelihood-ratio statistic of h2 = 0), p_lrt (half chi-square 1), n_related, pairs, evals, h_bound, as [reml_tau()].
#' @export
bernstein_null <- function(formula, data, kinship = NULL, id_col = "IID", para = list()) {
  D <- .mm_design(formula, data, "bernstein", id_col, NULL)
  nl <- .bernstein_fit(D, kinship, .override(bernstein_para(), para), proj = FALSE, robust = FALSE)
  c(nl$est, list(h = data.frame(id = D$ids, y = D$y, h = nl$h)))
}

#' Defaults of [bernstein_null()] and of [gwas()] and [gxe()] with `family = "bernstein"`
#'
#' order 6 degree of the Bernstein polynomial, the number of free parameters of the transformation; tail 0.005 the
#' transformation is a polynomial between the `tail` and `1 - tail` quantiles of the phenotype and a straight line outside
#' them; max_iter 100 Newton steps; tol 1e-5 the fit has converged when the next step is expected to raise the
#' log-likelihood by less; rank_tol 1e-10 a covariate column is aliased (dropped with a warning) when its residual sum
#' of squares on the earlier columns is below rank_tol x its own sum of squares. With kinship: h_max 0.999, h_tol 1e-6, max_eval 100, kin_scale 2 and diag 1
#' are h_max, tol, max_eval, kin_scale and diag of [reml_tau_para()].
#' @export
bernstein_para <- function()
  list(order = 6L, tail = 0.005, max_iter = 100L, tol = 1e-5, rank_tol = 1e-10,
       h_max = 0.999, h_tol = 1e-6, max_eval = 100L, kin_scale = 2, diag = 1)

# The fit of a design D (.mm_design): the estimates (est), the transformed phenotype (h) and, with proj, the null-model
# object of the association streams (null: external pointer, made and read in compiled code only), with robust what the
# sandwich variance needs (without kinship only).
.bernstein_fit <- function(D, kinship, P, proj, robust) {
  kin <- if (is.null(kinship)) NULL else .kin_prepare(kinship, D$ids, P$kin_scale)
  if (length(kin$i)) {
    f <- reml_tau_bernstein_cpp(D$y, D$X, kin$i, kin$j, kin$v, P$diag, as.integer(P$order), P$tail,
                                as.integer(P$max_iter), P$tol, P$h_max, P$h_tol, as.integer(P$max_eval), P$rank_tol, proj)
    lrt <- max(0, f$m2l_0 - f$m2l)
    kv <- list(h2 = f$h, lrt = lrt, p_lrt = if (lrt > 0) 0.5 * stats::pchisq(lrt, 1, lower.tail = FALSE) else 1,
               n_related = f$n_related, pairs = f$pairs, evals = f$evals, h_bound = f$h_bound)
  } else {  # no related pair
    f <- bernstein_null_cpp(D$y, D$X, as.integer(P$order), P$tail, as.integer(P$max_iter), P$tol, P$rank_tol, proj, robust)
    kv <- NULL
  }
  if (!f$converged) warning("The null model did not converge.", call. = FALSE)
  if (length(f$keep) < ncol(D$X))
    warning("Aliased covariate column(s) dropped: ", paste(colnames(D$X)[-f$keep], collapse = ", "), call. = FALSE)
  list(est = c(list(delta = f$delta, support = f$support, loglik = f$loglik,
                    beta = stats::setNames(f$beta, colnames(D$X)[f$keep]), converged = f$converged,
                    iterations = f$iterations, n = length(D$y)), kv),
       h = f$hy, null = f$null)
}

# gwas() with family = "bernstein": the null model is fitted once, then the variants are streamed against it. With r
# the residual h(y) - X beta and A the information of g given the covariates and the transformation
# (bernstein_null.cpp; with kinship reml_tau_bernstein.cpp), BETA = g' r / A and SE = A^-1/2; robust: SE_ROBUST = B^1/2 / A.
.gwas_bernstein <- function(formula, data, out, gf, kinship, robust, id_col, rank_tol, threads, mem_gb, block, para) {
  if (isTRUE(robust) && !is.null(kinship)) stop("Robust standard errors are not available with kinship.", call. = FALSE)
  t0 <- proc.time()[["elapsed"]]
  P <- .override(bernstein_para(), para)
  threads <- .threads(threads); mem_gb <- .mem_gb(mem_gb, threads)
  D <- .mm_design(formula, data, "bernstein", id_col, gf$samples$iid)
  nl <- .bernstein_fit(D, kinship, P, proj = TRUE, robust = isTRUE(robust))
  t1 <- proc.time()[["elapsed"]]
  res <- gwas_kin_stream_cpp(gf$ptr, out, "Z", as.integer(D$srow - 1L), nl$null, rank_tol,
                             threads, mem_gb, as.integer(block))
  t2 <- proc.time()[["elapsed"]]
  invisible(c(list(out = out, variants = res$variants, bytes = res$bytes), .kin_value(nl, "bernstein", res),
              list(time = c(null = t1 - t0, stream = t2 - t1, total = t2 - t0))))
}

# gxe() with family = "bernstein": the null model of .gwas_bernstein, c = Z' r and A (S x S) for Z = [g, g e_1, ...].
.gxe_bernstein <- function(formula, data, exposure, out, int_covar, gf, kinship, robust, id_col, center,
                           rank_tol, threads, mem_gb, block, para) {
  if (isTRUE(robust) && !is.null(kinship)) stop("Robust standard errors are not available with kinship.", call. = FALSE)
  if (is.null(robust)) robust <- is.null(kinship)
  t0 <- proc.time()[["elapsed"]]
  P <- .override(bernstein_para(), para)
  threads <- .threads(threads); mem_gb <- .mem_gb(mem_gb, threads)
  D <- .mm_design(formula, data, "bernstein", id_col, gf$samples$iid)
  I <- .gxe_terms(D, exposure, int_covar, center)
  nl <- .bernstein_fit(D, kinship, P, proj = TRUE, robust = robust)
  t1 <- proc.time()[["elapsed"]]
  res <- gxe_kin_stream_cpp(gf$ptr, out, as.integer(D$srow - 1L), nl$null, I$E, I$n_exp, rank_tol,
                            threads, mem_gb, as.integer(block))
  t2 <- proc.time()[["elapsed"]]
  invisible(c(list(out = out, variants = res$variants, bytes = res$bytes), .kin_value(nl, "bernstein", res),
              list(exposure_terms = I$exposure_terms, int_covar_terms = I$int_covar_terms,
                   time = c(null = t1 - t0, stream = t2 - t1, total = t2 - t0))))
}
