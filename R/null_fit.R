#' Fit the null model of a scan
#'
#' Fits the model of the phenotype on the covariates (and, for [gxe()], the exposures) that [gwas()] and [gxe()] test every
#' variant against. To use a model fitted elsewhere, see [null_model()].
#'
#' Given a fit of another package instead of a formula (any that [null_model()] takes) and a `kinship`, the same models
#' are fitted with the kinship from there: its samples, its design, and its estimates to start from. The smooths of a
#' `gam()` keep their smoothing parameters; the kinship variance and all coefficients are estimated again, the smooths as
#' random effects whose variances keep their proportion to that of the residuals (linear) or their value (logistic). A
#' `BoxCox()` fit gives its phenotype, covariates and order; the transformation is estimated again with the basis of
#' [bernstein_null()]. A fit with an `offset` is not accepted.
#'
#' Without `kinship`: least squares, logistic regression, the Cox partial-likelihood fit (Breslow ties), or the
#' transformation model of [bernstein_null()]. With `kinship` the null model accounts for the similarity of relatives
#' through a sparse kinship matrix `K`. Linear: the mixed model `formula + b`, `b ~ N(0, tau K)`, by REML (as fastGWA, Jiang
#' et al. 2019). Logistic and Cox: the marginal model in which the Pearson residuals of relatives have correlation `h K_ij`
#' (Cox: on the records of the life table of the data); see [reml_tau()]. `"bernstein"`: `h(y)` follows the linear mixed
#' model, `h` and the kinship variance estimated together. Samples without a listed relative enter as in the ordinary
#' model.
#'
#' @param model The null model: a fit, or a formula, `phenotype ~ covariates`, as for [stats::glm()]: e.g. `y ~ age + sex + PC1`,
#'   `y ~ 1` without covariates; transformations, factors and interactions among covariates as in base R. Logistic:
#'   the phenotype is coded 0/1 (or 1/2, PLINK case/control). Cox: `cbind(time, status)` (or `survival::Surv(time,
#'   status)`), `status` 1 for an event and 0 for censoring. Every variable must be a column of `data`; `.` and
#'   `offset()` are not accepted.
#' @param data With a formula: data.frame with one row per sample: the IDs and the columns named in `formula`. Samples with a missing value
#'   in any of them are left out. A covariate that is not finite after its transformation (e.g. `log(0)`) in one of the
#'   analysed samples is an error. The scans need every sample of the null model in the genotype file: take the others
#'   out first.
#' @param family With a formula: `"gaussian"` (linear), `"binomial"` (logistic), `"cox"` (proportional hazards) or `"bernstein"`
#'   (linear after an estimated increasing transformation of the phenotype).
#' @param kinship `NULL` (the samples are taken as unrelated), or the related pairs as a three-column data.frame: ID, ID,
#'   kinship coefficient (see [reml_tau()]).
#' @param id With a formula: the column of `data` with the sample IDs (.psam / .fam IID). With a fit: the sample IDs
#'   themselves, as in [null_model()].
#' @param para Named list overriding [reml_tau_para()] (with `kinship`, and for the Cox model) or [bernstein_para()].
#' @return As [null_model()]; `est` holds the estimates as [reml_tau()] and [bernstein_null()] return them.
#' @examples
#' G <- matrix(rbinom(200 * 50, 2, 0.3), 200)
#' X <- geno_construct(G, paste0("1:", 1:50, ":A:G"), paste0("s", 1:200))
#' d <- data.frame(IID = X$sample, y = rnorm(200), age = rnorm(200, 50, 10), smoke = rbinom(200, 1, 0.3))
#' null <- null_fit(y ~ age + smoke, d)
#' null
#' @export
null_fit <- function(model, data, family = c("gaussian", "binomial", "cox", "bernstein"), kinship = NULL, id = "IID",
                     para = list()) {
  if (inherits(model, "formula")) {
    family <- match.arg(family)
    D <- .mm_design(model, data, family, id)
    if (family == "binomial") .warn_separated(D, D$y)
    return(.fit_design_null(D, D, family, kinship, para))
  }
  if (!missing(data) || !missing(family)) stop("data and family go with a formula, not with a fit.", call. = FALSE)
  if (is.null(kinship)) stop("Without a kinship there is nothing to fit: use null_model().", call. = FALSE)
  P <- .read_fit(model)
  off <- if (is.null(model$offset)) stats::model.offset(stats::model.frame(model)) else model$offset
  if (any(off != 0)) stop("A fit with an offset is not accepted with a kinship.", call. = FALSE)
  if (P$family == "binomial") .warn_separated(P$design, P$y)
  D <- list(ids = .fit_ids(P$left_out, id, P$n), y = P$y, status = P$status, X = if (is.null(P$X)) P$design$X else P$X)
  if (P$family == "bernstein" && is.null(para$order)) para$order <- P$order
  .fit_design_null(D, P$design, P$family, kinship, para, P$start)
}

# The null model of the samples D (.mm_design: ids, y, status, X); design: the columns gxe() can take; start: .reml_null.
.fit_design_null <- function(D, design, family, kinship, para, start = list()) {
  if (family == "bernstein") {
    nl <- .bernstein_fit(D, kinship, .override(bernstein_para(), para), proj = TRUE)
  } else if (is.null(kinship) && family != "cox") {
    if (length(para)) stop("para is used with kinship, or for a Cox or Bernstein model, only.", call. = FALSE)
    nl <- .glm_null(D, family)
  } else {  # the Cox model of unrelated samples is that with no related pair
    if (is.null(kinship)) kinship <- data.frame(character(0), character(0), numeric(0))
    nl <- .reml_null(D, kinship, family, .reml_para(para), proj = TRUE, start = start)
  }
  .new_null(D$ids, family, nl$null, length(nl$est$beta), design, nl$est,
            robust = is.null(kinship) && family %in% c("gaussian", "bernstein"))
}

# Linear or logistic regression of a design (.mm_design) of unrelated samples, reduced as null_model() does.
.glm_null <- function(D, family) {
  fit <- if (family == "gaussian") stats::lm.fit(D$X, D$y) else suppressWarnings(  # separation: .warn_separated()
    stats::glm.fit(D$X, D$y, family = stats::binomial()))
  if (family == "binomial" && !fit$converged) warning("The null model did not converge.", call. = FALSE)
  mu <- fit$fitted.values
  f <- null_unpenalised_cpp(D$X, D$y - mu, mu, family, .mu_min)
  b <- stats::coef(fit)
  if (anyNA(b)) warning("Aliased covariate column(s) dropped: ", paste(names(b)[is.na(b)], collapse = ", "), call. = FALSE)
  list(est = list(beta = b[!is.na(b)], n = length(D$y), converged = family == "gaussian" || fit$converged), null = f$null)
}
