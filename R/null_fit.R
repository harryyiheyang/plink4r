#' Fit the null model of a scan
#'
#' Fits the model of the phenotype on the covariates (and, for [gxe()], the exposures) that [gwas()] and [gxe()] test every
#' variant against. To use a model fitted elsewhere, see [null_model()].
#'
#' Without `kinship`: least squares, logistic regression, the Cox partial-likelihood fit (Breslow ties), or the
#' transformation model of [bernstein_null()]. With `kinship` the null model accounts for the similarity of relatives
#' through a sparse kinship matrix `K`. Linear: the mixed model `formula + b`, `b ~ N(0, tau K)`, by REML (as fastGWA, Jiang
#' et al. 2019). Logistic and Cox: the marginal model in which the Pearson residuals of relatives have correlation `h K_ij`
#' (Cox: on the records of the life table of the data); see [reml_tau()]. `"bernstein"`: `h(y)` follows the linear mixed
#' model, `h` and the kinship variance estimated together. Samples without a listed relative enter as in the ordinary
#' model.
#'
#' @param formula The null model, `phenotype ~ covariates`, as for [stats::glm()]: e.g. `y ~ age + sex + PC1`,
#'   `y ~ 1` without covariates; transformations, factors and interactions among covariates as in base R. Logistic:
#'   the phenotype is coded 0/1 (or 1/2, PLINK case/control). Cox: `cbind(time, status)` (or `survival::Surv(time,
#'   status)`), `status` 1 for an event and 0 for censoring. Every variable must be a column of `data`; `.` and
#'   `offset()` are not accepted.
#' @param data data.frame with one row per sample: the IDs and the columns named in `formula`. Samples with a missing value
#'   in any of them are left out. A covariate that is not finite after its transformation (e.g. `log(0)`) in one of the
#'   analysed samples is an error. The scans need every sample of the null model in the genotype file: take the others
#'   out first.
#' @param family `"gaussian"` (linear), `"binomial"` (logistic), `"cox"` (proportional hazards) or `"bernstein"`
#'   (linear after an estimated increasing transformation of the phenotype).
#' @param kinship `NULL` (the samples are taken as unrelated), or the related pairs as a three-column data.frame: ID, ID,
#'   kinship coefficient (see [reml_tau()]).
#' @param id Column of `data` with the sample IDs (.psam / .fam IID).
#' @param para Named list overriding [reml_tau_para()] (with `kinship`, and for the Cox model) or [bernstein_para()].
#' @return As [null_model()]; `est` holds the estimates as [reml_tau()] and [bernstein_null()] return them.
#' @export
null_fit <- function(formula, data, family = c("gaussian", "binomial", "cox", "bernstein"), kinship = NULL, id = "IID",
                     para = list()) {
  family <- match.arg(family)
  D <- .mm_design(formula, data, family, id)
  if (family == "binomial") .warn_separated(D, D$y)
  if (family == "bernstein") {
    nl <- .bernstein_fit(D, kinship, .override(bernstein_para(), para), proj = TRUE)
  } else if (is.null(kinship) && family != "cox") {
    if (length(para)) stop("para is used with kinship, or for a Cox or Bernstein model, only.", call. = FALSE)
    nl <- .glm_null(D, family)
  } else {  # the Cox model of unrelated samples is that with no related pair
    if (is.null(kinship)) kinship <- data.frame(character(0), character(0), numeric(0))
    nl <- .reml_null(D, kinship, family, .reml_para(para), proj = TRUE)
  }
  .new_null(D$ids, family, nl$null, length(nl$est$beta), D, nl$est,
            robust = is.null(kinship) && family %in% c("gaussian", "bernstein"))
}

# Linear or logistic regression of a design (.mm_design) of unrelated samples, reduced as null_model() does.
.glm_null <- function(D, family) {
  fit <- if (family == "gaussian") stats::lm.fit(D$X, D$y) else suppressWarnings(  # separation: .warn_separated()
    stats::glm.fit(D$X, D$y, family = stats::binomial()))
  if (family == "binomial" && !fit$converged) warning("The null model did not converge.", call. = FALSE)
  mu <- fit$fitted.values
  f <- null_unpenalised_cpp(D$X, D$y - mu, if (family == "binomial") mu * (1 - mu) else numeric(0), .w_min)
  b <- stats::coef(fit)
  if (anyNA(b)) warning("Aliased covariate column(s) dropped: ", paste(names(b)[is.na(b)], collapse = ", "), call. = FALSE)
  list(est = list(beta = b[!is.na(b)], n = length(D$y), converged = family == "gaussian" || fit$converged), null = f$null)
}
