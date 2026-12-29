#' The null model of a scan, from a model that has been fitted
#'
#' [gwas()] and [gxe()] test every variant against one null model: that of the phenotype on the covariates (and, for
#' [gxe()], the exposures), without the variant. `null_model()` takes it from a fit of another package. It fits nothing: the
#' residuals, the weights and the covariance of the coefficients are read from the fit and reduced to what a scan needs.
#' [null_fit()] fits the null model here instead, and adds a kinship to a fit.
#'
#' Accepted are the results of
#' * [stats::lm()];
#' * [stats::glm()] with `gaussian()` (identity link) or `binomial()` (logit link);
#' * `mgcv::gam()` and `mgcv::bam()` with the same two families;
#' * `survival::coxph()` of right-censored times with `ties = "breslow"` (or no tied event times), without `strata()`,
#'   `cluster()`, `tt()` or penalised terms;
#' * `tram::BoxCox()` of a phenotype observed exactly (a numeric variable), without strata, scale terms or frailty: the
#'   model of [bernstein_null()], with the basis of the fit.
#'
#' Anything else is an error, a fit of a class derived from these included. The phenotype of a logistic model is 0/1.
#' Prior weights are not accepted; an `offset` is, except by `BoxCox()`.
#'
#' A `gam` enters with its smooths as they were penalised: at the smoothing parameters of the fit, the covariance `Vp` of
#' its coefficients is that of a model with the smooths as Gaussian random effects, and a variant gets the generalised
#' least squares of that model (one step from the fit for the logistic one). So a linear model gives what
#' `gam(... + g, sp = <those of the fit>)` gives, its residual variance estimated on the degrees of freedom on which the
#' fit estimated its own.
#'
#' A logistic model in which one level of a covariate has only cases or no case has no finite estimate for it. This is
#' warned of; the tests of the variants are not harmed by it, as those samples then carry no information. A penalised
#' term, e.g. `s(centre, bs = "re")` of `mgcv::gam()`, gives a finite estimate.
#'
#' @param fit The fit.
#' @param id Sample IDs (those of the .psam / .fam IID): one for each sample of the fit, or for each row of the data it
#'   was given (those left out for a missing value are then taken out here too).
#' @return An object of class `plink4r_null`: a list with `ids`, `family`, `n`, `rank` (of the covariates), `est` (the
#'   estimates of the fit) and, for compiled code, the null model itself. That one is in memory only: it is lost when the
#'   object is saved.
#' @export
null_model <- function(fit, id) {
  P <- .read_fit(fit)
  ids <- .fit_ids(P$left_out, id, P$n)
  if (P$family == "binomial") .warn_separated(P$design, P$y)
  f <- P$reduce()
  .new_null(ids, P$family, f$null, f$rank, P$design, est = list(beta = stats::coef(fit), n = P$n),
            robust = P$family %in% c("gaussian", "bernstein"))
}

#' @export
print.plink4r_null <- function(x, ...) {
  what <- c(gaussian = "linear", binomial = "logistic", cox = "Cox", bernstein = "transformation (Bernstein)")
  cat("Null model: ", what[[x$family]], "\n", x$n, " samples, covariates of rank ", x$rank, "\n", sep = "")
  if (!is.null(x$est$h2)) cat("h2 = ", format(x$est$h2), ", ", x$est$n_related, " samples with a relative\n", sep = "")
  v <- unique(c(x$design$labels, names(x$design$smooth)))
  if (length(v)) cat("Terms gxe() can take:", paste(v, collapse = ", "), "\n")
  invisible(x)
}

# The object of null_model() and null_fit(). null: the external pointer; design: the columns gxe() can take its exposures
# from: X, assign (the term of each column) and labels (.mm_design), and smooth, a data.frame of the variables of smooths;
# robust: whether gxe() adds robust standard errors unasked.
.new_null <- function(ids, family, null, rank, design, est, robust) {
  structure(list(ids = ids, family = family, n = length(ids), rank = rank, est = est, robust = robust,
                 design = design[c("X", "assign", "labels", "smooth")], null = null), class = "plink4r_null")
}

# ---- what is read of a fit: n, family, y (the phenotype; Cox: the time, with status), design, left_out (the rows left out
# for a missing value), reduce(), which makes the null model in C++ as it was fitted, and for a fit with kinship from there
# (null_fit) start (.reml_null) and, where it is not that of design, the matrix X of all columns.
.read_fit <- function(fit)
  switch(class(fit)[1L], lm = .from_lm(fit), glm = .from_glm(fit), gam = , bam = .from_gam(fit),
         coxph = , coxph.null = .from_coxph(fit), BoxCox = .from_boxcox(fit),
         stop("The null model must be a fit of lm(), glm(), gam(), bam(), coxph() or BoxCox(), not of class ",
              paste(class(fit), collapse = " / "), ".", call. = FALSE))

.from_lm <- function(fit) {
  if (!is.null(fit$weights)) stop("A fit with prior weights is not accepted.", call. = FALSE)
  D <- .fit_design(fit)
  list(n = nrow(D$X), family = "gaussian", design = D, y = as.numeric(fit$fitted.values + fit$residuals), left_out = fit$na.action,
       reduce = function() null_unpenalised_cpp(D$X, as.numeric(fit$residuals), numeric(0), "gaussian", .mu_min))
}

.from_glm <- function(fit) {
  family <- .fit_family(fit)
  D <- .fit_design(fit)
  y <- as.numeric(fit$y); mu <- as.numeric(fit$fitted.values)
  if (length(y) != nrow(D$X)) stop("The fit does not hold its phenotype (y = TRUE).", call. = FALSE)
  if (!isTRUE(fit$converged)) warning("The null model did not converge.", call. = FALSE)
  list(n = nrow(D$X), family = family, design = D, y = y, left_out = fit$na.action,
       start = list(eta = fit$linear.predictors),
       reduce = function() null_unpenalised_cpp(D$X, y - mu, mu, family, .mu_min))
}

.from_gam <- function(fit) {
  .need("mgcv")
  family <- .fit_family(fit)
  if (!is.null(fit$AR1.rho) && fit$AR1.rho != 0) stop("A bam() fit with rho is not accepted.", call. = FALSE)
  if (!isTRUE(fit$converged) && !is.null(fit$converged)) warning("The null model did not converge.", call. = FALSE)
  y <- as.numeric(fit$y); mu <- as.numeric(fit$fitted.values)
  left_out <- fit$na.action
  fit$na.action <- NULL  # the design of the samples of the fit, without rows for the others
  X <- stats::predict(fit, type = "lpmatrix")
  if (nrow(X) != length(y)) stop("The design of the fit does not match its samples.", call. = FALSE)
  D <- list(X = X[, seq_len(fit$nsdf), drop = FALSE], assign = fit$assign, labels = .gam_labels(fit),
            smooth = .smooth_variables(fit))
  list(n = length(y), family = family, design = D, y = y, left_out = left_out, X = X,
       start = list(eta = fit$linear.predictors, Vp = fit$Vp, s2 = fit$sig2),
       reduce = function() null_penalised_cpp(X, fit$Vp, fit$sig2, y - mu, mu, family, .mu_min, sum(y * (y - mu))))
}

.from_coxph <- function(fit) {
  .need("survival")
  no <- function(...) stop("A coxph() fit ", ..., " is not accepted.", call. = FALSE)
  sp <- attr(fit$terms, "specials")
  if (length(sp$strata)) no("with strata()")
  if (length(sp$tt)) no("with tt()")
  if (length(sp$cluster) || !is.null(fit$naive.var)) no("with cluster() or a robust variance")
  if (!is.null(fit$weights)) no("with weights")
  if (!identical(attr(fit$y, "type"), "right")) no("of other than right-censored times (time, status), or without y = TRUE,")
  time <- fit$y[, "time"]; status <- as.numeric(fit$y[, "status"])
  if (!identical(fit$method, "breslow") && anyDuplicated(time[status == 1])) no("with tied event times and ties other than \"breslow\"")
  n <- length(status)
  X <- if (is.null(fit$coefficients)) NULL else stats::model.matrix(fit)
  D <- list(X = cbind("(Intercept)" = rep(1, n), X), assign = 0L, labels = attr(fit$terms, "term.labels"))
  if (!is.null(X)) {
    if (nrow(X) != n) stop("The design of the fit does not match its samples.", call. = FALSE)
    asg <- attr(X, "assign")
    if (is.list(asg)) asg <- rep(match(names(asg), D$labels), lengths(asg))[order(unlist(asg))]
    D$assign <- c(0L, asg)
  }
  resid <- as.numeric(fit$residuals)  # martingale: status - expected events
  list(n = n, family = "cox", design = D, y = as.numeric(time), status = status, left_out = fit$na.action,
       start = list(beta = if (!anyNA(fit$coefficients)) fit$coefficients),
       reduce = function() null_unpenalised_cpp(D$X, resid, status - resid, "cox", .mu_min))
}

.from_boxcox <- function(fit) {
  .need("tram"); .need("mlt"); .need("basefun")
  no <- function(...) stop("A BoxCox() fit ", ..., " is not accepted.", call. = FALSE)
  if (any(fit$weights != 1)) no("with weights")
  if (!is.null(fit$offset) && any(fit$offset != 0)) no("with an offset")
  if (!identical(fit$todistr$name, "normal")) no("with frailty")
  b <- fit$model$bases
  if (!is.null(b$interacting) || !is.null(b$scaling)) no("with strata or a scale term")
  d <- fit$data; yn <- fit$model$response; y <- d[[yn]]
  if (!is.double(y)) no("of a phenotype that is not a numeric variable")
  # h(y) = B(y) theta, increasing in theta_1 <= theta_2 <= ...: in the increments of theta, those above 0
  B <- stats::model.matrix(b$response, data = d)
  B1 <- stats::model.matrix(b$response, data = d, deriv = stats::setNames(1, yn))
  theta <- fit$coef[seq_len(ncol(B))]
  delta <- diff(theta)
  free <- which(delta > 1e-6 * (theta[length(theta)] - theta[1L]))
  from <- function(A) vapply(free, function(j) rowSums(A[, (j + 1L):ncol(A), drop = FALSE]), numeric(nrow(A)))
  tm <- if (is.null(fit$terms$x)) stats::terms(~ 1) else fit$terms$x
  X <- stats::model.matrix(tm, d)
  list(n = nrow(X), family = "bernstein", y = y, order = ncol(B) - 1L, left_out = attr(d, "na.action"),
       design = list(X = X, assign = attr(X, "assign"), labels = attr(tm, "term.labels")),
       reduce = function() null_transformation_cpp(X, from(B), from(B1), as.numeric(delta[free])))
}

# The package whose methods read the fit.
.need <- function(pkg) if (!requireNamespace(pkg, quietly = TRUE))
  stop("Package ", pkg, " is needed to read this fit.", call. = FALSE)

# Fitted probabilities are held this far from 0 and 1, expected events from 0 (as mu_eps of reml_tau_para()).
.mu_min <- 1e-10

# "gaussian" or "binomial" of a glm() or gam() fit with 0/1 phenotype and no prior weights.
.fit_family <- function(fit) {
  fam <- fit$family$family; link <- fit$family$link
  if (!identical(c(fam, link), c("gaussian", "identity")) && !identical(c(fam, link), c("binomial", "logit")))
    stop("The null model must be gaussian (identity link) or binomial (logit link), not ", fam, " (", link, ").",
         call. = FALSE)
  if (any(fit$prior.weights != 1)) stop("A fit with prior weights is not accepted.", call. = FALSE)
  if (fam == "binomial" && !all(fit$y %in% c(0, 1))) stop("A logistic phenotype must be coded 0/1.", call. = FALSE)
  fam
}

# The design of an lm() or glm() fit, as .mm_design() gives it.
.fit_design <- function(fit) {
  X <- stats::model.matrix(fit)
  if (nrow(X) != length(fit$fitted.values)) stop("The design of the fit does not match its samples.", call. = FALSE)
  if (attr(stats::terms(fit), "intercept") != 1L) stop("The null model must have an intercept.", call. = FALSE)
  list(X = X, assign = attr(X, "assign"), labels = attr(stats::terms(fit), "term.labels"))
}

.gam_labels <- function(fit) {
  tm <- fit$pterms
  if (is.list(tm) && !inherits(tm, "terms")) stop("A gam() with several linear predictors is not accepted.", call. = FALSE)
  if (attr(tm, "intercept") != 1L) stop("The null model must have an intercept.", call. = FALSE)
  attr(tm, "term.labels")
}

# The numeric variables of the smooths of a gam() fit, by the name they have in the formula.
.smooth_variables <- function(fit) {
  v <- unique(unlist(lapply(fit$smooth, function(s) c(s$term, if (s$by != "NA") s$by))))
  z <- lapply(stats::setNames(nm = v), function(t)
    if (t %in% names(fit$model)) fit$model[[t]] else eval(str2lang(t), fit$model, environment(fit$formula)))
  as.data.frame(lapply(Filter(function(x) is.numeric(x) && is.null(dim(x)), z), as.numeric), optional = TRUE,
                row.names = seq_along(fit$y))
}

# The IDs of the n samples of a fit: id, or id without the rows the fit left out (out).
.fit_ids <- function(out, id, n) {
  if (missing(id)) stop("Give the sample IDs of the fit (id).", call. = FALSE)
  id <- .id_text(id)
  if (length(id) != n && length(out) && length(id) == n + length(out)) id <- id[-as.integer(out)]
  if (length(id) != n) stop("id has ", length(id), " values, the fit ", n, " samples.", call. = FALSE)
  if (anyNA(id) || anyDuplicated(id)) stop("Sample IDs missing or repeated.", call. = FALSE)
  id
}

# Warns of the 0/1 columns of the parametric design, and the reference levels of its factors, with cases only or without a
# case among their samples.
.warn_separated <- function(D, y) {
  X <- D$X; n <- length(y)
  ind <- which(D$assign > 0 & vapply(seq_len(ncol(X)), function(j) all(X[, j] == 0 | X[, j] == 1), NA))
  if (!length(ind)) return(invisible())
  bad <- function(size, cases) size > 0 & size < n & (cases == 0 | cases == size)
  n1 <- colSums(X[, ind, drop = FALSE]); k1 <- drop(crossprod(X[, ind, drop = FALSE], y))
  out <- colnames(X)[ind][bad(n1, k1)]
  term <- D$assign[ind]
  for (t in unique(term)) {  # the samples with 0 in all columns of the term
    j <- term == t
    if (sum(term == t) == sum(D$assign == t) && bad(n - sum(n1[j]), sum(y) - sum(k1[j])))
      out <- c(out, paste0(D$labels[t], " (reference level)"))
  }
  if (length(out))
    warning("Only cases, or no case, among the samples with: ", paste(out, collapse = ", "),
            ". Their coefficients have no finite estimate; the tests of the variants are not affected. ",
            "A penalised term, e.g. s(x, bs = \"re\") in mgcv::gam(), gives finite ones.", call. = FALSE)
  invisible()
}
