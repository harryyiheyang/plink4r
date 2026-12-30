#' Genome-wide association of one trait
#'
#' Tests every variant of a PGEN or BED for association with one phenotype, against a null model that has been fitted once:
#' [null_model()] takes it from a fit of [stats::lm()], [stats::glm()], mgcv, `survival::coxph()` or
#' `tram::BoxCox()`, [null_fit()] fits it here. Variants are
#' streamed from the file in blocks whose size follows from `mem_gb` and reduced in C++ to a few numbers each (the
#' StreamBlock scheme of GEM 2: two products with fixed n x m matrices per block); the genotype matrix is never formed.
#' Memory is about `8 n (2 k + 3)` bytes shared (`k` the rank of the covariates; `8 n (3 k + 4)` with `robust`; [gxe()]:
#' about `S` times that, `S` = 1 + interaction terms) plus, per thread, `n / 4` bytes per variant of the block (2-bit
#' calls; `2 n` for a PGEN with dosages).
#'
#' With `V` the covariance of the (working) response under the null model and
#' `P = V^-1 - V^-1 X (X' V^-1 X)^-1 X' V^-1`, a variant gets `BETA = g' P y / g' P g` and `SE = (g' P g)^-1/2`, a missing
#' call replaced by the variant's mean among the samples. Linear model of unrelated samples: these are `BETA`, `SE`, `T` and
#' `P` of `lm(y ~ covar + g)` (t distribution; the residual variance is that of the model with `g`). Logistic and Cox: one
#' Newton step from the null model (`BETA` a log odds or log hazard ratio), `Z^2` is the score test. Bernstein: `BETA` is in
#' standard deviations of the residual of `h(y)`, and the standard error accounts for the estimation of `h`. With a
#' kinship: the exact generalised least squares, no GRAMMAR-GAMMA approximation, and the normal `P`.
#'
#' Common variants: every test here is a large-sample test, meant for variants with a minor allele frequency above 0.01.
#' Logistic and Cox models with few cases (events): a variant with a normal P value of at most `spa_p` gets that of the
#' saddlepoint approximation of the same score; `BETA` of a logistic model is then held by an anchor (`anchor`), and `SE` is
#' `|BETA|` over the `|Z|` of that P value, so that the three agree. With a kinship the distribution of the score is that of
#' unrelated samples with the same means, scaled to the variance the kinship gives (as SAIGE, Zhou et al. 2018). Variants are not filtered here: every variant of the
#' file is tested, in file order. To test a part of them, write that part to a file of its own first (e.g. with PLINK).
#'
#' The result is written to the text file `out` as the scan goes; R holds nothing of it. The file is tab-separated,
#' with one row per variant, in file order: row i of `out` is row i of [geno_file()]`$variants`. A `.pvar` line with
#' several ALT alleles is one variant per ALT allele, each tested as the count of that allele. A row is `CHR`, `BP`,
#' `A1`, `A2`, the chromosome, position and alleles as they are written in the `.bim` / `.pvar` (nothing is recoded;
#' `A1` is the counted allele, which `BETA` is per copy of: one ALT allele of a PGEN, .bim column 5 of a BED; `A2` is
#' the other: REF of a PGEN, .bim column 6), then `A1Freq` (frequency of the counted allele), `N` (non-missing calls
#' among the analysed samples), `BETA`, `SE`, `T` (linear) or `Z` (the others), `P`, and `SE_ROBUST`, `P_ROBUST`
#' when `robust`. A variant with no variation among the analysed samples or a singular `Z'WZ` has `NA` after `N`.
#' Numbers are written with the digits that read back as the same double.
#'
#' @param null The null model: a result of [null_model()] or [null_fit()]. Its samples are the analysed samples, and all of
#'   them must be in the genotype file.
#' @param out Path of the text file to write (replaced when it exists); read it with `data.table::fread(out)`.
#' @param pfile PLINK2 prefix (.pgen/.pvar/.psam; .pvar may be .pvar.zst); or give `bfile`.
#' @param bfile PLINK1 prefix (.bed/.bim/.fam).
#' @param file A [geno_file()] result of the genotype file, used instead of reading its variant and sample tables
#'   (then leave `pfile` and `bfile` `NULL`).
#' @param robust Linear and Bernstein models of unrelated samples only: add the sandwich `A^-1 B A^-1`, with `B` from the
#'   residuals of the null model, as GEM.
#' @param threads OpenMP threads; 0 takes them from [plink4r_resources()].
#' @param mem_gb Memory budget in GB that sets the block size; 0 takes it from [plink4r_resources()].
#' @param block Variants per thread and block; 0 = the largest that fits `mem_gb` (at most 4096). A thread expands
#'   its block of genotypes to doubles 2048 samples at a time, and a few hundred variants keep that within the
#'   cache: 256 took 0.4 to 0.6 of the time of 4096 for 1,000 and 20,000 samples (linear, logistic, kinship, Cox;
#'   0.5 to 0.65 for [gxe()]).
#' @param rank_tol A variant that is a linear combination of the covariates (e.g. itself a covariate) has `NA` for all its
#'   statistics; in [gxe()] one whose interactions cannot be told apart from its main effect or from one another (e.g. no
#'   exposed sample carries the allele) has `NA` in all columns but those of the marginal test. Both are counted in
#'   `singular`. This is so when, given the covariates (and, in [gxe()], the terms before it), at most `rank_tol` of the
#'   sum of squares of the variant (or of an interaction term) is left.
#' @param spa_p Logistic and Cox models: a P value of at most `spa_p` is computed again by the saddlepoint approximation
#'   (as REGENIE and SAIGE do), as the normal distribution is wrong far out when there are few cases (events). 0: never.
#' @param anchor Logistic model: the number of imaginary samples, with the risk the null model gives them, that hold
#'   `BETA` where `spa_p` applies, so that it stays finite when the carriers are all cases or none is. `NULL`: the square root
#'   of the number of cases; 0: none, `BETA` is the one step from the null model. The P value does not depend on it.
#' @return Invisibly, a list: `out` (the file), `variants` (its rows), `bytes` (size of the file), and the run: samples,
#'   block size, threads, memory budget, SIMD set, whether dosages were read, variants recomputed by explicit
#'   projection, `monomorphic` and `singular` (variants without statistics), and `seconds`.
#' @examples
#' G <- matrix(rbinom(200 * 50, 2, 0.3), 200)
#' X <- geno_construct(G, paste0("1:", 1:50, ":A:G"), paste0("s", 1:200))
#' f <- file.path(tempdir(), "toy")
#' geno_write(X, f, "pgen", hard_call = 0.1)
#' d <- data.frame(IID = X$sample, y = rnorm(200), age = rnorm(200, 50, 10), smoke = rbinom(200, 1, 0.3))
#' null <- null_fit(y ~ age + smoke, d)
#' out <- file.path(tempdir(), "y.txt")
#' gwas(null, out, pfile = f)
#' head(data.table::fread(out))
#' @export
gwas <- function(null, out, pfile = NULL, bfile = NULL, file = NULL, robust = FALSE, threads = 0L, mem_gb = 0,
                 block = 256L, rank_tol = 1e-10, spa_p = 0.05,
                 anchor = NULL) {
  t0 <- proc.time()[["elapsed"]]
  R <- .scan_run(null, out, pfile, bfile, file, threads, mem_gb)
  res <- gwas_stream_cpp(R$gf$ptr, R$out, if (null$family == "gaussian") "T" else "Z", R$rows, null$null,
                         isTRUE(robust), rank_tol, spa_p, .anchor(anchor), R$threads, R$mem_gb, as.integer(block))
  invisible(.scan_value(R, null, res, t0))
}

#' Gene-environment interaction of one trait
#'
#' For every variant fits the null model `+ g + g:E + g:int_covar` as GEM does, from the null model of [gwas()], whatever it
#' was fitted with, and the same streaming. The null model contains the main effects of the exposures and interaction
#' covariates: as terms of its formula, or, from `mgcv::gam()`, inside a smooth such as `s(E)`, which keeps a non-linear main
#' effect of `E` from passing for an interaction. Several exposures are tested together: `exposure` may name any
#' number of terms, factors and character columns become indicator columns (one interaction term each), and `int_covar` names
#' terms whose interaction with `g` is adjusted for but not tested. `center = TRUE` centres the exposures and interaction
#' covariates (numeric ones and indicators alike), so `BETA_G` is the effect of `g` at their mean; the interaction estimates
#' do not change.
#'
#' With `P` as in [gwas()] and `Z = [g, g e_1, ..., g e_{S-1}]` (the exposure terms, then the interaction covariates), a
#' variant gets `c = Z' P y` and `A = Z' P Z`. Written to `out`, after `CHR`, `BP`, `A1`, `A2`, `A1Freq` and `N` as [gwas()]
#' writes them: the marginal effect from the model without interactions, `c_1 / A_11` (`BETA_MARGINAL`, `SE_MARGINAL`,
#' `P_MARGINAL`, as [gwas()]); from `A^-1 c` with covariance `A^-1` the main effect `BETA_G`, `SE_G` and every interaction
#' `BETA_GxE_<term>`, `SE_GxE_<term>` (terms of `exposure` and `int_covar`, after expansion); `P_INT`, the Wald test
#' of all exposure interactions (`df` = number of exposure terms), and `P_JOINT`, of `g` and those interactions
#' together (`df` + 1). These are generalised least squares for a linear model, one step from the null model for the others.
#' Linear model of unrelated samples: the variances use the residual variance of the full model (`lm`). `robust` adds
#' `SE_ROBUST_*`, `P_INT_ROBUST`, `P_JOINT_ROBUST` and `SE_MARGINAL_ROBUST`. Chi-square tests throughout. The exposures of
#' a Cox model are fixed in time.
#'
#' Bernstein: an interaction is one on the scale of the transformed phenotype. One that only reflects the scale on which `y`
#' is recorded is removed as far as the polynomial can follow the true transformation; for a strongly skewed phenotype give
#' its logarithm (`log(y) ~ ...`) or raise `order`.
#'
#' Logistic and Cox models with few cases: the saddlepoint approximation and the anchor as in [gwas()], for the marginal
#' effect, `BETA_G` and every interaction, and so for `P_INT` of one exposure term. The anchor holds `BETA_G` and the
#' interactions together, in one model; those whose normal P value is at most `spa_p` are written from it. Where the
#' carriers of a rare variant are all cases or hold none, such an interaction can have the other sign than its score.
#' `P_JOINT`, and `P_INT` of several terms, stay chi-square tests, which are too small far out when there are few cases.
#'
#' Common variants, as [gwas()]: use variants with a minor allele frequency above 0.01.
#'
#' @inheritParams gwas
#' @param exposure Names of the exposures (one or more): terms of the null model as written there, e.g. `"smoke"` for
#'   `y ~ age + smoke`, `"log(bmi)"` for `y ~ age + log(bmi)`, `"bmi"` for `y ~ age + s(bmi)`.
#' @param int_covar Names of interaction covariates (adjusted for, not tested), terms of the null model, or `NULL`.
#' @param center Centre the exposures and interaction covariates.
#' @param robust Linear and Bernstein models of unrelated samples only: add sandwich standard errors (default, `NULL`:
#'   for those models). They stay valid when the residual variance differs between exposure groups, but need enough minor
#'   alleles among the exposed: with a rare binary exposure and few of them the middle of the distribution of the robust
#'   P values is too small (genomic inflation above 1) while the small P values are too rare.
#' @return Invisibly, a list as that of [gwas()], with the columns of the design used as `exposure_terms` and
#'   `int_covar_terms`.
#' @examples
#' G <- matrix(rbinom(200 * 50, 2, 0.3), 200)
#' X <- geno_construct(G, paste0("1:", 1:50, ":A:G"), paste0("s", 1:200))
#' f <- file.path(tempdir(), "toy")
#' geno_write(X, f, "pgen", hard_call = 0.1)
#' d <- data.frame(IID = X$sample, y = rnorm(200), age = rnorm(200, 50, 10), smoke = rbinom(200, 1, 0.3))
#' null <- null_fit(y ~ age + smoke, d)
#' out <- file.path(tempdir(), "y_smoke.txt")
#' gxe(null, "smoke", out, pfile = f)
#' head(data.table::fread(out))
#' @export
gxe <- function(null, exposure, out, int_covar = NULL, pfile = NULL, bfile = NULL, file = NULL, center = TRUE,
                robust = NULL, threads = 0L, mem_gb = 0, block = 256L, rank_tol = 1e-10, spa_p = 0.05,
                 anchor = NULL) {
  t0 <- proc.time()[["elapsed"]]
  if (missing(exposure) || !length(exposure)) stop("Give at least one exposure.", call. = FALSE)
  R <- .scan_run(null, out, pfile, bfile, file, threads, mem_gb)
  I <- .gxe_terms(null$design, exposure, int_covar, center)
  res <- gxe_stream_cpp(R$gf$ptr, R$out, R$rows, null$null, I$E, I$n_exp,
                        if (is.null(robust)) null$robust else isTRUE(robust), rank_tol, spa_p, .anchor(anchor), R$threads,
                        R$mem_gb, as.integer(block))
  invisible(c(.scan_value(R, null, res, t0), I[c("exposure_terms", "int_covar_terms")]))
}

# The size of the anchor for C++: -1, the square root of the number of cases.
.anchor <- function(anchor) {
  if (is.null(anchor)) return(-1)
  if (!is.numeric(anchor) || length(anchor) != 1L || !is.finite(anchor) || anchor < 0)
    stop("anchor must be a number of samples, or NULL.", call. = FALSE)
  as.numeric(anchor)
}

# What gwas() and gxe() share before the scan: the checked path of the result, the genotype file, the 0-based file rows of
# the samples of the null model, threads and memory.
.scan_run <- function(null, out, pfile, bfile, file, threads, mem_gb) {
  if (!inherits(null, "plink4r_null"))
    stop("null must be a result of null_model() or null_fit().", call. = FALSE)
  if (missing(out) || !is.character(out) || length(out) != 1L || is.na(out) || !nzchar(out))
    stop("out must be the path of the text file to write.", call. = FALSE)
  if (!dir.exists(dirname(out))) stop("No such directory: ", dirname(out), call. = FALSE)
  gf <- .as_geno_file(file, bfile, pfile)
  rows <- match(null$ids, gf$samples$iid)
  if (anyNA(rows))
    stop(sum(is.na(rows)), " of the ", null$n, " samples of the null model are not in the genotype file. Fit it on the ",
         "samples of geno_file(...)$samples$iid.", call. = FALSE)
  threads <- .threads(threads)
  list(out = path.expand(out), gf = gf, rows = rows - 1L, threads = threads, mem_gb = .mem_gb(mem_gb, threads))
}

# The value of gwas() and gxe(): the file and the run (R: .scan_run, res: the C++ stream).
.scan_value <- function(R, null, res, t0) {
  list(out = R$out, variants = res$variants, bytes = res$bytes, samples = null$n, family = null$family,
       covariate_rank = null$rank, block = res$block, threads = res$threads, mem_gb = res$mem_gb, simd = res$simd,
       dosage = res$dosage, explicit_projection = res$explicit, monomorphic = res$monomorphic, singular = res$singular,
       seconds = proc.time()[["elapsed"]] - t0)
}

# The interaction columns from the design D of a null model (.new_null): E, the columns of the terms `exposure` (the first
# n_exp), then those of `int_covar`, centred or not, and their names. A name is a term of the parametric part, or else a
# variable of a smooth.
.gxe_terms <- function(D, exposure, int_covar, center) {
  lab <- gsub("`", "", D$labels)
  smooth <- names(D$smooth)
  strip <- function(v) unique(gsub("`", "", v))
  exposure <- strip(exposure); int_covar <- strip(int_covar)
  nt <- setdiff(c(exposure, int_covar), c(lab, smooth))
  if (length(nt))
    stop("Not a term of the null model: ", paste(nt, collapse = ", "), ". Its terms: ",
         paste(unique(c(lab, smooth)), collapse = ", "), ".", call. = FALSE)
  if (length(intersect(exposure, int_covar)))
    stop("A term is given both as exposure and as int_covar.", call. = FALSE)
  cols <- function(v) {
    X <- D$X[, D$assign %in% match(v, lab), drop = FALSE]
    s <- setdiff(v, lab)
    if (length(s)) cbind(X, as.matrix(D$smooth[s])) else X
  }
  Ee <- cols(exposure); Ei <- cols(int_covar)
  E <- cbind(Ee, Ei)
  if (any(apply(E, 2L, stats::var) == 0))
    stop("An exposure or interaction covariate is constant among the analysed samples.", call. = FALSE)
  # centring changes the parametrisation only: the null model is not touched
  if (center) E <- sweep(E, 2L, colMeans(E))
  list(E = E, n_exp = ncol(Ee), exposure_terms = colnames(Ee), int_covar_terms = as.character(colnames(Ei)))
}

# The analysis samples of the null model `formula` (phenotype ~ covariates): rows of d with an ID and no missing
# value in the variables of the formula (and, with iid, present in the genotype file, in file order; srow = their
# file rows), a finite phenotype after any transformation, and that phenotype (0/1 for a logistic model; the
# follow-up time, with status the 0/1 event indicator, for a Cox model). Every route takes its samples here, so
# what no route handles is refused here: offset() in the formula, and a covariate that is not finite after its
# transformation in an analysed sample.
.pheno_samples <- function(d, formula, family, id_col, iid = NULL) {
  if (!inherits(formula, "formula") || length(formula) != 3L)
    stop("formula must be two-sided: phenotype ~ covariates.", call. = FALSE)
  vars <- all.vars(formula)
  if ("." %in% vars) stop("Write the covariates out in the formula ('.' is not accepted).", call. = FALSE)
  tm <- stats::terms(formula)
  if (attr(tm, "intercept") != 1L) stop("The formula must keep its intercept.", call. = FALSE)
  if (!is.null(attr(tm, "offset"))) stop("offset() is not accepted in the formula.", call. = FALSE)
  miss <- setdiff(c(id_col, vars), names(d))
  if (length(miss)) stop("data lacks column(s): ", paste(miss, collapse = ", "), call. = FALSE)
  ids <- as.character(d[[id_col]])
  if (anyDuplicated(ids[!is.na(ids)])) stop("IDs repeated in data.", call. = FALSE)
  ok <- !is.na(ids) & stats::complete.cases(d[, vars, drop = FALSE])
  srow <- NULL
  if (!is.null(iid)) {
    srow <- match(ids, iid)
    ok <- ok & !is.na(srow)
  }
  y <- eval(formula[[2L]], d, environment(formula))
  status <- NULL
  if (family == "cox") {  # time and event indicator: cbind(time, status), or survival::Surv(time, status)
    if (!is.matrix(y) || ncol(y) != 2L || nrow(y) != nrow(d) || !(is.numeric(y) || is.logical(y)))
      stop("A Cox model takes cbind(time, status) (or Surv(time, status)) as its phenotype.", call. = FALSE)
    status <- as.numeric(y[, 2L]); y <- as.numeric(y[, 1L])
    ok <- ok & is.finite(status)
  }
  if ((!is.numeric(y) && !is.logical(y)) || length(y) != nrow(d)) stop("The phenotype must be numeric.", call. = FALSE)
  y <- as.numeric(y)
  ok <- ok & is.finite(y)
  if (!any(ok)) stop("No sample of data has complete data", if (!is.null(iid)) " and is in the genotype file", ".",
                     call. = FALSE)
  d <- d[ok, , drop = FALSE]; y <- y[ok]; status <- status[ok]
  if (!is.null(iid)) {
    srow <- srow[ok]
    o <- order(srow); d <- d[o, , drop = FALSE]; srow <- srow[o]; y <- y[o]; status <- status[o]
  }
  if (family == "binomial") {
    u <- sort(unique(y))
    if (all(u %in% c(1, 2))) y <- y - 1 else if (!all(u %in% c(0, 1)))
      stop("A logistic phenotype must be coded 0/1 or 1/2.", call. = FALSE)
    if (length(unique(y)) < 2L) stop("The phenotype has one class only.", call. = FALSE)
  }
  if (family == "cox") {
    if (!all(status %in% c(0, 1))) stop("The event indicator of a Cox model must be coded 0/1.", call. = FALSE)
    if (!any(status == 1)) stop("No event among the analysed samples.", call. = FALSE)
    if (any(y < 0)) stop("Follow-up times must not be negative.", call. = FALSE)
  }
  for (cl in all.vars(formula[[3L]]))
    if ((is.factor(d[[cl]]) || is.character(d[[cl]])) && length(unique(d[[cl]])) < 2L)
      stop("Column ", cl, " has a single level among the analysed samples.", call. = FALSE)
  mf <- tryCatch(stats::model.frame(stats::delete.response(tm), d, na.action = stats::na.pass),
                 error = function(e) stop("A term of the formula cannot be evaluated on the analysed samples: ",
                                          conditionMessage(e), call. = FALSE))
  bad <- names(mf)[!vapply(mf, function(v) !is.numeric(v) || all(is.finite(v)), NA)]
  if (length(bad))
    stop("Not finite in an analysed sample (after its transformation): ", paste(bad, collapse = ", "), ".",
         call. = FALSE)
  list(d = d, srow = srow, y = y, status = status)
}

