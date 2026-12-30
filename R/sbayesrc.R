#' SBayesRC for one or several traits
#'
#' Polygenic score weights by SBayesRC (Zheng et al. 2024) on the eigen LD panel, for all traits in one run. The traits are
#' separate chains of the unchanged SBayesRC model, not a joint model: they share the LD, the annotations and the random
#' numbers, and are computed side by side by the same instructions, so the LD is read from memory once for all of them. A
#' trait gives the same result alone and with any others.
#'
#' Model of a trait. Per LD block, with the eigenvectors kept at the cutoff, `w = Q beta + e`, `Q = Lambda^(1/2) U'`,
#' `w = Lambda^(-1/2) U' bhat`, `e ~ N(0, Ve_b I / n_b)`.
#' * Effects: `beta_j | class k ~ N(0, gamma_k * 0.01 * Vg)`, `gamma` = 0, 0.001, 0.01, 0.1, 1, and `Vg = beta' R beta` of the
#'   last iteration.
#' * Annotations enter the class probabilities through nested probit models, `P(class > i | class >= i) = Phi(x' alpha_i)`,
#'   `alpha_i ~ N(0, s2_i)`; without annotations the class proportions have a flat Dirichlet prior.
#' * Residual variance: in every iteration a block with `sum(beta^2) / beta' R_b beta > resam_thresh` (1.1), the sign of an LD
#'   that does not fit the summary statistics, draws its own `Ve_b`; a draw at or below `ve_keep` and all other blocks take 1.
#' * In the burn-in, SNPs whose mean effect is inconsistent with the marginal one are removed (`qc_rate`).
#'
#' With several `cutoffs`, short chains without annotations on pseudo training statistics choose the eigen cutoff of every
#' trait by the correlation of their score in the pseudo validation statistics.
#' @param sumstat output of [sumstat_impute()] with the same panel (data.table or file), or a named list of them, one per
#'   trait. Every SNP of the blocks used needs Z and N.
#' @param ld_dir the LD panel folder: block<N>.eigen.bin and `snpinfo.parquet`.
#' @param ref panel SNP table as a data.frame or parquet path; NULL (default) reads `snpinfo.parquet` of `ld_dir`.
#' @param annot NULL, or the annotations (data.table or file): Block and Index of the panel and one numeric column per
#'   annotation, any finite values, without an intercept. Panel SNPs without a row, and missing values, get 0.
#' @param para list of the values of [sbayesrc_para()] to change.
#' @param threads OpenMP threads.
#' @param verbose print the progress.
#' @return A data.table: CHR, BP37, BP38, A1, A2, A1Freq, Block, Index, BETA (per A1 allele, phenotype in SD), SE (posterior
#'   SD), PIP, BETA_LAST (last sample). With a list as `sumstat`, a named list of such tables. A trait for which no cutoff can
#'   be chosen has NULL, with a warning. Attributes of a table: `cutoff`; `tune` (r and rel_r by cutoff);
#'   `par` (mean and SD after the burn-in of hsq, ssq = sum beta^2, nnz, ve and, by class, number of SNPs and share of ssq);
#'   `trace` (the same per iteration, and the class proportions `pi`); `block` (per LD block after the burn-in: mean Ve, share
#'   of the iterations with a drawn Ve, mean beta' R beta and sum beta^2); `removed` (rows removed in the burn-in); with
#'   annotations `enrich` (per-SNP heritability enrichment), `effect` and `effect_sd` (probit coefficients by class) and `prob`
#'   (class probabilities of a SNP with one annotation). Attribute `seconds` of the result: read, tune, fit.
#' @references Zheng Z. et al. (2024) Leveraging functional genomic annotations and genome coverage to improve polygenic
#'   prediction of complex traits within and between ancestries. Nature Genetics 56, 767-777.
#' @export
sbayesrc <- function(sumstat, ld_dir, ref = NULL, annot = NULL, para = list(), threads = 4L, verbose = interactive()) {
  threads <- .threads(threads)
  P <- sbayesrc_para()
  bad <- setdiff(names(para), names(P))
  if (length(bad)) stop("para: unknown ", paste(bad, collapse = ", "), call. = FALSE)
  P[names(para)] <- para
  one <- is.data.frame(sumstat) || is.character(sumstat) && length(sumstat) == 1L
  s <- if (one) list(trait = sumstat) else as.list(sumstat)
  if (!length(s) || is.null(names(s)) || any(names(s) == "") || anyDuplicated(names(s)))
    stop("sumstat needs one name per trait", call. = FALSE)

  r <- .with_bp(.ld_panel(ref, ld_dir))
  data.table::setorder(r, Block, Index)
  Z <- N <- NULL
  for (t in seq_along(s)) {
    x <- .read_table(s[[t]])
    miss <- setdiff(c("A1", "A2", "Z", "N", "Block", "Index"), names(x))
    if (length(miss)) stop(names(s)[t], " lacks ", paste(miss, collapse = ", "), ": give the output of sumstat_impute()", call. = FALSE)
    x <- x[is.finite(Z) & is.finite(N) & N > 0, .(A1 = as.character(A1), A2 = as.character(A2), Z = as.numeric(Z),
                                                 N = as.numeric(N), Block = as.integer(Block), Index = as.integer(Index))]
    if (t == 1L) {
      r <- r[Block %in% unique(x$Block)]
      Z <- N <- matrix(NA_real_, nrow(r), length(s))
    }
    i <- r[x, on = .(Block, Index), which = TRUE]
    if (anyNA(i) || anyDuplicated(i) || !isTRUE(all(r$A1[i] == x$A1 & r$A2[i] == x$A2)))
      stop(names(s)[t], " does not belong to this panel or covers other blocks than the first trait (its Block, Index, A1, A2 ",
           "must name panel SNPs, each once): make it with summarystat_tidy() and this panel", call. = FALSE)
    if (nrow(x) < nrow(r)) stop(names(s)[t], " has no Z for ", nrow(r) - nrow(x), " of the ", nrow(r),
                                " SNPs of its blocks: run sumstat_impute() first", call. = FALSE)
    Z[i, t] <- x$Z; N[i, t] <- x$N
  }
  bl <- r[, .(m = .N, whole = all(Index == seq_len(.N) - 1L)), by = Block]
  if (!all(bl$whole)) stop("the panel table does not hold every SNP of its blocks", call. = FALSE)

  A <- list()
  if (!is.null(annot)) {
    an <- .read_table(annot)
    if (!all(c("Block", "Index") %in% names(an))) stop("annot needs Block and Index", call. = FALSE)
    cols <- setdiff(names(an), c(.panel_cols, "SNP", "ID"))
    if (!length(cols) || !all(vapply(cols, function(k) is.numeric(an[[k]]) || is.logical(an[[k]]), NA)))
      stop("annot needs numeric annotation columns", call. = FALSE)
    if (anyDuplicated(an, by = c("Block", "Index"))) stop("annot has a SNP twice", call. = FALSE)
    i <- an[r, on = .(Block, Index), which = TRUE]
    if (anyNA(i)) message(sum(is.na(i)), " SNPs without a row in annot: their annotations are 0")
    A <- lapply(stats::setNames(cols, cols), function(k) { v <- as.numeric(an[[k]])[i]; v[is.na(v)] <- 0; v })
  }

  res <- sbayesrc_cpp(.ld_block_file(ld_dir, bl$Block), bl$m, Z, N, A, control = P, threads = threads, verbose = verbose)
  per_allele <- 1 / sqrt(2 * r$A1Freq * (1 - r$A1Freq))
  out <- lapply(stats::setNames(seq_along(s), names(s)), function(t)
    .sbayesrc_table(res$fit[[t]], names(s)[t], r, bl$Block, per_allele, P, names(A)))
  if (one) out <- out[[1L]]
  if (!is.null(out)) data.table::setattr(out, "seconds", res$seconds)
  out
}

.sbayesrc_table <- function(f, name, r, blocks, per_allele, P, annos) {
  tune <- if (!is.null(f$tune_r)) data.table::data.table(cutoff = P$cutoffs, r = f$tune_r, rel_r = f$tune_rel_r)
  if (is.null(f$beta)) { warning(name, ": ", f$error, call. = FALSE); return(NULL) }
  out <- r[, .(CHR, BP37, BP38, A1, A2, A1Freq, Block, Index)]
  out[, `:=`(BETA = f$beta * per_allele, SE = f$sd * per_allele, PIP = f$pip, BETA_LAST = f$last * per_allele)]
  K <- length(P$gamma)
  col <- function(x, n) { colnames(x) <- paste0(n, seq_len(K)); x }
  trace <- data.table::data.table(f$trace, col(f$pi, "pi"), col(f$n_class, "n"), col(f$vg_class, "vg"))
  post <- trace[-seq_len(P$burn), !paste0(c("pi", "n", "vg"), 1L), with = FALSE]
  at <- list(cutoff = f$cutoff, tune = tune, trace = trace, removed = f$removed,
             par = data.table::data.table(item = names(post), mean = vapply(post, mean, 0), sd = vapply(post, stats::sd, 0)),
             block = data.table::data.table(Block = blocks, f$block))
  if (length(annos)) {
    row <- c("intercept", annos)
    named <- function(x, n) { dimnames(x) <- list(row, n); x }
    at$enrich <- data.table::data.table(annotation = row, enrich = f$enrich, sd = f$enrich_sd)
    at$effect <- named(f$effect, paste0("p", seq_len(K - 1L))); at$effect_sd <- named(f$effect_sd, paste0("p", seq_len(K - 1L)))
    at$prob <- named(f$prob, paste0("class", seq_len(K)))
  }
  for (n in names(at)) data.table::setattr(out, n, at[[n]])
  out[]
}

#' Settings of [sbayesrc()]
#'
#' The defaults are those of SBayesRC. Chains: `cutoffs` (eigen variance cutoffs tried; one value: no tuning), `tune_iter`,
#' `tune_burn`, `niter`, `burn`, `thin` (annotation results every `thin` iterations), `seed`.
#' Effects: `gamma` (variance classes, 0 first, 2 to 8), `pi0` (starting proportions), `vg_scale` (a class has the variance
#' `gamma * vg_scale * Vg`), `h2_start` (Vg of the first iteration).
#' Residual variance: `resam_thresh` (a block draws Ve when `sum(beta^2) / beta' R beta` is above it), `nue` (prior degrees of
#' freedom), `ve_keep` (a draw at or below it is replaced by 1), `ve_eps` (blocks with either sum below it take 1).
#' Cutoff: `train_frac` (pseudo training share of N), `rel_r_min` (another cutoff than the largest one is taken when its
#' correlation is more than this many times that of the largest).
#' Removal of SNPs in the burn-in, every `qc_every` iterations: a SNP with a mean effect above the `qc_quantile` quantile of
#' |marginal effect| and a relative departure from its marginal effect above `qc_rate`: rows (until iteration, limit with the
#' same sign, limit with opposite signs).
#' Annotations: `anno_scale` and `anno_df` (prior of the variance of the probit coefficients, also its start), `anno_empty`
#' (intercept of a class without SNPs).
#' @export
sbayesrc_para <- function() {
  list(cutoffs = c(0.995, 0.99, 0.95, 0.9), tune_iter = 150L, tune_burn = 100L, niter = 3000L, burn = 1000L, thin = 10L,
       seed = 22, gamma = c(0, 0.001, 0.01, 0.1, 1), pi0 = c(0.99, 0.005, 0.003, 0.001, 0.001), vg_scale = 0.01, h2_start = 0.5,
       resam_thresh = 1.1, nue = 4, ve_keep = 0.7, ve_eps = 1e-8, train_frac = 0.9, rel_r_min = 1.25,
       qc_every = 100L, qc_quantile = 0.8,
       qc_rate = rbind(c(300, 4, 2), c(600, 3, 1.5), c(900, 2, 1.3), c(Inf, 1.5, 1.1)),
       anno_scale = 1, anno_df = 4, anno_empty = -10)
}
