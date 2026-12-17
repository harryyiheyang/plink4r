#' SBayesRC for several traits at once on the eigen LD panel
#'
#' [sbayesrc()] for T traits on one panel load: in the Gibbs sweep every int16 LD row of a block is read once for all
#' traits (the traits are otherwise independent; a pure speed-up). Each trait has its own random streams (as a
#' single-trait run with the same `seed` and `pseudo_seed`), pseudo summaries, cutoff chain, chosen cutoff and state, so
#' its weights equal [sbayesrc()] on that trait alone, up to the order of floating-point sums in the threaded annotation
#' M-step. The traits are fitted on the SNPs every sumstat has (the intersection by Block and Index).
#'
#' @param sumstats named list of sumstat tables (as `sumstat` of [sbayesrc()]), one per trait.
#' @inheritParams sbayesrc
#' @return named list of data.tables, one per trait, as [sbayesrc()] (attributes chain, cutoff, theta, sigma2,
#'   sigma_eig, vare, nnz, trace; vare_block: per LD block after burn-in, the mean vare_b, the share of iterations with a
#'   drawn vare_b, the share triggered, the mean sum beta^2 / beta' R_b beta, mean beta' R_b beta and sum beta^2); a trait whose cutoff rule fails is a list(error, chain).
#' @export
sbayesrc_multi <- function(sumstats, ld_dir, ref = NULL, annot = NULL, bin_file = NULL, control = sbayesrc_control(),
                           threads = 4L) {
  threads <- .threads(threads)
  if (!is.list(sumstats) || is.data.frame(sumstats) || is.null(names(sumstats)) || any(names(sumstats) == ""))
    stop("sumstats must be a named list of sumstat tables", call. = FALSE)
  ss <- lapply(sumstats, function(s) data.table::as.data.table(.read_table(s)))
  key <- Reduce(function(a, b) merge(a, b, by = c("Block", "Index")),
                lapply(ss, function(s) unique(s[is.finite(Z) & is.finite(N) & N > 1, .(Block = as.integer(Block), Index = as.integer(Index))])))
  ss <- lapply(ss, function(s) { s[, `:=`(Block = as.integer(Block), Index = as.integer(Index))]; s[key, on = .(Block, Index), nomatch = NULL] })
  d <- .prs_inputs(ss[[1]], ref, ld_dir)
  Zm <- Nm <- matrix(NA_real_, nrow(d$x), length(ss), dimnames = list(NULL, names(ss)))
  for (t in seq_along(ss)) {
    dt <- if (t == 1L) d else .prs_inputs(ss[[t]], ref, ld_dir)
    if (!identical(dt$x$Block, d$x$Block) || !identical(dt$x$Index, d$x$Index))
      stop("the sumstats do not share their SNPs after the intersection", call. = FALSE)
    Zm[, t] <- dt$x$Z; Nm[, t] <- dt$x$N
  }
  ctl <- do.call(sbayesrc_control, control)
  A <- matrix(0, nrow(d$x), 0)
  if (!is.null(annot)) A <- .prs_annot(annot, d$x)
  if (is.null(annot)) bin_file <- "" else {
    if (is.null(bin_file)) bin_file <- file.path(ld_dir, paste0("ldbin", ctl$bin_r2, ".bin"))
    if (!file.exists(bin_file)) stop("LD-bin list not found: ", bin_file, call. = FALSE)
  }
  t0 <- Sys.time()
  res <- sbayesrc_multi_cpp(.ld_block_file(ld_dir, d$blocks), d$blocks, d$keep, Zm, Nm, d$x$A1Freq, A, bin_file, d$start,
                            d$n_panel, control = ctl, threads = threads)
  message(sprintf("sbayesrc_multi: %d traits, %d SNPs, %.1f s", length(ss), nrow(d$x),
                  as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  out <- vector("list", length(ss)); names(out) <- names(ss)
  for (t in seq_along(ss)) {
    r <- res$traits[[t]]
    if (!is.null(r$error)) { out[[t]] <- r; message(names(ss)[t], ": ", r$error); next }
    x <- d$x[, .(CHR, BP37, BP38, A1, A2, A1Freq, Block, Index)]
    x[, `:=`(BETA = r$BETA, BETA_STD = r$BETA_STD, PIP = r$PIP,
             SUPPRESSED = if (length(res$suppressed)) res$suppressed else FALSE)]
    th <- r$theta
    dimnames(th) <- list(paste0("level", seq_len(nrow(th))), c("intercept", colnames(A)))
    attr(x, "chain") <- data.table::as.data.table(r$chain)
    attr(x, "cutoff") <- r$cutoff
    attr(x, "theta") <- th
    attr(x, "sigma2") <- r$sigma2
    attr(x, "sigma_eig") <- r$sigma_eig
    attr(x, "vare") <- c(mean = r$vare_mean, drawn = r$vare_frac)
    attr(x, "vare_block") <- data.table::as.data.table(r$vare_block)
    attr(x, "nnz") <- r$nnz
    attr(x, "trace") <- data.table::as.data.table(r$trace)
    out[[t]] <- x[]
    message(sprintf("  %s: cutoff %g, sigma2 %.3g, %.0f nonzero effects", names(ss)[t], r$cutoff, r$sigma2, r$nnz))
  }
  out
}
