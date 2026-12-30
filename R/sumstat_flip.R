#' Drop allele-flipped SNPs from tidy summary statistics, by the LD of the panel
#'
#' The check that [sumstat_impute()] runs with `flip_detect = TRUE` (there on the LD it reads for the imputation,
#' so the panel is read once), as a step of its own between [summarystat_tidy()] and [sumstat_impute()]. In an LD block the z-scores of the SNPs are correlated
#' as the LD, with or without association signal, so the z of a SNP is predicted from the other typed SNPs of its
#' block: zhat_j = R_j,-j (R_-j,-j + delta I)^{-1} z_-j, R = U diag(lam) U' truncated at `thresh`. A SNP whose
#' alleles are exchanged in the GWAS has the z of opposite sign. A typed SNP is a candidate when
#' * its z and zhat have opposite signs (a causal SNP also departs from its prediction, with the same sign),
#' * t = (z - zhat) / se(z - zhat) is beyond `t_min` in absolute value, and
#' * |z| > `z_min` (a flip of a z near 0 cannot be seen, and changes little).
#'
#' Candidates are dropped one at a time, the largest |t| first, the predictions of the SNPs left being updated
#' after each (a flipped SNP bends the prediction of its neighbours); at most `max_frac` of the typed SNPs of a
#' block are dropped. The SNPs are only dropped, their sign is not changed: [sumstat_impute()] imputes them as any
#' missing SNP. The differences z - zhat of a block come from one product with its eigenvectors, and the standard
#' error is computed only for the few SNPs those differences leave as possible candidates; each drop is a rank-one
#' update. OpenMP over blocks, costliest first, each block read once.
#'
#' What it cannot see: a flip of a SNP with a small predicted z or without close neighbours; a run of flipped SNPs
#' in close LD that outnumber their correctly coded neighbours (the correct ones then look flipped). Where the LD
#' of the GWAS differs from the panel's, correctly coded SNPs near a strong locus can be dropped: see `block_log`.
#' @param tidy output of [summarystat_tidy()] with the same panel (data.table or file).
#' @param ref panel SNP table as a data.frame or parquet path; NULL (default) reads `snpinfo.parquet` of `ld_dir`.
#' @param ld_dir the LD panel folder: block<N>.eigen.bin and `snpinfo.parquet`.
#' @param thresh eigenvalue variance kept; <= 0 keeps every stored pair.
#' @param delta diagonal added to R; must be > 0. It bounds the standard error of a prediction from below, so a
#'   small value makes t large wherever the truncated LD is not exact.
#' @param t_min a candidate has |t| > `t_min`.
#' @param z_min a candidate has |z| > `z_min`.
#' @param max_frac largest fraction of the typed SNPs of a block that is dropped (blocks stopped by it are
#'   `capped` in `block_log`).
#' @param threads OpenMP threads.
#' @param output optional output path (.parquet or text).
#' @return `tidy` without the dropped rows (rows with `INFO < 1` are passed through unchecked), by Block and
#'   Index. Attribute `dropped`: the dropped rows with `Zhat`, `T` (when dropped) and `order` (rank in their
#'   block). Attribute `block_log`: per block m, k, n_typed, n_drop, capped, seconds.
#' @export
sumstat_flip <- function(tidy, ref = NULL, ld_dir, thresh = 0.995, delta = sumstat_flip_para()$delta,
                         t_min = sumstat_flip_para()$t_min, z_min = sumstat_flip_para()$z_min,
                         max_frac = sumstat_flip_para()$max_frac, threads = 4L, output = NULL) {
  threads <- .threads(threads)
  .check_delta(delta)
  x <- .read_table(tidy)
  miss <- setdiff(c("CHR", "A1", "A2", "Z", "Block", "Index"), names(x))
  if (length(miss)) stop("tidy lacks ", paste(miss, collapse = ", "), ": give the output of summarystat_tidy()", call. = FALSE)
  x[, `:=`(Block = as.integer(Block), Index = as.integer(Index))]
  data.table::setorder(x, Block, Index)
  typed <- is.finite(x$Z) & (if ("INFO" %in% names(x)) x$INFO >= 1 else TRUE)
  r <- .ld_panel(ref, ld_dir)
  i <- r[x, on = .(Block, Index), which = TRUE]
  if (anyNA(i) || anyDuplicated(i) || !isTRUE(all(r$A1[i] == as.character(x$A1) & r$A2[i] == as.character(x$A2))))
    stop("tidy does not belong to this panel (its Block, Index, A1, A2 must name panel SNPs, each once): ",
         "make it with summarystat_tidy() and this panel", call. = FALSE)
  bl <- x[, .(typed = list(Index[typed[.I]]), z = list(Z[typed[.I]]), rows = list(.I[typed[.I]])), by = Block]
  run <- lengths(bl$typed) > 1L
  t0 <- Sys.time()
  res <- sumstat_flip_cpp(.ld_block_file(ld_dir, bl$Block[run]), as.integer(bl$Block[run]), lapply(bl$typed[run], as.integer),
                          lapply(bl$z[run], as.numeric), thresh = thresh, delta = delta, t_min = t_min, z_min = z_min,
                          max_frac = max_frac, threads = as.integer(threads))
  log <- data.table::as.data.table(attr(res, "block_log"))
  fl <- .flip_table(res, as.integer(bl$Block[run]), identity)
  d <- if (nrow(fl)) x[fl, on = .(Block, Index), which = TRUE] else integer()
  dropped <- x[d]
  if (length(d)) dropped[, `:=`(Zhat = fl$Zhat, T = fl$T, order = fl$order)]
  out <- if (length(d)) x[-d] else x
  message(sum(typed), " typed SNPs in ", sum(run), " blocks; ", length(d), " dropped as flipped in ", sum(log$n_drop > 0),
          " blocks (", sum(log$capped), " blocks stopped by max_frac); ",
          format(round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 2)), " s (", log$isa[1], ")")
  nthr <- threads; log[, threads := nthr]
  attr(out, "dropped") <- dropped[]
  attr(out, "block_log") <- log
  if (!is.null(output)) {
    if (grepl("\\.parquet$", output)) arrow::write_parquet(out, output) else data.table::fwrite(out, output, sep = "\t")
  }
  out[]
}

#' Defaults of the flip check of [sumstat_flip()] and [sumstat_impute()]
#' @return list(delta, t_min, z_min, max_frac): see [sumstat_flip()].
#' @export
sumstat_flip_para <- function() list(delta = 0.1, t_min = 5, z_min = 2, max_frac = 0.01)

# The SNPs dropped by the flip check, over the blocks `blocks` of a C++ result: Block, Index, Z (the GWAS's), Zhat,
# T, order. `get` takes the list(index, z, zhat, t, order) of a block out of its entry of `res`.
.flip_table <- function(res, blocks, get) {
  out <- data.table::rbindlist(lapply(seq_along(res), function(k) {
    f <- get(res[[k]])
    if (!length(f$index)) return(NULL)
    data.table::data.table(Block = blocks[k], Index = f$index, Z = f$z, Zhat = f$zhat, T = f$t, order = f$order)
  }))
  if (!nrow(out)) out <- data.table::data.table(Block = integer(), Index = integer(), Z = numeric(), Zhat = numeric(),
                                                T = numeric(), order = integer())
  out
}
