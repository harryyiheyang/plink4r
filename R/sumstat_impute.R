#' Impute summary statistics from eigen.bin LD blocks (SBayesRC setting, fast solver)
#'
#' z_M = R_MO (R_OO + delta I)^{-1} z_O per block, R = U diag(lam) U' truncated at `thresh`,
#' solved in the smallest exact space (missing-SNP / eigen / typed); OpenMP over blocks, largest first;
#' the dense algebra uses AVX-512 / AVX2 / generic code chosen at run time.
#' Output effects are standardized: BETA = Z / sqrt(N + Z^2), SE = 1 / sqrt(N + Z^2).
#'
#' `tidy` must have SNPs on every chromosome 1 to 22 (an error otherwise). X is optional: the output covers the
#' panel SNPs on the chromosomes of `tidy`, so without X in `tidy` it has no X rows.
#'
#' Imputation quality: `INFO` is 1 for a typed SNP and, for an imputed SNP, the null variance of its imputed Z
#' relative to the SNP's own: INFO = w' R_OO w / R_jj with w = (R_OO + delta I)^{-1} R_Oj, in [0, 1) (0 in a block
#' without typed SNPs, where Z = 0). The imputed Z is the conditional mean `E[z_j | z_O]`: it is consistent with the
#' panel LD and is not rescaled, so under the null it is distributed as sqrt(INFO) * N(0, 1). For a per-SNP use
#' (P values, LDSC, instrument selection) Z / sqrt(INFO) has unit null variance, with INFO * N as its sample size.
#' Only rows of `tidy` with `INFO == 1` (or without an `INFO` column) are used as typed, so re-running on an imputed
#' file re-imputes its imputed rows from the typed ones.
#'
#' Flip check (`flip_detect`): the typed SNPs of each block first go through the check of [sumstat_flip()], on the
#' LD of the block as read for the imputation (the panel is read once). A typed SNP it drops as allele-flipped is
#' imputed as any missing SNP (its INFO is then below 1); the dropped SNPs are listed in the attribute `flipped`.
#' @param tidy output of [summarystat_tidy()] with the same panel (data.table or file); its rows are placed in
#'   the panel by Block and Index.
#' @param ref panel SNP table (CHR, BP37 and/or BP38, A1, A2, A1Freq, Block, Index) as a data.frame or parquet
#'   path; NULL (default) reads `snpinfo.parquet` of `ld_dir`.
#' @param ld_dir the LD panel folder: block<N>.eigen.bin (SBayesRC or plink4r layout) and `snpinfo.parquet`.
#' @param thresh eigenvalue variance kept (SBayesRC default 0.995); <= 0 keeps every stored pair.
#' @param delta diagonal added to R; must be > 0. Default 0.01 (SBayesRC uses 0.1): with a panel of hundreds of thousands
#'   and the eigen truncation already regularising, the smaller delta imputes closer to the true Z.
#' @param threads OpenMP threads.
#' @param output optional output path (.parquet or text).
#' @param flip_detect drop allele-flipped typed SNPs before the imputation (see above).
#' @param flip_para list of the values of [sumstat_flip_para()] to change (`delta`, `t_min`, `z_min`, `max_frac`
#'   of the flip check; its `delta` is not the `delta` of the imputation).
#' @return data.table over the panel SNPs on the chromosomes of `tidy`, by Block and Index: CHR, BP37, BP38, A1,
#'   A2, A1Freq (of the GWAS where typed, else the panel's), Z, BETA, SE, P, N, INFO, Block, Index. Attribute
#'   `flipped` (with `flip_detect`): the typed SNPs dropped by the flip check, with the `Z` of the GWAS, `Zhat`,
#'   `T` and `order` (rank in their block). Attribute `block_log`.
#' @export
sumstat_impute <- function(tidy, ref = NULL, ld_dir, thresh = 0.995, delta = 0.01, threads = 4L, output = NULL,
                           flip_detect = TRUE, flip_para = list()) {
  threads <- .threads(threads)
  .check_delta(delta)
  FP <- sumstat_flip_para()
  bad <- setdiff(names(flip_para), names(FP))
  if (length(bad)) stop("flip_para: unknown ", paste(bad, collapse = ", "), call. = FALSE)
  FP[names(flip_para)] <- flip_para
  .check_delta(FP$delta)
  x <- .read_table(tidy)
  miss <- setdiff(c("CHR", "A1", "A2", "A1Freq", "Z", "N", "Block", "Index"), names(x))
  if (length(miss)) stop("tidy lacks ", paste(miss, collapse = ", "), ": give the output of summarystat_tidy()", call. = FALSE)
  if ("r2" %in% names(x) && !"INFO" %in% names(x)) stop("the imputation quality column is now INFO (was r2)", call. = FALSE)
  if (!"INFO" %in% names(x)) x[, INFO := 1]
  n_prev <- sum(is.finite(x$Z) & !(x$INFO >= 1))
  if (n_prev) message(n_prev, " rows with INFO < 1 (imputed before) are re-imputed, not used as typed")
  x <- x[is.finite(Z) & INFO >= 1]
  x[, `:=`(Block = as.integer(Block), Index = as.integer(Index))]
  chr <- unique(.chr_code(x$CHR))
  .need_autosomes(chr, "tidy")
  r <- .with_bp(.ld_panel(ref, ld_dir))
  r <- r[CHR %in% chr]
  data.table::setorder(r, Block, Index)
  i <- r[x, on = .(Block, Index), which = TRUE]
  if (anyNA(i) || anyDuplicated(i) || !isTRUE(all(r$A1[i] == as.character(x$A1) & r$A2[i] == as.character(x$A2))))
    stop("tidy does not belong to this panel (its Block, Index, A1, A2 must name panel SNPs, each once): ",
         "make it with summarystat_tidy() and this panel", call. = FALSE)
  N_med <- stats::median(x$N)
  r[, `:=`(Z = NA_real_, N = NA_real_)]
  data.table::set(r, i, "Z", as.numeric(x$Z))
  data.table::set(r, i, "N", as.numeric(x$N))
  data.table::set(r, i, "A1Freq", as.numeric(x$A1Freq))
  r[, INFO := data.table::fifelse(is.finite(Z), 1, NA_real_)]
  bl <- r[, .(typed = list(Index[is.finite(Z)]), z = list(Z[is.finite(Z)]), rows = list(.I)), by = Block]
  blocks <- bl$Block; typed <- bl$typed; zt <- bl$z
  run <- lengths(typed) > 0
  message(sum(run), " of ", length(blocks), " blocks have typed SNPs; ", sum(lengths(typed)), " typed SNPs")
  t0 <- Sys.time()
  files <- .ld_block_file(ld_dir, blocks[run]); bnum <- as.integer(blocks[run]); tix <- lapply(typed[run], as.integer)
  # the two entries walk the blocks alike (each read once): the imputation alone, or the flip check before it
  res <- if (isTRUE(flip_detect)) {
    sumstat_flip_impute_cpp(files, bnum, tix, zt[run], thresh = thresh, delta = delta, flip_delta = FP$delta,
                            t_min = FP$t_min, z_min = FP$z_min, max_frac = FP$max_frac, threads = as.integer(threads))
  } else {
    sumstat_impute_cpp(files, bnum, tix, zt[run], thresh = thresh, delta = delta, threads = as.integer(threads))
  }
  log <- data.table::as.data.table(attr(res, "block_log"))
  if (isTRUE(flip_detect)) {
    flipped <- .flip_table(res, bnum, function(x) x$flip)
    message(nrow(flipped), " typed SNPs dropped as allele-flipped in ", sum(log$n_flip > 0), " blocks (imputed instead; ",
            sum(log$capped), " blocks stopped by max_frac)")
    if (nrow(flipped)) {  # they are no longer typed: their Z is imputed below, their N and A1Freq stay those of the GWAS
      fr <- r[flipped, on = .(Block, Index), which = TRUE]
      data.table::set(r, fr, "Z", NA_real_)
      flipped <- cbind(r[fr, .(CHR, BP37, BP38, A1, A2)], flipped)
    }
  }
  message("imputation: ", format(round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 2)), " s (",
          log$isa[1], ")")
  for (k in seq_along(res)) {  # res[[k]]: z and INFO of every eigen row of block blocks[run][k]
    br <- bl$rows[[which(run)[k]]]
    br <- br[!is.finite(r$Z[br])]
    li <- r$Index[br] + 1L
    data.table::set(r, br, "Z", res[[k]]$z[li])
    data.table::set(r, br, "INFO", pmin(res[[k]]$INFO[li], 1 - 1e-6))
  }
  r[is.na(INFO), `:=`(Z = 0, INFO = 0)]
  r[is.na(N), N := N_med]
  r[, `:=`(BETA = Z / sqrt(N + Z^2), SE = 1 / sqrt(N + Z^2), P = 2 * stats::pnorm(-abs(Z)))]
  out <- r[, .(CHR, BP37, BP38, A1, A2, A1Freq, Z, BETA, SE, P, N, INFO, Block, Index)]
  message(sum(out$INFO >= 1), " typed, ", sum(out$INFO > 0 & out$INFO < 1), " imputed (median INFO ",
          format(stats::median(out$INFO[out$INFO > 0 & out$INFO < 1]), digits = 3), "), ",
          sum(out$INFO == 0), " with INFO = 0 (incl. blocks without typed SNPs)")
  nthr <- threads; log[, threads := nthr]
  attr(out, "block_log") <- log
  if (isTRUE(flip_detect)) attr(out, "flipped") <- flipped[]
  if (!is.null(output)) {
    if (grepl("\\.parquet$", output)) arrow::write_parquet(out, output) else data.table::fwrite(out, output, sep = "\t")
  }
  out[]
}
