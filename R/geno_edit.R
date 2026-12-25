# Editing geno objects in memory: row / column subsets, allele harmonisation (exact flips), missing cells.
# Every result is a new object (new external pointer); the input is never changed.

#' Rows and columns of a geno object as a new geno object
#'
#' The selected cells are copied as stored (missing cells keep their current fill; nothing is refilled) and
#' the rows of the missing cells follow the selection. `center`, `sd`, `n_miss` and `A1Freq` are those of the
#' subset. Use [genotype_fill()] afterwards to refill the missing cells from the subset's own samples.
#'
#' @param X A `geno` object.
#' @param sample_vec Rows to keep, as IIDs, `FID_IID` or 1-based row numbers of `X`, in the order wanted.
#'   `NULL` keeps all.
#' @param snp_vec Columns to keep, as column names (`X$snp`) or 1-based column numbers, in the order
#'   wanted. `NULL` keeps all.
#' @param threads Number of OpenMP threads; 0 takes them from [plink4r_resources()].
#' @return A `geno` object.
#' @export
geno_subset <- function(X, sample_vec = NULL, snp_vec = NULL, threads = X$threads) {
  if (!inherits(X, "geno")) stop("X must be a geno object.", call. = FALSE)
  rows <- .geno_index(sample_vec, X$sample, if (!is.null(X$fid)) paste(X$fid, X$sample, sep = "_"), "sample_vec")
  cols <- .geno_index(snp_vec, X$snp, NULL, "snp_vec")
  .geno_take(X, rows, cols, NULL, threads)
}

# Rows x cols (1-based) of X, columns with flip TRUE stored as 2 - x (A1 / A2 swapped, `flipped` toggled).
.geno_take <- function(X, rows, cols, flip = NULL, threads = X$threads) {
  ptr <- geno_take_cpp(X$ptr, as.integer(rows) - 1L, as.integer(cols) - 1L,
                       if (is.null(flip)) logical(0) else as.logical(flip), .threads(threads))
  cl <- .geno_cols(X, cols)
  if (!is.null(flip) && any(flip)) {
    a1 <- cl$A1
    cl$A1[flip] <- cl$A2[flip]; cl$A2[flip] <- a1[flip]
    cl$flipped <- xor(cl$flipped, flip)
  }
  .geno_new(ptr, cl, list(sample = X$sample[rows], fid = X$fid[rows]), impute = X$impute, scale = X$scale,
            threads = X$threads, file = X$file)
}

#' Put geno objects on one counted allele per variant
#'
#' Variants are matched across objects by chromosome, position and the allele pair: unordered for a SNV, as
#' written for a nonSNV ([variant_class()]; TC/T and T/TC are two variants, never flipped onto each other). Without `ref`, the counted allele of each variant is that of the first object holding it, and
#' every other object is flipped there exactly (stored x -> 2 - x on the 2-bit and int16 parts, so the
#' values, missing cells and fills of a flipped column are 2 minus the old ones). With `ref`, only `ref`
#' decides: columns matching a `ref` row are put on its A1, and columns absent from `ref` (or whose allele
#' pair does not match) are left as they are in every object (remove them with [geno_subset()]; the
#' `ref_row` column of the `variants` table is `NA` for them). A SNV whose unordered pair occurs twice
#' at one position in any object or in `ref` is matched by its ordered alleles and never flipped. A flipped column of one ALT allele of a `.pvar` line with several holds 2 minus the count of that
#' allele, i.e. the count of every other allele of the line, not of REF alone (as after `plink2` splits such a
#' line). Nothing is dropped and no sample or fill is changed; strand is not considered
#' (palindromic variants are only marked).
#'
#' @param X A named list of `geno` objects (or one object), in order of priority.
#' @param ref Optional SNP table giving the counted allele A1 of its variants. Columns: `CHR` (read as the
#'   chromosome code of [geno_file()], so X, chrX and 23 are the same), `BP` (or `BP37` / `BP38`: the build of the
#'   objects' positions), `A1`, `A2`, optional `A1Freq` (frequency of A1); alleles are upper-cased. The SNP table of an LD panel (`snpinfo.parquet`) is such a table.
#' @param build 37 or 38: which of `BP37` / `BP38` to use when `ref` has both.
#' @param threads Number of OpenMP threads; 0 takes them from [plink4r_resources()].
#' @return A list of `geno` objects like `X`, with column names `CHR:BP:A1:A2` (A1 = counted allele)
#'   and `A1`, `A2`, `flipped` updated; objects without a flip keep their store. Attribute `variants`: one
#'   row per column name (key, CHR, BP, A1, A2, anchor = name of the object (or "ref") fixing A1,
#'   ref_row = row of `ref` (NA if absent), A1Freq = `ref`'s A1Freq (NA if absent), present_<name>,
#'   A1Freq_<name> = observed frequency of A1 in that object, palindromic). Map an object's columns to it with
#'   `match(G$snp, variants$key)`.
#' @export
geno_harmonise <- function(X, ref = NULL, build = NULL, threads = NULL) {
  if (inherits(X, "geno")) X <- list(X)
  if (!is.list(X) || !length(X) || !all(vapply(X, inherits, NA, "geno"))) {
    stop("X must be a geno object or a list of geno objects.", call. = FALSE)
  }
  nm <- names(X)
  if (is.null(nm)) nm <- rep("", length(X))
  nm[!nzchar(nm)] <- paste0("G", which(!nzchar(nm)))
  if (anyDuplicated(nm)) stop("The names of X must be unique.", call. = FALSE)
  metas <- lapply(seq_along(X), function(k) {
    G <- X[[k]]
    if (anyNA(G$CHR) || anyNA(G$BP))
      stop(nm[k], " has columns without a chromosome code or a position.", call. = FALSE)
    data.table::data.table(CHR = G$CHR, BP = as.integer(G$BP), A1 = G$A1, A2 = G$A2)
  })
  # of ref, only the rows at a position of some object can name a column: the others are left out before keys are made
  r <- if (!is.null(ref)) .harm_ref(ref, build)[unique(data.table::rbindlist(metas)[, .(CHR, BP)]), on = .(CHR, BP),
                                                 nomatch = NULL][order(ref_row)]
  all_m <- c(if (!is.null(r)) list(r), metas)
  # a SNV is one variant in either order of its alleles; a nonSNV only as written
  for (m in all_m) m[, cid := ifelse(.is_snv(A1, A2), paste(CHR, BP, pmin(A1, A2), pmax(A1, A2), sep = ":"),
                                     paste(CHR, BP, A1, A2, sep = ":"))]
  amb <- unique(unlist(lapply(all_m, function(m) m$cid[duplicated(m$cid)])))
  for (m in all_m) m[, mk := ifelse(cid %in% amb, paste(CHR, BP, A1, A2, sep = ":"), cid)]
  # target allele per column: from ref (if given; columns not in ref keep their own), else from the first object
  tgt <- if (!is.null(r)) {
    lapply(seq_along(X), function(k) {
      m <- metas[[k]]; i <- match(m$mk, r$mk); hit <- !is.na(i)
      data.table::data.table(A1 = ifelse(hit, r$A1[i], m$A1), A2 = ifelse(hit, r$A2[i], m$A2),
                             anchor = ifelse(hit, "ref", nm[k]), ref_row = r$ref_row[i], A1Freq = r$A1Freq[i])
    })
  } else {
    all <- data.table::rbindlist(lapply(seq_along(metas), function(k) metas[[k]][, list(mk, A1, A2, k = k)]))
    U <- all[!duplicated(mk)]
    lapply(seq_along(X), function(k) {
      i <- match(metas[[k]]$mk, U$mk)
      data.table::data.table(A1 = U$A1[i], A2 = U$A2[i], anchor = nm[U$k[i]], ref_row = NA_integer_, A1Freq = NA_real_)
    })
  }
  out <- lapply(seq_along(X), function(k) {
    G <- X[[k]]; m <- metas[[k]]; t <- tgt[[k]]
    flip <- m$A1 != t$A1
    H <- if (any(flip)) .geno_take(G, seq_len(G$n), seq_len(G$p), flip, if (is.null(threads)) G$threads else threads) else {
      G
    }
    H$snp <- paste(m$CHR, m$BP, t$A1, t$A2, sep = ":"); H$A1 <- t$A1; H$A2 <- t$A2
    H
  })
  names(out) <- nm
  U <- data.table::rbindlist(lapply(seq_along(X), function(k) {
    t <- tgt[[k]]; m <- metas[[k]]
    data.table::data.table(snp_key = out[[k]]$snp, CHR = m$CHR, BP = m$BP, A1 = t$A1, A2 = t$A2, anchor = t$anchor,
                           ref_row = t$ref_row, A1Freq = t$A1Freq)
  }))
  data.table::setnames(U, "snp_key", "key")  # (data.table()'s own `key` argument would set a sort key)
  U <- U[!duplicated(key)]
  for (k in seq_along(out)) {
    H <- out[[k]]
    i <- match(U$key, H$snp)
    data.table::set(U, j = paste0("present_", nm[k]), value = !is.na(i))
    data.table::set(U, j = paste0("A1Freq_", nm[k]), value = H$A1Freq[i])
  }
  U[, palindromic := paste(A1, A2) %in% c("A T", "T A", "C G", "G C")]
  data.table::setorder(U, CHR, BP, A1, A2)
  attr(out, "variants") <- U[]
  out
}

# The SNP table `ref` of geno_harmonise() (CHR, BP or BP37 / BP38, A1, A2, optional A1Freq), cleaned: chromosome
# code, alleles upper-cased, positions integer, ref_row = its row in `ref`.
.harm_ref <- function(ref, build = NULL) {
  r <- data.table::as.data.table(ref)
  bc <- intersect(c("BP", "BP37", "BP38"), names(r))
  pcol <- if (!is.null(build)) paste0("BP", build) else if (length(bc) == 1L) bc else
    stop("ref needs exactly one of BP, BP37 and BP38, or set build", call. = FALSE)
  miss <- setdiff(c("CHR", pcol, "A1", "A2"), names(r))
  if (length(miss)) stop("ref lacks column(s): ", paste(miss, collapse = ", "), call. = FALSE)
  up <- function(a) .by_unique(as.character(a), toupper)
  data.table::data.table(CHR = .chr_code(r$CHR), BP = as.integer(r[[pcol]]), A1 = up(r$A1), A2 = up(r$A2),
                         A1Freq = if ("A1Freq" %in% names(r)) as.numeric(r$A1Freq) else NA_real_,
                         ref_row = seq_len(nrow(r)))
}

#' Take every cell of a geno object to the 0.01 grid
#'
#' Every cell is taken to the nearest 0.01 (halves up), the precision a dosage PGEN is read at (Beagle writes 0.01).
#' Hard calls are unchanged; filled missing cells of a BED (stored in 1/16384 steps) and any other value move by at
#' most 0.005. With every column on the grid, [geno_cor()] and [geno_crossprod()] of dosage-like data use the exact
#' integer kernels.
#'
#' @param X A `geno` object.
#' @param inplace `TRUE` changes the store of `X` itself (only for an object nobody else uses); `FALSE` (default)
#'   works on a copy.
#' @param threads Number of OpenMP threads; 0 takes them from [plink4r_resources()].
#' @return The `geno` object on the 0.01 grid.
#' @export
geno_grid <- function(X, inplace = FALSE, threads = X$threads) {
  if (!inherits(X, "geno")) stop("X must be a geno object.", call. = FALSE)
  ptr <- geno_grid_cpp(X$ptr, isTRUE(inplace), .threads(threads))
  .geno_new(ptr, .geno_cols(X), list(sample = X$sample, fid = X$fid), impute = X$impute, scale = X$scale,
            threads = X$threads, file = X$file)
}

#' Missing cells of a geno object
#'
#' The cells that were missing in the file (and are carried through [geno_subset()] and
#' [geno_harmonise()]), with the value each holds now (its fill, in the object's current counted-allele
#' orientation). The inverse of `genotype_fill(X, cells = )`.
#'
#' @param X A `geno` object.
#' @return data.table(snp, IID, g).
#' @export
geno_missing <- function(X) {
  if (!inherits(X, "geno")) stop("X must be a geno object.", call. = FALSE)
  mc <- geno_miss_cpp(X$ptr)
  j <- rep.int(seq_len(X$p), diff(mc$ptr))
  data.table::data.table(snp = X$snp[j], IID = X$sample[mc$i + 1L], g = mc$g)
}

# The object's variants as the table .ld_align() takes: CHR, BP, A1, A2 and row = the column of the object.
.geno_vartab <- function(X) {
  data.table::data.table(CHR = X$CHR, BP = as.integer(X$BP), A1 = X$A1, A2 = X$A2, row = seq_len(X$p))
}
