#' Open the haplotypes of a phased PGEN file as bits
#'
#' Reads, for the variants and samples asked for, the two haplotypes of every sample into two bit vectors per
#' variant behind an external pointer: `H` = the haplotypes that carry `A1`, `K` = the haplotypes whose allele is
#' known. Nothing is decoded into R. The read rule is that of [geno_haplotype()]: a homozygote or a heterozygote
#' whose phase the file holds is known on both haplotypes; a missing call is unknown on both (counted in
#' `n_missing`); a heterozygote of unknown phase is known (0, 0) when neither of its alleles is `A1`, else unknown
#' on both (counted in `n_unphased`). No variant is dropped: whether to use a variant with `n_unphased > 0` is the
#' caller's choice. The object is counted with [hap_table()] or, from compiled code, with the `plink4r_hap_*`
#' entries of `plink4r_api.h`.
#'
#' @param pgenfile PLINK 2 PGEN path or prefix.
#' @param snp_vec Variants, as names `CHR:BP:A1:A2` or rows of [geno_file()]`$variants` (1-based), in the column
#'   order wanted; `NULL` takes all.
#' @param sample_vec Samples, as IIDs (or `FID_IID`) or 1-based file rows, in the row order wanted; `NULL` takes all.
#' @param threads Number of OpenMP threads; 0 takes them from [plink4r_resources()].
#' @param file A [geno_file()] result of the same file, used instead of reading its tables (then `pgenfile = NULL`).
#' @return A `hap` object: `ptr`, `n_hap` (2 x samples), `p`, per variant `snp`, `CHR`, `BP`, `A1` (the allele
#'   counted), `A2`, `row` (of [geno_file()]`$variants`), `n_unphased`, `n_missing`; per sample `sample`, `fid`;
#'   `file`. The pointer is valid in this R session only (not after saving or sending to another process).
#' @export
hap_open <- function(pgenfile = NULL, snp_vec = NULL, sample_vec = NULL, threads = 4L, file = NULL) {
  threads <- .threads(threads)
  gf <- .as_geno_file(file, NULL, pgenfile)
  if (gf$type != "pgen") stop("hap_open() reads PGEN files; a BED file holds no phase.", call. = FALSE)
  v <- gf$variants
  s <- gf$samples
  vidx <- .geno_variants(gf, snp_vec)
  sidx <- .geno_samples(gf, sample_vec)
  out <- hap_open_cpp(gf$ptr, vidx - 1L, sidx - 1L, threads)
  structure(list(ptr = out$ptr, n_hap = out$n_hap, p = out$p, snp = .geno_vid(v[vidx]), CHR = v$CHR[vidx],
                 BP = v$BP[vidx], A1 = v$A1[vidx], A2 = v$A2[vidx], row = vidx, n_unphased = out$n_unphased,
                 n_missing = out$n_missing, sample = s$iid[sidx], fid = s$fid[sidx],
                 file = list(type = "pgen", path = gf$path)),
            class = "hap")
}

#' Haplotype tables of pairs or triples of variants
#'
#' Counts, for each tuple, the haplotypes whose allele is known at every variant of the tuple, by the combination
#' of carrying (`1`) or not carrying (`0`) `A1` at each.
#'
#' @param H A [hap_open()] object.
#' @param snps One tuple (a vector of 2 or 3 variants) or a matrix with 2 or 3 columns, one tuple per row; variants
#'   as names (`H$snp`, first match) or 1-based columns of `H`.
#' @return An integer matrix, one row per tuple, with 4 columns `00, 10, 01, 11` (cell x_j + 2 x_k) or 8 columns
#'   `000, 100, 010, 110, 001, 101, 011, 111` (cell x_j + 2 x_k + 4 x_l), the digits in the order of the tuple.
#'   `array(out[i, ], c(2, 2, 2))[x_j + 1, x_k + 1, x_l + 1]` is the usual table.
#' @export
hap_table <- function(H, snps) {
  if (!inherits(H, "hap")) stop("H must be a hap object (hap_open()).", call. = FALSE)
  if (is.null(dim(snps))) snps <- matrix(snps, nrow = 1L)
  d <- ncol(snps)
  if (!d %in% c(2L, 3L)) stop("snps must hold tuples of 2 or 3 variants.", call. = FALSE)
  idx <- if (is.character(snps)) match(snps, H$snp) else as.integer(snps)
  if (anyNA(idx) || any(idx < 1L | idx > H$p)) stop("snps names a variant that H does not hold.", call. = FALSE)
  idx <- matrix(idx - 1L, ncol = d)
  if (d == 2L) {
    out <- hap_table2_cpp(H$ptr, idx[, 1L], idx[, 2L])
    colnames(out) <- c("00", "10", "01", "11")
  } else {
    out <- hap_table3_cpp(H$ptr, idx[, 1L], idx[, 2L], idx[, 3L])
    colnames(out) <- c("000", "100", "010", "110", "001", "101", "011", "111")
  }
  out
}

#' @export
dim.hap <- function(x) c(x$n_hap, x$p)

#' @export
print.hap <- function(x, ...) {
  mb <- 2 * x$p * ceiling(x$n_hap / 64) * 8 / 2^20
  cat(sprintf("hap object: %d haplotypes x %d variants (%d with an unphased heterozygote), %.1f MB of bits\n",
              x$n_hap, x$p, sum(x$n_unphased > 0L), mb))
  invisible(x)
}
