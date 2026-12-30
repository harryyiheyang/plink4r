#' Open the haplotypes of a phased PGEN or VCF file as bits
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
#' @param file A [geno_file()] result of the same file, used instead of reading its tables (then `pgenfile = NULL`);
#'   for a VCF, `geno_file(vcffile = , region = )`.
#' @return A `hap` object: `ptr`, `n_hap` (2 x samples), `p`, per variant `snp`, `CHR`, `BP`, `A1` (the allele
#'   counted), `A2`, `row` (of [geno_file()]`$variants`), `n_unphased`, `n_missing`; per sample `sample`, `fid`;
#'   `file`. The pointer is valid in this R session only (not after saving or sending to another process).
#' @export
hap_open <- function(pgenfile = NULL, snp_vec = NULL, sample_vec = NULL, threads = 4L, file = NULL) {
  threads <- .threads(threads)
  gf <- .as_geno_file(file, NULL, pgenfile)
  if (gf$type == "bed") stop("hap_open() reads PGEN and VCF files; a BED file holds no phase.", call. = FALSE)
  v <- gf$variants
  s <- gf$samples
  vidx <- .geno_variants(gf, snp_vec)
  sidx <- .geno_samples(gf, sample_vec)
  out <- hap_open_cpp(gf$ptr, vidx - 1L, sidx - 1L, threads)
  structure(list(ptr = out$ptr, n_hap = out$n_hap, p = out$p, snp = .geno_vid(v[vidx]), CHR = v$CHR[vidx],
                 BP = v$BP[vidx], A1 = v$A1[vidx], A2 = v$A2[vidx], row = vidx, n_unphased = out$n_unphased,
                 n_missing = out$n_missing, sample = s$iid[sidx], fid = s$fid[sidx],
                 file = list(type = gf$type, path = gf$path)),
            class = "hap")
}

#' Haplotype tables of tuples of variants
#'
#' Counts, for each tuple of k variants, the haplotypes whose allele is known at all k, by the combination of
#' carrying (`1`) or not carrying (`0`) `A1` at each: k = 1 the A1 count on the known haplotypes, k = 2 the 2 x 2
#' table of two variants (LD: D, D', r^2), k = 3 or more the haplotypes of a small block.
#'
#' @param H A [hap_open()] object.
#' @param snps One tuple (a vector of k variants) or a matrix with k columns, one tuple per row; variants as names
#'   (`H$snp`, first match) or 1-based columns of `H`. 1 <= k <= 30.
#' @return An integer matrix, one row per tuple, 2^k columns: column c + 1 is cell c = sum_v x_v 2^v, named by the
#'   digits x_1 x_2 ... x_k in the order of the tuple (k = 2: `00, 10, 01, 11`).
#'   `array(out[i, ], rep(2, k))[x_1 + 1, ..., x_k + 1]` is the usual table.
#' @export
hap_table <- function(H, snps) {
  if (!inherits(H, "hap")) stop("H must be a hap object (hap_open()).", call. = FALSE)
  if (is.null(dim(snps))) snps <- matrix(snps, nrow = 1L)
  k <- ncol(snps)
  if (k < 1L || k > 30L) stop("snps must hold tuples of 1 to 30 variants.", call. = FALSE)
  idx <- if (is.character(snps)) match(snps, H$snp) else as.integer(snps)
  if (anyNA(idx) || any(idx < 1L | idx > H$p)) stop("snps names a variant that H does not hold.", call. = FALSE)
  out <- hap_table_cpp(H$ptr, matrix(idx - 1L, ncol = k))
  cells <- 0:(2^k - 1)
  colnames(out) <- vapply(cells, function(c) paste((c %/% 2^(seq_len(k) - 1)) %% 2, collapse = ""), "")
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
