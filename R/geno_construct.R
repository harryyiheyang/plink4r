#' A matrix of allele counts as a geno object
#'
#' Builds in memory the object [geno_open()] gives for the same values written to a VCF (`DS`, NA as `.`) and
#' converted to PGEN by `plink2 --vcf dosage=DS --make-pgen`, without the files: each column becomes the PGEN
#' record plink2 stores and is encoded by the PGEN reader. Constructed columns (e.g. haplotype counts) can then be
#' merged with the columns of a genotype file by [geno_merge()].
#'
#' As from such a file: when every value is within 1/32768 of 0, 1 or 2 the object holds hard calls (a missing cell
#' takes the column's lower median, `impute = "median"`); otherwise it holds dosages taken to the nearest 0.01 (a
#' missing cell takes the column's observed mean, `impute = "mean"`).
#'
#' @param M An n x k numeric matrix (or data.frame of numeric columns) of counts of `A1` in \[0, 2\]: rows are
#'   samples, columns variants; `NA` is a missing cell.
#' @param snp The k variants as `CHR:BP:A1:A2`, `A1` the allele `M` counts; read as a `.pvar` line is read
#'   (chromosome code, alleles in upper case).
#' @param sample The n IIDs, in the row order of `M`.
#' @param fid The n FIDs, or `NULL` for `"0"` (a `.psam` without FID).
#' @param scale Whether products and dense blocks are of the standardized matrix.
#' @param threads Number of OpenMP threads; 0 takes them from [plink4r_resources()].
#' @param hard_call Hard-call threshold of the records (plink2's `--hard-call-threshold`).
#' @return An object of class `geno` with the fields of [geno_open()]; `row` is 1..k and `file` is `NULL`.
#' @examples
#' G <- matrix(rbinom(200 * 50, 2, 0.3), 200)
#' X <- geno_construct(G, paste0("1:", 1:50, ":A:G"), paste0("s", 1:200))
#' X
#' geno_cor(X)[1:3, 1:3]
#' @export
geno_construct <- function(M, snp, sample, fid = NULL, scale = TRUE, threads = 4L, hard_call = 0.1) {
  threads <- .threads(threads)
  key <- data.table::tstrsplit(snp, ":", fixed = TRUE)
  v <- list(CHR = .chr_code(key[[1L]]), BP = as.integer(key[[2L]]), A1 = toupper(key[[3L]]), A2 = toupper(key[[4L]]))
  sample <- .id_text(sample)
  fid <- if (is.null(fid)) rep("0", length(sample)) else .id_text(fid)
  ptr <- geno_construct_cpp(as.matrix(M), hard_call, threads)
  k <- length(snp)
  X <- .geno_new(ptr, c(list(snp = .geno_vid(v)), v, list(row = seq_len(k), flipped = rep(FALSE, k))),
                 list(sample = sample, fid = fid), impute = "median", scale = scale, threads = threads)
  if (X$dosage) X$impute <- "mean"
  X
}
