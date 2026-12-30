# Writing a geno object to a genotype file: PGEN, BED or VCF.

#' Write a geno object to a PGEN, BED or VCF file
#'
#' Writes the cells of `X` as they are stored now, one variant per column, with the counted allele `A1` as ALT
#' (`.pvar`, VCF) or as the first allele of the `.bim` (column 5) and the other allele `A2` as REF / column 6, so that
#' [geno_open()] reads the file back to the same columns (`CHR:BP:A1:A2`).
#'
#' An observed cell is written as stored: a hard call, or the dosage of a dosage PGEN on its 0.01 grid. A cell that
#' was missing in the file is written with its current fill when `fill` covers its column, else as missing:
#' - `"ld"` (default): the columns whose missing cells hold an LD fill of [genotype_fill()] (`X$ld_fill`); the other
#'   columns' fills (median, mean, `af`, `const`) are not written;
#' - `"all"`: every column, whatever its fill;
#' - `"none"`: no column (the file's missing cells stay missing).
#'
#' Hard calls (`hard_call` = t): a value x is called k = round(x) in 0, 1, 2 when |x - k| <= t, else missing, the rule
#' of plink2 `--hard-call-threshold t` (t = 0.1: the call k holds at least 0.9 of the dosage). Dosages
#' (`dosage = TRUE`): x itself, clipped to `[0, 2]`.
#' - `"pgen"`: `<out>.pgen`, `.pvar`, `.psam`, written by pgenlib's own writer (the one plink2 uses): a standard
#'   compressed PGEN, with dosages (1/16384 steps) stored only for the cells whose value is not a whole genotype. A
#'   dosage PGEN also stores a hard call per cell: by `hard_call`, or by `pgen_hard_call` when it is `NULL`.
#' - `"bed"`: `<out>.bed`, `.bim`, `.fam`; hard calls only (a BED holds no dosage), so `hard_call` is required.
#' - `"vcf"`: `<out>.vcf.gz` in BGZF (`bcftools index` takes it), FORMAT `GT` (hard calls, unphased), `DS`
#'   (dosages, at most `ds_digits` decimals) or `GT:DS`. With `GT` and `ac_an = TRUE`, INFO carries `AC` (ALT alleles
#'   in the called genotypes) and `AN` (alleles in the called genotypes), as `bcftools +fill-tags -t AC,AN` sets them;
#'   without `GT` INFO is `.`.
#'
#' @param X A `geno` object.
#' @param out Output prefix (its folder must exist).
#' @param format "pgen" (default), "bed" or "vcf".
#' @param hard_call `NULL` (no hard calls) or the threshold t in [0, 0.5).
#' @param dosage Write dosages; by default when `hard_call` is `NULL`.
#' @param fill "ld", "all" or "none": the columns whose missing cells are written with their fill.
#' @param id Variant IDs, one per column; `NULL` takes `X$snp`.
#' @param threads Number of OpenMP threads; 0 takes them from [plink4r_resources()].
#' @param level zlib compression level of the VCF (1 to 9).
#' @param pgen_hard_call The hard-call threshold of the hard calls a dosage PGEN stores alongside its dosages when
#'   `hard_call` is `NULL` (0.1: plink2's default `--hard-call-threshold`).
#' @param ds_digits Decimals of a VCF `DS` value, at most (1 to 9).
#' @param ac_an VCF with `GT`: write INFO `AC` and `AN`.
#' @param block Variants whose records are computed in parallel at a time (then written in order).
#' @return Invisibly, a list: `files` (the paths written); `n_miss_call` and `n_miss_dosage`, per column the cells
#'   written as missing hard calls and as missing dosages (`NULL` when that kind is not written).
#' @examples
#' G <- matrix(rbinom(200 * 50, 2, 0.3), 200)
#' X <- geno_construct(G, paste0("1:", 1:50, ":A:G"), paste0("s", 1:200))
#' f <- file.path(tempdir(), "toy")
#' geno_write(X, f, "pgen", hard_call = 0.1)
#' list.files(tempdir(), "^toy")
#' @export
geno_write <- function(X, out, format = c("pgen", "bed", "vcf"), hard_call = NULL, dosage = is.null(hard_call),
                       fill = c("ld", "all", "none"), id = NULL, threads = X$threads, level = 6L,
                       pgen_hard_call = 0.1, ds_digits = 4L, ac_an = TRUE, block = 64L) {
  if (!inherits(X, "geno")) stop("X must be a geno object.", call. = FALSE)
  format <- match.arg(format)
  fill <- match.arg(fill)
  if (!is.null(hard_call) && (!is.numeric(hard_call) || length(hard_call) != 1L || !is.finite(hard_call) ||
                              hard_call < 0 || hard_call >= 0.5))
    stop("hard_call must be NULL or one number in [0, 0.5).", call. = FALSE)
  dosage <- isTRUE(dosage)
  if (is.null(hard_call) && !dosage) stop("nothing to write: give hard_call, or dosage = TRUE.", call. = FALSE)
  if (format == "bed" && dosage) stop("a BED file holds no dosages: give hard_call (and dosage = FALSE).", call. = FALSE)
  if (!is.numeric(level) || length(level) != 1L || !level %in% 1:9) stop("level must be one of 1 to 9.", call. = FALSE)
  if (!is.numeric(pgen_hard_call) || length(pgen_hard_call) != 1L || !is.finite(pgen_hard_call) || pgen_hard_call < 0 ||
      pgen_hard_call >= 0.5) stop("pgen_hard_call must be one number in [0, 0.5).", call. = FALSE)
  if (!is.numeric(ds_digits) || length(ds_digits) != 1L || !ds_digits %in% 1:9) stop("ds_digits must be one of 1 to 9.", call. = FALSE)
  if (!is.logical(ac_an) || length(ac_an) != 1L || is.na(ac_an)) stop("ac_an must be TRUE or FALSE.", call. = FALSE)
  if (!is.numeric(block) || length(block) != 1L || !is.finite(block) || block < 1) stop("block must be one number >= 1.", call. = FALSE)
  if (!dir.exists(dirname(out))) stop("the folder of out does not exist: ", dirname(out), call. = FALSE)
  id <- if (is.null(id)) X$snp else as.character(id)
  if (length(id) != X$p) stop("id needs one entry per column.", call. = FALSE)
  t_call <- if (!is.null(hard_call)) hard_call else if (format == "pgen") pgen_hard_call else -1
  wf <- switch(fill, ld = if (is.null(X$ld_fill)) rep(FALSE, X$p) else X$ld_fill, all = rep(TRUE, X$p),
               none = rep(FALSE, X$p))
  chr <- .chr_label(X$CHR)
  fid <- if (is.null(X$fid)) X$sample else X$fid
  if (format == "pgen") {
    files <- paste0(out, c(".pgen", ".pvar", ".psam"))
    data.table::fwrite(data.table::data.table(`#CHROM` = chr, POS = X$BP, ID = id, REF = X$A2, ALT = X$A1),
                       files[2L], sep = "\t", quote = FALSE)
    data.table::fwrite(data.table::data.table(`#FID` = fid, IID = X$sample), files[3L], sep = "\t", quote = FALSE)
  } else if (format == "bed") {
    files <- paste0(out, c(".bed", ".bim", ".fam"))
    data.table::fwrite(data.table::data.table(chr, id, 0L, X$BP, X$A1, X$A2), files[2L], sep = "\t", quote = FALSE,
                       col.names = FALSE)
    data.table::fwrite(data.table::data.table(fid, X$sample, 0L, 0L, 0L, -9L), files[3L], sep = "\t", quote = FALSE,
                       col.names = FALSE)
  } else {
    files <- paste0(out, ".vcf.gz")
    fmt <- paste(c(if (t_call >= 0) "GT", if (dosage) "DS"), collapse = ":")
    hdr <- paste0(c("##fileformat=VCFv4.2", "##source=plink4r::geno_write", sprintf("##contig=<ID=%s>", unique(chr)),
                    if (t_call >= 0 && ac_an) c(
                      "##INFO=<ID=AC,Number=A,Type=Integer,Description=\"Allele count in genotypes\">",
                      "##INFO=<ID=AN,Number=1,Type=Integer,Description=\"Total number of alleles in called genotypes\">"),
                    if (t_call >= 0) "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">",
                    if (dosage) "##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"Dosage of the ALT allele\">",
                    paste(c("#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", X$sample),
                          collapse = "\t")), "\n", collapse = "")
    ls <- paste(chr, X$BP, id, X$A2, X$A1, ".", ".", sep = "\t")
  }
  path <- path.expand(files[1L])
  res <- switch(format,
    pgen = geno_write_pgen_cpp(X$ptr, path, t_call, dosage, as.logical(wf), as.integer(block), .threads(threads)),
    bed = geno_write_bed_cpp(X$ptr, path, t_call, as.logical(wf), as.integer(block), .threads(threads)),
    vcf = geno_write_vcf_cpp(X$ptr, path, t_call, dosage, as.logical(wf), ac_an, hdr, ls, fmt, as.integer(level),
                             as.integer(ds_digits), as.integer(block), .threads(threads)))
  invisible(list(files = files, n_miss_call = if (t_call >= 0) res$n_miss_call,
                 n_miss_dosage = if (dosage) res$n_miss_dosage))
}

# Chromosome labels of the integer codes (see .chr_code): 1..22 as numbers, 23 X, 24 Y, 26 MT.
.chr_label <- function(code) {
  x <- as.character(code)
  x[code %in% 23L] <- "X"
  x[code %in% 24L] <- "Y"
  x[code %in% 26L] <- "MT"
  x
}
