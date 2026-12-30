#' Open a BED, PGEN or VCF file: its variant and sample tables, read once
#'
#' Reads `.bim` / `.fam` (BED) or `.pvar` / `.psam` (PGEN) once, in compiled code, without any genotypes. Every
#' function of the package that reads a genotype file takes the result as `file =` and then reads neither table
#' again; a path given in its place is opened by the same reader, once in that call.
#'
#' A VCF (`vcffile`) is read by its genotypes `GT`, phased or not, or by its dosages `DS` (`field`), and every function that takes `file =`
#' works on it: `geno_open(file = )`, `hap_open(file = )`, `geno_haplotype(file = )`, `gwas(file = )` and so on. The
#' file must be compressed with bgzip. Opening it reads the sites and passes over the genotypes: where `FORMAT` is `GT`
#' alone and every call is written with three characters (`0|1`), only the compressed blocks that hold the start of a
#' line are inflated, so the cost hardly depends on the number of samples. With a `.tbi` or `.csi` index next to the
#' file the sites are read by several threads and `region` goes straight to its part of the file; without one the file
#' is passed over from its first line to its last. The genotypes of a variant are read when a function asks for them,
#' and only its. In a VCF `a|b` is phased and `a/b` is not; a haploid call `a` is read as `a|a`; a call with a missing
#' allele is missing. With `field = "DS"` the genotypes are dosages, held to the nearest 0.01 like those of a PGEN; a
#' sample without a `DS` counts by its `GT`, and the haplotypes ([hap_open()], [geno_haplotype()]) are those of `GT`
#' still. Such lines have no fixed width, so opening the file inflates most of it.
#'
#' A `.pvar` or VCF line that names several ALT alleles is one variant per ALT allele, in the order the line names them:
#' each counts that one allele (a sample that carries another ALT of the line counts 0 of it), so every variant of
#' the table has one counted allele `A1` and one other allele `A2`, and every function works on it as on a line
#' with one ALT. A file without such lines has one variant per line. No variant ID is read: a variant is `CHR`,
#' `BP`, `A1`, `A2`.
#'
#' @param bedfile PLINK 1 BED path or prefix (`.bim` and `.fam` alongside).
#' @param pgenfile PLINK 2 PGEN path or prefix (`.pvar` or `.pvar.zst`, and `.psam` alongside).
#' @param vcffile VCF compressed with bgzip (`.vcf.gz`), its index `.tbi` or `.csi` alongside if there is one.
#' @param region For a VCF, the part to open: `"16"`, `"chr16:53700000"` (one position) or
#'   `"chr16:53700000-53800000"` (both ends included), or several of them; `NULL` opens the whole file. A variant is
#'   in a region when its `POS` is. The chromosome matches with or without `chr`.
#' @param field For a VCF, the genotypes to read: `"GT"` (hard calls) or `"DS"` (dosages of an imputed file).
#' @param filter For a VCF, the values of its `FILTER` column to take, e.g. `"PASS"` or `c("PASS", ".")`: a variant is
#'   taken when its `FILTER` names one of them. `NULL` takes every variant.
#' @param threads Number of OpenMP threads that read the sites of a VCF; 0 takes them from [plink4r_resources()].
#' @return A list of class `geno_file`: `type` ("bed" / "pgen" / "vcf"), `path` (the .bed / .pgen / .vcf.gz), `prefix`, `ptr` (the
#'   tables as the compiled code holds them: an external pointer, valid in this R session only, so the object is
#'   neither saved with `saveRDS` nor sent to parallel workers), `variants` = data.table(row, CHR, BP, A1, A2) with
#'   `A1` the counted allele (bim column 5 / one ALT allele) and `A2` the other (bim column 6 / REF), both in upper
#'   case, `CHR` the integer chromosome code: 1..22, 23 = X (a file's X, 23, PAR1, PAR2, XY and 25 are all 23),
#'   24 = Y, 26 = MT, `NA` for any other label, and `row` the place of the variant in this table; and `samples` =
#'   data.table(row, fid, iid). Select windows by row, e.g. `gf$variants[CHR == 16 & BP >= lo & BP <= hi, row]`,
#'   and pass them as `snp_vec`.
#' @examples
#' G <- matrix(rbinom(200 * 50, 2, 0.3), 200)
#' X <- geno_construct(G, paste0("1:", 1:50, ":A:G"), paste0("s", 1:200))
#' f <- file.path(tempdir(), "toy")
#' geno_write(X, f, "pgen", hard_call = 0.1)
#' g <- geno_file(pgenfile = f)
#' g$variants[1:3, ]
#' @export
geno_file <- function(bedfile = NULL, pgenfile = NULL, vcffile = NULL, region = NULL, field = c("GT", "DS"),
                      filter = NULL, threads = 4L) {
  field <- match.arg(field)
  if (sum(!is.null(bedfile), !is.null(pgenfile), !is.null(vcffile)) != 1L)
    stop("Give exactly one of bedfile, pgenfile and vcffile.", call. = FALSE)
  if (!is.null(vcffile)) return(.geno_file_vcf(vcffile, region, field, filter, .threads(threads)))
  if (!is.null(region) || field != "GT" || !is.null(filter)) stop("region, field and filter are for a VCF.", call. = FALSE)
  tmp <- NULL
  if (!is.null(bedfile)) {
    path <- .geno_bed_path(bedfile)
    base <- sub("\\.bed$", "", path)
    text <- paste0(base, c(".bim", ".fam"))
    type <- "bed"
  } else {
    files <- .geno_pgen_files(pgenfile)
    base <- files$prefix; path <- files$pgen
    pvar <- paste0(base, ".pvar")
    if (!file.exists(pvar)) {
      if (!file.exists(paste0(pvar, ".zst"))) stop("no .pvar or .pvar.zst for ", base, call. = FALSE)
      pvar <- tmp <- .zst_expand(paste0(pvar, ".zst"))
      on.exit(unlink(tmp), add = TRUE)
    }
    text <- c(pvar, paste0(base, ".psam"))
    type <- "pgen"
  }
  for (f in text) if (!file.exists(f)) stop("File not found: ", f, call. = FALSE)
  ptr <- geno_table_open_cpp(path, type == "bed", normalizePath(text[1L], winslash = "/"),
                             normalizePath(text[2L], winslash = "/"))
  .geno_file_new(ptr, type, path, base)
}

# geno_file() of a VCF.
.geno_file_vcf <- function(vcffile, region, field, filter, threads) {
  if (anyNA(filter)) stop("filter holds NA.", call. = FALSE)
  if (!file.exists(vcffile)) stop("File not found: ", vcffile, call. = FALSE)
  path <- normalizePath(vcffile, winslash = "/")
  index <- paste0(path, c(".tbi", ".csi"))
  index <- c(index[file.exists(index)], "")[1L]
  r <- .vcf_regions(region)
  .geno_file_new(geno_table_open_vcf_cpp(path, index, r$chr, r$beg, r$end, as.character(filter), field == "DS",
                                         threads), "vcf", path,
                 sub("\\.vcf(\\.b?gz)?$", "", path))
}

# "16", "chr16:100" or "chr16:100-200" as chromosome label, first and last position.
.vcf_regions <- function(region) {
  if (is.null(region)) return(list(chr = character(), beg = numeric(), end = numeric()))
  region <- as.character(region)
  re <- "^([^:]+)(:([0-9]+)(-([0-9]+))?)?$"
  if (!length(region) || anyNA(region) || !all(grepl(re, region)))
    stop('region must be written "chr16", "chr16:100" or "chr16:100-200".', call. = FALSE)
  part <- function(k) sub(re, paste0("\\", k), region)
  beg <- suppressWarnings(as.numeric(part(3L)))
  end <- suppressWarnings(as.numeric(part(5L)))
  end <- ifelse(is.na(beg), 2^31 - 1, ifelse(is.na(end), beg, pmin(end, 2^31 - 1)))
  beg <- ifelse(is.na(beg), 1, beg)
  if (any(beg > end)) stop("region ends before it starts: ", region[which(beg > end)[1L]], call. = FALSE)
  list(chr = part(1L), beg = beg, end = end)
}

# The geno_file object of the opened tables ptr.
.geno_file_new <- function(ptr, type, path, base) {
  v <- geno_table_variants_cpp(ptr)
  s <- geno_table_samples_cpp(ptr)
  structure(list(type = type, path = path, prefix = base, ptr = ptr,
                 variants = data.table::data.table(row = seq_along(v$BP), CHR = v$CHR, BP = v$BP, A1 = v$alleles[v$A1],
                                                   A2 = v$alleles[v$A2]),
                 samples = data.table::data.table(row = seq_along(s$iid), fid = s$fid, iid = s$iid)),
            class = "geno_file")
}

# The geno_file behind a call: `file` as given, else opened from bedfile / pgenfile.
.as_geno_file <- function(file = NULL, bedfile = NULL, pgenfile = NULL) {
  if (is.null(file)) return(geno_file(bedfile = bedfile, pgenfile = pgenfile))
  if (!inherits(file, "geno_file")) stop("file must be a geno_file() result.", call. = FALSE)
  if (!is.null(bedfile) || !is.null(pgenfile)) stop("Give file or a path, not both.", call. = FALSE)
  file
}

# The name of a variant: CHR:BP:A1:A2.
.geno_vid <- function(v) paste(v$CHR, v$BP, v$A1, v$A2, sep = ":")

# Rows of the names x (CHR:BP:A1:A2) in a variants table, as match(x, .geno_vid(v)) but naming only the rows at the
# positions in x (the second field of a name is its row's BP, so every row with that name is among them); if a name
# is not found, through all names.
.geno_vid_index <- function(v, x) {
  pos <- suppressWarnings(as.integer(sub("^[^:]*:([^:]*):.*$", "\\1", x)))
  if (!anyNA(pos)) {
    cand <- which(v$BP %in% pos)
    idx <- cand[match(x, .geno_vid(v[cand]))]
    if (!anyNA(idx)) return(idx)
  }
  .geno_index(x, .geno_vid(v), NULL, "snp_vec")
}

# The variants (rows of the table) that snp_vec names: NULL = all, names CHR:BP:A1:A2, or rows.
.geno_variants <- function(gf, snp_vec) {
  v <- gf$variants
  if (is.character(snp_vec)) .geno_vid_index(v, snp_vec) else .geno_index(snp_vec, v$row, NULL, "snp_vec")
}

# The samples (file rows) that sample_vec names: NULL = all, IIDs (or FID_IID), or rows.
.geno_samples <- function(gf, sample_vec) {
  s <- gf$samples
  .geno_index(sample_vec, s$iid, paste(s$fid, s$iid, sep = "_"), "sample_vec")
}

# Per row of a variants table (CHR, BP, A1, A2): whether another row has its CHR, BP and A2. Such rows are the ALT
# alleles of one position (a .pvar line with several ALT alleles, or the same written on several lines): 2 - x of
# one of them counts "not A1", which is not the count of A2, so it is never matched in the swapped orientation.
.several <- function(v) {
  k <- data.table::data.table(CHR = v$CHR, BP = v$BP, A2 = v$A2)
  duplicated(k) | duplicated(k, fromLast = TRUE)
}
