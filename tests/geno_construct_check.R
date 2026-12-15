# PI 12-14 ("OK，这个你来让fable 5.2出设计，opus 5.5写，sonnet 5.5测试，你验收")
# Acceptance test of geno_construct() (design section 4), following the PI's decisions of 12-14: no range, duplicate
# or key checks in the package (so no error-case or key-normalisation tests; keys here are well formed), the dosage
# mode follows the k constructed columns as in design 1.3, `file` of the result is NULL.
#
#   Rscript geno_construct_check.R main  <work dir> <threads> <variant> <lib>
#       variant "base": B is a second geno_open() of the same PGEN as A (harness check on a package without
#                       geno_construct); variant "full": B = geno_construct(M, ...).
#       Writes <work dir>/result_<variant>.tsv (check, pass, first, detail) and detail_<variant>.tsv, prints the table.
#   Rscript geno_construct_check.R write <lib> <out dir>
#       geno_write(P_ds, format = "pgen") at hard_call = NULL and 0.1 into <out dir> (cmp-ed by the sbatch).
args <- commandArgs(TRUE)
mode <- args[1L]
PLINK2 <- "/home/yxy1234/Plink2/plink2_b13_20261031"
REAL <- "/mnt/vstor/SOM_EPBI_XXZ10/yxy1234/Large_Temp/geno_write_main_20261212"
script_dir <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L]))

if (mode == "write") {
  .libPaths(c(args[2L], .libPaths()))
  library(plink4r, lib.loc = args[2L])
  dir.create(args[3L], showWarnings = FALSE, recursive = TRUE)
  P <- geno_open(pgenfile = file.path(REAL, "a_pgen_ds"), threads = 4L)
  geno_write(P, file.path(args[3L], "hc_null"), format = "pgen", hard_call = NULL, threads = 4L)
  geno_write(P, file.path(args[3L], "hc_0.1"), format = "pgen", hard_call = 0.1, threads = 4L)
  cat("write done:", args[3L], "\n")
  quit(save = "no", status = 0L)
}

FIELDS_D <- c("n", "p", "snp", "CHR", "BP", "A1", "A2", "A1Freq", "sample", "fid", "impute", "scale", "center", "sd",
              "threads", "dosage", "dosage_nnz", "row", "flipped", "ld_fill", "n_miss")
if (mode == "dump") {
  # geno_open of the reference PGENs in this library's own process; list fields and products saved to RDS
  lib <- args[2L]; rundir <- args[3L]; out <- args[4L]
  .libPaths(c(lib, .libPaths()))
  library(plink4r, lib.loc = lib)
  pg <- c(T1 = file.path(rundir, "T1"), T2 = file.path(rundir, "T2"), T3 = file.path(rundir, "T3"),
          a_pgen_hc = file.path(REAL, "a_pgen_hc"), a_pgen_ds = file.path(REAL, "a_pgen_ds"))
  D <- list()
  for (nm in names(pg)) for (sc in c(TRUE, FALSE)) {
    X <- geno_open(pgenfile = pg[[nm]], scale = sc, threads = 2L)
    set.seed(1L)
    Mr <- matrix(rnorm(X$n * 3L), X$n, 3L); Br <- matrix(rnorm(X$p * 3L), X$p, 3L)
    d <- lapply(FIELDS_D, function(f) X[[f]]); names(d) <- FIELDS_D
    d$geno_missing <- geno_missing(X)
    d$info <- plink4r:::geno_info_cpp(X$ptr)
    d$cols <- as.matrix(X)
    d$xtx <- geno_crossprod(X, threads = 2L)
    d$xtm <- geno_crossprod(X, Mr, threads = 2L)
    d$mx <- geno_multiply(X, Br, threads = 2L)
    d$cor <- geno_cor(X, threads = 2L)
    D[[paste0(nm, ".scale=", sc)]] <- d
  }
  saveRDS(D, out)
  cat("dump done:", out, "\n")
  quit(save = "no", status = 0L)
}
if (mode == "cmpdump") {
  # compare two dumps (base library vs writer library) with identical(); append rows to the result tsv
  A <- readRDS(args[2L]); B <- readRDS(args[3L]); res <- args[4L]
  rows <- character()
  for (k in names(A)) {
    bad <- names(A[[k]])[!mapply(identical, A[[k]], B[[k]][names(A[[k]])])]
    rows <- c(rows, sprintf("geno_open_cross.%s\t%s\t%s\t%d fields/products", k, if (length(bad)) "FAIL" else "pass",
                            paste(bad, collapse = ","), length(A[[k]])))
  }
  cat(rows, file = res, sep = "\n", append = TRUE)
  cat(rows, sep = "\n")
  quit(save = "no", status = 0L)
}

stopifnot(mode == "main")
work <- args[2L]; threads <- as.integer(args[3L]); variant <- args[4L]; lib <- args[5L]
stopifnot(variant %in% c("base", "full"))
.libPaths(c(lib, .libPaths()))
library(plink4r, lib.loc = lib)
suppressPackageStartupMessages(library(data.table))
Rcpp::sourceCpp(file.path(script_dir, "geno_construct_check.cpp"), cacheDir = file.path(work, paste0("srccache_", variant)))
wd <- file.path(work, paste0("run_", variant))
dir.create(wd, showWarnings = FALSE, recursive = TRUE)
cat("plink4r from:", find.package("plink4r"), "\n")

# ---- result bookkeeping -------------------------------------------------------------------------------------------
RES <- list(); DET <- list()
add <- function(check, pass, first = "", detail = "") {
  RES[[length(RES) + 1L]] <<- data.frame(check = check, pass = if (is.na(pass)) "skip" else if (pass) "pass" else "FAIL",
                                         first = first, detail = detail, stringsAsFactors = FALSE)
  cat(sprintf("%-40s %-5s %s %s\n", check, RES[[length(RES)]]$pass, first, detail))
}
guard <- function(label, expr) {
  tryCatch(expr, error = function(e) add(label, FALSE, "ERROR", gsub("[\t\n]+", " ", conditionMessage(e))))
}

# ---- the matrices of design 4.3 ----------------------------------------------------------------------------------
TYPES <- c("int", "int_na", "all_na", "const1", "hapcount", "ds2", "ds4_na", "ties", "near_int")
make_M <- function(n) {
  set.seed(20261214L)
  na10 <- function(x) { x[sample(n, round(0.1 * n))] <- NA; x }
  M <- cbind(
    int = as.numeric(sample(0:2, n, TRUE, prob = c(0.4, 0.4, 0.2))),
    int_na = na10(as.numeric(sample(0:2, n, TRUE))),
    all_na = rep(NA_real_, n),
    const1 = rep(1, n),
    hapcount = as.numeric(rbinom(n, 2, 0.03)),
    ds2 = round(runif(n, 0, 2), 2),
    ds4_na = na10(round(2 * rbeta(n, 0.5, 0.5), 4)),
    ties = rep_len(c(0.125, 0.375, 0.625, 1.125, 1.875, 0.5, 1.5, 0.495, 0.505, 1.995, 1 / 32768, 3 / 32768,
                     16385 / 32768, 0, 2), n),
    near_int = rep_len(c(1e-6, 0.00003, 0.00004, 0.99999, 1.00003, 1.99997), n))
  M
}
small_keys <- function() {
  paste("9", 1000L * 1:9, c("A", "C", "G", "T", "A", "C", "G", "T", "A"), c("G", "T", "A", "C", "C", "A", "T", "G", "G"),
        sep = ":")
}

# ---- VCF text and plink2 -----------------------------------------------------------------------------------------
fmt_ds <- function(x) {
  s <- sprintf("%.15g", x)
  e <- grepl("e", s, fixed = TRUE)
  s[e] <- sprintf("%.15f", x[e])
  s[is.na(x)] <- "."
  s
}
write_vcf <- function(path, M, snp, sample, fmt) {
  f <- strsplit(snp, ":", fixed = TRUE)
  chr <- vapply(f, `[`, "", 1L); bp <- vapply(f, `[`, "", 2L); a1 <- vapply(f, `[`, "", 3L); a2 <- vapply(f, `[`, "", 4L)
  hdr <- c("##fileformat=VCFv4.2", sprintf("##contig=<ID=%s>", unique(chr)),
           if (fmt == "GT") "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">" else
             "##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"Dosage\">",
           paste(c("#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", sample), collapse = "\t"))
  body <- vapply(seq_along(snp), function(j) {
    x <- M[, j]
    v <- if (fmt == "GT") { g <- c("0/0", "0/1", "1/1")[x + 1]; g[is.na(x)] <- "./."; g } else fmt_ds(x)
    paste(c(chr[j], bp[j], snp[j], a2[j], a1[j], ".", ".", ".", fmt, v), collapse = "\t")
  }, "")
  writeLines(c(hdr, body), path)
}
plink2_vcf <- function(vcf, prefix, ds = FALSE, double_id = FALSE) {
  a <- c("--vcf", vcf, if (ds) "dosage=DS", if (double_id) "--double-id", "--make-pgen", "--threads", threads,
         "--memory", "8000", "--out", prefix)
  st <- system2(PLINK2, a, stdout = paste0(prefix, ".stdout"), stderr = paste0(prefix, ".stderr"))
  if (st != 0L || !file.exists(paste0(prefix, ".pgen")))
    stop("plink2 failed on ", vcf, ": ", paste(tail(c(readLines(paste0(prefix, ".stdout"), warn = FALSE)), 8L), collapse = " | "))
  prefix
}
build_ref <- function(name, M, snp, sample, fmt, ds_flag, double_id) {
  vcf <- file.path(wd, paste0(name, ".vcf"))
  write_vcf(vcf, M, snp, sample, fmt)
  plink2_vcf(vcf, file.path(wd, name), ds = ds_flag, double_id = double_id)
}

# ---- comparison of two geno objects (design 4.2) ----------------------------------------------------------------
FIELDS <- c("n", "p", "snp", "CHR", "BP", "A1", "A2", "A1Freq", "sample", "fid", "impute", "scale", "center", "sd",
            "threads", "dosage", "dosage_nnz", "row", "flipped", "ld_fill", "n_miss")
first_diff <- function(x, y) {
  if (length(x) != length(y)) return(sprintf("length %d vs %d", length(x), length(y)))
  if (typeof(x) != typeof(y)) return(sprintf("type %s vs %s", typeof(x), typeof(y)))
  if (is.atomic(x) && length(x)) {
    d <- which(!((x == y) | (is.na(x) & is.na(y))))
    if (length(d)) return(sprintf("i=%d (%s vs %s)", d[1L], format(x[d[1L]], digits = 17), format(y[d[1L]], digits = 17)))
  }
  "values equal but not identical (NA / -0 / attributes)"
}
compare_obj <- function(label, A, B, merged = FALSE) {
  S <- list()
  sb <- function(name, ok, first = "", a = NA_real_, b = NA_real_) S[[length(S) + 1L]] <<-
    data.frame(check = paste0(label, "::", name), pass = ok, first = first, a = a, b = b, stringsAsFactors = FALSE)
  for (f in c(FIELDS, if (!is.null(A$uncovered) || !is.null(B$uncovered)) "uncovered"))
    sb(f, identical(A[[f]], B[[f]]), if (identical(A[[f]], B[[f]])) "" else first_diff(A[[f]], B[[f]]))
  gm <- identical(geno_missing(A), geno_missing(B))
  sb("geno_missing", gm, if (gm) "" else "tables differ")
  ia <- plink4r:::geno_info_cpp(A$ptr); ib <- plink4r:::geno_info_cpp(B$ptr)
  sb("geno_info_cpp", identical(ia, ib), if (identical(ia, ib)) "" else paste(names(ia)[!mapply(identical, ia, ib)], collapse = ","))
  if (variant == "full" && !merged) sb("file_is_NULL", is.null(B$file), "")
  geno_api_warm(A$ptr); geno_api_warm(B$ptr)
  pc <- geno_pair_check(A$ptr, B$ptr, 20261214L, threads)
  S[[length(S) + 1L]] <- data.frame(check = paste0(label, "::", pc$check), pass = pc$pass == 1L, first = pc$first,
                                    a = pc$a, b = pc$b, stringsAsFactors = FALSE)
  D <- do.call(rbind, S)
  DET[[length(DET) + 1L]] <<- D
  bad <- D[!D$pass, , drop = FALSE]
  if (!nrow(bad)) add(label, TRUE, "", sprintf("%d subchecks", nrow(D)))
  else add(label, FALSE, paste(sub(paste0("^", label, "::"), "", bad$check[1L]), bad$first[1L]),
           sprintf("%d of %d subchecks fail; first a=%.17g b=%.17g", nrow(bad), nrow(D), bad$a[1L], bad$b[1L]))
  invisible(D)
}

# ---- B: geno_construct (variant full) or a second geno_open of the same PGEN (variant base) ----------------------
make_B <- function(prefix, M, snp, sample, fid, scale, perm = NULL) {
  if (variant == "base") return(geno_open(pgenfile = prefix, scale = scale, threads = threads, sample_vec = perm))
  if (!is.null(perm)) { M <- M[perm, , drop = FALSE]; sample <- sample[perm]; if (!is.null(fid)) fid <- fid[perm] }
  geno_construct(M, snp, sample, fid = fid, scale = scale, threads = threads)
}

# ======================================== T1 / T2 / T3 (design 4.3) ===============================================
n <- 331L
M <- make_M(n); snp <- small_keys(); sid <- sprintf("S%03d", seq_len(n))
i5 <- 1:5
Tdef <- list(T1 = list(cols = i5, fmt = "GT", ds = FALSE, flag = FALSE), T2 = list(cols = 1:9, fmt = "DS", ds = TRUE, flag = TRUE),
             T3 = list(cols = i5, fmt = "DS", ds = TRUE, flag = FALSE))
refs <- list()
for (nm in names(Tdef)) guard(paste0(nm, ".build"), {
  d <- Tdef[[nm]]
  refs[[nm]] <- build_ref(nm, M[, d$cols, drop = FALSE], snp[d$cols], sid, d$fmt, d$ds, FALSE)
})
for (nm in names(refs)) guard(paste0(nm, ".compare"), {
  d <- Tdef[[nm]]
  for (sc in c(TRUE, FALSE)) {
    A <- geno_open(pgenfile = refs[[nm]], scale = sc, threads = threads)
    if (sc) add(paste0(nm, ".A_dosage_flag_is_", d$flag), identical(A$dosage, d$flag), "", sprintf("A$dosage = %s", A$dosage))
    B <- make_B(refs[[nm]], M[, d$cols, drop = FALSE], snp[d$cols], sid, NULL, sc)
    compare_obj(sprintf("%s.scale=%s", nm, sc), A, B)
    if (nm == "T2" && sc) T2B <- B
  }
})
# T2 through the package's own VCF writer (GT:DS) and plink2 back: a round trip of the object to itself
guard("T2.roundtrip.GT:DS", {
  pre <- file.path(wd, "T2_rt")
  geno_write(T2B, pre, format = "vcf", hard_call = 0.1, dosage = TRUE, threads = threads)
  plink2_vcf(paste0(pre, ".vcf.gz"), file.path(wd, "T2_rt_pgen"), ds = TRUE)
  A <- geno_open(pgenfile = file.path(wd, "T2_rt_pgen"), scale = TRUE, threads = threads)
  compare_obj("T2.roundtrip", A, T2B, merged = TRUE)
})
# fid: plink2 --double-id against fid = sample
guard("T2d", {
  pre <- build_ref("T2d", M, snp, sid, "DS", TRUE, TRUE)
  A <- geno_open(pgenfile = pre, scale = TRUE, threads = threads)
  B <- make_B(pre, M, snp, sid, sid, TRUE)
  compare_obj("T2d.double_id", A, B)
})

# ======================================== through geno_merge with the real PGENs (design 4.4) ====================
guard("merge", {
  pv <- fread(file.path(REAL, "a_pgen_hc.pvar"), skip = "#CHROM", sep = "\t", colClasses = "character", header = TRUE)
  ps <- fread(file.path(REAL, "a_pgen_hc.psam"), sep = "\t", colClasses = "character", header = TRUE)
  iid <- ps[[2L]]; N <- length(iid)
  bp <- as.integer(pv$POS); stopifnot(!is.unsorted(bp))
  eq <- 400L + which(nchar(pv$REF[401:550]) == 1L & nchar(pv$ALT[401:550]) == 1L)[1L]
  slot_bp <- c(min(bp) - 5000L, min(bp) - 3000L, bp[100L] + 1L, bp[200L] + 1L, bp[300L] + 1L, bp[eq], bp[600L] + 1L,
               max(bp) + 3000L, max(bp) + 5000L)
  a1 <- c("A", "C", "G", "T", "A", pv$ALT[eq], "G", "T", "A"); a2 <- c("G", "T", "A", "C", "C", pv$REF[eq], "T", "G", "G")
  keys <- paste("11", slot_bp, a1, a2, sep = ":")
  pk <- paste(pv$`#CHROM`, pv$POS, pv$ALT, pv$REF, sep = ":")
  add("merge.keys_ok", !is.unsorted(slot_bp, strictly = TRUE) && sum(keys %in% pk) == 1L && keys[6L] %in% pk, "",
      sprintf("equal key %s; bp %s", keys[6L], paste(slot_bp, collapse = ",")))
  M3 <- make_M(N)
  r9 <- build_ref("R9", M3, keys, iid, "DS", TRUE, TRUE)
  # geno_merge refuses one column held in two units (hard call vs 0.01 dosage): the equal-key column (slot 6) goes
  # only into the merge with the dosage PGEN P_ds; with the hard-call PGEN P_hc the 8 other columns are merged
  r8 <- build_ref("R8", M3[, -6L], keys[-6L], iid, "DS", TRUE, TRUE)
  r5 <- build_ref("R5", M3[, i5], keys[i5], iid, "GT", FALSE, TRUE)
  P_hc <- geno_open(pgenfile = file.path(REAL, "a_pgen_hc"), threads = threads)
  P_ds <- geno_open(pgenfile = file.path(REAL, "a_pgen_ds"), threads = threads)
  A9 <- geno_open(pgenfile = r9, threads = threads); A5 <- geno_open(pgenfile = r5, threads = threads)
  B9 <- make_B(r9, M3, keys, iid, iid, TRUE); B5 <- make_B(r5, M3[, i5], keys[i5], iid, iid, TRUE)
  A8 <- geno_open(pgenfile = r8, threads = threads); B8 <- make_B(r8, M3[, -6L], keys[-6L], iid, iid, TRUE)
  compare_obj("N3000.8col", A8, B8); compare_obj("N3000.9col", A9, B9); compare_obj("N3000.5col", A5, B5)
  mg <- function(P, X) geno_merge(P, X, threads = threads)
  M1r <- mg(P_hc, A8); M1b <- mg(P_hc, B8)
  compare_obj("M1.P_hc+8col", M1r, M1b, merged = TRUE)
  add("M1.uncovered_all_0", all(M1b$uncovered == 0) && all(M1r$uncovered == 0), "", sprintf("sum %g / %g", sum(M1b$uncovered), sum(M1r$uncovered)))
  add("M1.column_order", identical(M1b$snp, M1r$snp) && !is.unsorted(M1b$BP) && sum(M1b$snp %in% keys[-6L]) == 8L, "",
      sprintf("p = %d", M1b$p))
  M2r <- mg(P_ds, A9); M2b <- mg(P_ds, B9)
  compare_obj("M2.P_ds+9col", M2r, M2b, merged = TRUE)
  compare_obj("M2.P_ds+5col_hardcall", mg(P_ds, A5), mg(P_ds, B5), merged = TRUE)
  compare_obj("M2.P_hc+5col_hardcall", mg(P_hc, A5), mg(P_hc, B5), merged = TRUE)
  set.seed(7L); perm <- sample(N)
  B8p <- make_B(r8, M3[, -6L], keys[-6L], iid, iid, TRUE, perm = perm)
  compare_obj("M3.rows_permuted", M1r, mg(P_hc, B8p), merged = TRUE)
  for (nmM in c("M1", "M2")) {
    Xr <- if (nmM == "M1") M1r else M2r; Xb <- if (nmM == "M1") M1b else M2b
    fr <- genotype_fill(Xr); fb <- genotype_fill(Xb)
    compare_obj(paste0("M4.", nmM, ".fill_mean"), fr, fb, merged = TRUE)
    cv <- ifelse(Xr$snp %in% keys, 0.123456, NA_real_)
    compare_obj(paste0("M4.", nmM, ".fill_const"), genotype_fill(fr, const = cv), genotype_fill(fb, const = cv), merged = TRUE)
  }
  cr <- geno_cor(M1r); cb <- geno_cor(M1b)
  add("M5.geno_cor_identical", identical(cr, cb), if (identical(cr, cb)) "" else first_diff(c(cr), c(cb)))
})

# ---- the table ----------------------------------------------------------------------------------------------------
if (variant == "base") add("note", NA, "", "variant base: B is a second geno_open(); geno_construct not exercised")
R <- do.call(rbind, RES)
fwrite(R, file.path(work, paste0("result_", variant, ".tsv")), sep = "\t", quote = FALSE)
if (length(DET)) fwrite(do.call(rbind, DET), file.path(work, paste0("detail_", variant, ".tsv")), sep = "\t", quote = FALSE)
cat("\n==== R part: result table ====\n")
print(R[, c("check", "pass", "first")], right = FALSE, row.names = FALSE)
cat(sprintf("\nR part: %d pass, %d FAIL, %d skip\n", sum(R$pass == "pass"), sum(R$pass == "FAIL"), sum(R$pass == "skip")))
quit(save = "no", status = if (any(R$pass == "FAIL")) 1L else 0L)
