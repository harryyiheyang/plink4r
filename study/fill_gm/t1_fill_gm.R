# G, M in place of H for the cross-block LD fill: real chr19 panel, real genotypes around APOE (PGEN as it is).
# A. every block of the chromosome: G_t, M_t from the stored H (double), time; H back from G alone by the recursion from
#    the first block (double, and after int16 storage of G and M), against the stored H.
# B. the fill3 factor of blocks (a, a+1, a+2): dense Cholesky of the joint M (H route) against the factor put together
#    from H_ab, G_c, M_c; time and max difference, in two builds (as the package compiles Eigen / AVX2 + OpenMP).
# C. genotype_fill() of the cells missing in the file with the stored H and with H written back from the int16 G, M:
#    time, and the filled values of the two against each other.
# Prints counts and summaries only (no genotype, no sample ID).
# Usage: Rscript t1_fill_gm.R panel= pgen= out= kernel= [chr=19 apoe=1206 threads=8 flank=2500 reps=2]   (bed= in place of pgen= for a dry run)
suppressPackageStartupMessages({ library(plink4r); library(data.table); library(Rcpp) })
A <- list(chr = 19, apoe = 1206, threads = 8, flank = 2500, reps = 2, kernel = "gm_kernel.cpp", pgen = "", bed = "")
for (kv in strsplit(commandArgs(TRUE), "=", fixed = TRUE)) A[[kv[1]]] <- kv[2]
for (nm in c("chr", "apoe", "threads", "flank", "reps")) A[[nm]] <- as.numeric(A[[nm]])
stopifnot(!is.null(A$panel), !is.null(A$out), file.exists(A$kernel))
dir.create(A$out, recursive = TRUE, showWarnings = FALSE)
cat("args:", paste(names(A), unlist(A), sep = "=", collapse = " "), "\n")
cat("plink4r", as.character(packageVersion("plink4r")), "|", R.version.string, "|", Sys.info()[["sysname"]], "\n")
win <- .Platform$OS.type == "windows"
build <- function(tag, cxx, cpp) {
  f <- file.path(A$out, paste0("gm_kernel_", tag, ".cpp"))
  file.copy(A$kernel, f, overwrite = TRUE)
  Sys.setenv(PKG_CXXFLAGS = cxx, PKG_CPPFLAGS = cpp)
  e <- new.env()
  sourceCpp(f, env = e, rebuild = TRUE, cacheDir = file.path(A$out, paste0("cache_", tag)))
  e
}
KP <- build("pkg", "", "-DEIGEN_DONT_PARALLELIZE")   # Eigen as the package compiles it: R's own flags, one thread
KF <- build("fast", paste("-O3 -mavx2 -mfma", if (win) "-Wa,-muse-unaligned-vector-move"), "")
Sys.unsetenv(c("PKG_CXXFLAGS", "PKG_CPPFLAGS"))
KF$gm_threads(A$threads)
el <- function() proc.time()[["elapsed"]]

rd_H <- function(fn) {
  con <- file(fn, "rb"); on.exit(close(con))
  h <- readBin(con, "integer", 4L, size = 4L, endian = "little")
  sc <- readBin(con, "numeric", h[4], size = 4L, endian = "little")
  Q <- matrix(readBin(con, "integer", h[3] * h[4], size = 2L, signed = TRUE, endian = "little"), h[3], h[4])
  H <- sweep(Q, 2L, sc, `*`); attr(H, "step") <- median(sc); H
}
wr_H <- function(fn, a, b, H) {   # the layout of src/ld_cross_bin.h
  sc <- apply(abs(H), 2L, max) / 32767; sc[sc == 0] <- 1
  sc <- readBin(writeBin(sc, raw(), size = 4L), "numeric", length(sc), size = 4L)   # the float32 the file will hold
  q <- round(sweep(H, 2L, sc, `/`)); q[q > 32767] <- 32767; q[q < -32767] <- -32767
  con <- file(fn, "wb"); on.exit(close(con))
  writeBin(as.integer(c(a, b, nrow(H), ncol(H))), con, size = 4L, endian = "little")
  writeBin(sc, con, size = 4L, endian = "little")
  writeBin(as.integer(q), con, size = 2L, endian = "little")
}
chr_code <- function(x) { x <- sub("^chr", "", as.character(x)); x[x == "X"] <- "23"; as.integer(x) }
hf <- function(a, b) file.path(A$panel, sprintf("H_%d_%d.bin", a, b))

bed <- fread(file.path(A$panel, "ldminfo.bed"))
setnames(bed, 1:3, c("chr", "start", "end"))
bed[, block := if ("block" %in% names(bed)) as.integer(block) else .I]
bl <- sort(bed[chr_code(chr) == A$chr, block])
a <- A$apoe; b <- a + 1L; cc <- a + 2L
stopifnot(all(c(a, b, cc) %in% bl), all(diff(bl) == 1L))
cat(sprintf("chromosome %d: %d blocks %d..%d; window blocks %d, %d, %d\n", A$chr, length(bl), bl[1], bl[length(bl)], a, b, cc))

# ---------------- A. G, M of every block and H back from them
cat("\n==== A. G, M per block (double, AVX2 build,", A$threads, "threads) and H back from G by recursion\n")
cat("errors are max |recovered - stored H|; _d = G, M in double, _q = G, M after int16 storage (chain from the first block),\n")
cat("_q1 = int16 G, M with the stored H of the block before (one step, no chain); dev = max |G C G' + M M' - I|; step = median int16 step of the stored H1\n")
W <- list(); tab <- list(); bytes_gm <- 0; bytes_h <- 0
H1p <- NULL; H1d <- NULL; H1q <- NULL
for (ti in seq_along(bl)[-1]) {
  t <- bl[ti]
  H1 <- rd_H(hf(t - 1L, t)); step <- attr(H1, "step"); attr(H1, "step") <- NULL
  bytes_h <- bytes_h + file.size(hf(t - 1L, t))
  if (ti == 2L) {
    r <- KF$gm_l22(H1)
    G <- t(H1); M <- r$L22; secs <- r$secs_prod + r$secs_llt; piv <- r$min_piv
    Gq <- KF$gm_q16(G); Mq <- KF$gm_q16(M)
    n1d <- t(G); n1q <- t(Gq)
    row <- data.table(block = t, k = ncol(H1), secs = secs, min_piv = piv, H1_d = KF$gm_maxdiff(n1d, H1), H2_d = NA_real_,
                      H1_q = KF$gm_maxdiff(n1q, H1), H2_q = NA_real_, relF1_q = KF$gm_relF(n1q, H1), H1_q1 = KF$gm_maxdiff(n1q, H1),
                      H2_q1 = NA_real_, dev_d = NA_real_, dev_q = NA_real_, step = step)
    H2 <- NULL; n2q <- NULL
  } else {
    H2 <- rd_H(hf(t - 2L, t)); attr(H2, "step") <- NULL
    bytes_h <- bytes_h + file.size(hf(t - 2L, t))
    r <- KF$gm_solve(H1p, H2, H1)
    G <- r$G; M <- r$M
    Gq <- KF$gm_q16(G); Mq <- KF$gm_q16(M)
    rd <- KF$gm_recover(G, M, H1d); rq <- KF$gm_recover(Gq, Mq, H1q); r1 <- KF$gm_recover(Gq, Mq, H1p)
    n1d <- rd$H1; n1q <- rq$H1; n2q <- rq$H2
    row <- data.table(block = t, k = ncol(H1), secs = r$secs, min_piv = min(r$min_piv_C, r$min_piv_S),
                      H1_d = KF$gm_maxdiff(rd$H1, H1), H2_d = KF$gm_maxdiff(rd$H2, H2), H1_q = KF$gm_maxdiff(rq$H1, H1),
                      H2_q = KF$gm_maxdiff(rq$H2, H2), relF1_q = KF$gm_relF(rq$H1, H1), H1_q1 = KF$gm_maxdiff(r1$H1, H1),
                      H2_q1 = KF$gm_maxdiff(r1$H2, H2), dev_d = rd$dev, dev_q = rq$dev, step = step)
    rm(rd, rq, r1)
  }
  bytes_gm <- bytes_gm + 2 * (length(G) + nrow(M) * (nrow(M) + 1) / 2) + 4 * (ncol(G) + ncol(M)) + 16
  tab[[length(tab) + 1L]] <- row
  cat(sprintf("block %d k %d: %.1f s, min pivot %.4f, H1_q %.2e, H2_q %.2e, dev_q %.2e\n", t, row$k, row$secs, row$min_piv,
              row$H1_q, row$H2_q, row$dev_q))
  if (t == b) W$Hab <- H1; if (t == b) W$Hab_q <- n1q
  if (t == cc) { W$Hbc <- H1; W$Hac <- H2; W$Hbc_q <- n1q; W$Hac_q <- n2q; W$Gc <- G; W$Mc <- M; W$Gcq <- Gq; W$Mcq <- Mq }
  H1p <- H1; H1d <- n1d; H1q <- n1q
  rm(G, M, Gq, Mq, H1, H2, r); gc(FALSE)
}
tab <- rbindlist(tab)
options(width = 250)
print(tab, digits = 3)
fwrite(tab, file.path(A$out, "A_blocks.tsv"), sep = "\t")
cat(sprintf("G, M of %d blocks: %.1f s in all. Chain error _q: max over blocks H1 %.2e, H2 %.2e; first 5 blocks H1 %.2e, last 5 blocks H1 %.2e; one-step max H1 %.2e\n",
            nrow(tab), sum(tab$secs), max(tab$H1_q), max(tab$H2_q, na.rm = TRUE), max(head(tab$H1_q, 5)), max(tail(tab$H1_q, 5)),
            max(tab$H1_q1)))
cat(sprintf("storage: G + M as int16 (M lower triangle) %.1f MB; the H files read %.1f MB\n", bytes_gm / 1e6, bytes_h / 1e6))

# ---------------- B. the fill3 factor of (a, b, c): dense Cholesky against the factor from H_ab, G_c, M_c
cat("\n==== B. joint factor of blocks", a, b, cc, ": K =", nrow(W$Hab) + ncol(W$Hab) + ncol(W$Hbc), "\n")
resB <- list()
for (tag in c("pkg", "fast")) {
  K <- if (tag == "pkg") KP else KF
  d <- K$gm_dense3(W$Hab, W$Hac, W$Hbc)
  l <- K$gm_l22(W$Hab)
  s <- K$gm_stitch3(W$Hab, l$L22, W$Gc, W$Mc)
  sq <- K$gm_stitch3(W$Hab, l$L22, W$Gcq, W$Mcq)
  resB[[tag]] <- data.table(build = tag, dense_llt_s = d$secs_llt, l22_prod_s = l$secs_prod, l22_llt_s = l$secs_llt,
                            stitch_prod_s = s$secs_prod, maxdiff_double = KF$gm_maxdiff(d$L, s$L), maxdiff_int16 = KF$gm_maxdiff(d$L, sq$L))
  rm(d, l, s, sq); gc(FALSE)
}
resB <- rbindlist(resB)
print(resB, digits = 4)
cat("H route = dense_llt_s. G, M route = l22_prod_s + l22_llt_s + stitch_prod_s (fill2 needs the two l22 terms in both routes).\n")
cat("pkg = Eigen as plink4r compiles it (one thread); fast = -O3 AVX2 FMA,", A$threads, "threads.\n")
fwrite(resB, file.path(A$out, "B_factor.tsv"), sep = "\t")

# ---------------- C. genotype_fill() with the stored H and with H written back from the int16 G, M
if (nzchar(A$pgen) || nzchar(A$bed)) {
  cat("\n==== C. genotype_fill of the cells missing in the file\n")
  pgm <- file.path(A$out, "panel_gm"); dir.create(pgm, showWarnings = FALSE)
  for (f in c("snpinfo.parquet", "ldminfo.bed", sprintf("block%d.eigen.bin", c(a, b, cc))))
    stopifnot(file.copy(file.path(A$panel, f), file.path(pgm, f), overwrite = TRUE))
  wr_H(file.path(pgm, sprintf("H_%d_%d.bin", a, b)), a, b, W$Hab_q)
  wr_H(file.path(pgm, sprintf("H_%d_%d.bin", b, cc)), b, cc, W$Hbc_q)
  wr_H(file.path(pgm, sprintf("H_%d_%d.bin", a, cc)), a, cc, W$Hac_q)
  for (x in list(c(a, b, "Hab"), c(b, cc, "Hbc"), c(a, cc, "Hac"))) {
    back <- rd_H(file.path(pgm, sprintf("H_%s_%s.bin", x[1], x[2])))
    cat(sprintf("H_%s_%s written from G, M: max |file - stored H| %.2e\n", x[1], x[2], max(abs(back - W[[x[3]]]))))
  }
  rm(back)
  gf <- if (nzchar(A$pgen)) geno_file(pgenfile = A$pgen) else geno_file(bedfile = A$bed)
  n <- nrow(gf$samples); p <- nrow(gf$variants)
  pn <- plink4r:::.ld_panel(NULL, A$panel, blocks = c(a, b, cc))
  msz <- pn[, .(m = max(Index) + 1L), by = Block]; setkey(msz, Block)
  al <- plink4r:::.ld_align(pn, gf$variants)
  cat(sprintf("genotype file (%s): %d samples, %d variants; panel rows of blocks %d, %d, %d found in it: %s\n", gf$type, n, p, a, b, cc,
              paste(al[, .N, keyby = Block]$N, collapse = ", ")))
  ma <- msz[.(a), m]; Fk <- A$flank
  sets <- list(one_block = al[Block == a & Index >= ma - 2 * Fk],
               two_blocks = al[(Block == a & Index >= ma - Fk) | (Block == b & Index < Fk)],
               three_blocks = al[(Block == a & Index >= ma - Fk) | Block == b | (Block == cc & Index < Fk)])
  resC <- list()
  for (nm in names(sets)) {
    w <- sets[[nm]]; rows <- sort(w$vi + 1L)
    fills <- list()
    for (pan in c("H", "GM")) {
      if (nm == "one_block" && pan == "GM") next        # no H is read for one block
      pd <- if (pan == "H") A$panel else pgm
      secs <- numeric(0)
      for (rep in seq_len(A$reps)) {
        Xm <- geno_open(file = gf, snp_vec = rows, scale = FALSE, threads = A$threads)
        t0 <- el()
        Xf <- genotype_fill(Xm, ld = list(dir = pd), para = list(threads = A$threads))
        secs <- c(secs, el() - t0)
      }
      mm <- geno_missing(Xf)
      fills[[pan]] <- mm$g
      resC[[length(resC) + 1L]] <- data.table(set = nm, panel = pan, snps = length(rows), blocks = paste(sort(unique(w$Block)), collapse = ","),
        dosage = isTRUE(Xm$dosage), miss_cells = sum(Xm$n_miss), miss_cols = sum(Xm$n_miss > 0), people_with_miss = uniqueN(mm$IID),
        secs_min = min(secs), secs_all = paste(sprintf("%.1f", secs), collapse = ","))
      rm(Xm, Xf, mm); gc(FALSE)
    }
    if (length(fills) == 2L && length(fills$H))
      cat(sprintf("%s: filled values of %d missing cells, stored H against G, M: max |diff| %.3e, rms diff %.3e, share with |diff| > 0.001: %.2e; sd of the fills %.3f\n",
                  nm, length(fills$H), max(abs(fills$H - fills$GM)), sqrt(mean((fills$H - fills$GM)^2)), mean(abs(fills$H - fills$GM) > 1e-3), sd(fills$H)))
  }
  resC <- rbindlist(resC)
  print(resC, digits = 5)
  fwrite(resC, file.path(A$out, "C_fill.tsv"), sep = "\t")
  cat(sprintf("the dense Cholesky (pkg build) as a share of the three-block fill: %.1f%% of %.1f s\n",
              100 * resB[build == "pkg", dense_llt_s] / resC[set == "three_blocks" & panel == "H", secs_min],
              resC[set == "three_blocks" & panel == "H", secs_min]))
}
cat("\ndone\n")
