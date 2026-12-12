# usage: Rscript run_real.R <ld_dir> <annot_parquet> <out_dir> <chr> <nrep> [seed] [threads]
# Real LD (block<N>.eigen.bin, SBayesRC int16 layout) and real annotation (annot_panel7M, panel order, values x100)
# of one chromosome. Causal SNPs: baseline probability times the enrichment of each binary category the SNP has;
# a SNP with no binary annotation in an r2 >= 0.99 LD bin (block<N>.ldbin.bin column 2) with an annotated member gets
# probability 0 (exact LD-skip); each SNP is causal by Bernoulli. bhat ~ N(R beta, R / n), R = U Lambda U' of the panel.
# Fits sbayesrc() without annotation, with the binary annotations without suppression, and with suppression at 0.99.
a <- commandArgs(TRUE); suppressPackageStartupMessages({library(plink4r); library(data.table)})
ld <- a[1]; out <- a[3]; chr <- as.integer(a[4]); nrep <- as.integer(a[5])
set.seed(if (length(a) > 5) as.integer(a[6]) else 1); th <- if (length(a) > 6) as.integer(a[7]) else 8L
dir.create(out, showWarnings = FALSE, recursive = TRUE)
n <- 300000; h2 <- 0.02; ncau <- 300
enr <- c(High = 20, Moderate = 10, Low = 3, Splice_Region = 5, UTR_Core = 5, UTR3_Other = 3, UTR5_Other = 3,
         Promoter = 5, Enhancer = 2)
enr_cell <- 3

# ---- panel rows and annotation of the chromosome (binary columns only, as 0/1)
an <- (if (grepl("parquet$", a[2])) as.data.table(arrow::read_parquet(a[2])) else fread(a[2]))[CHR == chr]
setorder(an, Block, Index)
num <- setdiff(names(an), c("Block", "Index", "CHR", "BP", "BP38", "A1", "A2", "A1Freq"))
bin_cols <- num[sapply(num, function(k) all(an[[k]] %in% c(0, 100)))]
A <- as.matrix(an[, bin_cols, with = FALSE]) / 100
tab <- an[, .(CHR, BP37 = BP, BP38, A1, A2, A1Freq = if ("A1Freq" %in% names(an)) A1Freq else 0.5, Block, Index)]
blocks <- unique(tab$Block); M <- nrow(tab)
e_c <- ifelse(bin_cols %in% names(enr), enr[bin_cols], enr_cell); names(e_c) <- bin_cols

# ---- 0.99 LD bins (column 2 of block<N>.ldbin.bin) of the rows, and the int16 bin file sbayesrc() reads
b99 <- integer(M)
for (b in blocks) {
  con <- file(file.path(ld, paste0("block", b, ".ldbin.bin")), "rb")
  h <- readBin(con, "integer", 2, size = 4); tt <- readBin(con, "integer", h[2], size = 4)
  x <- matrix(readBin(con, "integer", h[1] * (h[2] + 1), size = 4), h[1], h[2] + 1); close(con)
  i <- which(tab$Block == b)
  if (tt[1] != 99 || !all(tab$Index[i] %in% x[, 1])) stop("ldbin of block ", b, " does not match")
  b99[i] <- x[match(tab$Index[i], x[, 1]), 2]
}
g <- paste(tab$Block, b99)
sz <- as.integer(table(g)[g])
bid <- rep(-1L, M); mi <- which(sz > 1)
bid[mi] <- ave(mi, tab$Block[mi], FUN = function(v) match(g[v], unique(g[v])) - 1L)
if (max(bid) > 32767) stop("more than 32768 multi-SNP bins in a block")
bf <- c(none = file.path(out, "ldbin_none.bin"), b99 = file.path(out, "ldbin0.99.bin"))
writeBin(rep(-1L, M), bf["none"], size = 2, endian = "little")
writeBin(as.integer(bid), bf["b99"], size = 2, endian = "little")
anyann <- rowSums(A) > 0
skip <- ave(anyann, g, FUN = any) & !anyann & sz > 1
pc <- exp(drop(A %*% log(e_c))); pc[skip] <- 0
sc <- uniroot(function(x) sum(pmin(x * pc, 1)) - ncau, c(0, ncau / min(pc[pc > 0])))$root
pc <- pmin(sc * pc, 1)

# ---- truth per replicate
B <- matrix(0, M, nrep); Z <- matrix(0, M, nrep); gv <- numeric(nrep)
for (r in 1:nrep) { cau <- which(runif(M) < pc); B[cau, r] <- rnorm(length(cau), 0, sqrt(h2 / length(cau))) }
for (b in blocks) {
  f <- file.path(ld, paste0("block", b, ".eigen.bin")); con <- file(f, "rb")
  h <- readBin(con, "integer", 2, size = 4); hd <- readBin(con, "double", 2, size = 4)
  lam <- readBin(con, "double", h[2], size = 4); sc <- readBin(con, "double", h[2], size = 4)
  q <- readBin(con, "integer", h[1] * h[2], size = 2); close(con)
  if (file.size(f) != 16 + 8 * h[2] + 2 * h[1] * h[2]) stop("not the SBayesRC int16 layout: ", f)
  X <- matrix(q, h[1], h[2]) %*% diag(sc * sqrt(pmax(lam, 0)))
  i <- which(tab$Block == b); X <- X[tab$Index[i] + 1, , drop = FALSE]
  XtB <- crossprod(X, B[i, , drop = FALSE])
  Z[i, ] <- sqrt(n) * (X %*% XtB + X %*% matrix(rnorm(ncol(X) * nrep), ncol(X)) / sqrt(n))
  gv <- gv + colSums(XtB^2)
}

# ---- fits
fit <- list()
for (r in 1:nrep) {
  ss <- tab[, .(A1, A2, Z = Z[, r], N = n, Block, Index)]
  ann <- data.table(tab[, .(Block, Index)], A)
  fit[[r]] <- list(noannot = sbayesrc(ss, ld, ref = tab, threads = th),
                   none = sbayesrc(ss, ld, ref = tab, annot = ann, bin_file = bf["none"], threads = th),
                   b99 = sbayesrc(ss, ld, ref = tab, annot = ann, bin_file = bf["b99"], threads = th))
}
saveRDS(list(B = B, fit = fit, bin_cols = bin_cols, e_c = e_c, skip = skip), file.path(out, "fits.rds"))

# ---- evaluation: PRS accuracy against the true genetic value, PIP, annotation slopes
num <- array(0, c(nrep, 3)); den <- array(0, c(nrep, 3)); mth <- c("noannot", "none", "b99")
for (b in blocks) {
  f <- file.path(ld, paste0("block", b, ".eigen.bin")); con <- file(f, "rb")
  h <- readBin(con, "integer", 2, size = 4); hd <- readBin(con, "double", 2, size = 4)
  lam <- readBin(con, "double", h[2], size = 4); sc <- readBin(con, "double", h[2], size = 4)
  q <- readBin(con, "integer", h[1] * h[2], size = 2); close(con)
  X <- matrix(q, h[1], h[2]) %*% diag(sc * sqrt(pmax(lam, 0)))
  i <- which(tab$Block == b); X <- X[tab$Index[i] + 1, , drop = FALSE]
  XtB <- crossprod(X, B[i, , drop = FALSE])
  for (r in 1:nrep) for (k in 1:3) {
    xb <- crossprod(X, fit[[r]][[mth[k]]]$BETA_STD[i])
    num[r, k] <- num[r, k] + sum(xb * XtB[, r]); den[r, k] <- den[r, k] + sum(xb^2)
  }
}
res <- list(); slo <- list()
for (r in 1:nrep) for (k in 1:3) {
  f <- fit[[r]][[mth[k]]]; cau <- B[, r] != 0; tht <- attr(f, "theta")
  res[[length(res) + 1]] <- data.table(rep = r, method = mth[k], n_cau = sum(cau), n_skip = sum(skip),
    r2 = num[r, k]^2 / (den[r, k] * gv[r]), cutoff = attr(f, "cutoff"), n_sup = sum(f$SUPPRESSED),
    cau_sup = sum(f$SUPPRESSED & cau), pip_cau = mean(f$PIP[cau]), n05 = sum(f$PIP > 0.5),
    tp05 = sum(f$PIP > 0.5 & cau), epip05 = sum(f$PIP[f$PIP > 0.5]))
  if (ncol(tht) > 1) slo[[length(slo) + 1]] <- data.table(rep = r, method = mth[k], col = bin_cols,
    slope1 = tht[1, -1], log_enr = log(e_c), af = colMeans(A))
}
fwrite(rbindlist(res), file.path(out, "res.tsv"), sep = "\t")
fwrite(rbindlist(slo), file.path(out, "slopes.tsv"), sep = "\t")
