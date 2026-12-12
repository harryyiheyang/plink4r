# usage: Rscript real_gwas.R <ld_dir> <annot_parquet> <freq_file> <gwas_tsv_gz> <N> <out_dir> [threads]
# Real GWAS (GWAS-SSF, GRCh37) on the ukbEUR_Imputed_new panel: sbayesrc() without annotation, with the binary
# annotations without LD-bin suppression, and with suppression at r2 >= 0.99 (block<N>.ldbin.bin column 2).
# freq_file: Block, Index, A1Freq of the panel (A1 = the panel's A1). Only panel SNPs found in the GWAS are fitted.
a <- commandArgs(TRUE); suppressPackageStartupMessages({library(plink4r); library(data.table)})
ld <- a[1]; n <- as.numeric(a[5]); out <- a[6]; th <- if (length(a) > 6) as.integer(a[7]) else 16L
dir.create(out, showWarnings = FALSE, recursive = TRUE)

# ---- panel table, binary annotations (0/1), allele frequency
an <- as.data.table(arrow::read_parquet(a[2]))
setorder(an, Block, Index)
num <- setdiff(names(an), c("Block", "Index", "CHR", "BP", "BP38", "A1", "A2", "A1Freq"))
bin_cols <- num[sapply(num, function(k) all(an[[k]] %in% c(0, 100)))]
fq <- fread(a[3])[, .(Block, Index, A1Freq)]
tab <- fq[an[, .(CHR, BP37 = BP, BP38, A1, A2, Block, Index)], on = .(Block, Index)]
if (anyNA(tab$A1Freq)) stop("A1Freq missing for ", sum(is.na(tab$A1Freq)), " panel SNPs")

# ---- GWAS aligned to the panel by CHR, BP37 and the allele pair (either orientation)
gw <- fread(a[4], select = c("chromosome", "base_pair_location", "effect_allele", "other_allele", "beta",
                             "standard_error", "low_confidence"))
gw <- gw[low_confidence == FALSE & is.finite(beta) & standard_error > 0]
gw[, chromosome := as.character(chromosome)]
tab[, CHRc := as.character(CHR)]
s1 <- gw[tab, on = .(chromosome = CHRc, base_pair_location = BP37, effect_allele = A1, other_allele = A2), nomatch = NULL,
         .(Block = i.Block, Index = i.Index, Z = beta / standard_error)]
s2 <- gw[tab, on = .(chromosome = CHRc, base_pair_location = BP37, effect_allele = A2, other_allele = A1), nomatch = NULL,
         .(Block = i.Block, Index = i.Index, Z = -beta / standard_error)]
ss <- unique(rbind(s1, s2), by = c("Block", "Index"))
ss <- tab[ss, on = .(Block, Index), .(A1, A2, Z, N = n, Block, Index)]
setorder(ss, Block, Index)
tab[, CHRc := NULL]
cat(sprintf("GWAS rows %d; panel SNPs %d; matched %d (%.1f%%)\n", nrow(gw), nrow(tab), nrow(ss), 100 * nrow(ss) / nrow(tab)))

# ---- LD-bin files over the panel order: none, and r2 >= 0.99 (multi-SNP bins only, renumbered per block)
b99 <- integer(nrow(tab))
for (b in unique(tab$Block)) {
  con <- file(file.path(ld, paste0("block", b, ".ldbin.bin")), "rb")
  h <- readBin(con, "integer", 2, size = 4); tt <- readBin(con, "integer", h[2], size = 4)
  x <- matrix(readBin(con, "integer", h[1] * (h[2] + 1), size = 4), h[1], h[2] + 1); close(con)
  i <- which(tab$Block == b)
  if (tt[1] != 99 || !identical(x[, 1], tab$Index[i])) stop("ldbin of block ", b, " does not match the panel table")
  b99[i] <- x[, 2]
}
g <- paste(tab$Block, b99); sz <- as.integer(table(g)[g])
bid <- rep(-1L, nrow(tab)); mi <- which(sz > 1)
bid[mi] <- ave(mi, tab$Block[mi], FUN = function(v) match(g[v], unique(g[v])) - 1L)
if (max(bid) > 32767) stop("more than 32768 multi-SNP bins in a block")
bf <- c(none = file.path(out, "ldbin_none.bin"), b99 = file.path(out, "ldbin0.99.bin"))
writeBin(rep(-1L, nrow(tab)), bf["none"], size = 2, endian = "little")
writeBin(as.integer(bid), bf["b99"], size = 2, endian = "little")
ann <- data.table(tab[, .(Block, Index)], as.matrix(an[, bin_cols, with = FALSE]) / 100)

# ---- fits
t0 <- Sys.time(); f0 <- sbayesrc(ss, ld, ref = tab, threads = th); s0 <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
t0 <- Sys.time(); fN <- sbayesrc(ss, ld, ref = tab, annot = ann, bin_file = bf["none"], threads = th); sN <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
t0 <- Sys.time(); f9 <- sbayesrc(ss, ld, ref = tab, annot = ann, bin_file = bf["b99"], threads = th); s9 <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
saveRDS(list(noannot = f0, none = fN, b99 = f9, secs = c(s0, sN, s9)), file.path(out, "fits.rds"))

# ---- summaries: pseudo-validation r per cutoff, chosen cutoff, time, effects, PIP, theta
fits <- list(noannot = f0, none = fN, b99 = f9); secs <- c(s0, sN, s9)
sm <- list(); ch <- list(); thl <- list()
for (k in 1:3) {
  f <- fits[[k]]; c0 <- attr(f, "chain")
  sm[[k]] <- data.table(method = names(fits)[k], seconds = secs[k], cutoff = attr(f, "cutoff"),
    r_pseudo = c0$r[c0$cut == attr(f, "cutoff")], sigma2 = attr(f, "sigma2"), nnz = attr(f, "nnz"),
    n_sup = sum(f$SUPPRESSED), pip_sum = sum(f$PIP), n_pip05 = sum(f$PIP > 0.5), n_pip09 = sum(f$PIP > 0.9),
    vg_last = tail(attr(f, "trace")$vg, 1))
  ch[[k]] <- data.table(method = names(fits)[k], c0)
  tt <- attr(f, "theta")
  if (ncol(tt) > 1) thl[[length(thl) + 1]] <- data.table(method = names(fits)[k], col = colnames(tt)[-1],
    af = colMeans(ann[, bin_cols, with = FALSE]), slope1 = tt[1, -1], slope2 = tt[2, -1])
}
sm <- rbindlist(sm)
sm[, `:=`(cor_beta_none = c(cor(f0$BETA_STD, fN$BETA_STD), 1, cor(f9$BETA_STD, fN$BETA_STD)),
          pip_none_on_sup = sum(fN$PIP[f9$SUPPRESSED]))]
fwrite(sm, file.path(out, "summary.tsv"), sep = "\t")
fwrite(rbindlist(ch), file.path(out, "chain.tsv"), sep = "\t")
fwrite(rbindlist(thl), file.path(out, "theta.tsv"), sep = "\t")
fwrite(data.table(ss[, .(Block, Index, A1, A2, Z)], noannot = f0$BETA, none = fN$BETA, b99 = f9$BETA,
                  pip_noannot = f0$PIP, pip_none = fN$PIP, pip_b99 = f9$PIP, sup = f9$SUPPRESSED),
       file.path(out, "weights.tsv.gz"), sep = "\t")
