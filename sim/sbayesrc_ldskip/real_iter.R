# usage: Rscript real_iter.R <ld_dir> <annot_parquet> <freq_file> <gwas_tsv_gz> <N> <out_dir> [threads] [iters] [burn_frac]
# Monte Carlo error of the short Gibbs + Rao-Blackwell fit on a real GWAS: sbayesrc() with the binary annotations and
# LD-bin suppression at r2 >= 0.99, Gibbs seeds 1 and 2, main_iter in iters (default 100,800; burn-in
# burn_frac of it, default 0.3); agreement of the two seeds at each length.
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

# ---- fits: two Gibbs seeds at each main fit length
iters <- as.integer(strsplit(if (length(a) > 7) a[8] else "100,800", ",")[[1]])
burns <- as.integer(round(iters * (if (length(a) > 8) as.numeric(a[9]) else 0.3))); seeds <- c(1, 2)
fit <- list(); sm <- list()
for (l in seq_along(iters)) for (s in seeds) {
  ctl <- sbayesrc_control(main_iter = iters[l], main_burn = burns[l], seed = s)
  t0 <- Sys.time()
  f <- sbayesrc(ss, ld, ref = tab, annot = ann, bin_file = bf["b99"], control = ctl, threads = th)
  sec <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  fit[[paste0("it", iters[l], "_s", s)]] <- f
  c0 <- attr(f, "chain")
  sm[[length(sm) + 1]] <- data.table(iter = iters[l], seed = s, seconds = sec, cutoff = attr(f, "cutoff"),
    r_pseudo = c0$r[c0$cut == attr(f, "cutoff")], sigma2 = attr(f, "sigma2"), nnz = attr(f, "nnz"),
    pip_sum = sum(f$PIP), n_pip05 = sum(f$PIP > 0.5), n_pip09 = sum(f$PIP > 0.9))
}
sm <- rbindlist(sm)
ag <- list()
for (l in seq_along(iters)) {
  f1 <- fit[[paste0("it", iters[l], "_s1")]]; f2 <- fit[[paste0("it", iters[l], "_s2")]]
  b1 <- f1$BETA_STD; b2 <- f2$BETA_STD; p1 <- f1$PIP; p2 <- f2$PIP; big <- p1 > 0.1 | p2 > 0.1
  ag[[l]] <- data.table(iter = iters[l], cor_beta = cor(b1, b2), cor_beta_top = cor(b1[big], b2[big]),
    cor_pip = cor(p1, p2), cor_pip_top = cor(p1[big], p2[big]), mad_pip_top = mean(abs(p1[big] - p2[big])),
    n_pip05_both = sum(p1 > 0.5 & p2 > 0.5), n_pip05_either = sum(p1 > 0.5 | p2 > 0.5),
    prs_cor = sum(b1 * b2) / sqrt(sum(b1^2) * sum(b2^2)))
}
ag <- rbindlist(ag)
L <- max(iters)
x <- fit[[paste0("it", L, "_s1")]]$BETA_STD; y <- fit[[paste0("it", L, "_s2")]]$BETA_STD
ag[, cor_with_longest_avg := sapply(iters, function(it) cor(fit[[paste0("it", it, "_s1")]]$BETA_STD, (x + y) / 2))]
fwrite(sm, file.path(out, "iter_summary.tsv"), sep = "\t")
fwrite(ag, file.path(out, "iter_agreement.tsv"), sep = "\t")
saveRDS(fit, file.path(out, "iter_fits.rds"))
