# usage: Rscript real_mix.R <ld_dir> <annot_parquet> <freq_file> <gwas_tsv_gz> <N> <out_dir> [threads] [prev_fits_rds]
#   [burn] [keep] [thin] [n_random]
# Mixing of the Gibbs sampler on a real GWAS: sbayesrc() with the binary annotations and LD-bin suppression at
# r2 >= 0.99, Gibbs seeds 1 and 2, main fit burn + keep iterations (default 200 + 800), posterior means over every
# thin-th iteration after the burn-in (default 2). Every iteration of the main fit is recorded for the SNPs with PIP > 0.1
# in prev_fits_rds (real_iter.R output) plus n_random random SNPs (default 2000): sampled beta, Rao-Blackwell mean,
# inclusion probability; and sigma2, nnz, beta' bhat, theta. Writes the records, autocorrelations, effective sample
# sizes, R-hat of the two chains, and trace / ACF plots.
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

# ---- recorded SNPs
burn <- if (length(a) > 8) as.integer(a[9]) else 200L; keep <- if (length(a) > 9) as.integer(a[10]) else 800L
thin <- if (length(a) > 10) as.integer(a[11]) else 2L; nrand <- if (length(a) > 11) as.integer(a[12]) else 2000L
set.seed(7)
top <- integer(0)
if (length(a) > 7 && file.exists(a[8])) {
  pf <- readRDS(a[8]); pp <- sapply(pf, function(f) f$PIP); top <- which(apply(pp, 1, max) > 0.1)
}
rec <- sort(unique(c(top, sample(setdiff(seq_len(nrow(ss)), top), nrand))))
rec_type <- ifelse(rec %in% top, "top", "random")

# ---- two chains
ch <- list()
for (s in 1:2) {
  ctl <- sbayesrc_control(main_iter = burn + keep, main_burn = burn, main_thin = thin, record = rec, seed = s)
  t0 <- Sys.time()
  f <- sbayesrc(ss, ld, ref = tab, annot = ann, bin_file = bf["b99"], control = ctl, threads = th)
  ch[[s]] <- list(fit = f, seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")))
}
saveRDS(list(rec = rec, rec_type = rec_type, snp = ss[rec, .(Block, Index, A1, A2, Z)], burn = burn, thin = thin,
             chain1 = list(record = attr(ch[[1]]$fit, "record"), trace = attr(ch[[1]]$fit, "trace")),
             chain2 = list(record = attr(ch[[2]]$fit, "record"), trace = attr(ch[[2]]$fit, "trace"))),
        file.path(out, "mix_record.rds"))
fwrite(data.table(ss[, .(Block, Index, A1, A2)], beta1 = ch[[1]]$fit$BETA, beta2 = ch[[2]]$fit$BETA,
                  pip1 = ch[[1]]$fit$PIP, pip2 = ch[[2]]$fit$PIP), file.path(out, "mix_weights.tsv.gz"), sep = "\t")

# ---- diagnostics on the kept iterations (after burn-in): ACF at lags 1..10, ESS (initial positive sequence), R-hat
kp <- (burn + 1):(burn + keep); kt <- kp[seq(1, keep, thin)]
acfk <- function(x, L) { x <- x - mean(x); v <- sum(x^2); if (v == 0) return(rep(NA_real_, L)); sapply(1:L, function(l) sum(x[-(1:l)] * x[1:(length(x) - l)]) / v) }
ess <- function(x) { r <- acfk(x, min(200, length(x) - 2)); if (anyNA(r)) return(NA_real_)
  s <- 0; for (l in seq(1, length(r) - 1, 2)) { p <- r[l] + r[l + 1]; if (p < 0) break; s <- s + p }; length(x) / (1 + 2 * s) }
rhat <- function(x1, x2) { n <- length(x1); m <- c(mean(x1), mean(x2)); W <- (var(x1) + var(x2)) / 2
  if (W == 0) return(NA_real_); B <- n * var(m); sqrt(((n - 1) / n * W + B / n) / W) }
sc <- list()
tr1 <- attr(ch[[1]]$fit, "trace"); tr2 <- attr(ch[[2]]$fit, "trace")
th1 <- attr(ch[[1]]$fit, "record")$theta; th2 <- attr(ch[[2]]$fit, "record")$theta
qn <- c("intercept", bin_cols); L <- ncol(th1) / length(qn)
tn <- paste0("theta", rep(1:L, each = length(qn)), "_", rep(qn, L))
S1 <- cbind(as.matrix(tr1[, .(sigma2, nnz, beta_bhat, vg)]), th1); S2 <- cbind(as.matrix(tr2[, .(sigma2, nnz, beta_bhat, vg)]), th2)
colnames(S1) <- colnames(S2) <- c("sigma2", "nnz", "beta_bhat", "vg", tn)
for (k in colnames(S1)) {
  x1 <- S1[kp, k]; x2 <- S2[kp, k]; r1 <- acfk(x1, 10)
  sc[[k]] <- data.table(stat = k, mean1 = mean(x1), mean2 = mean(x2), sd1 = sd(x1), acf1 = r1[1], acf2 = r1[2],
                        acf5 = r1[5], acf10 = r1[10], ess1 = ess(x1), ess2 = ess(x2), rhat = rhat(x1, x2),
                        acf1_thin = acfk(S1[kt, k], 1))
}
sc <- rbindlist(sc)
sn <- list(); R1 <- attr(ch[[1]]$fit, "record"); R2 <- attr(ch[[2]]$fit, "record")
for (i in seq_along(rec)) {
  b1 <- R1$beta[kp, i]; b2 <- R2$beta[kp, i]; r1 <- R1$rb[kp, i]; r2 <- R2$rb[kp, i]; ab <- acfk(b1, 10); ar <- acfk(r1, 10)
  sn[[i]] <- data.table(row = rec[i], type = rec_type[i], pip1 = ch[[1]]$fit$PIP[rec[i]], pip2 = ch[[2]]$fit$PIP[rec[i]],
    beta_acf1 = ab[1], beta_acf2 = ab[2], beta_acf10 = ab[10], rb_acf1 = ar[1], rb_acf2 = ar[2], rb_acf10 = ar[10],
    beta_ess1 = ess(b1), rb_ess1 = ess(r1), rb_rhat = rhat(r1, r2), beta_rhat = rhat(b1, b2),
    rb_acf1_thin = acfk(R1$rb[kt, i], 1), switch_rate1 = mean(diff(b1 != 0) != 0))
}
sn <- rbindlist(sn)
fwrite(sc, file.path(out, "mix_scalars.tsv"), sep = "\t")
fwrite(sn, file.path(out, "mix_snps.tsv"), sep = "\t")
q50 <- function(x) quantile(x, c(0.1, 0.5, 0.9), na.rm = TRUE)
smy <- sn[, .(n = .N, beta_acf1 = list(q50(beta_acf1)), rb_acf1 = list(q50(rb_acf1)), rb_acf2 = list(q50(rb_acf2)),
              rb_acf1_thin = list(q50(rb_acf1_thin)), rb_ess = list(q50(rb_ess1)), rb_rhat = list(q50(rb_rhat)),
              frac_rhat_gt_1.1 = mean(rb_rhat > 1.1, na.rm = TRUE), switch_rate = list(q50(switch_rate1))), by = type]
capture.output(print(smy), file = file.path(out, "mix_snps_summary.txt"))
fwrite(data.table(chain = 1:2, seconds = c(ch[[1]]$seconds, ch[[2]]$seconds),
  cor_beta = cor(ch[[1]]$fit$BETA_STD, ch[[2]]$fit$BETA_STD), cor_pip = cor(ch[[1]]$fit$PIP, ch[[2]]$fit$PIP),
  n_pip09 = c(sum(ch[[1]]$fit$PIP > 0.9), sum(ch[[2]]$fit$PIP > 0.9))), file.path(out, "mix_chains.tsv"), sep = "\t")

# ---- plots: scalar traces (both chains), ACF, traces of the top-PIP recorded SNPs
pdf(file.path(out, "mix_plots.pdf"), width = 11, height = 8.5)
par(mfrow = c(3, 2), mar = c(4, 4, 2, 1))
for (k in c("sigma2", "nnz", "beta_bhat", "vg")) {
  matplot(cbind(S1[, k], S2[, k]), type = "l", lty = 1, col = c("black", "red"), xlab = "iteration", ylab = k, main = k)
  abline(v = burn, lty = 2)
}
for (k in c("sigma2", "beta_bhat")) {
  plot(0:30, c(1, acfk(S1[kp, k], 30)), type = "h", xlab = "lag", ylab = "ACF", main = paste("ACF", k, "chain 1")); abline(h = 0)
}
nz <- tn[apply(th1[kp, , drop = FALSE], 2, sd) > 0]
for (k in head(nz, 12)) {
  matplot(cbind(S1[, k], S2[, k]), type = "l", lty = 1, col = c("black", "red"), xlab = "iteration", ylab = k, main = k)
  abline(v = burn, lty = 2)
}
o <- order(-pmax(sn$pip1, sn$pip2)); o <- c(head(o[sn$type[o] == "top"], 9), head(which(sn$type == "random" & sn$pip1 > 0.01), 3))
for (i in o) {
  matplot(cbind(R1$beta[, i], R2$beta[, i]), type = "l", lty = 1, col = c("black", "red"), xlab = "iteration", ylab = "beta draw",
          main = sprintf("row %d (%s) PIP %.2f / %.2f", sn$row[i], sn$type[i], sn$pip1[i], sn$pip2[i]))
  abline(v = burn, lty = 2)
  matplot(cbind(R1$rb[, i], R2$rb[, i]), type = "l", lty = 1, col = c("black", "red"), xlab = "iteration", ylab = "RB mean",
          main = "Rao-Blackwell mean"); abline(v = burn, lty = 2)
}
dev.off()
