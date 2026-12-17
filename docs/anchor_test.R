# [PI 21:05] checks of sbayesrc_anchor (core package for review by other jobs):
#  T1 with no anchor (anchor_z = Inf) it equals sbayesrc_noisechain at the same settings (chr22, FinnGen HDL)
#  T2 on chr19 / FinnGen LDL and chr16 / FinnGen HDL: anchors, chosen SNPs (APOE e4 45411941, e2 45412079; CETP proxy
#     56988044, rs3764261 56993324, BP37), V, piL, time
suppressPackageStartupMessages({library(plink4r); library(data.table)})
B <- "/mnt/vstor/SOM_EPBI_XXZ10/yxy1234"; ld <- file.path(B, "LDpanel/PanUKB_EUR_LD_6M")
ref <- as.data.table(arrow::read_parquet(file.path(ld, "snpinfo.parquet")))
st <- fread("/home/yxy1234/epr_fit/snp_table_epr10.tsv", select = c("SNP", "Block", "A1", "A2"))
st[, Index := seq_len(.N) - 1L, by = Block]
inputs <- function(tr, chr) {
  g <- fread(file.path(B, "epr_in", paste0(tr, ".tsv")))[as.integer(sub(":.*", "", SNP)) == chr]
  s2 <- merge(st, ref[CHR == chr, .(Block, Index, CHR)], by = c("Block", "Index"))
  p <- tstrsplit(g$SNP, ":", fixed = TRUE); g[, SNPf := paste(p[[1]], p[[2]], p[[4]], p[[3]], sep = ":")]
  m <- unique(rbind(merge(s2, g[, .(SNP, Z, N)], by = "SNP"), merge(s2, g[, .(SNP = SNPf, Z = -Z, N)], by = "SNP")), by = c("Block", "Index"))
  list(ss = m[is.finite(Z), .(A1, A2, Z, N, Block, Index)], ref = ref[CHR == chr])
}
common <- list(cutoffs = c(0.9, 0.95, 0.99, 0.995), main_iter = 40L, main_burn = 20L, seed = 1, noise_seed = 11,
               gam = c(0, 1e-3, 1e-2, 1e-1, 1), e_grid = c(1, 1.2, 1.6, 2, 4, 8, 16, 32), weights = c(rep(15, 6), 9, 1),
               tau2_grid = c(0, 0.03, 0.06, 0.09), tau2_weights = c(45, 45, 7.5, 2.5))
pi0 <- c(0.99, 0.005, 0.003, 0.001, 0.001)
cat("== T1: no anchor vs noisechain (chr22, FinnGen HDL)\n")
x <- inputs("FinnGen_HDL", 22)
a <- sbayesrc_anchor(x$ss, ld, ref = x$ref, control = do.call(sbayesrc_anchor_control, c(common, list(pi0 = pi0, anchor_z = Inf))), threads = 4)
b <- sbayesrc_noisechain(x$ss, ld, ref = x$ref, control = do.call(sbayesrc_noisechain_control, c(common, list(pi0 = pi0))), threads = 4)
cat("anchors:", nrow(attr(a, "anchors")), "| max |dBETA_STD| =", max(abs(a$BETA_STD - b$BETA_STD)), "\n")
for (cs in list(list("FinnGen_LDL", 19, c(e4 = 45411941, e2 = 45412079)), list("FinnGen_HDL", 16, c(CETP_proxy = 56988044, rs3764261 = 56993324)))) {
  cat("\n== T2:", cs[[1]], "chr", cs[[2]], "\n")
  x <- inputs(cs[[1]], cs[[2]])
  t0 <- Sys.time()
  f <- sbayesrc_anchor(x$ss, ld, ref = x$ref, control = do.call(sbayesrc_anchor_control, c(common, list(pi0 = pi0))), threads = 4)
  cat("seconds", round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 1), "\n")
  an <- attr(f, "anchors"); tr <- attr(f, "trace_anchor")
  cat("anchors", nrow(an), "| V start/end", signif(tr$V[1], 3), signif(tail(tr$V, 1), 3), "| piL end", signif(tail(tr$piL, 1), 3),
      "| active (last 5)", paste(tail(tr$n_active, 5), collapse = " "), "\n")
  print(an[order(-abs(top_alpha))][1:min(10, nrow(an)), .(BP37, top_BP37, p_none = round(p_none, 3), top_alpha = round(top_alpha, 3))])
  d <- as.data.table(f)
  for (g in names(cs[[3]])) { v <- d[BP37 == cs[[3]][[g]]]
    cat(sprintf("%s: BETA_STD %.4f (large %.4f, PIP_LARGE %.3f), PIP diffuse %.3f\n", g, v$BETA_STD, v$BETA_STD_LARGE, v$PIP_LARGE, v$PIP)) }
  cat("sum BETA_STD^2", signif(sum(d$BETA_STD^2), 3), "| |b|>0.05:", sum(abs(d$BETA_STD) > 0.05), "\n")
}
