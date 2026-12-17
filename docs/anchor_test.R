# Integration checks for the PanUKB EUR panel. Run after installation.
# Required environment variables point to the LD directory, summary directory and SNP map.
suppressPackageStartupMessages({library(plink4r); library(data.table)})
input_path <- function(name) {
  value <- Sys.getenv(name)
  if (!nzchar(value)) stop("Set ", name, " before running the integration checks.")
  value
}
ld <- input_path("PLINK4R_LD")
stats_dir <- input_path("PLINK4R_SUMSTATS")
snp_table <- input_path("PLINK4R_SNP_TABLE")
threads <- as.integer(Sys.getenv("PLINK4R_THREADS", "4"))
stopifnot(dir.exists(ld), dir.exists(stats_dir), file.exists(snp_table))
ref <- as.data.table(arrow::read_parquet(file.path(ld, "snpinfo.parquet")))
st <- fread(snp_table, select = c("SNP", "Block", "A1", "A2"))
st[, Index := seq_len(.N) - 1L, by = Block]
inputs <- function(tr, chr) {
  g <- fread(file.path(stats_dir, paste0(tr, ".tsv")))[as.integer(sub(":.*", "", SNP)) == chr]
  s2 <- merge(st, ref[CHR == chr, .(Block, Index, CHR)], by = c("Block", "Index"))
  p <- tstrsplit(g$SNP, ":", fixed = TRUE); g[, SNPf := paste(p[[1]], p[[2]], p[[4]], p[[3]], sep = ":")]
  m <- unique(rbind(merge(s2, g[, .(SNP, Z, N)], by = "SNP"), merge(s2, g[, .(SNP = SNPf, Z = -Z, N)], by = "SNP")), by = c("Block", "Index"))
  list(ss = m[is.finite(Z), .(A1, A2, Z, N, Block, Index)], ref = ref[CHR == chr])
}
common <- list(cutoffs = c(0.9, 0.95, 0.99, 0.995), main_iter = 40L, main_burn = 20L, seed = 1, noise_seed = 11,
               gam = c(0, 1e-3, 1e-2, 1e-1, 1), e_grid = c(1, 1.2, 1.6, 2, 4, 8, 16, 32), weights = c(rep(15, 6), 9, 1),
               tau2_grid = c(0, 0.03, 0.06, 0.09), tau2_weights = c(45, 45, 7.5, 2.5))
pi0 <- c(0.99, 0.005, 0.003, 0.001, 0.001)
common$pi0 <- pi0
cat("T1  FinnGen HDL chr22. Interface smoke test only. Independent reference in tests/anchor.R.\n")
x <- inputs("FinnGen_HDL", 22L)
a <- sbayesrc_anchor(x$ss, ld, ref = x$ref, control = c(common, list(piL_start = 0)), threads = threads)
b <- sbayesrc_noisechain(x$ss, ld, ref = x$ref, control = common, threads = threads)
stopifnot(!nrow(attr(a, "anchors")), identical(a$BETA_STD, b$BETA_STD), identical(a$PIP, b$PIP))
for (key in c("trace", "noise", "record", "cutoff", "vg_beta"))
  stopifnot(identical(attr(a, key), attr(b, key)))
cat("T1 shared-kernel interface check passed.\n")
rm(a, b)
targets <- list(list("FinnGen_LDL", 19L, c(e4 = 45411941L, e2 = 45412079L)),
                list("FinnGen_HDL", 16L, c(CETP_proxy = 56988044L, rs3764261 = 56993324L)))
for (cs in targets) {
  cat("T2 ", cs[[1]], "chr", cs[[2]], "\n")
  x <- inputs(cs[[1]], cs[[2]])
  for (init in c(0, 1)) {
    f <- sbayesrc_anchor(x$ss, ld, ref = x$ref, control = c(common, list(anchor_init = init)), threads = threads)
    an <- attr(f, "anchors")
    cat("Initial fraction", init, "  fitted SNPs", nrow(f), "  panel rows", nrow(x$ref),
        "  windows", nrow(an), "  training windows", attr(f, "train_anchors"), "  retained", attr(f, "retained_anchors"), "\n")
    if (!nrow(an)) stop("No anchors on ", cs[[1]], " chr", cs[[2]])
    print(tail(attr(f, "trace_anchor")))
    for (name in names(cs[[3]])) {
      bp <- cs[[3]][[name]]
      rows <- which(f$BP37 == bp)
      if (!length(rows)) {
        warning(name, " missing among fitted SNPs at BP37 ", bp)
        next
      }
      for (j in rows) {
        windows <- an[lo <= j & hi >= j]
        cat(name, "  windows covering target", nrow(windows), "  is lead", j %in% an$anchor,
            "  is top", j %in% an$top, "\n")
        print(f[j, .(CHR, BP37, A1, A2, BETA_STD, BETA_STD_LARGE, PIP, PIP_LARGE, PIP_ANY)])
        print(windows[, .(BP37, top_BP37, p_none, top_alpha)])
      }
    }
    if (!any(f$BP37 %in% cs[[3]])) stop("None of the target positions are present. Check build and coverage.")
  }
}
