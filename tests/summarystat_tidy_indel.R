library(plink4r)

# summarystat_tidy(): a SNP with A1/A2 exchanged is converted; an indel is aligned only as written.
row <- function(CHR, BP37, A1, A2, f = 0.3, BETA = 0.1) data.frame(CHR, BP37, A1, A2, A1Freq = f, BETA, SE = 0.02, N = 1000)
filler <- row(2:22, 100L, "A", "G")
panel <- rbind(
  row(1, 100L, "A", "G"),    # SNP, GWAS as written
  row(1, 200L, "A", "G"),    # SNP, GWAS exchanged
  row(1, 300L, "TC", "T"),   # indel, GWAS as written
  row(1, 400L, "TC", "T"),   # indel, GWAS exchanged
  row(1, 500L, "TC", "T"),   # indel, GWAS holds both orientations
  row(1, 600L, "I", "D"),    # indel in I/D coding, GWAS exchanged
  row(1, 700L, "C", "-"),    # indel in dash coding, GWAS exchanged
  row(1, 800L, "tc", "t"),   # lower case indel, GWAS exchanged
  filler)[, c("CHR", "BP37", "A1", "A2", "A1Freq")]
panel$Block <- 1L
panel$Index <- seq_len(nrow(panel))
gwas <- rbind(
  row(1, 100L, "A", "G"),
  row(1, 200L, "G", "A", f = 0.7),
  row(1, 300L, "TC", "T"),
  row(1, 400L, "T", "TC", f = 0.7),
  row(1, 500L, "TC", "T", BETA = 0.2),
  row(1, 500L, "T", "TC", f = 0.7, BETA = 0.3),
  row(1, 600L, "D", "I", f = 0.7),
  row(1, 700L, "-", "C", f = 0.7),
  row(1, 800L, "T", "TC", f = 0.7),
  filler)

out <- suppressMessages(summarystat_tidy(gwas, panel, build = 37))
chr1 <- out[out$CHR == 1, ]
stopifnot(
  identical(chr1$BP37, c(100L, 200L, 300L, 500L)),           # exchanged indels of 400, 600, 700, 800 are removed
  all(chr1$Z[c(1, 3, 4)] > 0), chr1$Z[2] < 0,                # the exchanged SNP is converted
  isTRUE(all.equal(chr1$A1Freq, rep(0.3, 4))),
  chr1$Z[4] > chr1$Z[3],                                     # 500 keeps the row as written (BETA 0.2), not both removed
  nrow(out) == 4L + 21L)
all_msg <- character()
invisible(withCallingHandlers(summarystat_tidy(gwas, panel, build = 37),
  message = function(m) { all_msg <<- c(all_msg, conditionMessage(m)); invokeRestart("muffleMessage") }))
stopifnot(any(grepl("1 SNPs with A1/A2 swapped \\(converted\\); 5 indels with A1/A2 exchanged", all_msg)))
