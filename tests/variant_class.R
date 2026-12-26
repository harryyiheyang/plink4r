library(plink4r)

# The alleles of a SNV may be exchanged in a match; a nonSNV is matched only as written. One check per matching
# function of the package. Run from tests/ (the compiled check includes ../src/quad_match.h), or give the src
# folder in the environment variable PLINK4R_SRC.

# ---- the class
stopifnot(identical(
  variant_class(c("A", "a", "TC", "T", "I", "-", "*", "<DEL>", "AT", "N", NA), c("G", "t", "T", "TC", "D", "C", "C", "C", "GC", "A", "A")),
  c("SNV", "SNV", rep("nonSNV", 9))))

# ---- summarystat_tidy()
row <- function(CHR, BP37, A1, A2, f = 0.3, BETA = 0.1) data.frame(CHR, BP37, A1, A2, A1Freq = f, BETA, SE = 0.02, N = 1000)
filler <- row(2:22, 100L, "A", "G")
panel <- rbind(
  row(1, 100L, "A", "G"),    # SNV, GWAS as written
  row(1, 200L, "A", "G"),    # SNV, GWAS exchanged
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
all_msg <- character()
out <- withCallingHandlers(summarystat_tidy(gwas, panel, build = 37),
  message = function(m) { all_msg <<- c(all_msg, conditionMessage(m)); invokeRestart("muffleMessage") })
chr1 <- out[out$CHR == 1, ]
stopifnot(
  identical(chr1$BP37, c(100L, 200L, 300L, 500L)),           # the exchanged indels of 400, 600, 700, 800 are removed
  all(chr1$Z[c(1, 3, 4)] > 0), chr1$Z[2] < 0,                # the exchanged SNV is converted
  isTRUE(all.equal(chr1$A1Freq, rep(0.3, 4))),
  chr1$Z[4] > chr1$Z[3],                                     # 500 keeps the row as written (BETA 0.2), not both removed
  nrow(out) == 4L + 21L,
  any(grepl("1 SNVs with A1/A2 swapped \\(converted\\); 5 nonSNVs with A1/A2 exchanged", all_msg)))

# ---- the alignment of an LD panel to a genotype file (.ld_align) and ld_panel_build()'s matching (.ldb_match)
# file variants (counted allele A1): SNV as in the panel, SNV exchanged, indel as in the panel, indel exchanged
fv <- data.table::data.table(CHR = 1L, BP = c(100L, 200L, 300L, 400L), A1 = c("A", "G", "TC", "T"),
                             A2 = c("G", "A", "T", "TC"), row = 1:4)
pn <- data.table::data.table(CHR = 1L, BP37 = c(100L, 200L, 300L, 400L), A1 = c("A", "A", "TC", "TC"),
                             A2 = c("G", "G", "T", "T"), A1Freq = 0.3, Block = 1L, Index = 1:4)
al <- plink4r:::.ld_align(pn, fv)
stopifnot(identical(al$Index, 1:3), identical(al$sign, c(1L, -1L, 1L)))
gv <- list(variants = data.table::data.table(file = 1L, row = fv$row, CHR = fv$CHR, BP = fv$BP, cnt = fv$A1,
                                             oth = fv$A2, several = FALSE))
lm <- plink4r:::.ldb_match(data.table::data.table(CHR = pn$CHR, BP = pn$BP37, A1 = pn$A1, A2 = pn$A2), gv)
data.table::setorder(lm, BP)
stopifnot(identical(lm$BP, c(100L, 200L, 300L)), identical(lm$sgn, c(1L, -1L, 1L)))

# ---- geno_harmonise(): the second object counts the other allele of the SNV and writes the indel exchanged
set.seed(3)
n <- 50L
M <- matrix(as.numeric(rbinom(n * 2L, 2, 0.4)), n)
a <- geno_construct(M, c("1:100:A:G", "1:300:TC:T"), seq_len(n), scale = FALSE, threads = 1L)
b <- geno_construct(M, c("1:100:G:A", "1:300:T:TC"), seq_len(n), scale = FALSE, threads = 1L)
h <- geno_harmonise(list(a = a, b = b))
stopifnot(identical(h$b$snp, c("1:100:A:G", "1:300:T:TC")),     # the SNV is put on A; the indel is not touched
          identical(h$b$flipped, c(TRUE, FALSE)),
          isTRUE(all.equal(as.matrix(h$b)[, 1L], 2 - M[, 1L], check.attributes = FALSE)),
          isTRUE(all.equal(as.matrix(h$b)[, 2L], M[, 2L], check.attributes = FALSE)),
          nrow(attr(h, "variants")) == 3L)                      # the indel is two variants

# ---- geno_score(): weights for the other allele of the SNV (scored as 2 - x) and for the indel exchanged (skipped)
pre <- tempfile()
geno_write(a, pre, format = "pgen", threads = 1L)
w <- data.frame(CHR = 1L, BP = c(100L, 300L), A1 = c("G", "T"), A2 = c("A", "TC"), w = c(1, 1))
s <- suppressMessages(geno_score(pre, w, score_cols = "w", impute = "none", threads = 1L))
stopifnot(isTRUE(all.equal(as.numeric(s$sum), 2 - M[, 1L])), nrow(s$skipped) == 1L, s$skipped$BP == 300L)
w$A1[2] <- "TC"; w$A2[2] <- "T"
s <- suppressMessages(geno_score(pre, w, score_cols = "w", impute = "none", threads = 1L))
stopifnot(isTRUE(all.equal(as.numeric(s$sum), 2 - M[, 1L] + M[, 2L])), nrow(s$skipped) == 0L)

# ---- geno_score(): an indel written in both orders is two variants, in the weights and in the file; a SNV is one
w2 <- data.frame(CHR = 1L, BP = c(100L, 300L, 300L), A1 = c("A", "TC", "T"), A2 = c("G", "T", "TC"), w = c(1, 1, 1))
s <- suppressMessages(geno_score(pre, w2, score_cols = "w", impute = "none", threads = 1L))   # the file holds TC/T only
stopifnot(isTRUE(all.equal(as.numeric(s$sum), M[, 1L] + M[, 2L])), nrow(s$skipped) == 1L, s$skipped$A1 == "T")
M3 <- cbind(M, as.numeric(rbinom(n, 2, 0.4)))
pre2 <- tempfile()
geno_write(geno_construct(M3, c("1:100:A:G", "1:300:TC:T", "1:300:T:TC"), seq_len(n), scale = FALSE, threads = 1L),
           pre2, format = "pgen", threads = 1L)
s <- suppressMessages(geno_score(pre2, w2, score_cols = "w", impute = "none", threads = 1L))  # the file holds both
stopifnot(isTRUE(all.equal(as.numeric(s$sum), rowSums(M3))), nrow(s$skipped) == 0L)
w2$A1[3] <- "G"; w2$A2[3] <- "A"; w2$BP[3] <- 100L                                             # the SNV in both orders
stopifnot(inherits(try(geno_score(pre2, w2, score_cols = "w", impute = "none", threads = 1L), silent = TRUE), "try-error"))

# ---- weight_condition()'s matching (quad_match.h), compiled here
src <- normalizePath(Sys.getenv("PLINK4R_SRC", "../src"))
Sys.setenv(PKG_CPPFLAGS = paste0("-I", shQuote(src)))
Rcpp::sourceCpp(code = '
#include <Rcpp.h>
#include "quad_match.h"
// [[Rcpp::export]]
Rcpp::List quad_check(std::vector<int> rc, std::vector<int> rb, std::vector<std::string> r1, std::vector<std::string> r2,
                      std::vector<int> qc, std::vector<int> qb, std::vector<std::string> q1, std::vector<std::string> q2) {
  const plink4r::Quad R{&rc, &rb, &r1, &r2}, Q{&qc, &qb, &q1, &q2};
  const plink4r::QuadHit h = plink4r::quad_match(R, Q, NA_INTEGER);
  const std::vector<char> d = plink4r::quad_dup(Q, NA_INTEGER);
  return Rcpp::List::create(Rcpp::_["row"] = h.row, Rcpp::_["sign"] = h.sign,
                            Rcpp::_["dup"] = std::vector<int>(d.begin(), d.end()));
}')
# reference: SNV, indel. Query: SNV exchanged, indel as written, the same indel exchanged, SNV twice
q <- quad_check(c(1L, 1L), c(100L, 300L), c("A", "TC"), c("G", "T"),
                c(1L, 1L, 1L, 1L), c(100L, 300L, 300L, 100L), c("G", "TC", "T", "A"), c("A", "T", "TC", "G"))
stopifnot(identical(q$row, c(0L, 1L, -1L, -2L)),   # the exchanged indel is unmatched; the second SNV row is a duplicate
          identical(q$sign, c(-1L, 1L, 0L, 0L)),
          identical(q$dup, c(1L, 0L, 0L, 1L)))      # the two orientations of the indel are not one variant twice
