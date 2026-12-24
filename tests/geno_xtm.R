library(plink4r)

# Compare X'M to the decoded genotypes, including stored dosage rounding and imputation.
check_xtm <- function(n, p, widths) {
  snp <- sprintf("1:%d:A:G", seq_len(p))
  calls <- matrix(rbinom(n * p, 2, 0.3), n)
  calls[c(1, 64, 65, n), 2] <- NA_real_
  dosage <- calls
  dosage[, c(1:7, p)] <- runif(n * 8, 0, 2)
  dosage[c(1, 64, 65, n), 1] <- NA_real_
  M <- matrix(rnorm(n * max(widths)), n)

  for (G in list(calls, dosage)) for (sc in c(FALSE, TRUE)) {
    X <- geno_construct(G, snp, as.character(seq_len(n)), scale = sc, threads = 1L)
    ref <- crossprod(as.matrix(X), M)
    for (k in widths) {
      rhs <- M[, seq_len(k), drop = FALSE]
      got <- geno_crossprod(X, rhs, threads = 1L)
      stopifnot(identical(got, geno_crossprod(X, rhs, threads = 2L)),
                isTRUE(all.equal(got, ref[, seq_len(k), drop = FALSE], tolerance = 1e-12)))
    }
  }
}

set.seed(127)
# Every tail width, including partial panels after one or more full panels.
check_xtm(139L, 19L, 1:65)
# Partial genotype words, multiple row blocks and a second variant block.
check_xtm(2049L, 17L, c(3L, 7L, 15L, 23L))
check_xtm(4099L, 37L, c(1L, 5L, 31L, 64L, 65L))
check_xtm(67L, 1025L, 31L)
