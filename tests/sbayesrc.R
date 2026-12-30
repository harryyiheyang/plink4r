# sbayesrc(): a trait gives the same result alone and with others, for both numbers of lanes, with and without annotations;
# the causal SNPs of a simulated panel are found; a trait with missing SNPs is refused.
library(plink4r)
set.seed(1)
nb <- 3L; m <- 300L; M <- nb * m; N <- 2e4; n_trait <- 9L
dir <- tempfile("panel"); dir.create(dir)
ref <- data.frame(CHR = 1L, BP37 = seq_len(M), A1 = "A", A2 = "G", A1Freq = runif(M, 0.05, 0.5), Block = rep(seq_len(nb), each = m),
                  Index = rep(seq_len(m) - 1L, nb))
B <- matrix(0, M, n_trait)
for (t in seq_len(n_trait)) B[sample(M, 5), t] <- 0.15
Z <- B
for (b in seq_len(nb)) {
  X <- matrix(rnorm(1000 * m), 1000)
  for (j in 2:m) X[, j] <- 0.9 * X[, j - 1] + sqrt(1 - 0.81) * X[, j]
  R <- cor(X); e <- eigen(R, TRUE); l <- pmax(e$values, 0)
  k <- which(cumsum(l) / sum(l) >= 0.995)[1]
  con <- file(file.path(dir, paste0("block", b, ".eigen.bin")), "wb")
  writeBin(c(m, k), con, 4L); writeBin(c(sum(l), 0.995, l[1:k], as.vector(e$vectors[, 1:k])), con, 4L); close(con)
  i <- (b - 1L) * m + seq_len(m)
  bhat <- R %*% B[i, ] + e$vectors %*% (sqrt(l) * matrix(rnorm(m * n_trait), m)) / sqrt(N)
  Z[i, ] <- bhat * sqrt(N) / sqrt(1 - bhat^2)
}
S <- lapply(seq_len(n_trait), function(t) data.frame(ref[c("A1", "A2", "Block", "Index")], Z = Z[, t], N = N))
names(S) <- paste0("t", seq_len(n_trait))
A <- data.frame(ref[c("Block", "Index")], causal = as.numeric(rowSums(B != 0) > 0), noise = rnorm(M))
para <- list(niter = 200L, burn = 100L, tune_iter = 40L, tune_burn = 20L)
for (annot in list(NULL, A)) {
  all <- sbayesrc(S, dir, ref = ref, annot = annot, para = para, threads = 2L)
  one <- sbayesrc(S[[9]], dir, ref = ref, annot = annot, para = c(para, list(cutoffs = attr(all$t9, "cutoff"))), threads = 1L)
  stopifnot(identical(one$BETA, all$t9$BETA), identical(one$SE, all$t9$SE), identical(one$PIP, all$t9$PIP))
  for (t in names(S)) stopifnot(cor(all[[t]]$BETA * sqrt(2 * ref$A1Freq * (1 - ref$A1Freq)), B[, match(t, names(S))]) > 0.8)
}
stopifnot(attr(all$t1, "enrich")$enrich[2] > 5)
stopifnot(inherits(try(sbayesrc(S[[1]][-1, ], dir, ref = ref), silent = TRUE), "try-error"))
cat("sbayesrc: ok\n")
