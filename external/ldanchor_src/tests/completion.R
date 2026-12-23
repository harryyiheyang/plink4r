# A thresholded matrix is completed from a noisy panel: anchors are matched, the hidden pairs come closer, the signs are recovered.
library(ldanchor)
set.seed(1); m <- 150L; dir <- tempfile(); dir.create(dir); n <- 2 * m
truth <- lapply(1:2, function(b) { F <- matrix(rnorm(m * 4), m) * .5; cov2cor(toeplitz(c(.9, .8)[b]^(0:(m - 1))) + tcrossprod(F) * .1) }); files <- file.path(dir, paste0("p", 1:2)); out <- file.path(dir, paste0("q", 1:2)); P <- list()
for (b in 1:2) { R <- cov2cor(rWishart(1, 1500, truth[[b]])[, , 1]); P[[b]] <- R; e <- eigen(R, symmetric = TRUE); con <- file(files[b], "wb"); writeBin(c(m, m), con, size = 4); writeBin(c(m, 1), con, size = 4); writeBin(e$values, con, size = 4); writeBin(as.vector(e$vectors), con, size = 4); close(con) }
sg <- sample(c(-1, 1), n, TRUE, c(.2, .8)); id <- sprintf("chr1_%d_A_G", 1:n); id[c(5, 200)] <- NA; gz <- file.path(dir, "ld.gz"); con <- gzfile(gz, "w"); writeLines("#chr\tpos\tvariant1\tvariant2\tr\tr2", con)
for (b in 1:2) { off <- (b - 1L) * m; w <- which(abs(truth[[b]]) >= .1 & row(truth[[b]]) != col(truth[[b]]), TRUE) + off; w <- w[!is.na(id[w[, 1]]) & !is.na(id[w[, 2]]), ]; w <- w[order(w[, 1]), ]
  v <- truth[[b]][w - off] * sg[w[, 1]] * sg[w[, 2]]; writeLines(sprintf("1\t%d\t%s\t%s\t%.4f\t%.4f", w[, 1], id[w[, 1]], id[w[, 2]], v, v^2), con) }
close(con); block <- rep(1:2, each = m); p <- read_pairs(gz, id, block); stopifnot(all(p$i < p$j), all(block[p$i] == block[p$j]), identical(which(!p$found), c(5L, 200L)))
f <- complete_panel(files, out, block, p, cores = 2L); print(f$blocks); stopifnot(f$blocks$same_sign > .999, f$blocks$min_eigen > 0, f$blocks$anchor_rms < .02, f$blocks$gap_over < .01, file.exists(out))
for (b in 1:2) { s <- (b - 1L) * m + 1:m; a <- f$snps$sign[s] * sg[s]; q <- p$i %in% s; o <- complete_block(files[b], p$i[q] - s[1] + 1L, p$j[q] - s[1] + 1L, p$r[q], rep(1, m), p$found[s], return_matrix = TRUE)
  h <- abs(truth[[b]]) < .1; e1 <- sqrt(mean((o$R - truth[[b]])[h]^2)); e0 <- sqrt(mean((P[[b]] - truth[[b]])[h]^2)); cat("hidden pairs: panel", round(e0, 4), "completed", round(e1, 4), "\n"); stopifnot(e1 < e0) }
unlink(dir, recursive = TRUE)
