# Blocks with an AR(1) LD written as eigen.bin files; background, large loci and an intercept of 1.2 are recovered.
library(gcorreml)
write_eigen <- function(R, path) { e <- eigen(R, symmetric = TRUE); k <- which(cumsum(e$values) >= .9999 * nrow(R))[1]; con <- file(path, "wb"); on.exit(close(con))
  writeBin(c(nrow(R), k), con, size = 4); writeBin(c(nrow(R), .9999), con, size = 4); writeBin(e$values[1:k], con, size = 4); writeBin(as.vector(e$vectors[, 1:k]), con, size = 4) }
set.seed(3); B <- 120L; m <- 200L; N <- 4e5; vl <- .02; dir <- tempfile(); dir.create(dir)
rho <- runif(B, .7, .97); R <- lapply(rho, function(r) toeplitz(r^(0:(m - 1)))); files <- file.path(dir, paste0("block", 1:B, ".eigen.bin")); for (b in 1:B) write_eigen(R[[b]], files[b])
beta <- matrix(rnorm(B * m, 0, sqrt(vl)), m); loci <- 1:8; truth <- 0
for (b in loci) { j <- sample(m, 2); d <- numeric(m); d[j] <- c(1, -1) * sqrt(c(if (b == 1) 4000 else 400, 120)); beta[, b] <- beta[, b] + d; truth <- truth + sum(d * (R[[b]] %*% d)) / N }
z <- lapply(1:B, function(b) drop(R[[b]] %*% beta[, b] + sqrt(1.2) * t(chol(R[[b]])) %*% rnorm(m)))
out <- file.path(dir, "trait.offset"); l2 <- unlist(lapply(R, function(x) colSums(x^2)))
o <- offset_build(files, out, rep(m, B), unlist(z), l2, N); md5 <- tools::md5sum(out)
o2 <- offset_build(files, out, rep(m, B), unlist(z), l2, N, threads = 2L); stopifnot(tools::md5sum(out) == md5)
f <- fit_background(out); f2 <- fit_background(out, threads = 2L)
print(round(c(background = f$h2[["background"]] / (vl * B * m / N), offset = f$h2[["offset"]] / truth, e = f$e, signals = nrow(o$signals)), 3))
stopifnot(all.equal(f$h2, f2$h2), f$converged, abs(f$h2[["offset"]] / truth - 1) < .1, abs(f$e - 1.2) < .1, all(o$signals$block %in% loci),
          abs(f$h2[["background"]] - vl * B * m / N) < 4 * f$h2_background_se)
unlink(dir, recursive = TRUE)
