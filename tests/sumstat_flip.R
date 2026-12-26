library(plink4r)

# sumstat_flip() against the same rule computed with one explicit inverse per step, on a toy panel of two blocks:
# block 1 in the eigen space (k < typed SNPs), block 2 in the typed space (typed SNPs <= k).
set.seed(11)
ld_dir <- tempfile(); dir.create(ld_dir)
sim_R <- function(m, n, rho) {  # LD of m SNPs: an AR(1) latent, n samples
  e <- matrix(rnorm(n * m), n)
  for (j in 2:m) e[, j] <- rho * e[, j - 1] + sqrt(1 - rho^2) * e[, j]
  cor(e)
}
blocks <- c(list(list(m = 300L, thresh = 0.99, typed = sort(sample(300L, 270L)), chr = 1L),
                 list(m = 60L, thresh = 1, typed = sort(sample(60L, 40L)), chr = 1L)),
            lapply(2:22, function(chr) list(m = 30L, thresh = 1, typed = sort(sample(30L, 25L)), chr = chr)))  # sumstat_impute() needs 1 to 22
panel <- list(); gw <- list(); ref_fit <- list()
for (b in seq_along(blocks)) {
  B <- blocks[[b]]
  R <- sim_R(B$m, 2000L, 0.95)
  write_eigen_bin(R, file.path(ld_dir, paste0("block", b, ".eigen.bin")), thresh = B$thresh)
  e <- eigen(R, symmetric = TRUE)
  k <- min(which(cumsum(pmax(e$values, 0)) / sum(pmax(e$values, 0)) >= B$thresh)[1], B$m)
  Rt <- e$vectors[, 1:k] %*% (e$values[1:k] * t(e$vectors[, 1:k]))  # the LD the file holds
  beta <- numeric(B$m); beta[sample(B$m, 2L)] <- c(8, -6)
  z <- as.numeric(R %*% beta + t(chol(R)) %*% rnorm(B$m))
  flip <- B$typed[order(-abs(z[B$typed]))[c(2L, 9L, 25L)]]
  z[flip] <- -z[flip]
  panel[[b]] <- data.frame(CHR = B$chr, BP37 = 1000L * b + seq_len(B$m), A1 = "A", A2 = "G", A1Freq = 0.3, Block = b,
                           Index = seq_len(B$m) - 1L)
  gw[[b]] <- data.frame(panel[[b]][B$typed, ], Z = z[B$typed], N = 1e5, INFO = 1)
  ref_fit[[b]] <- list(Rt = Rt[B$typed, B$typed], z = z[B$typed], flip = match(flip, B$typed))
}
panel <- do.call(rbind, panel); gw <- do.call(rbind, gw)

slow <- function(Rt, z, delta, t_min, z_min, max_drop) {  # the rule, one inverse per step
  act <- seq_along(z); dropped <- integer(); zh_d <- t_d <- numeric()
  while (length(dropped) < max_drop) {
    Q <- solve(Rt[act, act] + delta * diag(length(act)))
    g <- as.numeric(Q %*% z[act])
    zh <- z[act] - g / diag(Q); tt <- g / sqrt(diag(Q))
    cand <- which(z[act] * zh < 0 & abs(tt) > t_min & abs(z[act]) > z_min)
    if (!length(cand)) break
    j <- cand[which.max(abs(tt[cand]))]
    dropped <- c(dropped, act[j]); zh_d <- c(zh_d, zh[j]); t_d <- c(t_d, tt[j])
    act <- act[-j]
  }
  list(dropped = dropped, zhat = zh_d, t = t_d)
}

for (par in list(list(delta = 0.1, t_min = 5, z_min = 1, max_frac = 1), list(delta = 0.05, t_min = 3, z_min = 0.5, max_frac = 0.02))) {
  out <- suppressMessages(sumstat_flip(gw, ref = panel, ld_dir = ld_dir, thresh = 0, delta = par$delta, t_min = par$t_min,
                                       z_min = par$z_min, max_frac = par$max_frac, threads = 2L))
  dr <- attr(out, "dropped")
  for (b in seq_along(blocks)) {
    f <- ref_fit[[b]]
    s <- slow(f$Rt, f$z, par$delta, par$t_min, par$z_min, ceiling(par$max_frac * length(f$z)))
    d <- dr[dr$Block == b, ]; d <- d[order(d$order), ]
    stopifnot(identical(d$Index, blocks[[b]]$typed[s$dropped] - 1L),         # the same SNPs in the same order
              isTRUE(all.equal(d$Zhat, s$zhat, tolerance = 2e-3)), isTRUE(all.equal(d$T, s$t, tolerance = 2e-3)))
    if (par$max_frac == 1)  # every planted flip with |z| > 2 is found, and nothing else is dropped
      stopifnot(all(f$flip[abs(f$z[f$flip]) > 2] %in% s$dropped), all(s$dropped %in% f$flip))
  }
  stopifnot(nrow(out) + nrow(dr) == nrow(gw), !any(paste(out$Block, out$Index) %in% paste(dr$Block, dr$Index)),
            identical(names(out), names(gw)))
}

# sumstat_impute(flip_detect = TRUE) is sumstat_flip() then the imputation, on one reading of the panel
a <- suppressMessages(sumstat_impute(gw, ref = panel, ld_dir = ld_dir, thresh = 0, threads = 2L))
dr <- attr(suppressMessages(sumstat_flip(gw, ref = panel, ld_dir = ld_dir, thresh = 0, threads = 2L)), "dropped")
kept <- suppressMessages(sumstat_flip(gw, ref = panel, ld_dir = ld_dir, thresh = 0, threads = 2L))
b2 <- suppressMessages(sumstat_impute(kept, ref = panel, ld_dir = ld_dir, thresh = 0, threads = 2L, flip_detect = FALSE))
fl <- attr(a, "flipped")
key <- function(d) paste(d$Block, d$Index)
stopifnot(nrow(dr) >= 5L, setequal(key(fl), key(dr)),
          isTRUE(all.equal(fl$Zhat[match(key(dr), key(fl))], dr$Zhat, tolerance = 1e-6)),
          isTRUE(all.equal(fl$Z[match(key(dr), key(fl))], dr$Z, tolerance = 1e-6)),
          isTRUE(all.equal(a$Z, b2$Z, tolerance = 1e-6)), isTRUE(all.equal(a$INFO, b2$INFO, tolerance = 1e-6)),
          all(a$INFO[match(key(dr), key(a))] < 1),                       # the dropped SNPs are imputed
          sign(a$Z[match(key(dr), key(a))]) == -sign(dr$Z))              # back on the side of their neighbours
