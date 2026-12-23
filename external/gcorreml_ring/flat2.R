pri1 <- function(G, sp, B) { k <- ((B-sp)/sp)^2; lu <- seq(-log(k)-12, 12, length=400); ku <- k*exp(lu); lw <- lu-1.5*log1p(exp(lu))
  p <- vapply(G, function(x) { q <- lw+(1+ku)*log(ku)-lgamma(1+ku)-(2+ku)*log(x)-ku/x; m <- max(q); m+log(sum(exp(q-m))) }, 0)+log(G); p-max(p) }
mix_fit <- function(b, l, y, version = c("A","B"), sp = 3, rounds = 40, tol = 1e-3, threads = 1) {
  version <- match.arg(version); r <- rle(b); start <- c(0L, cumsum(r$lengths)); B <- length(r$lengths)
  GH <- exp(seq(-1.5, 9, by=.5)); GE <- if (version=="B") exp(seq(-1, 5, by=1)) else 1; GT <- exp(seq(-12, 6, by=.5)); PZ <- sapply(seq(-14, 4, by=1), function(z) { x <- log(GT)-z; p <- exp(.5*x-log1p(exp(x))); p/sum(p) })
  f <- block_mix(start, l, y, GH, GE, GT, pri1(GH, sp, B), if (version=="B") pri1(GE, sp, B) else 0, PZ, 0.1/mean(l), 1.05, rounds, tol, threads); f$block <- r$values; f }
