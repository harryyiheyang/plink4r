# source() after flat2.R and Rcpp::sourceCpp("flat3.cpp"). b sorted block id, l eigenvalue (each block decreasing), y = (u'z)^2 / l. e >= 1, h_b excess heritability of a block.
pri1 <- function(G, sp, B) { k <- ((B-sp)/sp)^2; lu <- seq(-log(k)-12, 12, length=400); ku <- k*exp(lu); lw <- lu-1.5*log1p(exp(lu))
  p <- vapply(G, function(x) { q <- lw+(1+ku)*log(ku)-lgamma(1+ku)-(2+ku)*log(x)-ku/x; m <- max(q); m+log(sum(exp(q-m))) }, 0)+log(G); p-max(p) }
# eigenvalue shrinkage: lt = (1-delta_b) l + delta_b, Var(w) = v h_b lt^2/l + e lt/l; delta_b mixed over the levels
shrink_fit <- function(b, l, y, delta = c(0,.02,.05,.1,.2,.35), h_grid = exp(seq(-1.5, 9, by=.5)), alpha = 1.5, sp = 3, rounds = 60, tol = 1e-3, threads = 1) {
  r <- rle(b); st <- c(0L, cumsum(r$lengths)); B <- length(r$lengths); K <- length(delta)
  a <- sapply(delta, function(d) ((1-d)*l+d)^2/l); cc <- sapply(delta, function(d) (1-d)+d/l)
  f <- delta_mix(st, y, a, cc, 0*a, h_grid, pri1(h_grid, sp, B), rep(1/K, K), rep(1/K, K), rep(alpha, K), 0.1/mean(l), 1, FALSE, rounds, tol, threads)
  f$delta <- drop(f$R %*% delta); f$block <- r$values; f }
# one genome-wide tau: Var(w) = v h_b l + e + tau l^-p_b; p_b mixed over the levels; each level is a start, the best marginal likelihood is kept
power_fit <- function(b, l, y, p = c(.5,.75,1), h_grid = exp(seq(-1.5, 9, by=.5)), alpha = 1.5, sp = 3, rounds = 60, tol = 1e-3, threads = 1) {
  r <- rle(b); st <- c(0L, cumsum(r$lengths)); B <- length(r$lengths); K <- length(p); one <- matrix(1, length(l), K); g <- sapply(p, function(q) l^-q)
  f <- lapply(1:K, function(k) delta_mix(st, y, one*l, one, g, h_grid, pri1(h_grid, sp, B), rep(1/K, K), as.numeric(1:K==k), rep(alpha, K), 0.1/mean(l), 1, FALSE, rounds, tol, threads))
  f <- f[[which.max(sapply(f, `[[`, "loglik"))]]; f$delta <- drop(f$R %*% p); f$block <- r$values; f }
