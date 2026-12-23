# source() after Rcpp::sourceCpp("flat3.cpp"). b sorted block id, l eigenvalue (each block decreasing), y = (u'z)^2 / l. e >= 1, h_b excess heritability of a block.
pri1 <- function(G, sp, B) { k <- ((B-sp)/sp)^2; lu <- seq(-log(k)-12, 12, length=400); ku <- k*exp(lu); lw <- lu-1.5*log1p(exp(lu))
  p <- vapply(G, function(x) { q <- lw+(1+ku)*log(ku)-lgamma(1+ku)-(2+ku)*log(x)-ku/x; m <- max(q); m+log(sum(exp(q-m))) }, 0)+log(G); p-max(p) }
# eigenvalue models that keep the block sum of eigenvalues (0.995 p): lt has sum(lt) = sum(l) in every block; Var(w) = v h_b lt^2/l + e lt/l
eig_fit <- function(b, l, y, lt, delta, h_grid = exp(seq(-1.5, 9, by=.5)), alpha = 1.5, sp = 3, rounds = 60, tol = 1e-3, threads = 1) {
  r <- rle(b); st <- c(0L, cumsum(r$lengths)); B <- length(r$lengths); K <- length(delta)
  f <- delta_mix(st, y, lt^2/l, lt/l, 0*lt, h_grid, pri1(h_grid, sp, B), rep(1/K, K), rep(1/K, K), rep(alpha, K), 0.1/mean(l), 1, FALSE, rounds, tol, threads)
  f$delta <- drop(f$R %*% delta); f$block <- r$values; f }
lt_linear <- function(b, l, delta) { m <- ave(l, b); sapply(delta, function(d) (1-d)*l+d*m) }
lt_power  <- function(b, l, delta) { s <- ave(l, b); sapply(delta, function(d) { x <- l^(1-d); x*s/ave(x, b) }) }
