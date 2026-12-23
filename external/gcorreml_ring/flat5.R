# Version B: source() after Rcpp::sourceCpp("flat5.cpp") and flat3.R (priors and eigenvalue models). Noise e r_b lt/l, r_b with an IG-CS prior at 1.
eig_fit_e <- function(b, l, y, lt, delta, h_grid = exp(seq(-1.5, 9, by=.5)), e_grid = exp(seq(-1, 4, by=.5)), alpha = 1.5, sp = 3, sp_e = 3, e_min = 1, rounds = 60, tol = 1e-3, threads = 1) {
  s <- rle(b); st <- c(0L, cumsum(s$lengths)); B <- length(s$lengths); K <- length(delta)
  f <- delta_mix_e(st, y, lt^2/l, lt/l, h_grid, e_grid, pri1(h_grid, sp, B), pri1(e_grid, sp_e, B), rep(1/K, K), rep(alpha, K), 0.1/mean(l), 1.05, e_min, rounds, tol, threads)
  f$delta <- drop(f$R %*% delta); f$block <- s$values; f }
