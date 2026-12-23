# Step 2: three-part variance on the stored projection minus its offset
fit_background <- function(file, delta = c(0, .2, .4, .8), delta_weight = c(3, 2, 2, 2), h = exp(seq(-1.5, 9, by = .5)), sparsity = 3,
                           prior_nodes = 400L, rho = c(0, 1, 2, 4), rho_weight = c(1, 1, 1, 1), first = c(1L, 3L), e_min = 1, maxit = 200L, tol = 1e-3, threads = 1L)
  fit_background_cpp(file, delta, delta_weight, h, sparsity, prior_nodes, rho, rho_weight, first, e_min, maxit, tol, threads)
