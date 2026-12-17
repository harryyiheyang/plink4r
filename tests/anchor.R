# Run after installing plink4r, from tests/ or the repository root.
suppressPackageStartupMessages(library(plink4r))
Rcpp::sourceCpp(if (file.exists("anchor_oracle.cpp")) "anchor_oracle.cpp" else "tests/anchor_oracle.cpp")
run_checks <- function() {
  ld <- tempfile("panel")
  dir.create(ld)
  on.exit(unlink(ld, recursive = TRUE))
  x <- synthetic_panel(ld, c(28, 8, -1, 1, 25, -2, 0, 6, 14, 1, -7, 1), m = 4)
  base <- list(cutoffs = 1, record = 1:12, resid_blocks = 1:3, main_thin = 3L,
               main_iter = 81L, main_burn = 20L, chain_burn = 3L, seed = 91)
  equal <- c(base, list(pi0 = c(.99,.005,.003,.001,.001), tau2_grid = c(0,.03,.06,.09),
                        tau2_weights = c(45,45,7.5,2.5), class_prob = TRUE))
  a <- sbayesrc_anchor(x$ss, ld, x$ref, control = c(equal, list(piL_start = 0)), threads = 1L)
  b <- sbayesrc_noisechain(x$ss, ld, x$ref, control = equal, threads = 2L)
  h <- sbayesrc_anchor(x$ss, ld, x$ref, control = c(equal, list(anchor_z = Inf)), threads = 2L)
  stopifnot(!nrow(attr(a, "anchors")), identical(a$PIP_ANY, a$PIP))
  for (key in c("BETA_STD", "PIP", "BETA")) stopifnot(identical(a[[key]], b[[key]]), identical(a[[key]], h[[key]]))
  for (key in c("record", "trace", "noise", "class_prob", "vg_beta", "block_accept"))
    stopifnot(identical(attr(a, key), attr(b, key)), identical(attr(a, key), attr(h, key)))
  cat("No anchors and different thread counts agree.\n")

  for (every in c(0L, 1L, 5L)) {
    ctl <- c(base, list(noise_every = every))
    for (fun in list(sbayesrc_anchor, sbayesrc_noisechain, sbayesrc_noisegrid, sbayesrc_noisescale, sbayesrc_noisemix)) {
      f <- fun(x$ss, ld, x$ref, control = ctl, threads = 1L)
      noise <- attr(f, "noise")
      check_rows(noise$block_prob, noise$resid$std_resid2, every == 0L)
    }
  }
  cat("Five modules passed all three noise schedules.\n")
  fixed <- list(e_grid = 1, weights = 1, tau2_grid = 0, tau2_weights = 1)
  active <- c(base, fixed, list(anchor_window = 8L, anchor_sep = 3L, class_prob = TRUE, anchor_init = 1))
  for (direct in c(0L, 1L, 4L)) {
    ctl <- c(active, list(linked_exact = direct))
    f <- sbayesrc_anchor(x$ss, ld, x$ref, control = ctl, threads = 2L)
    stopifnot(nrow(attr(f, "anchors")) > 1, all(f$PIP_LARGE >= 0 & f$PIP_LARGE <= 1),
              all(f$PIP_ANY >= f$PIP_LARGE & f$PIP_ANY <= 1), all(f$E_N_LARGE >= f$PIP_LARGE),
              all(f$PIP_ANY >= f$PIP), all(f$E_N_LARGE_RB >= 0))
    check_accounting(f, x$ss, 4L, 0.5, base$main_burn, base$main_thin)
    check_rows(attr(f, "class_prob"), attr(f, "noise")$resid$std_resid2, FALSE)
  }
  cat("Overlapping anchors, LD cross terms, residuals and thinning passed.\n")
  for (bad in list(list(rescale_moves = -1), list(sigma2_scale = 0), list(main_thin = 0),
                   list(V_b = 0), list(piL_start = 1), list(anchor_window = 0), list(record = 13L))) {
    error <- try(sbayesrc_anchor(x$ss, ld, x$ref, control = bad, threads = 1L), silent = TRUE)
    stopifnot(inherits(error, "try-error"))
  }
  y <- synthetic_panel(ld, c(3.8, 2.5), m = 1)
  target <- c(fixed, list(cutoffs = 1, gam = c(0, 1), pi0 = c(.75,.25), nu = 4,
                         sigma2_scale = .0004, V_a = 2, V_b = .0008, anchor_z = 3,
                         anchor_window = 2L, anchor_sep = 2L, record = 1:2, resid_blocks = 1:2, seed = 132, main_iter = 30000L, main_burn = 1000L))
  for (direct in c(1L, 0L)) {
    f <- sbayesrc_anchor(y$ss, ld, y$ref, control = c(target, list(linked_exact = direct)), threads = 1L)
    stopifnot(nrow(attr(f, "anchors")) == 1L, any(attr(f, "trace_anchor")$transfers > 0))
    check_accounting(f, y$ss, 1L, 0.5, target$main_burn, 1L)
    print(check_posterior(f, y$ss))
    print(f[, c("PIP", "PIP_LARGE", "BETA_STD")])
  }
  cat("Two-site posterior agrees with independent numerical integration.\n")
}
suppressMessages(run_checks())
