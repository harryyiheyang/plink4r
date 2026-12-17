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
  for (key in c("record", "trace", "noise", "class_prob", "vg_beta"))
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
  for (nthreads in c(1L, 2L)) {
    ctl <- active
    f <- sbayesrc_anchor(x$ss, ld, x$ref, control = ctl, threads = nthreads)
    stopifnot(nrow(attr(f, "anchors")) > 1, all(f$PIP_LARGE >= 0 & f$PIP_LARGE <= 1),
              all(f$PIP_ANY >= f$PIP_LARGE & f$PIP_ANY <= 1), all(f$E_N_LARGE >= f$PIP_LARGE),
              all(f$PIP_ANY >= f$PIP), all(f$E_N_LARGE_RB >= 0))
    check_accounting(f, x$ss, 4L, 0.5, base$main_burn, base$main_thin)
    check_rows(attr(f, "class_prob"), attr(f, "noise")$resid$std_resid2, FALSE)
  }
  cat("Overlapping anchors, LD cross terms, residuals and thinning passed.\n")
  for (bad in list(list(sigma2_scale = 0), list(main_thin = 0),
                   list(V_b = 0), list(piL_start = 1), list(anchor_window = 0), list(record = 13L))) {
    error <- try(sbayesrc_anchor(x$ss, ld, x$ref, control = bad, threads = 1L), silent = TRUE)
    stopifnot(inherits(error, "try-error"))
  }
  z <- synthetic_panel(ld, c(4.6,1.8,-1.5,2.6,-0.4,1.1,-3,1.3,3.8), m = 3L)
  old <- c(fixed, list(cutoffs = 1, main_iter = 5L, main_burn = 0L, chain_iter = 2L,
       chain_burn = 0L, pi0 = c(.72,.28), gam = c(0,1), record = 1:9, noise_every = 0L,
       replay = list(normal = rep(0,9), seed = as.character(1:21), chisq = c(9,10,9,8,7,8,8))))
  ref <- sbayesrc_anchor(z$ss, ld, z$ref, control = c(old, list(piL_start = 0)), threads = 1L)
  # std::normal_distribution can differ by C++ standard library.
  if (uses_libstdcpp()) check_db906f4(ref)
  check_diffuse_rb(ref, z$ss, 3L, .5, .72)
  cat("Independent diffuse conditional check passed.\n")

  s <- synthetic_panel(ld, c(4.6,1.7,-.8), m = 1L)
  init <- c(fixed, list(cutoffs = 1, main_iter = 1L, main_burn = 0L, chain_iter = 2L,
      chain_burn = 0L, pi0 = c(.1,.9), gam = c(0,1), record = 1:3,
      replay = list(normal = c(0,0,0), seed = as.character(1:10), chisq = c(8,8,8))))
  base1 <- sbayesrc_noisechain(s$ss, ld, s$ref, control = init, threads = 1L)
  ser <- sbayesrc_anchor(s$ss, ld, s$ref, control = c(init, list(anchor_z = 4.5, anchor_window = 3L,
                        V_start = .0005, piL_start = .45)), threads = 1L)
  st <- attr(ser, "record")
  stopifnot(attr(ser, "train_anchors") == 0, nrow(attr(ser, "anchors")) == 1,
            any(st$initial_diffuse != 0), identical(st$initial_diffuse, attr(base1, "record")$initial_diffuse),
            identical(st$initial_sigma2, attr(base1, "record")$initial_sigma2))
  check_diffuse_rb(base1, s$ss, 1L, .5, .1)
  check_first_ser(ser, base1, s$ss, .5, .0005, .45)
  cat("Warm state and one-draw cross-block SER check passed.\n")

  # H=.5. A single innovation gives (10,5,2.5) before train scaling.
  # Independent split noise would produce only the first training window.
  pred <- synthetic_panel(ld, c(0,0,0), m = 1L)
  warm <- init
  warm$replay$seed <- as.character(1:16)
  warm$replay$normal <- c(10,0,0)
  pred_fit <- sbayesrc_anchor(pred$ss, ld, pred$ref, control = c(warm,
      list(anchor_z = 1.3, anchor_window = 1L, anchor_sep = 1L)), threads = 1L)
  stopifnot(attr(pred_fit, "train_anchors") == 2L, !nrow(attr(pred_fit, "anchors")),
            attr(pred_fit, "retained_anchors") == 0L,
            any(attr(pred_fit, "record")$initial_diffuse != 0))
  shifted <- synthetic_panel(ld, c(8,4.6,0), m = 1L)
  warm$replay$normal <- c(0,0,0)
  part <- sbayesrc_anchor(shifted$ss, ld, shifted$ref, control = c(warm,
      list(anchor_z = 4.5, anchor_window = 1L, anchor_sep = 1L)), threads = 1L)
  stopifnot(attr(part, "train_anchors") == 1L, nrow(attr(part, "anchors")) == 2L,
            attr(part, "retained_anchors") == 1L)
  cat("Correlated training split and partial window retention passed.\n")

  for (nb in c(8L, 32L, 128L)) {
    chain <- synthetic_panel(ld, rep(c(7,1,1,1), length.out = nb), m = 1L)
    for (on in c(FALSE, TRUE)) {
      cfg <- c(fixed, list(cutoffs = 1, chain_iter = 2L, main_iter = 4L, main_burn = 0L,
              anchor_z = if (on) 5 else Inf, anchor_sep = 3L, anchor_window = 5L,
              resid_blocks = seq_len(nb), record = seq_len(nb)))
      fc <- sbayesrc_anchor(chain$ss, ld, chain$ref, control = cfg, threads = 1L)
      check_cross_cost(fc, nb, on)
      check_accounting(fc, chain$ss, 1L, .5, 0L, 1L)
      cat(nb, "blocks,", nrow(attr(fc, "anchors")), "windows,", attr(fc, "trace")$edge_ops[1], "products per sweep.\n")
    }
  }
  y <- synthetic_panel(ld, c(3.8, 2.5), m = 1)
  target <- c(fixed, list(cutoffs = 1, gam = c(0, 1), pi0 = c(.75,.25), nu = 4,
                         sigma2_scale = .0004, V_a = 2, V_b = .0008, anchor_z = 3,
                         anchor_window = 2L, anchor_sep = 2L, record = 1:2, resid_blocks = 1:2, main_iter = 30000L, main_burn = 1000L))
  for (init in c(0, 1)) {
    f <- sbayesrc_anchor(y$ss, ld, y$ref, control = c(target, list(anchor_init = init, seed = if (init) 133L else 132L)), threads = 1L)
    stopifnot(nrow(attr(f, "anchors")) == 1L, any(attr(f, "trace_anchor")$transfers > 0))
    check_accounting(f, y$ss, 1L, 0.5, target$main_burn, 1L)
    print(check_posterior(f, y$ss))
    print(f[, c("PIP", "PIP_LARGE", "BETA_STD")])
  }
  cat("Two-site posterior agrees with independent numerical integration.\n")
}
suppressMessages(run_checks())

# No pass/fail threshold for the allocation. Print it even when the two
# starts agree on the total, so mixing problems remain visible.
peak_sensitivity <- function(panel_seed = 125L, seeds = 1:20) {
  ld <- tempfile("peak")
  dir.create(ld)
  on.exit(unlink(ld, recursive = TRUE))
  set.seed(panel_seed)
  peak <- peak_panel(ld)
  for (init in c(0, 1)) {
    draws <- vapply(seeds, function(seed) {
      f <- sbayesrc_anchor(peak$ss, ld, peak$ref, threads = 1L,
                           control = list(anchor_init = init, seed = seed))
      stopifnot(nrow(attr(f, "anchors")) == 1L, all(attr(f, "trace_anchor")$transfers == 0L))
      c(f$BETA_STD[1], f$PIP_LARGE[1])
    }, numeric(2))
    cat("Short-chain peak medians, anchor_init =", init, "\n")
    print(peak_summary(draws))
  }
}
suppressMessages(peak_sensitivity())
