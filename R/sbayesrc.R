#' Polygenic score weights by SBayesRC on the eigen LD panel
#'
#' SBayesRC's model (Zheng et al. 2024) fitted as fastSBayesRC (Yihe Yang): short Gibbs chains for the effects and
#' stochastic-approximation EM for the annotation coefficients, on the int16 eigen panel. Per LD block the data are
#' w = Lambda^{-1} X' bhat with X = U Lambda^{1/2}; beta_j ~ sum_k pi_jk N(0, gam_k sigma^2) with gam_0 = 0, and
#' annotations enter only the prior weights through SBayesRC's nested structure
#' P(delta_j >= k | delta_j >= k - 1) = logistic(f_j' theta_k), f_j = (1, A_j), with the adaptive spike-and-slab lasso
#' on the slopes. Blocks are sampled in parallel.
#'
#' LD-bin suppression: the panel's LD-bin list `ld_dir`/ldbin<bin_r2>.bin (default ldbin0.95.bin) gives, for every
#' panel SNP in panel order (block, ld_index), its bin id inside its block as int16 (-1 = no bin). Inside a bin with at
#' least one annotated member (any nonzero binary 0/1 annotation column), the members without annotation get no prior
#' mass on the nonzero classes (beta = 0) in every fit and are left out of the annotation regression. Without binary
#' annotation columns nothing is suppressed.
#'
#' Steps (fast_chain.py):
#' 1. SBayesRC pseudo summaries: bhat_t = bhat + sqrt(1 / n_t - 1 / N) X z (z ~ N(0, I)), n_t = round(train_frac N),
#'    bhat_v = (N bhat - n_t bhat_t) / (N - n_t).
#' 2. Warm-start chain over `cutoffs` (eigen variance kept per block): `chain_iter` iterations per level on bhat_t,
#'    each level started from the previous one; pseudo-validation r = beta' bhat_v / sqrt(beta' R beta).
#' 3. SBayesRC rule: base = the largest cutoff; another level is chosen when its |r / r_base| > `rel_r_min` (r > 0), or
#'    when r_base < 0; choosing the smallest cutoff is an error (widen the grid).
#' 4. Main fit on bhat at the chosen cutoff, warm from that level: `main_iter` iterations, posterior mean over the
#'    iterations after `main_burn`.
#'
#' Residual variance: as SBayesRC's default sSamVe = "allMixVe" (`samve`), every iteration a block whose
#' sum beta_j^2 / beta' R_b beta exceeds `resam_thresh` draws its own residual variance
#' vare_b ~ (n ||w_b - X_b' beta||^2 + nue scalee) / chi^2_{k_b + nue}, scalee = (nue - 2) / nue ve, kept when
#' vare_b / ve > `ve_keep` (else ve); the precision of that block is n / vare_b. `samve = "fixVe"`: ve everywhere.
#'
#' @param sumstat output of [sumstat_impute()] (or [summarystat_tidy()]) with this panel: A1, A2, Z, N, Block, Index (r2 optional; rows with
#'   r2 <= 0 are dropped). bhat = Z / sqrt(N + Z^2); N = median N. The original fits every panel SNP, so the input
#'   should cover the panel (the output of [summarystat_impute()]); otherwise only the panel rows with data are used.
#' @param ld_dir the LD panel folder: block<N>.eigen.bin (plink4r int16 layout, or SBayesRC layout quantized to int16
#'   on reading) and snpinfo.parquet.
#' @param ref panel SNP table in place of snpinfo.parquet of `ld_dir`.
#' @param annot NULL, or annotations keyed by Block and Index (or CHR and BP37 / BP38), one numeric column per
#'   annotation (continuous columns as given); panel SNPs absent from it get 0.
#' @param bin_file LD-bin list used with `annot` (default `ld_dir`/ldbin<bin_r2>.bin, see above).
#' @param control [sbayesrc_control()].
#' @param threads OpenMP threads (0: [plink4r_resources()]).
#' @param output optional output path (.parquet or text).
#' @return data.table: CHR, BP37, BP38, A1, A2, A1Freq, Block, Index, BETA (per A1 allele), BETA_STD, PIP (Rao-Blackwell
#'   posterior inclusion probability of the main fit after burn-in); attributes `chain` (one row
#'   per cutoff), `cutoff` (chosen), `record` (list of iteration x SNP matrices beta, rb, pip and iteration x
#'   coefficient matrix theta of the main fit; see `record`), `theta` (levels x (intercept, annotations)), `sigma2`,
#'   `sigma_eig` (n sum_b ||w_b - X_b' beta||^2 / vare_b / sum k at the last draw; about 1 when the noise holds),
#'   `vare` (after burn-in: mean vare_b and the share of blocks with a drawn vare_b), `nnz` (mean number of
#'   nonzero effects after burn-in), `trace` of the main fit (vg, nnz, sigma2, beta_bhat = sampled beta' bhat per iteration), `n_bins` and `n_suppressed` (LD-bin suppression), and
#'   column SUPPRESSED (TRUE: held at 0 by the suppression).
#' @export
sbayesrc <- function(sumstat, ld_dir, ref = NULL, annot = NULL, bin_file = NULL, control = sbayesrc_control(),
                     threads = 4L, output = NULL) {
  threads <- .threads(threads)
  d <- .prs_inputs(sumstat, ref, ld_dir)
  ctl <- do.call(sbayesrc_control, control)
  A <- matrix(0, nrow(d$x), 0)
  if (!is.null(annot)) {
    A <- .prs_annot(annot, d$x)
  }
  if (is.null(annot)) bin_file <- "" else {
    if (is.null(bin_file)) bin_file <- file.path(ld_dir, paste0("ldbin", ctl$bin_r2, ".bin"))
    if (!file.exists(bin_file)) stop("LD-bin list not found: ", bin_file, call. = FALSE)
  }
  t0 <- Sys.time()
  res <- sbayesrc_cpp(.ld_block_file(ld_dir, d$blocks), d$blocks, d$keep, d$x$Z, d$x$N, d$x$A1Freq, A, bin_file, d$start, d$n_panel,
                      control = ctl, replay = ctl$replay, threads = threads)
  n_sup <- sum(res$suppressed)
  message(sprintf("sbayesrc: %d SNPs (%d suppressed in %.0f LD bins), cutoff %g, sigma2 %.3g, %.0f nonzero effects, %.1f s",
                  nrow(d$x), n_sup, res$n_bins, res$cutoff, res$sigma2, res$nnz,
                  as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  out <- d$x[, .(CHR, BP37, BP38, A1, A2, A1Freq, Block, Index)]
  out[, `:=`(BETA = res$BETA, BETA_STD = res$BETA_STD, PIP = res$PIP,
             SUPPRESSED = if (length(res$suppressed)) res$suppressed else FALSE)]
  th <- res$theta
  dimnames(th) <- list(paste0("level", seq_len(nrow(th))), c("intercept", colnames(A)))
  attr(out, "chain") <- data.table::as.data.table(res$chain)
  attr(out, "cutoff") <- res$cutoff
  attr(out, "theta") <- th
  attr(out, "sigma2") <- res$sigma2
  attr(out, "sigma_eig") <- res$sigma_eig
  attr(out, "vare") <- c(mean = res$vare_mean, drawn = res$vare_frac)
  attr(out, "nnz") <- res$nnz
  attr(out, "trace") <- data.table::as.data.table(res$trace)
  attr(out, "record") <- res$record
  attr(out, "n_bins") <- res$n_bins
  attr(out, "n_suppressed") <- n_sup
  .prs_write(out, output)
  out[]
}

#' Control settings of [sbayesrc()]
#'
#' Defaults are those of fastSBayesRC (sbrc_mc.fit, fast_chain.py).
#' @param cutoffs eigen variance cutoffs of the chain, run in this order (the largest is the SBayesRC base).
#' @param chain_iter,chain_burn iterations per chain level and burn-in of its posterior mean.
#' @param main_iter,main_burn iterations and burn-in of the main fit.
#' @param main_thin the posterior means of the main fit use every main_thin-th iteration after the burn-in (the first
#'   one included).
#' @param record rows of the output (1-based, the fitted SNPs in the order Block, Index) whose sampled beta,
#'   Rao-Blackwell mean and inclusion probability are kept at every main-fit iteration (attribute `record`, with the
#'   annotation coefficients theta per iteration; columns of theta: level-major, intercept first).
#' @param rel_r_min SBayesRC rule threshold on |r / r_base|.
#' @param bin_r2 r2 threshold of the LD bins of the suppression (selects `ld_dir`/ldbin<bin_r2>.bin).
#' @param train_frac,pseudo_seed pseudo training proportion and its random seed.
#' @param seed seed of the Gibbs sampler (every fit restarts it, as the original).
#' @param gam,pi0 mixture variances (relative to sigma^2; 0 = point mass) and their starting weights.
#' @param ve residual variance of the eigen likelihood (precision n / ve), the value of every block not resampled.
#' @param samve residual variance per block: "allMixVe" (SBayesRC's default, see above) or "fixVe" (ve everywhere).
#' @param resam_thresh,nue,ve_keep,ve_eps allMixVe: threshold of sum beta^2 / beta' R_b beta, prior degrees of freedom,
#'   minimum vare_b / ve kept, floor of both sums below which the block keeps ve (SBayesRC: 1.1, 4, 0.7, 1e-8).
#' @param nu prior degrees of freedom of sigma^2 (scaled inverse chi^2 centred at the current value).
#' @param hess_every refresh the Hessian of the annotation M-step every this many iterations.
#' @param slope_start annotation slopes enter after this many iterations (intercepts only before, unless warm-started).
#' @param warm iterations after `slope_start` with the ridge prior on the slopes before the SSL starts.
#' @param ridge_prec ridge precision of the slopes in the warm phase.
#' @param ssl_ratio,ssl_l1,ssl_beta,ssl_gamma,ssl_th_range adaptive SSL: lam0 = ssl_ratio lam1, start lam1, Beta mixture
#'   prior of the slab weight (rows a, b), Gamma(shape, rate) prior of lam1, clip of the slab weight.
#' @param newton_steps Newton steps of the intercept-only M-step.
#' @param pen_intercept ridge precision of the intercepts.
#' @param cd_maxit,cd_tol,irls_tol coordinate descent iterations / tolerance, Newton step tolerance.
#' @param eta_clip,w_floor,h_floor clip of the linear predictor, minimum soft-count weight, minimum Newton weight.
#' @param het_floor floor of 2p(1-p) in BETA = BETA_STD / sqrt(2p(1-p)).
#' @param lam_eps eigenvalues at or below are dropped from w.
#' @param vg_floor floor of the starting genetic variance.
#' @param replay NULL; a list(normal, seed, chisq) of recorded random draws replays them (validation only).
#' @return a list.
#' @export
sbayesrc_control <- function(cutoffs = c(0.9, 0.95, 0.99, 0.995), chain_iter = 10L, chain_burn = NULL,
                             main_iter = 80L, main_burn = 30L, main_thin = 1L, record = integer(0), rel_r_min = 1.25, bin_r2 = 0.95,
                             train_frac = 0.9, pseudo_seed = 22,
                             seed = 1, gam = c(0, 1e-3, 1e-2, 1e-1, 1), pi0 = NULL, ve = 1, samve = "allMixVe",
                             resam_thresh = 1.1, nue = 4, ve_keep = 0.7, ve_eps = 1e-8,
                             nu = 4, hess_every = 5L,
                             slope_start = 5L, warm = 10L, ridge_prec = 1, ssl_ratio = 10, ssl_l1 = 0.5,
                             ssl_beta = rbind(c(1.5, 8.5), c(7.5, 42.5), c(30, 170)), ssl_gamma = c(2, 1),
                             ssl_th_range = c(1e-3, 0.999), newton_steps = 3L, pen_intercept = 1e-8, cd_maxit = 200L,
                             cd_tol = 1e-7, irls_tol = 1e-7, eta_clip = 30, w_floor = 1e-12, h_floor = 1e-12,
                             het_floor = 1e-6, lam_eps = 1e-8, vg_floor = 1e-6, replay = NULL) {
  K <- length(gam)
  if (is.null(pi0)) pi0 <- c(0.99, rep(0.01 / (K - 1), K - 1))
  if (is.null(chain_burn)) chain_burn <- chain_iter %/% 2L
  list(cutoffs = as.numeric(cutoffs), chain_iter = as.integer(chain_iter), chain_burn = as.integer(chain_burn),
       main_iter = as.integer(main_iter), main_burn = as.integer(main_burn), main_thin = as.integer(main_thin),
       record = as.integer(record), rel_r_min = as.numeric(rel_r_min), bin_r2 = as.numeric(bin_r2),
       train_frac = as.numeric(train_frac), pseudo_seed = as.numeric(pseudo_seed), seed = as.numeric(seed),
       gam = as.numeric(gam), pi0 = as.numeric(pi0), ve = as.numeric(ve), samve = as.character(samve),
       resam_thresh = as.numeric(resam_thresh), nue = as.numeric(nue), ve_keep = as.numeric(ve_keep),
       ve_eps = as.numeric(ve_eps),
       nu = as.numeric(nu),
       hess_every = as.integer(hess_every), slope_start = as.integer(slope_start), warm = as.integer(warm),
       ridge_prec = as.numeric(ridge_prec), ssl_ratio = as.numeric(ssl_ratio), ssl_l1 = as.numeric(ssl_l1),
       ssl_beta = matrix(as.numeric(ssl_beta), ncol = 2), ssl_gamma = as.numeric(ssl_gamma),
       ssl_th_range = as.numeric(ssl_th_range), newton_steps = as.integer(newton_steps),
       pen_intercept = as.numeric(pen_intercept), cd_maxit = as.integer(cd_maxit), cd_tol = as.numeric(cd_tol),
       irls_tol = as.numeric(irls_tol), eta_clip = as.numeric(eta_clip), w_floor = as.numeric(w_floor),
       h_floor = as.numeric(h_floor), het_floor = as.numeric(het_floor), lam_eps = as.numeric(lam_eps),
       vg_floor = as.numeric(vg_floor), replay = replay)
}
