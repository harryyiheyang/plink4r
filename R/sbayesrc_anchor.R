#' SBayesRC with anchored single effects
#'
#' Effect of SNP j: beta_j = beta_j^S + sum_a 1(g_a = j) b_a. The diffuse part beta^S has the classes of `gam` (times
#' sigma2) with prior shares held at `pi0` (every sweep draws each SNP's class from prior x likelihood). Anchored single
#' effects: anchors are the SNPs with |z| >= `anchor_z`, chosen greedily by |z| at least `anchor_sep` SNPs apart on a
#' chromosome; anchor a has a window of `anchor_window` SNPs and an indicator g_a in {none, window SNPs} with
#' P(none) = 1 - piL, P(j) = piL / W, and b_a ~ N(0, V); piL ~ Beta(`piL_a`, `piL_b`) and V ~ IG(`V_a`, `V_b`) are drawn from
#' their conditionals every sweep. Each sweep: the diffuse part along every chromosome chain (LD between blocks by Markov
#' completion of the panel's H files), then every anchor's single effect (SER log Bayes factors on the residual), then
#' sigma2, V, piL and the block noise: (e_b + tau2_b / lambda_t) / n with the pair from `e_grid` x `tau2_grid` (fixed
#' prior weights). No annotations. The weights are the Rao-Blackwell means of the diffuse part plus the anchored effects.
#'
#' @inheritParams sbayesrc
#' @param control [sbayesrc_anchor_control()].
#' @details The unit-noise model uses sampling covariance C/n, where C is the completed LD in
#'   block coordinates. Unequal noise uses the original block-local working weights.
#'   `trace$edge_ops` counts cross-factor products per sweep. `record$beta` and `record$rb`
#'   are totals. Their diffuse counterparts have suffix `_diffuse`. `PIP` and `nnz` are diffuse.
#'   `PIP_LARGE` counts inclusion by at least one anchor, `E_N_LARGE` is the expected number of
#'   anchors at the SNP. `PIP_ANY_RB` averages the conditional union at the SER step and
#'   `PIP_ANY` bounds it by the two marginal estimates. `E_N_LARGE_RB` sums the window probabilities.
#'   `retained_anchors` counts matched or remapped training windows. `record$initial_diffuse`
#'   records the main-chain starting diffuse effects for the requested rows.
#'   Only an explicit fixed sigma2_scale permits collapsed transfers at fixed total effect.
#'   Without a fixed prior the original Gibbs and SER scan updates the two layers.
#'   Training windows use pseudo-training data only.
#' @return as [sbayesrc()]; attribute `noise`: list(components = data.table(component, intercept (e), tau2, pi),
#'   block_prob (blocks x components: mean posterior probability after burn-in), block_e = data.table(block, e, tau2:
#'   posterior means per block)).
#' @export
sbayesrc_anchor <- function(sumstat, ld_dir, ref = NULL, annot = NULL, bin_file = NULL,
                              control = sbayesrc_anchor_control(), threads = 4L, output = NULL) {
  threads <- .threads(threads)
  d <- .prs_inputs(sumstat, ref, ld_dir)
  ctl <- do.call(sbayesrc_anchor_control, control)
  if (!is.null(annot) || !is.null(bin_file)) stop("Fixed prior does not support annotations or bins.", call. = FALSE)
  A <- matrix(0, nrow(d$x), 0)
  bin_file <- ""
  t0 <- Sys.time()
  cross <- .prs_chain_links(d, ld_dir)
  res <- sbayesrc_anchor_cpp(.ld_block_file(ld_dir, d$blocks), cross, d$blocks, d$keep, d$x$Z, as.integer(d$x$CHR), d$x$N, d$x$A1Freq, A, bin_file,
                               d$start, d$n_panel, control = ctl, replay = ctl$replay, threads = threads)
  nc <- length(res$comp_e)
  comp <- data.table::data.table(component = seq_len(nc) - 1L, intercept = res$comp_e, tau2 = res$comp_tau2,
                                 pi = res$comp_pi)
  message(sprintf("sbayesrc_anchor: %d SNPs, cutoff %g, sigma2 %.3g, %.0f nonzero effects, %.1f s",
                  nrow(d$x), res$cutoff, res$sigma2, res$nnz,
                  as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  out <- d$x[, .(CHR, BP37, BP38, A1, A2, A1Freq, Block, Index)]
  out[, `:=`(BETA = res$BETA, BETA_STD = res$BETA_STD, PIP = res$PIP,
             BETA_STD_LARGE = res$BETA_LARGE,
             PIP_LARGE = res$PIP_LARGE, E_N_LARGE = res$E_N_LARGE,
             E_N_LARGE_RB = res$E_N_LARGE_RB, PIP_ANY = res$PIP_ANY, PIP_ANY_RB = res$PIP_ANY_RB,
             SUPPRESSED = FALSE)]
  th <- res$theta
  dimnames(th) <- list(paste0("level", seq_len(nrow(th))), c("intercept", colnames(A)))
  bp <- res$block_prob
  dimnames(bp) <- list(d$blocks, paste0("k", seq_len(nc) - 1L))
  attr(out, "chain") <- data.table::as.data.table(res$chain)
  attr(out, "cutoff") <- res$cutoff
  attr(out, "theta") <- th
  attr(out, "sigma2") <- res$sigma2
  attr(out, "sigma_eig") <- res$sigma_eig
  attr(out, "noise") <- list(components = comp, block_prob = bp,
                             block_e = data.table::data.table(block = d$blocks, e = res$block_e, tau2 = res$block_tau2),
                             resid = data.table::rbindlist(lapply(res$resid, data.table::as.data.table)))
  attr(out, "nnz") <- res$nnz
  an <- data.table::as.data.table(res$anchors)
  if (nrow(an)) an[, `:=`(CHR = out$CHR[anchor], BP37 = out$BP37[anchor], top_BP37 = out$BP37[top])]
  attr(out, "anchors") <- an
  attr(out, "retained_anchors") <- res$retained_anchors
  attr(out, "train_anchors") <- res$train_anchors
  attr(out, "trace_anchor") <- data.table::as.data.table(res$trace_anchor)
  attr(out, "vg_beta") <- res$vg_beta  # beta' R beta of the posterior-mean beta (the PRS variance), not the mean vg
  if (length(res$class_prob)) { cp <- res$class_prob; colnames(cp) <- paste0("gam", ctl$gam); attr(out, "class_prob") <- cp }
  attr(out, "trace") <- data.table::as.data.table(res$trace)
  attr(out, "record") <- res$record
  attr(out, "n_bins") <- 0L
  attr(out, "n_suppressed") <- 0L
  .prs_write(out, output)
  out[]
}

#' Control settings of [sbayesrc_anchor()]
#'
#' [sbayesrc_control()] (`ve` is not used; `gam` and `pi0` set the classes of the beta prior) plus the noise model.
#' @param ... arguments of [sbayesrc_control()]. With NULL chain_burn, warm_burn_fraction
#'   (default 0.5) sets the burn-in fraction. When pi0 is NULL, spike_share (default 0.99)
#'   sets the spike probability, with equal mass across the remaining classes.
#' @param e_grid block noise scales; `weights` their prior weights (normalised).
#' @param tau2_grid block tau2 values; `tau2_weights` their prior weights (normalised).
#' @param class_prob record the posterior probability of every class of the beta prior per SNP (mean after burn-in;
#'   attribute `class_prob`, SNPs x classes).
#' @param pi0 prior shares of the classes of the diffuse part (`gam`), held through the fit (default: the starting
#'   shares of SBayesRC 0.2.6).
#' @param anchor_z anchors: |z| at or above this (default: two-sided p < 5e-8).
#' @param anchor_window,anchor_sep window of each anchor (SNPs, inside its chromosome) and the least distance between two
#'   anchors (SNPs).
#' @param anchor_init Fraction of the lead marginal used to initialise a cold anchor, from 0 to 1.
#' @param piL_start,piL_a,piL_b start (0 disables all anchors) and Beta prior of piL, the probability that an anchor has a single effect.
#' @param V_start,V_a,V_b start (0: the mean squared marginal effect of the anchors) and inverse-gamma prior IG(V_a, V_b) of V,
#'   the variance of the single effects.
#' @param sigma2_scale NULL keeps the original previous-draw scale. A positive number
#'   explicitly specifies a fixed scaled-inverse-chi-square prior scale with `nu` degrees of freedom.
#' @param sigma2_start Initial diffuse variance. Zero estimates it from the projected summaries.
#' @param pseudo_e,pseudo_tau2 Assumed eigen noise for the pseudo split.
#' @param noise_every update the noise every this many iterations (0: never).
#' @param e_floor lower bound of e.
#' @param noise_seed seed of the block noise stream, restarted at every fit.
#' @param resid_blocks block ids whose standardised squared residual per kept eigen direction is recorded.
#' @return a list.
#' @export
sbayesrc_anchor_control <- function(..., pi0 = c(0.99, 0.005, 0.003, 0.001, 0.001), e_grid = c(1, 1.2, 1.6, 2, 4, 8, 16, 32),
                                    weights = c(rep(15, 6), 9, 1), tau2_grid = c(0, 0.03, 0.06, 0.09),
                                    tau2_weights = c(45, 45, 7.5, 2.5), anchor_z = 5.45131043813647,
                                    anchor_window = 3000, anchor_sep = 1500, anchor_init = 0, piL_start = 0.5, piL_a = 1, piL_b = 1,
                                    V_start = 0, V_a = 1, V_b = 1e-6, class_prob = FALSE, noise_every = 1L,
                                    e_floor = 1e-3, noise_seed = 11, resid_blocks = integer(0),
                                    sigma2_scale = NULL, sigma2_start = 0, pseudo_e = 1, pseudo_tau2 = 0) {
  c(.prs_chain_control(..., pi0 = pi0),
    list(sigma2_scale = sigma2_scale, sigma2_start = as.numeric(sigma2_start),
         pseudo_e = as.numeric(pseudo_e), pseudo_tau2 = as.numeric(pseudo_tau2),
         e_grid = as.numeric(e_grid), weights = as.numeric(weights),
         tau2_grid = as.numeric(tau2_grid), tau2_weights = as.numeric(tau2_weights),
         anchor_z = as.numeric(anchor_z), anchor_window = as.numeric(anchor_window),
         anchor_sep = as.numeric(anchor_sep), anchor_init = as.numeric(anchor_init), piL_start = as.numeric(piL_start),
         piL_a = as.numeric(piL_a), piL_b = as.numeric(piL_b), V_start = as.numeric(V_start),
         V_a = as.numeric(V_a), V_b = as.numeric(V_b), class_prob = isTRUE(class_prob),
         noise_every = noise_every, e_floor = as.numeric(e_floor),
         noise_seed = as.numeric(noise_seed), resid_blocks = as.integer(resid_blocks)))
}
