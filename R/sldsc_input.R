# Inputs shared by the sLDSC modules (sldsc_univ.R, sldsc_multi.R). The LD scores are a table keyed by Block and
# Index (the panel's key, as from ld_score()): L2 (the all-ones annotation), one L2_<name> and one A_<name> per
# annotation; every row is a reference SNP, so M = its number of rows and the annotation sums run over all of it
# (the annotation values A_<name> on the scale the LD scores were computed with). Summary statistics are matched to
# it by Block and Index (.ldsc_gwas, .ldsc_at in ldsc_input.R).

# list(L = names of the LD-score columns, A = names of the annotation columns, annot = annotation names,
#      acov = annotation sums incl. the base (= M), M = reference SNPs, ld = the table)
.sldsc_ld <- function(ldscore) {
  ld <- .read_table(ldscore)
  an <- sub("^A_", "", grep("^A_", names(ld), value = TRUE))
  lcol <- c("L2", paste0("L2_", an))
  miss <- setdiff(c("Block", "Index", lcol), names(ld))
  if (length(miss)) stop("ldscore lacks ", paste(miss, collapse = ", "), ": give a table as from ld_score() with annot",
                         call. = FALSE)
  ld[, `:=`(Block = as.integer(Block), Index = as.integer(Index))]
  A <- as.matrix(ld[, paste0("A_", an), with = FALSE])
  list(L = lcol, annot = an, acov = c(nrow(ld), colSums(A)), M = nrow(ld), ld = ld)
}

# The control list of sldsc_univ_cpp() / sldsc_multi_cpp().
.sldsc_control <- function(intercept, penalize_base, z_max, ld_floor, h2_init, eig_floor, n_reweight, lambda,
                           lambda_grid, tol, threads, pair_chunk) {
  list(intercept = isTRUE(intercept), penalize_base = isTRUE(penalize_base), z_max = as.numeric(z_max),
       ld_floor = as.numeric(ld_floor), h2_init = as.numeric(h2_init), eig_floor = as.numeric(eig_floor),
       n_reweight = as.integer(n_reweight), lambda = if (is.null(lambda)) NaN else as.numeric(lambda),
       lambda_grid = as.numeric(lambda_grid), tol = as.numeric(tol), threads = .threads(threads),
       pair_chunk = as.integer(pair_chunk))
}
