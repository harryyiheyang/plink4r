#' @useDynLib ldanchor, .registration = TRUE
#' @importFrom Rcpp evalCpp
NULL
# Published pairs of the panel SNPs, one pass over the file
read_pairs <- function(file, id, block) { id[is.na(id)] <- ""; read_pairs_cpp(file, id, as.integer(block)) }
# One block: the panel LD moved to the published pairs
complete_block <- function(panel, i, j, r, sign, published = rep(TRUE, length(sign)), bound = .1, align = TRUE, nugget = .02, ridge = 1e-3,
                           step = 1, relax = 1.6, maxit = 60L, tol = 1e-3, energy = .995, out = "", return_matrix = FALSE)
  complete_block_cpp(panel, i, j, r, sign, published, bound, align, nugget, ridge, step, relax, maxit, tol, energy, out, return_matrix)
# All blocks: files in panel order, block and id per panel SNP; blocks run in parallel, the largest first
complete_panel <- function(files, out, block, pairs, sign = rep(1, length(block)), cores = 1L, ...) {
  row <- split(seq_along(block), block); stopifnot(length(files) == length(row), length(out) == length(row), length(sign) == length(block))
  pos <- integer(length(block)); pos[unlist(row)] <- sequence(lengths(row)); pb <- split(seq_along(pairs$r), factor(block[pairs$i], names(row)))
  one <- function(b) { s <- row[[b]]; q <- pb[[b]]; complete_block(files[b], pos[pairs$i[q]], pos[pairs$j[q]], pairs$r[q], sign[s], pairs$found[s], out = out[b], ...) }
  ord <- order(-lengths(row)); f <- vector("list", length(row)); f[ord] <- parallel::mclapply(ord, one, mc.cores = cores, mc.preschedule = FALSE)
  bad <- vapply(f, inherits, NA, "try-error"); if (any(bad)) stop("block ", names(row)[bad][1], ": ", f[[which(bad)[1]]])
  snp <- data.frame(block = block, sign = NA_real_, ldscore = NA_real_); for (b in seq_along(row)) { snp$sign[row[[b]]] <- f[[b]]$sign; snp$ldscore[row[[b]]] <- f[[b]]$ldscore }
  list(blocks = do.call(rbind, lapply(seq_along(f), function(b) data.frame(block = names(row)[b], f[[b]][setdiff(names(f[[b]]), c("sign", "ldscore", "R"))]))), snps = snp)
}
