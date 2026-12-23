# Step 1, once per trait: projection on the LD eigenvectors and the SuSiE signals as a fixed offset, stored in `out`.
# files: eigen.bin per block; block_size: SNPs per block; z, ldscore: one value per panel SNP, blocks concatenated.
offset_build <- function(files, out, block_size, z, ldscore, n, z2_cap = 50, e_min = 1, ld_cut = 0.995, L = 5L, width = 3000L,
                         z2_min = 29.7, purity_min = 0.5, cs_cover = 0.95, cs_max = 500L, V = exp(seq(0, log(1e5), length.out = 25)),
                         maxit = 100L, tol = 1e-3, threads = 1L)
  offset_build_cpp(files, out, c(0, cumsum(as.numeric(block_size))), z, ldscore, n, z2_cap, e_min, ld_cut, L, width, z2_min, purity_min,
                   cs_cover, cs_max, V, maxit, tol, threads)
