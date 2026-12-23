\name{offset_build}
\alias{offset_build}
\title{Projection and SuSiE offset of one trait}
\description{Projects the z-scores on the eigenvectors of every LD block, finds the genome-wide significant signals with SuSiE and stores the projection with their joint least-squares fit. It is run once per trait.}
\usage{
offset_build(files, out, block_size, z, ldscore, n, z2_cap = 50, e_min = 1, ld_cut = 0.995,
  L = 5L, width = 3000L, z2_min = 29.7, purity_min = 0.5, cs_cover = 0.95, cs_max = 500L,
  V = exp(seq(0, log(1e5), length.out = 25)), maxit = 100L, tol = 1e-3, threads = 1L)
}
\arguments{
\item{files}{Eigen files, one per block.}
\item{out}{Offset file to write.}
\item{block_size}{SNPs of every block, in the order of \code{files}.}
\item{z, ldscore}{One value per panel SNP, blocks concatenated in panel row order. A missing z counts as 0.}
\item{n}{Sample size.}
\item{z2_cap, e_min}{Cap of squared z-scores and lower bound of the intercept in the LD score regression.}
\item{ld_cut}{Share of the LD kept in every block.}
\item{L, width}{Most signals per window, and SNPs per window.}
\item{z2_min}{Line for a hit, on squared z over the background.}
\item{purity_min, cs_cover, cs_max}{Smallest correlation inside a credible set, its coverage and its largest size.}
\item{V}{Grid of prior variances of an effect, in squared z units.}
\item{maxit, tol}{SuSiE iterations and tolerance.}
\item{threads}{Threads over blocks.}
}
\value{A list with the file name, the LD score intercept and slope, the heritability of the offset, windows per block, the signals, and the SNP rows and weights of their credible sets.}
