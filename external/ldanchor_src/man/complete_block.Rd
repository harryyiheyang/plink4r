\name{complete_block}
\alias{complete_block}
\alias{complete_panel}
\title{Panel LD moved to the published in-sample LD}
\description{Finds the matrix closest to the panel LD (Kullback-Leibler) that equals the published r on the published pairs and stays within
\code{bound} on the pairs the study has but does not list; SNPs the study lacks follow the panel. The result is positive definite and is
stored as an eigen file.}
\usage{
complete_block(panel, i, j, r, sign, published = rep(TRUE, length(sign)), bound = .1,
  align = TRUE, nugget = .02, ridge = 1e-3, step = 1, relax = 1.6, maxit = 60L, tol = 1e-3,
  energy = .995, out = "", return_matrix = FALSE)
complete_panel(files, out, block, pairs, sign = rep(1, length(block)), cores = 1L, ...)
}
\arguments{
\item{panel, files}{Eigen file(s) of the panel blocks.}
\item{i, j, r}{Published pairs: rows of the block and r.}
\item{sign}{-1 where the study counts the other allele than the panel, else 1.}
\item{published}{SNP present in the study's LD.}
\item{bound}{Publication threshold on |r|.}
\item{align}{Turn the signs of the study towards the panel.}
\item{nugget}{Weight of the identity in the panel.}
\item{ridge}{Ridge on the change of the precision at the anchors.}
\item{step, relax}{ADMM step and over-relaxation.}
\item{maxit, tol}{Iterations; root mean square change of the matrix over 5 iterations.}
\item{energy}{Share of the variance kept in the eigen file.}
\item{out}{Eigen file(s) to write.}
\item{return_matrix}{Return the matrix.}
\item{block}{Block of every panel SNP, in panel order.}
\item{pairs}{Result of \code{\link{read_pairs}}.}
\item{cores}{Blocks run in parallel.}
\item{...}{Passed to \code{complete_block}.}
}
\value{Diagnostics per block (sign agreement at |r| > 0.5, distance to the anchors before and after, share of unlisted pairs beyond
1.2 \code{bound}, smallest eigenvalue, convergence), the signs and the LD scores.}
