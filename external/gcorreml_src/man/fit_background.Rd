\name{fit_background}
\alias{fit_background}
\title{Background heritability from a stored projection}
\description{Fits polygenic signal, sampling noise and LD mismatch to the projection minus its offset, with a block-level excess of heritability.}
\usage{
fit_background(file, delta = c(0, .2, .4, .8), delta_weight = c(3, 2, 2, 2),
  h = exp(seq(-1.5, 9, by = .5)), sparsity = 3, prior_nodes = 400L,
  rho = c(0, 1, 2, 4), rho_weight = c(1, 1, 1, 1), first = c(1L, 3L), e_min = 1, maxit = 200L, tol = 1e-3, threads = 1L)
}
\arguments{
\item{file}{File written by \code{\link{offset_build}}.}
\item{delta, delta_weight}{Levels of the mismatch exponent and their prior weights.}
\item{h}{Grid of the block excess; it must contain 1.}
\item{sparsity}{Blocks expected away from 1 in the prior of the excess.}
\item{prior_nodes}{Nodes of the prior integral.}
\item{rho, rho_weight}{Levels of the share of the block excess sent to the noise and their prior weights, mixed per block; 0 sends all of it to the signal.}
\item{first}{Levels of \code{delta} used as starting points.}
\item{e_min}{Lower bound of the sampling noise.}
\item{maxit, tol}{Iterations and relative tolerance.}
\item{threads}{Threads over blocks.}
}
\value{A list with the heritabilities (background, excess, offset, total), the noise e, the mismatch tau, the block estimates, the block probabilities of the levels of rho (rho_prob; they equal the prior where the block has no excess) and convergence.}
