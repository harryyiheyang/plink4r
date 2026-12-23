\name{fit_background}
\alias{fit_background}
\title{Background heritability from a stored projection}
\description{Fits polygenic signal, sampling noise and LD mismatch to the projection minus its offset, with a block-level excess of heritability.}
\usage{
fit_background(file, delta = c(0, .2, .4, .8), delta_weight = c(3, 2, 2, 2),
  h = exp(seq(-1.5, 9, by = .5)), sparsity = 3, prior_nodes = 400L,
  rho = c(0, .25, .5, .75, 1, 1.5), first = c(1L, 3L), e_min = 1, maxit = 200L, tol = 1e-3, threads = 1L)
}
\arguments{
\item{file}{File written by \code{\link{offset_build}}.}
\item{delta, delta_weight}{Levels of the mismatch exponent and their prior weights.}
\item{h}{Grid of the block excess; it must contain 1.}
\item{sparsity}{Blocks expected away from 1 in the prior of the excess.}
\item{prior_nodes}{Nodes of the prior integral.}
\item{rho}{Grid of the power that ties the block noise to the block excess; the best likelihood is kept.}
\item{first}{Levels of \code{delta} used as starting points.}
\item{e_min}{Lower bound of the sampling noise.}
\item{maxit, tol}{Iterations and relative tolerance.}
\item{threads}{Threads over blocks.}
}
\value{A list with the heritabilities (background, excess, offset, total), the noise e, the mismatch tau, rho and its likelihoods, the block estimates and convergence.}
