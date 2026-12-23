\name{read_pairs}
\alias{read_pairs}
\title{Published LD pairs of the panel SNPs}
\description{One pass over a gzip file with the columns chr, pos, variant1, variant2, r (every pair listed both ways).}
\usage{read_pairs(file, id, block)}
\arguments{
\item{file}{The LD file.}
\item{id}{Name of every panel SNP in the file; NA when the study does not have it.}
\item{block}{Block of every panel SNP.}
}
\value{A list: panel rows \code{i} < \code{j} of the pairs inside a block, \code{r}, \code{found} (SNP seen in the file), \code{lines} read.}
