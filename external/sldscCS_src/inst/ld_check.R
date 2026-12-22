# Phenotype-free, LD-correlated Z-score simulation. This directly draws
# Z = sqrt(N) R beta + sqrt(a_b) e with e ~ N(0,R) in each block.
# The statistic has the requested second moment but non-diagonal noise.
library(sldscCS)
data.table::setDTthreads(1)
set.seed(20261221)
B <- 300L
m <- 80L
M <- m*B
N <- 300000
p <- 10
blk <- rep(seq_len(B),each=m)
ld <- data.frame(Block=blk,Index=rep(seq_len(m)-1L,B))
A <- matrix(0,M,p)
for (j in seq_len(p)) A[,j] <- as.integer(runif(M)<runif(B,.03,.39)[blk])
bidx <- split(seq_len(M),blk)
Rs <- lapply(runif(B,.1,.9),function(r)toeplitz(r^(0:(m-1))))
Ch <- lapply(Rs,chol)
L <- do.call(rbind,Map(function(idx,r)(r*r)%*%cbind(1,A[idx,]),bidx,Rs))
ld$L2 <- L[,1]
ld[paste0("A_c",seq_len(p))] <- as.data.frame(A)
ld[paste0("L2_c",seq_len(p))] <- as.data.frame(L[,-1])
Q <- sweep(rowsum(A,blk)/m,2,colMeans(A),"-")
v <- drop(cbind(1,A)%*%c(1,2,.8,.35,rep(0,p-3)))
v <- .25*v/sum(v)
tau <- c(2,.8,.35,rep(0,p-3))*.25/sum(1+2*A[,1]+.8*A[,2]+.35*A[,3])
one <- function(i) {
  beta <- rnorm(M,sd=sqrt(v))
  err <- rnorm(M)
  bg <- unlist(Map(function(ix,r) sqrt(N)*drop(r%*%beta[ix]),bidx,Rs),use.names=FALSE)
  e <- unlist(Map(function(ix,r) drop(crossprod(r,err[ix])),bidx,Ch),use.names=FALSE)
  do.call(rbind,lapply(c(0,0.4),function(ratio) {
    ab <- 1.05+ratio*N*drop(Q%*%tau)
    stopifnot(min(ab)>0)
    g <- data.frame(Block=blk,Index=ld$Index,N=N,Z=bg+e*sqrt(ab[blk]))
    f <- ldsc_strat_cs(g,ld)
    data.frame(rep=i,ratio=ratio,gamma_over_N=f$gamma/N,intercept=f$Parameter_summary$Estimate[1],
               h2=f$H2_summary$Estimate[1],status=f$status)
  }))
}
result <- do.call(rbind,lapply(1:100,one))
print(table(result$ratio,result$status))
print(aggregate(cbind(gamma_over_N,intercept,h2)~ratio+status,result,mean))
print(aggregate(cbind(gamma_over_N,intercept,h2)~ratio+status,result,sd))
change <- with(result,gamma_over_N[ratio==0.4]-gamma_over_N[ratio==0])
print(c(paired_delta=mean(change),paired_sd=sd(change)))
