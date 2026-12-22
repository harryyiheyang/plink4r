synth <- function(seed=31L, B=24L, m=10L, p=3L, ratio=1.4,noise=.04) {
  set.seed(seed)
  n <- m*B
  b <- rep(1:B,each=m); u <- rep(0:(m-1),B)
  ld <- data.frame(Block=10L*b,Index=u,A1="A",A2="G")
  A <- matrix(rbinom(n*p,1,as.vector(matrix(runif(B*p,.05,.55),B,p)[b,,drop=FALSE])),n,p)
  nm <- paste0("cat",seq_len(p))
  L <- matrix(0,n,p+1L)
  rho <- runif(B,.2,.85)
  for(k in 1:B) {
    idx <- ((k-1L)*m+1L):(k*m)
    L[idx,] <- toeplitz(rho[k]^(2*(0:(m-1))))%*%cbind(1,A[idx,,drop=FALSE])
  }
  ld$L2 <- L[,1]
  ld[paste0("A_",nm)] <- as.data.frame(A)
  ld[paste0("L2_",nm)] <- as.data.frame(L[,-1,drop=FALSE])
  N <- round(n*runif(n,1.5,2.5))
  tau <- c(.108,.28,.18,-.05,rep(0,max(0,p-3)))[seq_len(p+1)]/n
  Q <- sweep(rowsum(A,b)/m,2,colMeans(A),"-")
  gamma <- ratio*mean(N)
  mu <- 1.06+N*drop(L%*%tau)+gamma*drop(Q[b,,drop=FALSE]%*%tau[-1])
  dev <- rnorm(n)
  wt <- 1/pmax(1,L[,1])/(1/N+.1*L[,1]/n)^2
  value <- mu+noise*dev*N/sqrt(wt)
  g <- data.frame(Block=ld$Block,Index=u,A1="A",A2="G",N=N,Z=sqrt(pmax(value,.01)))
  list(ld=ld,g=g,A=A,L=L,Q=Q,N=N,b=b,tau=tau,gamma=gamma,wt=wt,mu=mu)
}
