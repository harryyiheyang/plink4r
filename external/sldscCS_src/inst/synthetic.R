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
# Toeplitz LD of block k, consistent with its LD score L2 = sum of r^2 at the first SNP.
block_ld <- function(d,k) {
  m <- sum(d$b==k); l2 <- d$L[which(d$b==k)[1],1]
  rho <- uniroot(function(x) sum(x^(2*(0:(m-1))))-l2,c(.01,.99),tol=1e-13)$root
  toeplitz(rho^(0:(m-1)))
}
# One eigen.bin file: kind 0 and 1 hold 16-bit vectors with 8 or 4 byte values, kind 2 floats.
write_panel <- function(file,R,kind=2) {
  e <- eigen(R,symmetric=TRUE); U <- e$vectors; lam <- e$values
  con <- file(file,"wb"); on.exit(close(con))
  bytes <- if (kind==0) 8L else 4L
  writeBin(as.integer(dim(U)),con,size=4)
  writeBin(sum(lam),con,size=bytes); writeBin(1.0,con,size=4); writeBin(lam,con,size=bytes)
  if (kind==2) writeBin(as.double(U),con,size=4) else {
    s <- apply(abs(U),2,max)/32760
    writeBin(s,con,size=4); writeBin(as.integer(round(sweep(U,2,s,"/"))),con,size=2)
  }
}
write_panels <- function(d,dir) {
  dir.create(dir); RR <- lapply(unique(d$b),function(k) block_ld(d,k))
  for (k in seq_along(RR)) write_panel(file.path(dir,paste0("block",10*k,".eigen.bin")),RR[[k]])
  RR
}
