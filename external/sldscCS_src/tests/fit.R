# Part 2, the S-LDSC-LMM: open blocks, joint solution, REML, residual scales, SEs, against dense algebra.
library(sldscCS)
source(system.file("synthetic.R",package="sldscCS"))
near <- function(x,y,tol=1e-6) { e <- max(abs(as.numeric(x)-as.numeric(y))); stopifnot(length(x)==length(y),is.finite(e),e<tol) }
B <- 14L; m <- 7L; p <- 3L; d <- synth(B=B,m=m,p=p); g <- d$g; ld <- d$ld; Mref <- nrow(ld)
path <- tempfile(); RR <- write_panels(d,path)
for (k in c(3,9,12)) { ix <- which(d$b==k); g$Z[ix] <- sqrt(g$Z[ix]^2+c(900,2500,1600)[match(k,c(3,9,12))]*g$N[ix]/mean(g$N)*RR[[k]][,4]^2) }
ix <- which(d$b==5); g$Z[ix] <- c(4.2,-.3,3.4,.2,4,-.3,2.5)   # misfit: large residual variance
ca <- ldsc_cs_prepare(g,ld,path,control=list(max_signals=1L)); unlink(path,recursive=TRUE)   # refits read no file
fit <- function(...) ldsc_cs_refit(ca,control=list(...))

# Open blocks follow the line and the cap.
z2 <- tapply(g$Z^2,d$b,max); line <- qchisq(5e-8,1,lower.tail=FALSE)*mean(ca$stats$lead_expected); pass <- which(z2>line)
f <- fit(max_open=.3,phi_sparsity=1); bs <- f$Block_summary
stopifnot(f$converged,length(pass)>=3,identical(which(bs$Open),unname(pass)),f$n_open==length(pass),all(bs$Local_h2[!bs$Open]==0))
f1 <- fit(); stopifnot(f1$converged,which(f1$Block_summary$Open)==which.max(z2),!any(fit(max_open=0)$Block_summary$Open))

# Joint solution.
O <- which(bs$Open); q <- length(O); D <- sapply(O,function(k) { i <- which(d$b==k); v <- numeric(Mref); v[i] <- RR[[k]][,which.max(abs(g$Z[i]))]^2; v })
X <- d$L[,-1]/Mref; F <- cbind(1/g$N,d$L[,1]/Mref,D); y <- g$Z^2/g$N; an <- f$Annotation_summary
wt <- 1/(pmax(1,d$L[,1])*(1/g$N+tail(f$init_h2,1)*d$L[,1]/Mref)^2); w <- wt/bs$Residual_scale[d$b]
Z <- cbind(F[,1:2],X,D); P <- c(0,0,f$lambda*an$Variance*an$E_inv_psi,rep(0,q))
H <- crossprod(Z,Z*w)+diag(P); s <- 1/sqrt(diag(H)); inv <- chol2inv(chol(H*outer(s,s)))*outer(s,s); bh <- drop(inv%*%crossprod(Z,w*y))
units <- c(1,rep(1/Mref,p+1)); G <- 1:(p+2)
near((bh[G]*units-f$Parameter_summary$Estimate)/f$Parameter_summary$SE,rep(0,p+2),1e-4); near(bh[-G]/bs$Local_h2[O],rep(1,q))
# REML: value, scale and optimum.
reml <- function(loglam) { V <- diag(1/w)+X%*%diag(1/(exp(loglam)*an$Variance*an$E_inv_psi))%*%t(X); cv <- chol(V); vi <- chol2inv(cv); vf <- vi%*%F
  K <- crossprod(F,vf); r <- drop(vi%*%y-vf%*%solve(K,crossprod(vf,y))); df <- Mref-ncol(F); sg <- sum(y*r)/df
  c(-.5*(2*sum(log(diag(cv)))+determinant(K)$modulus+df*(1+log(2*pi*sg))),sg) }
o <- optimize(function(x) -reml(x)[1],log(f$lambda)+c(-2,2),tol=1e-10); ref <- reml(log(f$lambda))
near(ref[1],f$working_logREML,1e-3); near(ref[2],f$sigma2); near(-o$objective,f$working_logREML,1e-3); near(o$minimum,log(f$lambda),1e-3); near(f$lambda*f$Vg,f$sigma2,1e-12)
# Fixed point: gamma-gamma moments and block residual scales (direct integration).
near(log(an$E_delta),log(1.5/(1+an$E_psi)),3e-5)
t <- as.numeric(tapply(wt*drop(y-Z%*%bh)^2,d$b,mean))/f$sigma2; k <- (B-1)^2
h <- uniroot(function(h) trigamma(h)-mad(log(t))^2,c(.01,1e4),tol=1e-12)$root
ig <- function(t,num) integrate(function(l) sapply(l,function(l) { u <- exp(l); al <- 1+k*u; be <- k*u
  exp(l-1.5*log1p(u)+al*log(be)+lgamma(al+h)-lgamma(al)-(al+h)*log(be+h*t)+h*log(h*max(t,1)))*(if (num) (al+h)/(be+h*t) else 1) }),-18,12,subdivisions=5000,rel.tol=1e-9)$value
near(log(bs$Residual_scale),-log(sapply(t,ig,TRUE)/sapply(t,ig,FALSE)),1e-3); stopifnot(which.max(bs$Residual_scale)==5,bs$Residual_scale[5]>3)

# Heritability and enrichment are sums over SNPs.
v <- drop(cbind(1,d$A)%*%(bh[2:(p+2)]/Mref)); lead <- (O-1)*m+1+bs$Lead_index[O]; v[lead] <- v[lead]+bh[-G]
near(sum(v)/f$total_h2,1,1e-5); near(f$background_h2+f$local_h2,f$total_h2); near(sum(f$H2_summary$Estimate[-(1:2)]),f$total_h2)
near(crossprod(d$A,v)/f$total_h2,an$Category_h2/f$total_h2,1e-5); near(crossprod(d$A,v)/colSums(d$A)/mean(v),an$Enrichment,1e-5)
# Standard errors: CR0 sandwich of the coefficients and the variance identities.
sc <- rowsum(Z*w*drop(y-Z%*%bh),d$b); vc <- (inv%*%crossprod(sc)%*%inv)[G,G]*outer(units,units); se <- sqrt(diag(vc)); near((f$vcov-vc)/outer(se,se),rep(0,(p+2)^2),1e-3)
dc <- f$se_decomposition; h2 <- f$H2_summary
near(dc$var_total,dc$var_background+dc$var_local+2*dc$cov_background_local,1e-10); near(dc$var_total,dc$total_cr0+dc$total_noncentral+dc$total_central,1e-10)
near(sqrt(c(dc$var_total,dc$var_background,dc$var_local)),h2$SE[match(c("Total","Background","Block_deviation"),h2$Category)],1e-10)

off <- fit(max_open=.3,phi_sparsity=0); stopifnot(off$converged,all(off$Block_summary$Residual_scale==1),off$n_open==f$n_open)

# Stopping rule: at least min_iter sweeps, then both changes below their tolerance.
ctl <- ldsc_cs_control(); stopifnot(ctl$min_iter==30L,ctl$tol==1e-5,ctl$tol_local==1e-5); hs <- f$history
stopifnot(which(seq_len(nrow(hs))>=30 & hs$outer_change<1e-5 & hs$local_change<1e-5)[1]==f$iter,fit(tol=10,tol_local=10)$iter==30L)
stopifnot(inherits(try(fit(max_iter=10L),silent=TRUE),"try-error"),inherits(try(fit(phi_sparsity=B),silent=TRUE),"try-error"))
stopifnot(!suppressWarnings(fit(min_iter=1L,max_iter=2L))$converged)
for (a in c(.75,1.4)) stopifnot(fit(a_cs=a,b_cs=.75)$converged)
cat("Open-block, joint-solution, REML, residual-scale and SE checks passed.\n")
