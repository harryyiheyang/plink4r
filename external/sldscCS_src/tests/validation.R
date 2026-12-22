# Global path (no ld_dir): dense GLS / BLUP / REML / CR0 reference in R.
library(sldscCS)
source(system.file("synthetic.R",package="sldscCS"))
close_to <- function(label,x,y,tol=1e-7) {
  e <- max(abs(as.numeric(x)-as.numeric(y)))
  cat(sprintf("%-44s %.4g\n",label,e))
  if (length(x)!=length(y) || !is.finite(e) || e>tol) stop(label)
}
reject <- function(x) stopifnot(inherits(try(force(x),silent=TRUE),"try-error"))
dense <- function(d,f,lambda=f$lambda,pr=f$Annotation_summary$E_inv_psi) {
  N <- d$g$N; Mref <- nrow(d$ld)
  idx <- match(paste(d$g$Block,d$g$Index),paste(d$ld$Block,d$ld$Index))
  n <- length(N)
  F <- cbind(1/N,d$L[idx,1]/Mref)
  X <- d$L[idx,-1,drop=FALSE]/Mref
  y <- d$g$Z^2/N
  varA <- colMeans(d$A^2)-colMeans(d$A)^2
  W <- 1/pmax(1,d$L[idx,1])/(1/N+tail(f$pilot_h2,1)*d$L[idx,1]/Mref)^2
  G <- diag(1/(lambda*pr*varA),nrow=ncol(X))
  V <- diag(1/W)+X%*%G%*%t(X)
  cv <- chol(V); vi <- chol2inv(cv); vf <- vi%*%F
  fi <- solve(crossprod(F,vf)); P <- vi-vf%*%fi%*%t(vf)
  a <- fi%*%crossprod(vf,y); u <- G%*%crossprod(X,P%*%y)
  sig <- drop(crossprod(y,P%*%y))/(n-2)
  logreml <- -.5*(2*sum(log(diag(cv)))+2*sum(log(diag(chol(crossprod(F,vf)))))+(n-2)*(1+log(2*pi*sig)))
  Z <- cbind(F,X)
  bread <- solve(crossprod(Z,W*Z)+diag(c(0,0,lambda*pr*varA)))
  scores <- rowsum(Z*drop(W*(y-Z%*%c(a,u))),d$b[idx])
  sand <- bread%*%crossprod(scores)%*%bread
  list(coef=c(a,u),sig=sig,vcov=sand,logreml=logreml,Mref=Mref)
}
d <- synth(B=14L,m=7L,p=3L)
f <- ldsc_strat_cs(d$g,d$ld,n_reweight=0)
stopifnot(f$converged)
r <- dense(d,f)
sc <- c(1,rep(1/r$Mref,4))
close_to("dense GLS / BLUP (original units)",f$Parameter_summary$Estimate,r$coef*sc)
close_to("dense REML",f$working_logREML,r$logreml,1e-6)
close_to("dense profile scale",f$sigma2,r$sig)
close_to("cluster sandwich (original units)",f$vcov,r$vcov*outer(sc,sc),1e-9)
close_to("profile ratio",f$lambda*f$Vg,f$sigma2)
close_to("per-SNP sum h2",sum(cbind(1,d$A)%*%(r$coef[-1]/r$Mref)),f$total_h2)
close_to("background = total without LD",f$background_h2,f$total_h2)
vhat <- drop(cbind(1,d$A)%*%(r$coef[-1]/r$Mref))
close_to("overlap-aware category h2",f$Annotation_summary$Category_h2, crossprod(d$A,vhat))
close_to("overlap-aware enrichment",f$Annotation_summary$Enrichment,drop(crossprod(d$A,vhat))/colSums(d$A)/mean(vhat))
eval_nll <- function(par) -dense(d,f,exp(par))$logreml
o <- optimize(eval_nll,log(f$lambda)+c(-2,2),tol=1e-10)
close_to("optimized REML loss",o$objective,-f$working_logREML,1e-6)
close_to("log(lambda)",o$minimum,log(f$lambda),1e-4)
for (a in c(1,.75,1.4)) {
  ff <- ldsc_strat_cs(d$g,d$ld,n_reweight=0,control=list(a_cs=a,b_cs=.75,tol=2e-5))
  stopifnot(ff$converged)
  ac <- ff$Annotation_summary
  chi <- ac$Variance*(ff$Parameter_summary$Estimate[-(1:2)]*r$Mref)^2/ff$Vg
  # posterior variance is not exported; check the moment identities with the prior chain only
  om <- 2*ac$E_delta
  close_to("Gamma log E[delta]",log(ac$E_delta),log((a+.75)/(1+ac$E_psi)),2.1e-5)
}
d2 <- d; d2$g <- d$g[-seq(1,nrow(d$g),by=4),]
r2 <- ldsc_strat_cs(d2$g,d$ld); stopifnot(r2$converged, r2$qc[["regression"]]==nrow(d2$g))
reject(ldsc_strat_cs(d$g,d$ld,control=list(gamma_limit=1)))
reject(ldsc_strat_cs(d$g,transform(d$ld,L2=NULL)))
gz <- tempfile(fileext=".tsv.gz"); con <- gzfile(gz,"w"); write.table(d$ld,con,sep="\t",quote=FALSE,row.names=FALSE); close(con)
fz <- ldsc_strat_cs(d$g,gz,n_reweight=0)
close_to("gzip and table inputs",fz$Parameter_summary$Estimate,f$Parameter_summary$Estimate,1e-9)
unlink(gz)
cat("Global-path validation checks passed.\n")
