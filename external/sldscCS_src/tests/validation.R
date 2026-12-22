library(sldscCS)
source(system.file("synthetic.R",package="sldscCS"))
close_to <- function(label,x,y,tol=1e-7) {
  e <- max(abs(as.numeric(x)-as.numeric(y)))
  cat(sprintf("%-44s %.4g\n",label,e))
  if (length(x)!=length(y) || !is.finite(e) || e>tol) stop(label)
}
reject <- function(x) stopifnot(inherits(try(force(x),silent=TRUE),"try-error"))
# Independent dense REML based on an n by n marginal covariance.
# The fixed effects and BLUP are computed by GLS and the cross covariance.
dense <- function(d,f,lambda=f$lambda,gamma=f$gamma,pr=f$Annotation_summary$E_inv_psi) {
  N <- d$g$N
  idx <- match(paste(d$g$Block,d$g$Index),paste(d$ld$Block,d$ld$Index))
  n <- length(N)
  F <- cbind(1/N,d$L[idx,1])
  X <- d$L[idx,-1,drop=FALSE]+gamma*d$Q[d$b[idx],,drop=FALSE]/N
  y <- d$g$Z^2/N
  varA <- colMeans(d$A^2)-colMeans(d$A)^2
  W <- 1/pmax(1,F[,2])/(1/N+tail(f$pilot_h2,1)*F[,2]/nrow(d$ld))^2
  G <- diag(1/(lambda*pr*varA),nrow=ncol(X))
  V <- diag(1/W)+X%*%G%*%t(X)
  cv <- chol(V)
  vi <- chol2inv(cv)
  vf <- vi%*%F
  fi <- solve(crossprod(F,vf))
  P <- vi-vf%*%fi%*%t(vf)
  a <- fi%*%crossprod(vf,y)
  u <- G%*%crossprod(X,P%*%y)
  sig <- drop(crossprod(y,P%*%y))/(n-2)
  logreml <- -.5*(2*sum(log(diag(cv)))+2*sum(log(diag(chol(crossprod(F,vf)))))+
                    (n-2)*(1+log(2*pi*sig)))
  pu <- sig*(G-G%*%crossprod(X,P%*%X)%*%G)
  Z <- cbind(F,X)
  bread <- solve(crossprod(Z,W*Z)+diag(c(0,0,lambda*pr*varA)))
  scores <- rowsum(Z*drop(W*(y-Z%*%c(a,u))),d$b[idx])
  sand <- bread%*%crossprod(scores)%*%bread
  list(coef=c(a,u),sig=sig,post=pu,vcov=sand,logreml=logreml)
}
d <- synth(B=14L,m=7L,p=3L)
f <- ldsc_strat_cs(d$g,d$ld,n_reweight=0)
stopifnot(f$converged)
r <- dense(d,f)
close_to("dense GLS / BLUP",f$Parameter_summary$Estimate,r$coef)
close_to("dense REML",f$working_logREML,r$logreml,1e-6)
close_to("dense profile scale",f$sigma2,r$sig)
close_to("posterior variance, relative",f$post_cov[-(1:2),-(1:2)]/max(r$post),r$post/max(r$post),1e-6)
close_to("cluster sandwich", f$vcov,r$vcov)
close_to("profile ratio",f$lambda*f$Vg,f$sigma2)
close_to("centered block intercept",weighted.mean(f$Block_summary$Intercept,f$Block_summary$M_ref),
         f$Parameter_summary$Estimate[1])
close_to("per-SNP sum h2",sum(cbind(1,d$A)%*%r$coef[-1]),f$H2_summary$Estimate[1])
vhat <- drop(cbind(1,d$A)%*%r$coef[-1])
close_to("overlap-aware category h2",f$Annotation_summary$Category_h2, crossprod(d$A,vhat))
close_to("overlap-aware enrichment",f$Annotation_summary$Enrichment,
         drop(crossprod(d$A,vhat))/colSums(d$A)/mean(vhat))
# Independent optimizer of the dense likelihood, conditional on final CS moments.
eval_nll <- function(par) -dense(d,f,exp(par[1]),par[2]*mean(d$N))$logreml
o <- optim(c(log(f$lambda)+.4,f$gamma/mean(d$N)-.2),eval_nll,method="BFGS",
           control=list(reltol=1e-13,ndeps=c(1e-5,1e-6)))
close_to("optimized REML loss",o$value,-f$working_logREML,1e-6)
close_to("log(lambda), gamma/mean(N)",o$par,c(log(f$lambda),f$gamma/mean(d$N)),1e-4)
first <- f$history[1,]
r1 <- dense(d,f,first$lambda,first$gamma,rep(1,3))
close_to("Gaussian initialization",first$sigma2,r1$sig)
for (a in c(1,.75,1.4)) {
  ff <- ldsc_strat_cs(d$g,d$ld,n_reweight=0,control=list(a_cs=a,b_cs=.75,tol=2e-5))
  stopifnot(ff$converged)
  ac <- ff$Annotation_summary
  chi <- ac$Variance*(ff$Parameter_summary$Estimate[-(1:2)]^2+
          diag(ff$post_cov)[-(1:2)])/ff$Vg
  om <- 2*ac$E_delta
  z <- sqrt(chi*om)
  K <- function(h) besselK(z,abs(a-.5+h),expon.scaled=TRUE)
  close_to("GIG log E[psi^-1]",log(ac$E_inv_psi),log(sqrt(om/chi)*K(-1)/K(0)),2.1e-5)
  close_to("GIG E[psi]",ac$E_psi,sqrt(chi/om)*K(1)/K(0))
  close_to("Gamma log E[delta]",log(ac$E_delta),log((a+.75)/(1+ac$E_psi)),2.1e-5)
}
d2 <- d
d2$g <- d$g[-seq(1,nrow(d$g),by=4),]
r2 <- ldsc_strat_cs(d2$g,d$ld)
stopifnot(r2$converged)
close_to("full reference Q with missing SNPs",r2$Q,d$Q)
close_to("missing rows, unequal N, dense REML",r2$working_logREML,dense(d2,r2)$logreml,1e-6)
close_to("reference h2 after filtering",r2$H2_summary$Estimate[1],
         sum(cbind(1,d$A)%*%r2$Parameter_summary$Estimate[-1]))
set.seed(323)
ff <- ldsc_strat_cs(d2$g[sample(nrow(d2$g)),],d$ld[sample(nrow(d$ld)),],
                   control=list(chunk=3L))
close_to("shuffle/chunk invariance",r2$Parameter_summary$Estimate,ff$Parameter_summary$Estimate,1e-6)
close_to("gamma shuffle/chunk relative",r2$gamma/ff$gamma,1,1e-5)
# Check the boundary explicitly using residuals orthogonal to both designs.
g0 <- d$g
U <- cbind(1/d$N,d$L,d$Q[d$b,]/d$N)
res <- lm.wfit(U,rnorm(nrow(U)),w=d$wt)$residuals
g0$Z <- sqrt(1+d$N*.001*d$L[,1]+res*.005)
f0 <- suppressWarnings(ldsc_strat_cs(g0,d$ld,n_reweight=0))
stopifnot(f0$status=="zero_variance",is.na(f0$gamma),f0$Vg==0)
early <- suppressWarnings(ldsc_strat_cs(d$g,d$ld,control=list(max_iter=1L)))
stopifnot(!early$converged,early$status=="max_iter",early$iter==1)
reject(ldsc_strat_cs(rbind(d$g,d$g[1,]),d$ld))
reject(ldsc_strat_cs(d$g,rbind(d$ld,d$ld[2,])))
reject(ldsc_strat_cs(transform(d$g,A1="C"),d$ld))
reject(ldsc_strat_cs(d$g,transform(d$ld,A_cat1=0)))
reject(ldsc_strat_cs(d$g,d$ld,control=list(angle_grid=1)))
reject(ldsc_strat_cs(transform(d$g,Z=NA_real_),d$ld))
cat("All validation checks passed.\n")
# Refit a deletion from scratch and compare to compiled block subtraction.
fj <- ldsc_strat_cs(d$g,d$ld,n_reweight=0,jackknife=TRUE)
jj <- fj$jackknife
stopifnot(all(jj$status=="converged"))
fd <- suppressWarnings(ldsc_strat_cs(d$g[d$b!=2,],d$ld,n_reweight=0))
close_to("delete-block direct coefficients",fd$Parameter_summary$Estimate,jj$estimates[2,1:5])
close_to("delete-block gamma, relative",fd$gamma/jj$estimates[2,"gamma"],1,1e-5)
close_to("jackknife gamma SE",jj$se["gamma"],sd(jj$estimates[,"gamma"])*(nrow(jj$estimates)-1)/sqrt(nrow(jj$estimates)))
stopifnot(is.null(f$jackknife))
# Replicate a reweight pass with the legacy working mean and the full panel.
beta0 <- lm.wfit(cbind(1/d$N,d$L),d$g$Z^2/d$N,w=d$wt)$coefficients
fp <- ldsc_strat_cs(d$g,d$ld,n_reweight=1)
close_to("pilot weights", fp$pilot_h2[2],sum(cbind(1,d$A)%*%beta0[-1]))
# The extra free coupling must permit both signs.
dneg <- synth(ratio=-0.85)
fneg <- ldsc_strat_cs(dneg$g,dneg$ld,n_reweight=0)
stopifnot(fneg$converged, fneg$gamma<0)
ftr <- ldsc_strat_cs(rbind(transform(d$g,Z=ifelse(Index==1,-Z,Z)),
                             transform(d$g[1,],Block=-5)),d$ld,z_max=max(d$g$Z)-.0001,n_reweight=0)
stopifnot(ftr$n_truncated==1,ftr$qc["unmatched_gwas"]==1)
cat("Deletion, pilot, negative coupling and truncation passed.\n")
gp <- tempfile(fileext=".tsv.gz")
co <- gzfile(gp,open="wt")
write.table(d$g,file=co,sep="\t",row.names=FALSE,quote=FALSE)
close(co)
fgz <- ldsc_strat_cs(gp,d$ld,n_reweight=0)
unlink(gp)
close_to("gzip and table inputs",fgz$Parameter_summary$Estimate,f$Parameter_summary$Estimate,1e-6)
cat("All source-package validation checks passed.\n")
