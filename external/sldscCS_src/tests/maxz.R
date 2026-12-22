library(sldscCS)
source(system.file("synthetic.R",package="sldscCS"))
B<-14L;m<-7L;p<-3L;d<-synth(B=B,m=m,p=p)
g<-d$g; ld<-d$ld;n<-nrow(ld)
path<-tempfile();dir.create(path)
write_panel<-function(file,R,kind){
  e<-eigen(R,symmetric=TRUE)
  U<-e$vectors;lam<-e$values
  con<-file(file,"wb");on.exit(close(con))
  writeBin(as.integer(dim(U)),con,size=4)
  bytes<-if(kind==0)8L else 4L
  writeBin(sum(lam),con,size=bytes)
  writeBin(1.0,con,size=4)
  writeBin(lam,con,size=bytes)
  if(kind==2){
    writeBin(as.double(U),con,size=4)
  }else{
    scale<-apply(abs(U),2,max)/32760
    q<-round(sweep(U,2,scale,"/"))
    writeBin(scale,con,size=4)
    writeBin(as.integer(q),con,size=2)
  }
}
# Baseline LD at the edge = sum(rho^(2*i)) for these synthetic blocks.
DD<-matrix(0,n,B)
for(b in seq_len(B)){
 ix<-which(d$b==b)
 rho<-uniroot(function(x)sum(x^(2*(0:(m-1))))-ld$L2[ix[1]],c(.01,.99),tol=1e-13)$root
 R<-toeplitz(rho^(0:(m-1)))
 write_panel(file.path(path,paste0("block",10*b,".eigen.bin")),R,2)
 j<-which.max(abs(g$Z[ix]))
 g$Z[ix[j]]<--g$Z[ix[j]]
 DD[ix,b]<-R[,j]^2
}
cache<-ldsc_cs_prepare(g,ld,path,n_reweight=0)
fit<-ldsc_cs_refit(cache,sparsity=1)
print(fit$status)
stopifnot(fit$converged)
check_near<-function(x,y,tol=1e-6){
 er<-max(abs(x-y))
 stopifnot(length(x)==length(y),is.finite(er),er<tol)
}
shuffled<-ldsc_strat_cs(g[sample(n),],ld[sample(n),],n_reweight=0,ld_dir=path,sparsity=1)
check_near(fit$Parameter_summary$Estimate,shuffled$Parameter_summary$Estimate)
check_near(fit$Block_summary$Local_h2,shuffled$Block_summary$Local_h2)
f<-fit
# Build the dense unprofiled mixed-model equations at the fitted precisions.
Z<-cbind(1/g$N,d$L[,1],d$L[,-1]+fit$gamma*d$Q[d$b,]/g$N,DD)
s<-colSums(DD^2*d$wt)
P<-c(0,0,f$lambda*f$Annotation_summary$Variance*f$Annotation_summary$E_inv_psi,
      s*f$Block_summary$E_inv_psi/f$kappa^2)
H<-crossprod(Z,Z*d$wt)+diag(P)
sc<-1/sqrt(diag(H))
inv<-chol2inv(chol(H*outer(sc,sc)))*outer(sc,sc)
y<-g$Z^2/g$N
bhat<-drop(inv%*%crossprod(Z,d$wt*y))
check_near(bhat,c(f$Parameter_summary$Estimate,f$Block_summary$Local_h2))
check_near(sqrt(diag(inv)*f$sigma2),c(f$Parameter_summary$Posterior_SD,f$Block_summary$Local_posterior_SD))
v<-drop(cbind(1,d$A)%*%bhat[2:(p+2)])
lead<-seq(0,by=m,length.out=B)+1+f$Block_summary$Lead_index
v[lead]<-v[lead]+tail(bhat,B)
check_near(sum(v),f$total_h2)
check_near(sum(f$H2_summary$Estimate[-1]),f$total_h2)
check_near(crossprod(d$A,v),f$Annotation_summary$Category_h2)
check_near(crossprod(d$A,v)/colSums(d$A)/mean(v),f$Annotation_summary$Enrichment)
# Independent n x n marginal covariance check includes block determinant.
D<-Z[,-(1:2)]
V<-diag(1/d$wt)+tcrossprod(sweep(D,2,sqrt(P[-(1:2)]),"/"))
L<-chol(V);F<-Z[,1:2]
T<-crossprod(F,chol2inv(L)%*%F)
ll<- -sum(log(diag(L)))-sum(log(diag(chol(T))))-(n-2)*(1+log(2*pi*f$sigma2))/2
check_near(ll,fit$working_logREML,1e-5)
# Conventional deletion keeps sparsity odds fixed for the remaining blocks.
outside<-suppressWarnings(ldsc_strat_cs(g[d$b!=2,],ld,n_reweight=0,ld_dir=path,sparsity=(B-1)/B))
# Missing regression rows, variable N, tied absolute values, selection before cap.
gg<-g[-1,];gg$Z[2:3]<-c(-80,80)
ca<-ldsc_cs_prepare(gg,ld,path,n_reweight=0,z_max=3)
stopifnot(ca$stats$lead[1]==2L,ca$stats$absZ[1]==80,ca$stats$truncated==2)
reject<-function(expr)stopifnot(inherits(try(force(expr),silent=TRUE),"try-error"))
reject(ldsc_cs_refit(cache,sparsity=B))
reject(ldsc_cs_refit(cache,control=list(weight_intercept=2)))
reject(ldsc_cs_prepare(g,transform(ld,Index=Index+1),path))
reject(ldsc_cs_prepare(g,ld,path,thresh=2))
file<-tempfile();saveRDS(cache,file)
unlink(path,recursive=TRUE)
jk<-ldsc_cs_refit(readRDS(file),sparsity=1,jackknife=TRUE)
stopifnot(jk$converged,jk$jackknife$status[2]=="converged",outside$converged)
check_near(jk$jackknife$estimates[2,1:(p+2)],outside$Parameter_summary$Estimate)
check_near(jk$jackknife$estimates[2,"h2"],outside$total_h2)
check_near(jk$jackknife$estimates[2,paste0("Enrichment_cat",1:p)],outside$Annotation_summary$Enrichment)
unlink(file)
cat("Max-|Z| dense, cache, deletion and input checks passed.\n")
# 0.2.1: fixed gamma shares the kernel; the dense normal equations with
# gamma = 0 reproduce the fit. SE decomposition identities hold exactly.
cache<-ldsc_cs_prepare(g,ld,path<-{p2<-tempfile();dir.create(p2);for(b in seq_len(B)){ix<-which(d$b==b);
  rho<-uniroot(function(x)sum(x^(2*(0:(m-1))))-ld$L2[ix[1]],c(.01,.99),tol=1e-13)$root
  write_panel(file.path(p2,paste0("block",10*b,".eigen.bin")),toeplitz(rho^(0:(m-1))),2)};p2},n_reweight=0)
f0<-ldsc_cs_refit(cache,sparsity=1,gamma_fixed=0)
stopifnot(f0$converged,identical(f0$gamma,0),identical(f0$gamma_fixed,0),is.null(fit$gamma_fixed))
Z0<-cbind(1/g$N,d$L[,1],d$L[,-1],DD)
P0<-c(0,0,f0$lambda*f0$Annotation_summary$Variance*f0$Annotation_summary$E_inv_psi,
      s*f0$Block_summary$E_inv_psi/f0$kappa^2)
H0<-crossprod(Z0,Z0*d$wt)+diag(P0);sc0<-1/sqrt(diag(H0))
inv0<-chol2inv(chol(H0*outer(sc0,sc0)))*outer(sc0,sc0)
check_near(drop(inv0%*%crossprod(Z0,d$wt*y)),c(f0$Parameter_summary$Estimate,f0$Block_summary$Local_h2))
stopifnot(abs(fit$gamma)>1e-8, max(abs(f0$history$gamma))==0)
for (ff in list(fit,f0)) {
  dc<-ff$se_decomposition
  check_near(dc$var_total,dc$var_background+dc$var_local+2*dc$cov_background_local,1e-10)
  check_near(dc$var_local,dc$var_u_self+dc$var_u_correction-2*dc$cov_u_correction,1e-10)
  check_near(sqrt(dc$var_total),ff$H2_summary$SE[1],1e-10)
  check_near(sum(dc$influence_total^2,na.rm=TRUE),dc$var_total,1e-10)
  check_near(dc$var_u_centered,sum(((1-ff$Block_summary$Fraction)*ff$Block_summary$Local_h2)^2,na.rm=TRUE),1e-12)
  stopifnot(dc$var_u_conditional_model>0)
}
# Old rule (all local scales) still available and agrees on the point estimates.
fold<-ldsc_cs_refit(cache,sparsity=1,control=list(local_convergence=TRUE,max_iter=1000L))
stopifnot(fold$converged, fold$iter>=fit$iter)
check_near(fold$total_h2,fit$total_h2,1e-4)
check_near(fold$Parameter_summary$Estimate,fit$Parameter_summary$Estimate,1e-4)
reject(ldsc_cs_refit(cache,sparsity=1,gamma_fixed=NA))
reject(ldsc_cs_refit(cache,sparsity=1,gamma_fixed=1e9))
unlink(p2,recursive=TRUE)
g0<-ldsc_strat_cs(g,ld,n_reweight=0,gamma_fixed=0)
stopifnot(g0$converged,identical(g0$gamma,0))
cat("0.2.1 fixed-gamma, SE decomposition and convergence-rule checks passed.\n")
