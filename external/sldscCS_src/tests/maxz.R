# Local path (ld_dir): dense normal equations, SE identities, cache/refit,
# deletion, thread consistency and numerical equivalence with 0.2.1 at gamma = 0.
library(sldscCS)
source(system.file("synthetic.R",package="sldscCS"))
B<-14L;m<-7L;p<-3L;d<-synth(B=B,m=m,p=p)
g<-d$g; ld<-d$ld;n<-nrow(ld)
write_panel<-function(file,R,kind){
  e<-eigen(R,symmetric=TRUE); U<-e$vectors;lam<-e$values
  con<-file(file,"wb");on.exit(close(con))
  writeBin(as.integer(dim(U)),con,size=4)
  bytes<-if(kind==0)8L else 4L
  writeBin(sum(lam),con,size=bytes); writeBin(1.0,con,size=4); writeBin(lam,con,size=bytes)
  if(kind==2){ writeBin(as.double(U),con,size=4) } else {
    scale<-apply(abs(U),2,max)/32760; q<-round(sweep(U,2,scale,"/"))
    writeBin(scale,con,size=4); writeBin(as.integer(q),con,size=2) }
}
make_panel<-function(dir){
  dir.create(dir); DD<-matrix(0,n,B); RR<-vector("list",B)
  for(b in seq_len(B)){
    ix<-which(d$b==b)
    rho<-uniroot(function(x)sum(x^(2*(0:(m-1))))-ld$L2[ix[1]],c(.01,.99),tol=1e-13)$root
    R<-toeplitz(rho^(0:(m-1))); RR[[b]]<-R
    write_panel(file.path(dir,paste0("block",10*b,".eigen.bin")),R,2)
    j<-which.max(abs(g$Z[ix])); DD[ix,b]<-R[,j]^2
  }
  list(DD=DD,RR=RR)
}
path<-tempfile(); pan<-make_panel(path); DD<-pan$DD
cache<-ldsc_cs_prepare(g,ld,path,n_reweight=0)
fit<-ldsc_cs_refit(cache,sparsity=1)
stopifnot(fit$converged, fit$timing$refit<1)
check_near<-function(x,y,tol=1e-6){ er<-max(abs(x-y)); stopifnot(length(x)==length(y),is.finite(er),er<tol) }
shuffled<-ldsc_strat_cs(g[sample(n),],ld[sample(n),],n_reweight=0,ld_dir=path,sparsity=1)
check_near(fit$Parameter_summary$Estimate,shuffled$Parameter_summary$Estimate)
check_near(fit$Block_summary$Local_h2,shuffled$Block_summary$Local_h2)
two<-ldsc_cs_prepare(g,ld,path,n_reweight=0,control=list(threads=2L))
check_near(two$stats$gram,cache$stats$gram,1e-12); check_near(two$stats$nc,cache$stats$nc,1e-12); check_near(two$stats$ct,cache$stats$ct,1e-12)
f<-fit; Mref<-n
# Dense mixed-model equations in the scaled parameterisation.
Z<-cbind(1/g$N,d$L[,1]/Mref,d$L[,-1]/Mref,DD)
s<-colSums(DD^2*d$wt)
P<-c(0,0,f$lambda*f$Annotation_summary$Variance*f$Annotation_summary$E_inv_psi, s*(1/f$Block_summary$Fraction-1)*f$kappa^2/f$kappa^2)
# Fraction = 1/(1+prec/kappa^2)  =>  prec = kappa^2 (1/Fraction - 1); penalty on u_b is prec * d'Wd / kappa^2
P[-(1:(p+2))]<-s*(1/f$Block_summary$Fraction-1)
H<-crossprod(Z,Z*d$wt)+diag(P); sc<-1/sqrt(diag(H))
inv<-chol2inv(chol(H*outer(sc,sc)))*outer(sc,sc)
y<-g$Z^2/g$N
bhat<-drop(inv%*%crossprod(Z,d$wt*y))
check_near(bhat[1:(p+2)]*c(1,rep(1/Mref,p+1)),f$Parameter_summary$Estimate)
check_near(tail(bhat,B),f$Block_summary$Local_h2)
v<-drop(cbind(1,d$A)%*%(bhat[2:(p+2)]/Mref))
lead<-seq(0,by=m,length.out=B)+1+f$Block_summary$Lead_index
v[lead]<-v[lead]+tail(bhat,B)
check_near(sum(v),f$total_h2); check_near(sum(f$H2_summary$Estimate[-(1:2)]),f$total_h2)
check_near(crossprod(d$A,v),f$Annotation_summary$Category_h2)
check_near(crossprod(d$A,v)/colSums(d$A)/mean(v),f$Annotation_summary$Enrichment)
# Reparameterisation: Vg and lambda are reported on the M-scale.
stopifnot(f$lambda*f$Vg==f$sigma2)
# SE identities.
dc<-f$se_decomposition
check_near(dc$var_total,dc$var_background+dc$var_local+2*dc$cov_background_local,1e-12)
check_near(dc$var_total,dc$total_cr0+dc$total_noncentral+dc$total_central,1e-12)
check_near(sqrt(dc$var_total),f$H2_summary$SE[1],1e-12)
check_near(sqrt(dc$var_background),f$H2_summary$SE[2],1e-12)
# NC and CT statistics against direct dense formulas, block 1.
b<-1; ix<-which(d$b==b); R<-pan$RR[[b]]; j<-which.max(abs(g$Z[ix])); r<-R[,j]
W<-d$wt[ix]; Nn<-g$N[ix]; X1<-cbind(1/Nn,d$L[ix,1]/Mref,d$L[ix,-1]/Mref,r^2)
Fm<-with(eigen(R,symmetric=TRUE),vectors%*%diag(sqrt(values)))
Gd<-t(Fm)%*%(X1*W*r/sqrt(Nn))
k1<-p+3; NCd<-crossprod(Gd)
unpack<-function(v,w){G<-matrix(0,w,w);t<-1;for(col in 1:w)for(row in 1:col){G[row,col]<-G[col,row]<-v[t];t<-t+1};G}
check_near(unpack(cache$stats$nc[b,],k1)/max(abs(NCd)),NCd/max(abs(NCd)),1e-6)
cc<-W*r^2/Nn; keep<-r^2>=0.01
check_near(cache$stats$ct[b]/sum(outer(cc[keep],cc[keep])*R[keep,keep]^2),1,1e-6)
# Deletion refit equals a fit on the reduced GWAS with the sparsity odds held.
outside<-suppressWarnings(ldsc_strat_cs(g[d$b!=2,],ld,n_reweight=0,ld_dir=path,sparsity=(B-1)/B))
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
# Stopping rule: at least min_iter sweeps, then outer and inner changes both below tolerance.
path2<-tempfile(); invisible(make_panel(path2))
ctl<-ldsc_cs_control(); stopifnot(ctl$min_iter==30L,ctl$tol==1e-5,ctl$tol_local==1e-5)
fs<-ldsc_strat_cs(g,ld,n_reweight=0,ld_dir=path2,sparsity=1); hs<-fs$history
ok<-seq_len(nrow(hs))>=30L & hs$outer_change<1e-5 & hs$local_change<1e-5
stopifnot(fs$converged,which(ok)[1]==fs$iter)
stopifnot(ldsc_strat_cs(g,ld,ld_dir=path2,control=list(tol=1,tol_local=1))$iter==30L)
reject(ldsc_strat_cs(g,ld,ld_dir=path2,control=list(max_iter=10L)))
# Numerical equivalence with 0.2.1 at gamma = 0 (reference values saved by tests/ref_021.R when available).
ref<-Sys.getenv("SLDSCCS_REF021")
if (nzchar(ref) && file.exists(ref)) {
  r0<-readRDS(ref)   # 0.2.1, gamma_fixed = 0, tol = 1e-9
  f9<-ldsc_strat_cs(g,ld,n_reweight=0,ld_dir=path2,sparsity=1,control=list(tol=1e-9,tol_local=1e-9))
  check_near(r0$coef,f9$Parameter_summary$Estimate,1e-9)
  check_near(r0$u,f9$Block_summary$Local_h2,1e-9)
  check_near(r0$h2,f9$total_h2,1e-9)
  check_near(r0$Vg*Mref^2,f9$Vg,1e-7*f9$Vg); check_near(r0$lambda/Mref^2,f9$lambda,1e-7*f9$lambda)
  check_near(r0$enrich,f9$Annotation_summary$Enrichment,1e-7)
  cat("0.2.1 (gamma = 0) equivalence passed.\n")
}
unlink(path2,recursive=TRUE)
cat("Local-path dense, SE-statistic, cache, deletion and thread checks passed.\n")
