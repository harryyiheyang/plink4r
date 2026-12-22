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
fit<-ldsc_cs_refit(cache,sparsity=1,control=list(max_pass=1L))   # one residual variance; the full model is checked below
stopifnot(fit$converged, fit$timing$refit<1)
check_near<-function(x,y,tol=1e-6){ er<-max(abs(x-y)); stopifnot(length(x)==length(y),is.finite(er),er<tol) }
shuffled<-ldsc_strat_cs(g[sample(n),],ld[sample(n),],n_reweight=0,ld_dir=path,sparsity=1,control=list(max_pass=1L))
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
outside<-suppressWarnings(ldsc_strat_cs(g[d$b!=2,],ld,n_reweight=0,ld_dir=path,sparsity=(B-1)/B,control=list(max_pass=1L)))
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
jk<-ldsc_cs_refit(readRDS(file),sparsity=1,jackknife=TRUE,control=list(max_pass=1L))
stopifnot(jk$converged,jk$jackknife$status[2]=="converged",outside$converged)
check_near(jk$jackknife$estimates[2,1:(p+2)],outside$Parameter_summary$Estimate)
check_near(jk$jackknife$estimates[2,"h2"],outside$total_h2)
check_near(jk$jackknife$estimates[2,paste0("Enrichment_cat",1:p)],outside$Annotation_summary$Enrichment)
unlink(file)
# Stopping rule: at least min_iter sweeps, then outer and inner changes both below tolerance.
path2<-tempfile(); invisible(make_panel(path2))
ctl<-ldsc_cs_control(); stopifnot(ctl$min_iter==30L,ctl$tol==1e-5,ctl$tol_local==1e-5)
fs<-ldsc_strat_cs(g,ld,n_reweight=0,ld_dir=path2,sparsity=1,control=list(max_pass=1L)); hs<-fs$history
ok<-seq_len(nrow(hs))>=30L & hs$outer_change<1e-5 & hs$local_change<1e-5
stopifnot(fs$converged,which(ok)[1]==fs$iter)
stopifnot(ldsc_strat_cs(g,ld,ld_dir=path2,control=list(tol=1,tol_local=1))$iter==30L)
reject(ldsc_strat_cs(g,ld,ld_dir=path2,control=list(max_iter=10L)))
# Numerical equivalence with 0.2.1 at gamma = 0 (reference values saved by tests/ref_021.R when available).
ref<-Sys.getenv("SLDSCCS_REF021")
if (nzchar(ref) && file.exists(ref)) {
  r0<-readRDS(ref)   # 0.2.1, gamma_fixed = 0, tol = 1e-9
  f9<-ldsc_strat_cs(g,ld,n_reweight=0,ld_dir=path2,sparsity=1,control=list(tol=1e-9,tol_local=1e-9,max_pass=1L))
  check_near(r0$coef,f9$Parameter_summary$Estimate,1e-9)
  check_near(r0$u,f9$Block_summary$Local_h2,1e-9)
  check_near(r0$h2,f9$total_h2,1e-9)
  check_near(r0$Vg*Mref^2,f9$Vg,1e-7*f9$Vg); check_near(r0$lambda/Mref^2,f9$lambda,1e-7*f9$lambda)
  check_near(r0$enrich,f9$Annotation_summary$Enrichment,1e-7)
  cat("0.2.1 (gamma = 0) equivalence passed.\n")
}
# Block residual scales and starts: one block with a large misfit, one clear locus.
g3<-g; ix<-which(d$b==5); g3$Z[ix]<-c(60,-3,55,2,58,-1,40); jx<-which(d$b==9); g3$Z[jx]<-sqrt(g3$Z[jx]^2+2500*DD[jx,9])
D3<-matrix(0,n,B); for(b in 1:B){ i3<-which(d$b==b); D3[i3,b]<-pan$RR[[b]][,which.max(abs(g3$Z[i3]))]^2 }
c3<-ldsc_cs_prepare(g3,ld,path2,n_reweight=0,control=list(max_signals=1L)); f3<-ldsc_cs_refit(c3,sparsity=1,control=list(tol_pass=1e-6)); bs<-f3$Block_summary
print(data.frame(scale=round(bs$Residual_scale,3),start=bs$Open_start,fraction=round(bs$Fraction,4))); cat("passes",f3$passes,f3$status,"\n")
stopifnot(f3$converged,which.max(bs$Residual_scale)==5,all(bs$Residual_scale>=1),sum(bs$Open_start)<=13)
w3<-d$wt/bs$Residual_scale[d$b]; y3<-g3$Z^2/g3$N; X3<-cbind(1/g3$N,d$L[,1]/Mref,d$L[,-1]/Mref,D3); s3<-colSums(D3^2*w3)
P3<-c(0,0,f3$lambda*f3$Annotation_summary$Variance*f3$Annotation_summary$E_inv_psi,s3*(1/bs$Fraction-1))
H3<-crossprod(X3,X3*w3)+diag(P3); q3<-1/sqrt(diag(H3)); b3<-drop((chol2inv(chol(H3*outer(q3,q3)))*outer(q3,q3))%*%crossprod(X3,w3*y3))
check_near(b3[1:(p+2)]*c(1,rep(1/Mref,p+1)),f3$Parameter_summary$Estimate); check_near(tail(b3,B)/max(abs(b3)),bs$Local_h2/max(abs(b3)))
# Residual scales against a direct integral of the CS posterior mean at the fitted residuals.
rb<-as.numeric(tapply(d$wt*(y3-drop(X3%*%b3))^2,d$b,mean)); x3<-log(rb)-median(log(rb)); mad3<-mad(x3); k3<-f3$kappa^2
fr3<-sapply(x3/mad3,function(z){ h<-function(l,num){ v<-1+k3*exp(l); exp(l-1.5*log1p(exp(l))-.5*log(v)-.5*z^2/v)*(if(num) k3*exp(l)/v else 1) }
  integrate(h,-15,40,num=TRUE,subdivisions=5000,rel.tol=1e-8)$value/integrate(h,-15,40,num=FALSE,subdivisions=5000,rel.tol=1e-8)$value })
check_near(log(bs$Residual_scale),pmax(0,x3)*fr3,5e-3)
# Several signals in a block: selection by conditional |Z| and the joint LD shape, against dense formulas.
g4<-g; g4$N<-g$N*rep(c(1,1.2,.9,1,1.1,1,.8),B); b<-4L; ix<-which(d$b==b); R4<-pan$RR[[b]]
g4$Z[ix]<-sqrt(g4$N[ix])*drop(R4[,c(2,6)]%*%(c(90,-60)/sqrt(mean(g4$N[ix]))))+rep(c(.3,-.4),length.out=m)
# SNP 3 has no marginal signal although the panel LD predicts one: it must not be chosen.
g4$Z[ix[3]]<-.2
cut4<-qchisq(5e-8,1,lower.tail=FALSE)
dense<-function(z,N,R,x,E,marginal=TRUE,sign=TRUE){ joint<-function(S) solve(R[S,S,drop=FALSE],z[S]/sqrt(N[S])); S<-which.max(abs(z)); repeat{
  A<-R[S,S,drop=FALSE]; b0<-joint(S); f<-drop(R[,S,drop=FALSE]%*%b0); h<-sum(b0*drop(A%*%b0)); ans<-list(S=S,r=f/sqrt(h),share=b0*drop(A%*%b0)/h)
  v<-1-rowSums((R[,S,drop=FALSE]%*%solve(A))*R[,S,drop=FALSE]); t2<-(z-sqrt(N)*f)^2/v/E; ok<-v>=.1 & t2>cut4 & (!marginal | z^2/E>cut4)
  if(sign) for(j in which(ok)) ok[j]<-all(joint(c(S,j))*z[c(S,j)]>0)
  if(length(S)>=x || !any(ok)) return(ans); S<-c(S,which.max(ifelse(ok,t2,0))) } }
# The quick S-LDSC background: capped response, ridge on the annotations only.
back<-function(g,h){ z2<-pmin(g$Z^2,30); X<-cbind(1/g$N,d$L[,1]/Mref,d$L[,-1]/Mref); w<-1/(pmax(1,d$L[,1])*(1/g$N+h*d$L[,1]/Mref)^2)
  G<-crossprod(X,X*w); v<-colMeans(d$A^2)-colMeans(d$A)^2; dv<-diag(G)[-(1:2)]; H<-G+diag(c(0,0,.5*median(dv/v)*v)); s<-1/sqrt(diag(H))
  drop((solve(H*outer(s,s))*outer(s,s))%*%crossprod(X,w*z2/g$N)) }
for(x in 1:3){ c4<-ldsc_cs_prepare(g4,ld,path2,n_reweight=0,control=list(max_signals=x)); bk<-back(g4,.1); check_near(c4$stats$background/max(abs(bk)),bk/max(abs(bk)),1e-6); E4<-pmax(1,bk[1]+g4$N[ix]*drop(d$L[ix,]%*%bk[-1])/Mref); q4<-dense(g4$Z[ix],g4$N[ix],R4,x,E4)
  stopifnot(c4$stats$n_signals[b]==length(q4$S),identical(as.numeric(na.omit(c4$stats$signal_index[b,])),q4$S-1))
  check_near(na.omit(c4$stats$signal_share[b,]),q4$share,1e-5); check_near(c4$stats$load[b,],colSums(q4$share*d$A[ix[q4$S],,drop=FALSE]),1e-5)
  w4<-with(list(l=pmax(1,d$L[ix,1]),N=g4$N[ix]),1/(l*(1/N+c4$stats$pilot_h2*d$L[ix,1]/Mref)^2)); k4<-p+3; G4<-unpack(c4$stats$gram[b,],p+4)
  check_near(G4[k4,k4]/sum(w4*q4$r^4),1,1e-5); check_near(G4[k4,p+4]/sum(w4*q4$r^2*g4$Z[ix]^2/g4$N[ix]),1,1e-5) }
stopifnot(length(q4$S)>=2,!3%in%q4$S,3%in%dense(g4$Z[ix],g4$N[ix],R4,3,E4,marginal=FALSE,sign=FALSE)$S)
# A SNP that passes marginally while its joint effect opposes its marginal Z must not be chosen either.
g5<-g4; g5$Z[ix]<-sqrt(g5$N[ix])*R4[,2]*150/sqrt(mean(g5$N[ix])); k5<-order(-abs(R4[,2]))[2]; g5$Z[ix[k5]]<-.45*g5$Z[ix[k5]]
c5<-ldsc_cs_prepare(g5,ld,path2,n_reweight=2); bk<-c5$stats$background; E5<-pmax(1,bk[1]+g5$N[ix]*drop(d$L[ix,]%*%bk[-1])/Mref)
q5<-dense(g5$Z[ix],g5$N[ix],R4,3,E5); stopifnot(identical(as.numeric(na.omit(c5$stats$signal_index[b,])),q5$S-1),!k5%in%q5$S,k5%in%dense(g5$Z[ix],g5$N[ix],R4,3,E5,sign=FALSE)$S)
stopifnot(all(na.omit(c(c5$stats$signal_share))>0),all(na.omit(c(c4$stats$signal_share))>0))
reject(ldsc_cs_refit(c4,control=list(max_signals=1L)))
unlink(path2,recursive=TRUE)
cat("Local-path dense, SE-statistic, cache, deletion and thread checks passed.\n")
