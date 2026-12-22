# Repeated-GWAS simulation with LD, loci and random background effects.
# Z_b = sqrt(N) R_b beta_b + e_b,  e_b ~ N(0, a R_b);  background beta_j ~ N(0, v_j),
# L fixed-size loci at random SNPs of random blocks (effect size fixed, as in sim_blocks).
# Reports bias, empirical SD, root-mean estimated variance and 95% coverage.
suppressMessages(library(sldscCS))
args <- commandArgs(trailingOnly=TRUE)
reps <- if (length(args)) as.integer(args[1]) else 100L
loci_set <- if (length(args)>1) as.integer(strsplit(args[2],",")[[1]]) else c(0L,1L,3L,8L)
threads <- if (length(args)>2) as.integer(args[3]) else 2L
N <- if (length(args)>3) as.numeric(args[4]) else 20000
h2_bg <- if (length(args)>4) as.numeric(args[5]) else 0.10
fixed_bg <- length(args)>5 && args[6]=="fixed"   # background effects drawn once (then only GWAS noise varies)
set.seed(1)
B<-300L; m<-50L; p<-3L; n<-B*m; a_true<-1.05; h2_loci<-0.06
cat(sprintf("B %d  m %d  N %g  h2_bg %.3f  N*v_j ~ %.3f  background %s\n",B,m,N,h2_bg,N*h2_bg/n,if(fixed_bg)"fixed" else "random"))
b<-rep(1:B,each=m); u<-rep(0:(m-1),B)
A<-matrix(rbinom(n*p,1,rep(c(.3,.15,.5),each=n)),n,p)
rho<-runif(B,.3,.9)
RR<-lapply(1:B,function(k) toeplitz(rho[k]^(0:(m-1))))
L<-matrix(0,n,p+1)
for(k in 1:B){ idx<-((k-1)*m+1):(k*m); L[idx,]<-RR[[k]]^2%*%cbind(1,A[idx,]) }
ld<-data.frame(Block=10L*b,Index=u,L2=L[,1]); nm<-paste0("cat",1:p)
ld[paste0("A_",nm)]<-as.data.frame(A); ld[paste0("L2_",nm)]<-as.data.frame(L[,-1])
dir<-tempfile(); dir.create(dir)
FF<-vector("list",B)
for(k in 1:B){ e<-eigen(RR[[k]],symmetric=TRUE); U<-e$vectors; lam<-pmax(e$values,0)
  con<-file(file.path(dir,paste0("block",10*k,".eigen.bin")),"wb")
  writeBin(as.integer(c(m,m)),con,size=4); writeBin(sum(lam),con,size=4); writeBin(1.0,con,size=4)
  writeBin(lam,con,size=4); writeBin(as.double(U),con,size=4); close(con)
  FF[[k]]<-U%*%diag(sqrt(lam)) }
tau<-c(1,1.5,0.5,2.5)   # per-SNP variance multipliers: baseline + annotations (fold on top of baseline)
vj<-drop(cbind(1,A)%*%tau); vj<-vj/sum(vj)*h2_bg
beta0<-rnorm(n,0,sqrt(vj))
run<-function(Lc){
  out<-list()
  for(r in seq_len(reps)){
    beta<-if(fixed_bg) beta0 else rnorm(n,0,sqrt(vj))
    if(Lc>0){ kb<-sample(B,Lc); for(k in kb){ j<-(k-1)*m+sample(m,1); beta[j]<-beta[j]+sample(c(-1,1),1)*sqrt(h2_loci/Lc) } }
    Z<-numeric(n)
    for(k in 1:B){ idx<-((k-1)*m+1):(k*m); Z[idx]<-sqrt(N)*RR[[k]]%*%beta[idx]+sqrt(a_true)*FF[[k]]%*%rnorm(m) }
    g<-data.frame(Block=10L*b,Index=u,Z=Z,N=N)
    f<-ldsc_cs_refit(ldsc_cs_prepare(g,ld,dir,control=list(threads=threads)))
    truth_bg<-if(fixed_bg) sum(beta0^2) else sum(vj); truth_loc<-if(Lc>0) h2_loci else 0
    out[[r]]<-data.frame(tot=f$total_h2,bg=f$background_h2,loc=f$local_h2,
      se_tot=f$H2_summary$SE[1],se_bg=f$H2_summary$SE[2],se_loc=if(Lc>=0) f$H2_summary$SE[nrow(f$H2_summary)] else NA,
      cov=f$se_decomposition$cov_background_local,nc=f$se_decomposition$total_noncentral,ct=f$se_decomposition$total_central,cr0=f$se_decomposition$total_cr0,
      conv=f$converged,iter=f$iter,open=f$n_open,truth_tot=truth_bg+truth_loc,truth_bg=truth_bg,truth_loc=truth_loc,
      enr1=f$Annotation_summary$Enrichment[1],enr3=f$Annotation_summary$Enrichment[3])
  }
  do.call(rbind,out)
}
summ<-function(x,est,se,truth){ z<-(x[[est]]-x[[truth]])/x[[se]]
  sprintf("%-5s mean %.4f bias %+.4f sd %.4f rmse(SE) %.4f cover %.2f", est, mean(x[[est]]), mean(x[[est]]-x[[truth]]), sd(x[[est]]), sqrt(mean(x[[se]]^2)), mean(abs(z)<1.96)) }
for(Lc in loci_set){
  x<-run(Lc)
  cat(sprintf("\n== %d loci, %d reps, converged %d/%d, iter median %.0f, open blocks %.1f ==\n",Lc,reps,sum(x$conv),reps,median(x$iter),mean(x$open)))
  cat(summ(x,"tot","se_tot","truth_tot"),"\n"); cat(summ(x,"bg","se_bg","truth_bg"),"\n"); cat(summ(x,"loc","se_loc","truth_loc"),"\n")
  cat(sprintf("empirical cov(bg,loc) %.3g  mean estimated cov %.3g ; mean components cr0 %.3g nc %.3g ct %.3g\n",
      cov(x$bg,x$loc),mean(x$cov),mean(x$cr0),mean(x$nc),mean(x$ct)))
  cat(sprintf("enrichment cat1 %.2f (truth %.2f)  cat3 %.2f (truth %.2f)\n",mean(x$enr1),mean(vj[A[,1]==1])/mean(vj),mean(x$enr3),mean(vj[A[,3]==1])/mean(vj)))
}
