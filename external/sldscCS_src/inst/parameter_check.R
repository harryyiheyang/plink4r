# Reproduce the controlled sign-and-scale check. Each triplet uses common noise.
library(sldscCS)
source(system.file("synthetic.R",package="sldscCS"))
data.table::setDTthreads(1)
sweep_model <- function(seed,ratio,p=10,B=60,noise=.15) {
 d <- synth(seed=seed,B=B,p=p,ratio=ratio,noise=noise)
 f <- ldsc_strat_cs(d$g,d$ld)
 data.frame(seed=seed,true_ratio=ratio,est_ratio=f$gamma/mean(d$N),a=f$Parameter_summary$Estimate[1],h=f$H2_summary$Estimate[1],
  truth=sum(cbind(1,d$A)%*%d$tau), iter=f$iter, status=f$status,err=f$change,maxE=max(f$Annotation_summary$E_inv_psi))
}
out<-do.call(rbind,lapply(c(-.8,0,1.4),function(r) do.call(rbind,lapply(1:15,sweep_model,ratio=r))))
print(table(out$true_ratio,out$status))
print(aggregate(cbind(est_ratio,a,h,truth,iter)~true_ratio+status,out,mean))
