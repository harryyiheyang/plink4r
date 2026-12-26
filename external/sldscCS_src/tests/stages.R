# The single steps give exactly what the full pipeline uses.
library(sldscCS)
source(system.file("synthetic.R",package="sldscCS"))
near <- function(x,y,tol=1e-10) stopifnot(length(x)==length(y),max(abs(as.numeric(x)-as.numeric(y)))<tol)
B <- 14L; d <- synth(B=B,m=7L,p=3L); g <- d$g; ld <- d$ld; path <- tempfile(); RR <- write_panels(d,path)
for (k in c(3,9)) { i <- which(d$b==k); g$Z[i] <- sqrt(g$Z[i]^2+2500*g$N[i]/mean(g$N)*RR[[k]][,4]^2) }
ca <- ldsc_cs_prepare(g,ld,path); s <- ca$stats; M <- nrow(ld); ss <- ldsc_cs_prepare_susie(g,ld,path)$stats

# Initial S-LDSC.
i0 <- ldsc_cs_initial(g,ld)
near(i0$coef*c(1,rep(M,length(i0$coef)-1L)),s$init_beta); near(i0$h2_path,s$init_h2); stopifnot(nrow(i0$expected)==M)
# Rows without a GWAS result keep their Block and Index.
i1 <- ldsc_cs_initial(g[-c(2,20),],ld); stopifnot(identical(paste(i1$expected$Block,i1$expected$Index),paste(ld$Block,ld$Index)[-c(2,20)]))

# Signals of every block, also with a missing SNP.
for (way in list(list(ldsc_cs_signals,s),list(ldsc_cs_signals_susie,ss))) for (k in seq_len(B)) {
  i <- which(d$b==k); sg <- way[[1]](g$Z[i],g$N[i],RR[[k]],i0$expected$Expected[i]); q <- length(sg$signals); w <- way[[2]]
  stopifnot(q==w$n_signals[k],sg$signals-1L==w$signal_index[k,seq_len(q)]); near(sg$share,w$signal_share[k,seq_len(q)],1e-5); near(sum(sg$share),1)
}
u <- c(1,3:7); sg <- ldsc_cs_signals(g$Z[i][u],g$N[i][u],RR[[B]],pos=u); stopifnot(sg$signals[1L]==u[which.max(abs(g$Z[i][u]))],length(sg$d)==7L)
stopifnot(inherits(try(ldsc_cs_signals(g$Z[i],g$N[i],RR[[B]],pos=7:1),silent=TRUE),"try-error"))

# Open blocks and residual scales at the fixed point of the fit.
ct <- list(max_open=.3,phi_sparsity=1); f <- ldsc_cs_refit(ca,ct); op <- ldsc_cs_open(ca,ct)
stopifnot(f$converged,identical(op$Open,f$Block_summary$Open),any(op$Open),!any(ldsc_cs_open(ca,list(max_open=0))$Open))
an <- f$Annotation_summary; P <- f$Parameter_summary$Estimate; b <- d$b; D <- numeric(M)
for (k in which(op$Open)) { i <- which(b==k); D[i] <- ldsc_cs_signals(g$Z[i],g$N[i],RR[[k]],i0$expected$Expected[i])$d }
w <- 1/(pmax(1,d$L[,1])*(1/g$N+i0$h2*d$L[,1]/M)^2)
e <- g$Z^2/g$N-P[1]/g$N-drop(d$L%*%P[-1])-D*f$Block_summary$Local_h2[b]
phi <- ldsc_cs_residual_scale(as.numeric(tapply(w*e^2,b,mean)),rep(7,B),f$sigma2,do.call(ldsc_cs_control,ct))
near(log(phi),log(f$Block_summary$Residual_scale),1e-3)
stopifnot(ldsc_cs_residual_scale(1:B,rep(7,B),1,list(phi_sparsity=0))==1)
unlink(path,recursive=TRUE); cat("Single-step interface checks passed.\n")
