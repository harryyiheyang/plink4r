# Part 1 and the cache: initial S-LDSC, signals, LD shapes, block statistics, inputs.
library(sldscCS)
source(system.file("synthetic.R",package="sldscCS"))
near <- function(x,y,tol=1e-6) { e <- max(abs(as.numeric(x)-as.numeric(y))); stopifnot(length(x)==length(y),is.finite(e),e<tol) }
reject <- function(x) stopifnot(inherits(try(force(x),silent=TRUE),"try-error"))
unpack <- function(v,w) { G <- matrix(0,w,w); G[upper.tri(G,TRUE)] <- v; G[lower.tri(G)] <- t(G)[lower.tri(G)]; G }
B <- 14L; m <- 7L; p <- 3L; d <- synth(B=B,m=m,p=p); g <- d$g; ld <- d$ld; Mref <- nrow(ld)
path <- tempfile(); RR <- write_panels(d,path)
varA <- colMeans(d$A^2)-colMeans(d$A)^2

# Initial S-LDSC against dense algebra.
init <- function(g,steps,h=.1,cap=50,lambda=.25) {
  X <- cbind(1/g$N,d$L/Mref); path <- h
  for (s in 0:steps) {
    w <- 1/(pmax(1,d$L[,1])*(1/g$N+h*d$L[,1]/Mref)^2)
    y <- pmin(g$Z^2,cap)/g$N
    G <- crossprod(X,X*w); H <- G+diag(c(0,0,lambda*median(diag(G)[-(1:2)]/varA)*varA)); q <- 1/sqrt(diag(H))
    b <- drop((solve(H*outer(q,q))*outer(q,q))%*%crossprod(X,w*y))
    e <- pmax(1,g$N*drop(X%*%b)); h <- max(0,sum(b[-1]*c(1,colMeans(d$A)))); path <- c(path,h)
  }
  list(b=b,E=e,h=h,path=path)
}
big <- g; for (k in c(3,9)) { ix <- which(d$b==k); big$Z[ix] <- sqrt(big$Z[ix]^2+900*RR[[k]][,4]^2) }
for (s in c(0,1,4)) { ca <- ldsc_cs_prepare(big,ld,path,n_reweight=s); r <- init(big,s)
  near(ca$stats$init_beta/max(abs(r$b)),r$b/max(abs(r$b)),1e-7); near(ca$stats$init_h2,r$path,1e-7)
  top <- tapply(seq_len(Mref),d$b,function(i) i[which.max(abs(big$Z[i]))]); near(ca$stats$lead_expected,r$E[top],1e-6) }

# Cached block statistics against direct formulas, block 1 with one signal.
one <- ldsc_cs_prepare(big,ld,path,control=list(max_signals=1L)); r <- init(big,1)
ix <- which(d$b==1); R <- RR[[1]]; j <- which.max(abs(big$Z[ix])); s <- R[,j]; N1 <- g$N[ix]
W <- 1/(pmax(1,d$L[ix,1])*(1/N1+r$h*d$L[ix,1]/Mref)^2); X1 <- cbind(1/N1,d$L[ix,]/Mref,s^2); k1 <- p+3
rows <- cbind(X1,big$Z[ix]^2/N1); Gd <- crossprod(rows,rows*W); near(unpack(one$stats$gram[1,],k1+1)/outer(diag(Gd)^.5+1e-100,diag(Gd)^.5+1e-100),Gd/outer(diag(Gd)^.5+1e-100,diag(Gd)^.5+1e-100))
Fm <- with(eigen(R,symmetric=TRUE),vectors%*%diag(sqrt(values))); NC <- crossprod(t(Fm)%*%(X1*W*s/sqrt(N1)))
near(unpack(one$stats$nc[1,],k1)/max(abs(NC)),NC/max(abs(NC)))
cc <- W*s^2/N1; keep <- s^2>=.01; near(one$stats$ct[1]/sum(outer(cc[keep],cc[keep])*R[keep,keep]^2),1)

# Several signals: selection and joint LD shape against dense formulas.
g4 <- g; g4$N <- g$N*rep(c(1,1.2,.9,1,1.1,1,.8),B); b <- 4L; ix <- which(d$b==b); R4 <- RR[[b]]
g4$Z[ix] <- sqrt(g4$N[ix])*drop(R4[,c(2,6)]%*%(c(90,-60)/sqrt(mean(g4$N[ix]))))+rep(c(.3,-.4),length.out=m)
g4$Z[ix[3]] <- .2   # no marginal signal although the panel LD predicts one: must not be chosen
cut4 <- qchisq(5e-8,1,lower.tail=FALSE)
cojo <- function(z,N,R,x,E,marginal=TRUE,sign=TRUE) {
  joint <- function(S) solve(R[S,S,drop=FALSE],z[S]/sqrt(N[S])); S <- which.max(abs(z))
  repeat {
    A <- R[S,S,drop=FALSE]; b0 <- joint(S); f <- drop(R[,S,drop=FALSE]%*%b0); h <- sum(b0*drop(A%*%b0))
    ans <- list(S=S,r=f/sqrt(h),share=b0*drop(A%*%b0)/h)
    v <- 1-rowSums((R[,S,drop=FALSE]%*%solve(A))*R[,S,drop=FALSE]); t2 <- (z-sqrt(N)*f)^2/v/E
    ok <- v>=.1 & t2>cut4 & (!marginal | z^2/E>cut4)
    if (sign) for (j in which(ok)) ok[j] <- all(joint(c(S,j))*z[c(S,j)]>0)
    if (length(S)>=x || !any(ok)) return(ans)
    S <- c(S,which.max(ifelse(ok,t2,0)))
  }
}
leads <- function(z,R,L,E,grid=exp(seq(0,log(1e5),length.out=25))) {   # SuSiE, dense
  mu <- fit <- W <- matrix(0,length(z),L); at <- rep(NA,L); k <- grid/(1+grid)
  for (it in 1:100) { old <- mu
    for (l in 1:L) { r <- z-rowSums(fit[,-l,drop=FALSE]); t <- r^2/E
      ev <- sapply(seq_along(grid),function(v) { x <- k[v]*t/2; max(x)+log(mean(exp(x-max(x))))-log1p(grid[v])/2 }); v <- which.max(ev)
      if (ev[v]<=0) { mu[,l] <- 0; at[l] <- NA } else { w <- exp(k[v]*(t-max(t))/2); mu[,l] <- k[v]*w/sum(w)*r; at[l] <- which.max(t) }
      W[,l] <- if (is.na(at[l])) 0 else w/sum(w); fit[,l] <- R%*%mu[,l] }
    if (max(abs(mu-old))<1e-3) break }
  for (l in which(!is.na(at))) { o <- order(-W[,l]); o <- o[seq_len(min(which(cumsum(W[o,l])>=.95)))]; if (min(abs(R[o,o]))<.5) at[l] <- NA }
  unique(at[!is.na(at)])
}
susie <- function(z,N,R,x,E,marginal=TRUE,sign=TRUE) {
  joint <- function(S) solve(R[S,S,drop=FALSE],z[S]/sqrt(N[S])); S <- NULL
  if (any(z^2/E>cut4)) for (j in { q <- leads(z,R,x,E); q[order(-(z^2/E)[q])] }) {
    if (marginal && z[j]^2/E[j]<=cut4) next
    if (length(S)) { if (R[j,j]-drop(R[j,S]%*%solve(R[S,S,drop=FALSE],R[S,j]))<.1) next; if (sign && any(joint(c(S,j))*z[c(S,j)]<=0)) next }
    S <- c(S,j)
  }
  if (!length(S)) S <- which.max(abs(z))
  b0 <- joint(S); f <- drop(R[,S,drop=FALSE]%*%b0); h <- sum(b0*f[S])
  list(S=S,r=if (length(S)==1) R[,S] else f/sqrt(h),share=b0*f[S]/h)
}
E4 <- init(g4,1); chosen <- function(ca,b) as.numeric(na.omit(ca$stats$signal_index[b,]))+1
# A SNP that passes marginally while its joint effect opposes its marginal Z is not chosen either.
g5 <- g4; g5$Z[ix] <- sqrt(g5$N[ix])*R4[,2]*150/sqrt(mean(g5$N[ix])); k5 <- order(-abs(R4[,2]))[2]; g5$Z[ix[k5]] <- .45*g5$Z[ix[k5]]
E5 <- init(g5,1)$E[ix]
for (way in list(list(ldsc_cs_prepare,cojo,"max_signals"),list(ldsc_cs_prepare_susie,susie,"susie_effects"))) {
  prepare <- way[[1]]; dense <- way[[2]]
  for (x in c(1,3,5)) {
    c4 <- prepare(g4,ld,path,control=setNames(list(x),way[[3]])); q4 <- dense(g4$Z[ix],g4$N[ix],R4,x,E4$E[ix])
    stopifnot(identical(chosen(c4,b),as.numeric(q4$S)),c4$stats$n_signals[b]==length(q4$S),ncol(c4$stats$signal_index)==x)
    near(na.omit(c4$stats$signal_share[b,]),q4$share,1e-5); near(c4$stats$load[b,],colSums(q4$share*d$A[ix[q4$S],,drop=FALSE]),1e-5)
    w4 <- 1/(pmax(1,d$L[ix,1])*(1/g4$N[ix]+E4$h*d$L[ix,1]/Mref)^2); G4 <- unpack(c4$stats$gram[b,],p+4)
    near(G4[k1,k1]/sum(w4*q4$r^4),1,1e-5); near(G4[k1,p+4]/sum(w4*q4$r^2*g4$Z[ix]^2/g4$N[ix]),1,1e-5)
  }
  stopifnot(length(q4$S)>=2,!3%in%q4$S,3%in%dense(g4$Z[ix],g4$N[ix],R4,5,E4$E[ix],marginal=FALSE,sign=FALSE)$S)
  c5 <- prepare(g5,ld,path); q5 <- dense(g5$Z[ix],g5$N[ix],R4,5,E5)
  stopifnot(identical(chosen(c5,b),as.numeric(q5$S)),!k5%in%q5$S,k5%in%dense(g5$Z[ix],g5$N[ix],R4,5,E5,sign=FALSE)$S)
  stopifnot(all(na.omit(c(c5$stats$signal_share))>0),all(na.omit(c(c4$stats$signal_share))>0))
}

c4 <- ldsc_cs_prepare(g4,ld,path); s4 <- ldsc_cs_prepare_susie(g4,ld,path); stopifnot(identical(c(c4$settings$anchors,s4$settings$anchors),c("cojo","susie")))
# Same cache for any number of threads, any row order and gzipped tables; bad input is rejected.
key <- c("init_beta","gram","nc","ct","load","lead_expected")
same <- function(a,b) for (nm in key) near(a$stats[[nm]]/max(abs(a$stats[[nm]])),b$stats[[nm]]/max(abs(a$stats[[nm]])),1e-9)
same(c4,ldsc_cs_prepare(g4,ld,path,control=list(threads=1L))); same(c4,ldsc_cs_prepare(g4,ld,path,control=list(threads=2L)))
same(s4,ldsc_cs_prepare_susie(g4,ld,path,control=list(threads=1L))); same(s4,ldsc_cs_prepare_susie(g4,ld,path,control=list(threads=2L)))
same(c4,ldsc_cs_prepare(g4[sample(Mref),],ld[sample(Mref),],path))
gz <- tempfile(fileext=".tsv.gz"); con <- gzfile(gz,"w"); write.table(format(ld,digits=17),con,sep="\t",quote=FALSE,row.names=FALSE); close(con)
same(c4,ldsc_cs_prepare(g4,gz,path)); unlink(gz)
part <- ldsc_cs_prepare(g[-seq(1,Mref,by=4),],ld,path); stopifnot(part$qc[["regression"]]==Mref-length(seq(1,Mref,by=4)))
reject(ldsc_cs_prepare(g,ld)); reject(ldsc_cs_prepare(g,ld,tempfile())); reject(ldsc_cs_prepare(g,ld,path,thresh=2))
reject(ldsc_cs_prepare(g,transform(ld,Index=Index+1),path)); reject(ldsc_cs_prepare(g,transform(ld,L2=NULL),path))
reject(ldsc_cs_prepare(rbind(g,g[1,]),ld,path)); reject(ldsc_cs_prepare(g,ld,path,control=list(sparsity=3)))
for (nm in c("max_signals","susie_effects","susie_min_r","ld_floor","init_cap")) reject(ldsc_cs_refit(c4,control=setNames(list(if (nm=="susie_min_r") .6 else 2),nm)))
unlink(path,recursive=TRUE)
cat("Initial S-LDSC, signal, block-statistic and input checks passed.\n")
