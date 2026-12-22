#' Numerical controls for ldsc_strat_cs
#' @export
ldsc_cs_control <- function(a_cs = 1, b_cs = 0.5, max_iter = 300L, tol = 1e-5,
                            opt_tol = 1e-7, rank_tol = 1e-12, relax = 1,
                            angle_grid = 17L, log_grid = 25L, log_range = 28,
                            gamma_limit = 1e4, weight_intercept = 1, chunk = 4096L,
                            local_convergence = FALSE) {
  if (!is.logical(local_convergence) || length(local_convergence)!=1L || is.na(local_convergence))
    stop("local_convergence must be TRUE or FALSE", call. = FALSE)
  ans <- as.list(environment())
  for (nm in setdiff(names(ans),"local_convergence")) {
    x <- ans[[nm]]
    if (length(x) != 1L || !is.numeric(x) || !is.finite(x) || x <= 0)
      stop(nm, " must be a positive finite scalar", call. = FALSE)
  }
  for (nm in c("max_iter","angle_grid","log_grid","chunk")) {
    x <- ans[[nm]]
    if (x > .Machine$integer.max || x != floor(x)) stop(nm, " must be an integer", call. = FALSE)
    ans[[nm]] <- as.integer(x)
  }
  if (min(angle_grid,log_grid)<5 || relax>1 || opt_tol>=0.1 || rank_tol>=1 || log_range>=300)
    stop("Invalid optimization controls", call. = FALSE)
  ans
}

# Read gzipped tables using base R as a fallback on compute nodes with no
# R.utils installed. The temporary copy is local and removed on exit.
.scs_gzip <- function(path) {
  tmp <- tempfile(fileext=".tsv")
  on.exit(unlink(tmp), add=TRUE)
  src <- gzfile(path,open="rb")
  dst <- file(tmp,open="wb")
  tryCatch(repeat {
    b <- readBin(src,"raw",n=1048576L)
    if (!length(b)) break
    writeBin(b,dst)
  },finally={close(src);close(dst)})
  data.table::fread(file=tmp)
}

.scs_table <- function(x, needed, what) {
  if (is.character(x) && length(x)==1L) {
    x <- if (grepl("[.]parquet$", x, ignore.case=TRUE)) {
      if (!requireNamespace("arrow", quietly=TRUE)) stop("Reading Parquet files requires arrow.")
      arrow::read_parquet(x)
    } else if (grepl("[.]gz$",x,ignore.case=TRUE)) {
      .scs_gzip(x)
    } else data.table::fread(file=x)
  }
  if (!is.data.frame(x) || anyDuplicated(names(x)) || !nrow(x))
    stop(what, " must be a nonempty table with unique column names", call.=FALSE)
  miss <- setdiff(needed,names(x))
  if (length(miss)) stop(what, " lacks ",paste(miss,collapse=", "),call.=FALSE)
  for (nm in c("Block","Index")) {
    v <- x[[nm]]
    if (!is.numeric(v) || inherits(v,"integer64") || any(!is.finite(v)) || any(v != floor(v)))
      stop(what," requires finite integer-valued Block and Index",call.=FALSE)
  }
  x
}

.scs_check <- function(control, jackknife) {
  if (!is.logical(jackknife) || length(jackknife)!=1L || is.na(jackknife))
    stop("jackknife must be TRUE or FALSE",call.=FALSE)
  if (!is.list(control) || (length(control) && (is.null(names(control)) ||
      any(!nzchar(names(control))) || anyDuplicated(names(control)) ||
      length(setdiff(names(control),names(formals(ldsc_cs_control)))))))
    stop("Use named arguments of ldsc_cs_control().",call.=FALSE)
  control <- do.call(ldsc_cs_control, control)
  control
}

#' Shared annotations with optional max-absolute-Z block slopes
#' @export
ldsc_strat_cs <- function(gwas, ldscore, z_max = Inf, h2_init = 0.1, n_reweight = 3L,
                          control = ldsc_cs_control(), jackknife = FALSE,
                          ld_dir = NULL, thresh = 0, sparsity = 3, gamma_fixed = NULL) {
  control <- .scs_check(control,jackknife)
  gamma_fixed <- .scs_gamma(gamma_fixed)
  if (!is.null(ld_dir)) {
    cache <- ldsc_cs_prepare(gwas,ldscore,ld_dir,z_max,h2_init,n_reweight,control,thresh)
    return(ldsc_cs_refit(cache,sparsity=sparsity,jackknife=jackknife,
                         gamma_fixed=if (is.na(gamma_fixed)) NULL else gamma_fixed))
  }
  if (!missing(sparsity) || !missing(thresh))
    stop("Supply ld_dir to use blockwise max-|Z| options.",call.=FALSE)
  .scs_run(gwas,ldscore,z_max,h2_init,n_reweight,control,jackknife,NULL,0,gamma_fixed)
}

# gamma_fixed: NULL keeps the joint REML search over gamma and lambda; a finite
# number pins gamma (0 switches the intercept coupling off). NA_real_ is the
# internal code for NULL.
.scs_gamma <- function(gamma_fixed) {
  if (is.null(gamma_fixed)) return(NA_real_)
  if (!is.numeric(gamma_fixed) || length(gamma_fixed)!=1L || !is.finite(gamma_fixed))
    stop("gamma_fixed must be NULL or a single finite number.",call.=FALSE)
  as.numeric(gamma_fixed)
}

#' Cache max-absolute-Z block statistics in one pass over the eigen files
#' @export
ldsc_cs_prepare <- function(gwas, ldscore, ld_dir, z_max = Inf, h2_init = 0.1,
                            n_reweight = 3L, control = ldsc_cs_control(), thresh = 0) {
  if (!is.character(ld_dir) || length(ld_dir)!=1L || is.na(ld_dir) || !dir.exists(ld_dir))
    stop("ld_dir must point to a directory of block<N>.eigen.bin files.",call.=FALSE)
  if (!is.numeric(thresh) || length(thresh)!=1L || !is.finite(thresh) || thresh>1)
    stop("thresh must be a finite value at most one.",call.=FALSE)
  .scs_run(gwas,ldscore,z_max,h2_init,n_reweight,.scs_check(control,FALSE),FALSE,path.expand(ld_dir),thresh)
}

.scs_run <- function(gwas,ldscore,z_max,h2_init,n_reweight,control,jackknife,ld_dir,thresh,gamma_fixed=NA_real_) {
  if (!(is.numeric(z_max) && length(z_max)==1L && !is.na(z_max) && z_max>0 &&
        is.numeric(h2_init) && length(h2_init)==1L && is.finite(h2_init) && h2_init>=0 &&
        is.numeric(n_reweight) && length(n_reweight)==1L && is.finite(n_reweight) &&
        n_reweight>=0 && n_reweight<.Machine$integer.max && n_reweight==floor(n_reweight)))
    stop("Check z_max, h2_init and n_reweight",call.=FALSE)
  keys <- c("Block","Index")
  g <- .scs_table(gwas, c(keys,"Z","N"), "gwas")
  ld <- .scs_table(ldscore,c(keys,"L2"),"ldscore")
  if (!is.numeric(g$Z) || !is.numeric(g$N) || inherits(g$N,"integer64") || inherits(g$Z,"integer64"))
    stop("Z and N must be ordinary numeric vectors",call.=FALSE)
  ac <- grep("^A_", names(ld),value=TRUE)
  an <- sub("^A_","",ac)
  if (!length(an) || any(!nzchar(an)) || any(an %in% c("Intercept","Baseline")))
    stop("Supply named non-baseline annotations as A_<name> and L2_<name>",call.=FALSE)
  lc <- c("L2",paste0("L2_",an))
  missing <- setdiff(lc,names(ld))
  if (length(missing)) stop("Missing LD scores for ",paste(missing,collapse=", "),call.=FALSE)
  ref <- data.table::data.table(Block=ld$Block,Index=ld$Index)
  if (anyDuplicated(ref)) stop("Duplicate reference Block, Index",call.=FALSE)
  valid <- which(is.finite(g$Z) & is.finite(g$N) & g$N>0)
  if (!length(valid)) stop("No usable GWAS rows",call.=FALSE)
  gi <- data.table::data.table(Block=g$Block[valid],Index=g$Index[valid])
  if (anyDuplicated(gi)) stop("Duplicate GWAS Block, Index",call.=FALSE)
  matched <- ref[gi,on=keys,which=TRUE]
  ok <- which(!is.na(matched))
  if (!length(ok)) stop("No GWAS rows match the LD reference",call.=FALSE)
  i <- matched[ok]
  j <- valid[ok]
  if (all(c("A1","A2") %in% names(g)) && all(c("A1","A2") %in% names(ld))) {
    if (!isTRUE(all(ld$A1[i]==g$A1[j] & ld$A2[i]==g$A2[j])))
      stop("Alleles disagree at matched Block, Index",call.=FALSE)
  }
  ids <- sort(unique(ld$Block))
  rb <- match(ld$Block,ids)-1L
  if (!is.null(ld_dir)) {
    if (any(ids<1 | ids>.Machine$integer.max) ||
        any(ld$Index<0 | ld$Index>=tabulate(rb+1L,nbins=length(ids))[rb+1L]))
      stop("Need positive Block IDs and every zero-based reference Index within each block.",call.=FALSE)
    ord <- order(rb[i],ld$Index[i],method="radix")
  } else ord <- order(rb[i],i,method="radix")
  i <- i[ord]
  j <- j[ord]
  qc <- c(reference=nrow(ld),gwas=nrow(g),invalid_gwas=nrow(g)-length(valid),
          unmatched_gwas=length(valid)-length(i),regression=length(i))
  rm(gi,ref,valid,matched,ok,ord)
  settings <- list(z_max=z_max,h2_init=h2_init,n_reweight=n_reweight,control=control)
  if (!is.null(ld_dir)) {
    paths <- file.path(ld_dir,paste0("block",as.integer(ids),".eigen.bin"))
    settings$thresh <- thresh
    raw <- ldsc_prepare_cpp(as.numeric(g$Z[j]),as.numeric(g$N[j]),
      lapply(lc,function(nm) ld[[nm]]),lapply(ac,function(nm) ld[[nm]]),rb,i,
      as.integer(ld$Index),paths,thresh,z_max,h2_init,as.integer(n_reweight),control)
    return(structure(list(version=1L,stats=raw,ids=ids,annotations=an,qc=qc,settings=settings),
                     class="sldsc_cs_cache"))
  }
  settings$gamma_fixed <- if (is.na(gamma_fixed)) NULL else gamma_fixed
  fit <- ldsc_strat_cs_fit_cpp(as.numeric(g$Z[j]),as.numeric(g$N[j]),
    lapply(lc,function(nm) ld[[nm]]),lapply(ac,function(nm) ld[[nm]]),rb,i,
    length(ids),z_max,h2_init,as.integer(n_reweight),control,jackknife,gamma_fixed)
  .scs_report(fit,ids,an,qc,settings)
}

#' Refit without reading GWAS, LD scores or eigen files
#' @export
ldsc_cs_refit <- function(cache, sparsity=3, control=NULL, jackknife=FALSE, gamma_fixed=NULL) {
  gamma_fixed <- .scs_gamma(gamma_fixed)
  if (!inherits(cache,"sldsc_cs_cache") || !identical(cache$version,1L) ||
      !is.list(cache$stats) || length(cache$ids)!=cache$stats$B || length(cache$annotations)!=cache$stats$p ||
      length(cache$stats$lead)!=length(cache$ids) || length(cache$stats$absZ)!=length(cache$ids))
    stop("Supply an intact cache from ldsc_cs_prepare().",call.=FALSE)
  if (!is.numeric(sparsity) || length(sparsity)!=1L || !is.finite(sparsity) ||
      sparsity<=0 || sparsity>=sum(cache$stats$n>0))
    stop("sparsity must be positive and smaller than the represented block count.",call.=FALSE)
  settings <- cache$settings
  if (!is.null(control)) {
    .scs_check(control,jackknife)
    settings$control[names(control)] <- control
  }
  ctl <- .scs_check(settings$control,jackknife)
  if (ctl$weight_intercept!=cache$settings$control$weight_intercept)
    stop("Changing the weight intercept requires a new cache.",call.=FALSE)
  settings$control <- ctl
  settings$sparsity <- sparsity
  settings$gamma_fixed <- if (is.na(gamma_fixed)) NULL else gamma_fixed
  fit <- ldsc_refit_cpp(cache$stats,sparsity,ctl,jackknife,gamma_fixed)
  .scs_report(fit,cache$ids,cache$annotations,cache$qc,settings,cache$stats)
}

.scs_report <- function(fit,ids,an,qc,settings,raw=NULL) {
  control <- settings$control
  local <- !is.null(raw)
  cn <- c("Intercept","Baseline",an)
  names(fit$coef) <- names(fit$se) <- names(fit$post_sd) <- cn
  dimnames(fit$vcov) <- dimnames(fit$post_cov) <- list(cn,cn)
  dimnames(fit$Q) <- list(as.character(ids),an)
  colnames(fit$history) <- c("lambda","gamma","sigma2","Vg","relative_deviance","angle","change","hyper_change")
  colnames(fit$cat) <- c("Mean","Variance","Contribution","Contribution_SE",
                         "Category_h2","Category_SE","Enrichment","Enrichment_SE",
                         if(local)c("Background_h2","Local_h2","Background_enrichment"))
  names(fit$E_inv_psi) <- names(fit$E_psi) <- names(fit$E_delta) <- an
  params <- data.frame(Parameter=cn,Estimate=unname(fit$coef),SE=unname(fit$se),
                       Posterior_SD=unname(fit$post_sd))
  annotations <- data.frame(Annotation=an, fit$cat, E_inv_psi=unname(fit$E_inv_psi),
                            E_psi=unname(fit$E_psi), E_delta=unname(fit$E_delta))
  blocks <- data.frame(Block=ids, M_ref=fit$n_ref, M_reg=fit$n_reg, Intercept=fit$local_intercept)
  htab <- data.frame(Category=c("Total","Baseline",an),
    Estimate=c(fit$h2,unname(qc["reference"])*fit$coef[2L],annotations$Contribution),
    SE=c(fit$h2_se,unname(qc["reference"])*fit$se[2L],annotations$Contribution_SE),row.names=NULL)
  if (local) {
    active <- fit$n_reg>0
    blocks$Lead_index <- as.integer(raw$lead)
    blocks$Lead_absZ <- raw$absZ
    blocks$Local_h2 <- fit$u
    blocks$Local_posterior_SD <- ifelse(active,fit$u_sd,NA_real_)
    blocks$Fraction <- ifelse(active,fit$fraction,NA_real_)
    blocks$E_inv_psi <- ifelse(active,fit$u_prec,NA_real_)
    htab <- rbind(htab,data.frame(Category="Block_deviation",Estimate=fit$local_h2,SE=fit$local_se))
  }
  jk <- fit$jackknife
  if (!is.null(jk)) {
    cols <- c(cn,"h2","gamma","lambda","Vg","sigma2",paste0("Category_",an),paste0("Enrichment_",an))
    cols[seq_along(an)+2L] <- paste0("tau_",an)
    names(jk$se) <- colnames(jk$estimates) <- cols
    jk$Block <- ids[jk$block_row]
    rownames(jk$estimates) <- as.character(jk$Block)
    jk$block_row <- NULL
    if (any(jk$status!="converged"))
      warning("Some block deletions failed. Jackknife SEs are unavailable. Inspect jackknife$status.",call.=FALSE)
  }
  if (fit$joint_min_eigen <= control$rank_tol)
    warning("Rank-deficient joint [X,Q/N] design. Inspect coupling identifiability.",call.=FALSE)
  if (fit$status!="converged")
    warning("CS-REML status = ",fit$status,". Inspect history before interpreting estimates.",call.=FALSE)
  if (any(blocks$M_reg==0))
    warning("Some reference blocks have no matched GWAS rows. Their reported intercepts are extrapolations.",call.=FALSE)
  if (fit$h2<=0)
    warning("Nonpositive fitted h2. Enrichment is undefined.",call.=FALSE)
  ans <- list(Parameter_summary=params, H2_summary=htab, Annotation_summary=annotations,
       Block_summary=blocks, gamma=fit$gamma, lambda=fit$lambda, Vg=fit$Vg, sigma2=fit$sigma2,
       status=fit$status, converged=identical(fit$status,"converged"), iter=fit$iter,
       change=fit$change, local_change=fit$local_change, history=as.data.frame(fit$history),
       qc=qc, n_truncated=fit$n_truncated, gamma_fixed=settings$gamma_fixed,
       SE_method="LD-block sandwich conditional on W, gamma, lambda and local scales (CR0)",
       jackknife=jk, joint_min_eigen=fit$joint_min_eigen,
       vcov=fit$vcov, post_cov=fit$post_cov, Q=fit$Q, pilot_h2=fit$pilot_h2,
       working_logREML=fit$working_logREML, gamma_scale=fit$gamma_scale, lambda_scale=fit$lambda_scale,
       settings=settings)
  if (local) {
    ans$SE_method <- "Conditional block CR0 with fixed lead choices, weights and shrinkage scales"
    ans$kappa <- fit$kappa
    ans$background_h2 <- fit$background_h2
    ans$local_h2 <- fit$local_h2
    ans$total_h2 <- fit$h2
    dec <- fit$se_decomposition
    for (nm in c("influence_background","influence_local","influence_total"))
      dec[[nm]] <- stats::setNames(ifelse(active,dec[[nm]],NA_real_),as.character(ids))
    ans$se_decomposition <- dec
  }
  ans
}
