#' Numerical controls for sldscCS
#'
#' Every tunable number of the package lives here.
#' @param a_cs,b_cs positive shapes of the gamma-gamma continuous-shrinkage prior.
#' @param min_iter,max_iter smallest and largest number of mean-field sweeps.
#' @param tol outer tolerance on max(|dlog Vg|, |dlog sigma2|) between sweeps.
#' @param tol_local inner tolerance on the largest |dlog| over all local CS scales.
#'   The fit stops when both hold and min_iter is reached.
#' @param opt_tol absolute tolerance of the one-dimensional log(lambda) search.
#' @param rank_tol scaled Cholesky pivot below which a system is rejected.
#' @param relax damping of the local-scale updates on the log scale (1 = none).
#' @param log_grid number of points of the coarse scan over log(lambda).
#' @param log_range half-width of the log(lambda) search interval.
#' @param weight_intercept intercept used inside the S-LDSC weights.
#' @param chunk rows per block of the streaming Gram update.
#' @param ld_floor smallest r^2 with the lead SNP for a SNP to enter the central
#'   SE statistic CT_b (the non-central statistic uses every SNP).
#' @param threads OpenMP threads for the LD pass of ldsc_cs_prepare; 0 = all available.
#' @param max_signals,p_signal,min_cond_var SNPs that build the LD shape of a block:
#'   the largest |Z|, then up to max_signals in total by conditional |Z|. Conditional and
#'   marginal Z must both pass p_signal beyond the background, no joint effect may oppose
#'   its marginal Z, and the variance given the chosen SNPs must reach min_cond_var.
#' @param init_lambda,init_cap ridge parameter and cap on Z^2 of the quick S-LDSC fit
#'   that supplies this background; it is not used in the final model.
#' @param n_start,p_start blocks that may start unshrunk: the n_start largest lead
#'   |Z| that are also significant at p_start beyond the fitted background.
#' @param open_start prior precision of an unshrunk start relative to kappa^2.
#' @param max_pass,tol_pass passes that re-estimate the block residual scales and
#'   starts, and the tolerance on their log change; max_pass = 1 is the plain fit.
#' @param quad_grid quadrature points of the CS posterior mean of a residual scale.
#' @export
ldsc_cs_control <- function(a_cs = 1, b_cs = 0.5, min_iter = 30L, max_iter = 2000L,
                            tol = 1e-5, tol_local = 1e-5,
                            opt_tol = 1e-7, rank_tol = 1e-12, relax = 1,
                            log_grid = 25L, log_range = 28, weight_intercept = 1,
                            chunk = 4096L, ld_floor = 0.01, threads = 0L,
                            n_start = 13L, p_start = 5e-8, open_start = 1e-3,
                            max_pass = 30L, tol_pass = 1e-3, quad_grid = 400L,
                            max_signals = 3L, p_signal = 5e-8, min_cond_var = 0.1,
                            init_lambda = 0.5, init_cap = 30) {
  ans <- as.list(environment())
  for (nm in setdiff(names(ans),c("ld_floor","threads","n_start","init_lambda"))) {
    x <- ans[[nm]]
    if (length(x) != 1L || !is.numeric(x) || !is.finite(x) || x <= 0)
      stop(nm, " must be a positive finite scalar", call. = FALSE)
  }
  for (nm in c("ld_floor","threads","n_start","init_lambda")) {
    x <- ans[[nm]]
    if (length(x) != 1L || !is.numeric(x) || !is.finite(x) || x < 0)
      stop(nm, " must be a nonnegative finite scalar", call. = FALSE)
  }
  for (nm in c("min_iter","max_iter","log_grid","chunk","threads","n_start","max_pass","quad_grid","max_signals")) {
    x <- ans[[nm]]
    if (x > .Machine$integer.max || x != floor(x)) stop(nm, " must be an integer", call. = FALSE)
    ans[[nm]] <- as.integer(x)
  }
  if (min_iter>max_iter) stop("min_iter must not exceed max_iter", call. = FALSE)
  if (log_grid<5 || relax>1 || opt_tol>=0.1 || rank_tol>=1 || log_range>=300 || ld_floor>=1 ||
      p_start>=1 || open_start>=1 || quad_grid<50 ||
      p_signal>=1 || min_cond_var>=1)
    stop("Invalid optimization controls", call. = FALSE)
  ans
}

# Read gzipped tables with base R so compute nodes need no R.utils.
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
  do.call(ldsc_cs_control, control)
}

#' Stratified LD score regression with CS annotation effects and max-|Z| block slopes
#'
#' Fits  Z^2/N = a/N + tau0 L2 + X'tau + d_b u_b + e  by CS-REML. With ld_dir,
#' every LD block gets one shrunken slope u_b on the squared signed LD with its
#' max-|Z| SNP; without ld_dir the model is the plain stratified regression.
#' @export
ldsc_strat_cs <- function(gwas, ldscore, z_max = Inf, h2_init = 0.1, n_reweight = 3L,
                          control = ldsc_cs_control(), jackknife = FALSE,
                          ld_dir = NULL, thresh = 0, sparsity = 3) {
  control <- .scs_check(control,jackknife)
  cache <- ldsc_cs_prepare(gwas,ldscore,ld_dir,z_max,h2_init,n_reweight,control,thresh)
  ldsc_cs_refit(cache,sparsity=sparsity,jackknife=jackknife)
}

#' One pass over GWAS, LD scores and (optionally) eigen files
#'
#' Returns a compact cache from which ldsc_cs_refit fits in well under a second
#' without reading any file again. cache$timing separates table reading, the
#' pilot weights, eigen reading, LD computation and Gram construction.
#' @export
ldsc_cs_prepare <- function(gwas, ldscore, ld_dir = NULL, z_max = Inf, h2_init = 0.1,
                            n_reweight = 3L, control = ldsc_cs_control(), thresh = 0) {
  control <- .scs_check(control,FALSE)
  if (!is.null(ld_dir) && (!is.character(ld_dir) || length(ld_dir)!=1L || is.na(ld_dir) || !dir.exists(ld_dir)))
    stop("ld_dir must be NULL or a directory of block<N>.eigen.bin files.",call.=FALSE)
  if (!is.numeric(thresh) || length(thresh)!=1L || !is.finite(thresh) || thresh>1)
    stop("thresh must be a finite value at most one.",call.=FALSE)
  if (!(is.numeric(z_max) && length(z_max)==1L && !is.na(z_max) && z_max>0 &&
        is.numeric(h2_init) && length(h2_init)==1L && is.finite(h2_init) && h2_init>=0 &&
        is.numeric(n_reweight) && length(n_reweight)==1L && is.finite(n_reweight) &&
        n_reweight>=0 && n_reweight<.Machine$integer.max && n_reweight==floor(n_reweight)))
    stop("Check z_max, h2_init and n_reweight",call.=FALSE)
  t0 <- proc.time()[["elapsed"]]
  keys <- c("Block","Index")
  g <- .scs_table(gwas, c(keys,"Z","N"), "gwas")
  ld <- .scs_table(ldscore,c(keys,"L2"),"ldscore")
  t_read <- proc.time()[["elapsed"]]-t0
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
  with_ld <- !is.null(ld_dir)
  if (with_ld) {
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
  paths <- if (with_ld) file.path(path.expand(ld_dir),paste0("block",as.integer(ids),".eigen.bin")) else character()
  pindex <- if (with_ld) as.integer(ld$Index) else integer()
  t1 <- proc.time()[["elapsed"]]
  raw <- ldsc_prepare_cpp(as.numeric(g$Z[j]),as.numeric(g$N[j]),
    lapply(lc,function(nm) ld[[nm]]),lapply(ac,function(nm) ld[[nm]]),rb,i,
    pindex,paths,thresh,z_max,h2_init,as.integer(n_reweight),control)
  raw$timing$table_read <- t_read
  raw$timing$match <- t1-t0-t_read
  raw$timing$cpp_total <- proc.time()[["elapsed"]]-t1
  settings <- list(z_max=z_max,h2_init=h2_init,n_reweight=n_reweight,control=control,
                   thresh=if (with_ld) thresh else NULL, M=nrow(ld))
  structure(list(version=6L,stats=raw,ids=ids,annotations=an,qc=qc,settings=settings,
                 timing=raw$timing),class="sldsc_cs_cache")
}

#' Refit from a cache: no GWAS, LD score or eigen file is read
#' @export
ldsc_cs_refit <- function(cache, sparsity=3, control=NULL, jackknife=FALSE) {
  if (!inherits(cache,"sldsc_cs_cache") || !identical(cache$version,6L) ||
      !is.list(cache$stats) || length(cache$ids)!=cache$stats$B || length(cache$annotations)!=cache$stats$p)
    stop("Supply an intact cache from ldsc_cs_prepare() of this version.",call.=FALSE)
  if (!is.numeric(sparsity) || length(sparsity)!=1L || !is.finite(sparsity) ||
      sparsity<=0 || sparsity>=sum(cache$stats$n>0))
    stop("sparsity must be positive and smaller than the represented block count.",call.=FALSE)
  settings <- cache$settings
  if (!is.null(control)) {
    .scs_check(control,jackknife)
    settings$control[names(control)] <- control
  }
  ctl <- .scs_check(settings$control,jackknife)
  fixed <- c("weight_intercept","ld_floor","max_signals","p_signal","min_cond_var","init_lambda","init_cap")
  if (!identical(unlist(ctl[fixed]),unlist(cache$settings$control[fixed])))
    stop("Changing ",paste(fixed,collapse=", ")," requires a new cache.",call.=FALSE)
  settings$control <- ctl
  settings$sparsity <- sparsity
  t0 <- proc.time()[["elapsed"]]
  fit <- ldsc_refit_cpp(cache$stats,sparsity,ctl,jackknife)
  ans <- .scs_report(fit,cache$ids,cache$annotations,cache$qc,settings,cache$stats)
  ans$timing <- list(prepare=cache$timing,refit=proc.time()[["elapsed"]]-t0)
  ans
}

.scs_report <- function(fit,ids,an,qc,settings,raw) {
  control <- settings$control
  local <- isTRUE(raw$with_ld)
  cn <- c("Intercept","Baseline",an)
  names(fit$coef) <- names(fit$se) <- cn
  dimnames(fit$vcov) <- list(cn,cn)
  colnames(fit$history) <- c("lambda","sigma2","Vg","relative_deviance","local_change","outer_change")
  colnames(fit$cat) <- c("Mean","Variance","Contribution","Contribution_SE",
                         "Category_h2","Category_SE","Enrichment","Enrichment_SE",
                         "Background_h2","Local_h2","Background_enrichment")
  names(fit$E_inv_psi) <- names(fit$E_psi) <- names(fit$E_delta) <- an
  params <- data.frame(Parameter=cn,Estimate=unname(fit$coef),SE=unname(fit$se))
  annotations <- data.frame(Annotation=an, fit$cat, E_inv_psi=unname(fit$E_inv_psi),
                            E_psi=unname(fit$E_psi), E_delta=unname(fit$E_delta))
  M <- unname(qc["reference"])
  active <- fit$n_reg>0
  blocks <- data.frame(Block=ids, M_ref=fit$n_ref, M_reg=fit$n_reg)
  htab <- data.frame(Category=c("Total","Background","Baseline",an),
    Estimate=c(fit$h2,fit$background_h2,M*fit$coef[2L],annotations$Contribution),
    SE=c(fit$h2_se,fit$background_se,M*fit$se[2L],annotations$Contribution_SE),row.names=NULL)
  if (local) {
    blocks$Lead_index <- as.integer(raw$lead)
    blocks$Lead_absZ <- raw$absZ
    blocks$N_signals <- as.integer(raw$n_signals)
    blocks$Local_h2 <- fit$u
    blocks$Local_SE <- ifelse(active,fit$u_se,NA_real_)
    blocks$Fraction <- ifelse(active,fit$fraction,NA_real_)
    blocks$Residual_scale <- ifelse(active,fit$residual_scale,NA_real_)
    blocks$Open_start <- fit$start>0
    htab <- rbind(htab,data.frame(Category="Block_deviation",Estimate=fit$local_h2,SE=fit$local_se))
  }
  jk <- fit$jackknife
  if (!is.null(jk)) {
    cols <- c(cn,"h2","lambda","Vg","sigma2",paste0("Category_",an),paste0("Enrichment_",an))
    cols[seq_along(an)+2L] <- paste0("tau_",an)
    names(jk$se) <- colnames(jk$estimates) <- cols
    jk$Block <- ids[jk$block_row]
    rownames(jk$estimates) <- as.character(jk$Block)
    jk$block_row <- NULL
    if (any(jk$status!="converged"))
      warning("Some block deletions failed. Jackknife SEs are unavailable. Inspect jackknife$status.",call.=FALSE)
  }
  if (fit$status!="converged")
    warning("CS-REML status = ",fit$status,". Inspect history before interpreting estimates.",call.=FALSE)
  if (any(blocks$M_reg==0))
    warning("Some reference blocks have no matched GWAS rows.",call.=FALSE)
  if (fit$h2<=0)
    warning("Nonpositive fitted h2. Enrichment is undefined.",call.=FALSE)
  list(Parameter_summary=params, H2_summary=htab, Annotation_summary=annotations,
       Block_summary=blocks, lambda=fit$lambda, Vg=fit$Vg, sigma2=fit$sigma2,
       total_h2=fit$h2, background_h2=fit$background_h2, local_h2=fit$local_h2,
       status=fit$status, converged=identical(fit$status,"converged"), iter=fit$iter, passes=fit$passes,
       local_change=fit$change, history=as.data.frame(fit$history), qc=qc,
       n_truncated=fit$n_truncated, kappa=fit$kappa, pilot_h2=fit$pilot_h2,
       SE_method=paste("Background: LD-block CR0 sandwich.",
                       "Block deviations: Gaussian second-moment identity with signed LD (inst/SE_NOTE.md)."),
       se_decomposition=fit$se_decomposition, jackknife=jk, vcov=fit$vcov,
       working_logREML=fit$working_logREML, settings=settings)
}
