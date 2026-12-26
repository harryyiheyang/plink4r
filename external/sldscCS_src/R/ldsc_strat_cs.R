#' Numerical controls for sldscCS
#'
#' Every tunable number of the package lives here.
#' @param a_cs,b_cs positive shapes of the gamma-gamma continuous-shrinkage prior.
#' @param min_iter,max_iter smallest and largest number of mean-field sweeps.
#' @param tol outer tolerance on max(|dlog Vg|, |dlog sigma2|) between sweeps.
#' @param tol_local inner tolerance on the largest |dlog| over the annotation
#'   CS scales and the block residual scales.
#'   The fit stops when both hold and min_iter is reached.
#' @param opt_tol absolute tolerance of the one-dimensional log(lambda) search.
#' @param rank_tol scaled Cholesky pivot below which a system is rejected.
#' @param log_grid number of points of the coarse scan over log(lambda).
#' @param log_range half-width of the log(lambda) search interval.
#' @param chunk rows read at a time for the annotation cross products.
#' @param ld_floor smallest r^2 with the lead SNP for a SNP to enter the central
#'   SE statistic CT_b (the non-central statistic uses every SNP).
#' @param threads OpenMP threads of ldsc_cs_prepare; 0 = all available.
#' @param max_signals largest number of anchor SNPs that the stepwise search of ldsc_cs_prepare() gives a block.
#' @param p_signal,min_cond_var rules for an anchor in both searches: its Z must pass p_signal beyond the
#'   background, no joint effect may oppose its marginal Z, and the variance given the other anchors must
#'   reach min_cond_var.
#' @param susie_effects single effects of ldsc_cs_prepare_susie(), each gives at most one anchor.
#' @param susie_coverage,susie_min_r an effect counts if no two SNPs of its credible set of this coverage
#'   have |r| below susie_min_r.
#' @param susie_iter,susie_tol largest number of SuSiE sweeps and their tolerance on the effects (Z scale).
#' @param susie_grid,susie_vmax points and upper end of the grid of the SuSiE prior variance, in units of
#'   the expected Z^2.
#' @param max_open largest share of LD blocks that may have their own slope. A block is
#'   open when its largest Z^2 passes p_signal beyond the average background of the
#'   blocks; if too many pass, those with the largest |Z| are kept.
#' @param init_lambda,init_cap ridge parameter and cap on Z^2 of the initial S-LDSC.
#' @param phi_sparsity expected number of blocks with inflated residual variance in
#'   the inverse-gamma CS prior that down-weights them; 0 turns down-weighting off. It does not affect which blocks open.
#' @param quad_grid,quad_range points of the quadrature over the log local scale of a
#'   residual scale, and how far it extends beyond the spike and the tail.
#' @export
ldsc_cs_control <- function(a_cs = 1, b_cs = 0.5, min_iter = 30L, max_iter = 2000L,
                            tol = 1e-5, tol_local = 1e-5,
                            opt_tol = 1e-7, rank_tol = 1e-12,
                            log_grid = 25L, log_range = 28,
                            chunk = 4096L, ld_floor = 0.01, threads = 0L,
                            max_signals = 3L, p_signal = 5e-8, min_cond_var = 0.1,
                            susie_effects = 5L, susie_coverage = 0.95, susie_min_r = 0.5,
                            susie_iter = 100L, susie_tol = 1e-3, susie_grid = 25L, susie_vmax = 1e5,
                            max_open = 0.1, init_lambda = 0.25, init_cap = 50,
                            phi_sparsity = 3, quad_grid = 400L, quad_range = 12) {
  ans <- as.list(environment())
  for (nm in setdiff(names(ans),c("ld_floor","threads","max_open","init_lambda","phi_sparsity","susie_min_r"))) {
    x <- ans[[nm]]
    if (length(x) != 1L || !is.numeric(x) || !is.finite(x) || x <= 0)
      stop(nm, " must be a positive finite scalar", call. = FALSE)
  }
  for (nm in c("ld_floor","threads","max_open","init_lambda","phi_sparsity","susie_min_r")) {
    x <- ans[[nm]]
    if (length(x) != 1L || !is.numeric(x) || !is.finite(x) || x < 0)
      stop(nm, " must be a nonnegative finite scalar", call. = FALSE)
  }
  for (nm in c("min_iter","max_iter","log_grid","chunk","threads","quad_grid","max_signals","susie_effects","susie_iter","susie_grid")) {
    x <- ans[[nm]]
    if (x > .Machine$integer.max || x != floor(x)) stop(nm, " must be an integer", call. = FALSE)
    ans[[nm]] <- as.integer(x)
  }
  if (min_iter>max_iter) stop("min_iter must not exceed max_iter", call. = FALSE)
  if (log_grid<5 || opt_tol>=0.1 || rank_tol>=1 || log_range>=300 || ld_floor>=1 ||
      quad_grid<50 || max_open>1 || p_signal>=1 || min_cond_var>=1 ||
      susie_vmax<=1 || susie_grid<2 || susie_coverage>=1 || susie_min_r>=1)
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

.scs_check <- function(control) {
  if (!is.list(control) || (length(control) && (is.null(names(control)) ||
      any(!nzchar(names(control))) || anyDuplicated(names(control)) ||
      length(setdiff(names(control),names(formals(ldsc_cs_control)))))))
    stop("Use named arguments of ldsc_cs_control().",call.=FALSE)
  do.call(ldsc_cs_control, control)
}

.scs_start <- function(h2_init, n_reweight) {
  if (!(is.numeric(h2_init) && length(h2_init)==1L && is.finite(h2_init) && h2_init>=0 &&
        is.numeric(n_reweight) && length(n_reweight)==1L && is.finite(n_reweight) &&
        n_reweight>=0 && n_reweight<.Machine$integer.max && n_reweight==floor(n_reweight)))
    stop("Check h2_init and n_reweight",call.=FALSE)
}

# Match GWAS to reference rows, grouped by block. Columns are passed on without a copy.
.scs_match <- function(gwas, ldscore) {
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
  if (any(ids<1 | ids>.Machine$integer.max) ||
      any(ld$Index<0 | ld$Index>=tabulate(rb+1L,nbins=length(ids))[rb+1L]))
    stop("Need positive Block IDs and every zero-based reference Index within each block.",call.=FALSE)
  ord <- order(rb[i],ld$Index[i],method="radix")
  i <- i[ord]
  j <- j[ord]
  qc <- c(reference=nrow(ld),gwas=nrow(g),invalid_gwas=nrow(g)-length(valid),
          unmatched_gwas=length(valid)-length(i),regression=length(i))
  list(z=as.numeric(g$Z[j]),N=as.numeric(g$N[j]),L=lapply(lc,function(nm) ld[[nm]]),
       A=lapply(ac,function(nm) ld[[nm]]),block=rb,row=i,index=as.integer(ld$Index),
       ids=ids,annotations=an,qc=qc,read=t_read)
}

#' Read the data once and build the cache
#'
#' One pass over the GWAS, the LD scores and one eigen file per LD block: regression rows
#' by block, initial S-LDSC (its h2 gives the weights, its expected Z^2 the background),
#' anchor SNPs and LD shape of every block, block Gram matrices and the statistics of the
#' standard errors. cache$timing lists the time of every part.
#'
#' The two functions differ only in how the anchor SNPs of a block are chosen: ldsc_cs_prepare() by
#' stepwise conditional search (CoJo), ldsc_cs_prepare_susie() by SuSiE.
#' @param gwas,ldscore data frames or file names; see README.
#' @param ld_dir directory of block<N>.eigen.bin files.
#' @param h2_init heritability in the weights of the first step of the initial S-LDSC.
#' @param n_reweight further steps of the initial S-LDSC. Each step recomputes the
#'   weights from the previous fit.
#' @param control settings from ldsc_cs_control().
#' @param thresh eigenvalue share passed to the eigen reader; 0 keeps every stored one.
#' @export
ldsc_cs_prepare <- function(gwas, ldscore, ld_dir, h2_init = 0.1, n_reweight = 1L,
                            control = ldsc_cs_control(), thresh = 0)
  .scs_prepare(ldsc_prepare_cpp,"cojo",gwas,ldscore,ld_dir,h2_init,n_reweight,control,thresh)

#' @rdname ldsc_cs_prepare
#' @export
ldsc_cs_prepare_susie <- function(gwas, ldscore, ld_dir, h2_init = 0.1, n_reweight = 1L,
                                  control = ldsc_cs_control(), thresh = 0)
  .scs_prepare(ldsc_prepare_susie_cpp,"susie",gwas,ldscore,ld_dir,h2_init,n_reweight,control,thresh)

.scs_prepare <- function(build, anchors, gwas, ldscore, ld_dir, h2_init, n_reweight, control, thresh) {
  control <- .scs_check(control)
  if (!is.character(ld_dir) || length(ld_dir)!=1L || is.na(ld_dir) || !dir.exists(ld_dir))
    stop("ld_dir must be a directory of block<N>.eigen.bin files.",call.=FALSE)
  if (!is.numeric(thresh) || length(thresh)!=1L || !is.finite(thresh) || thresh>1)
    stop("thresh must be a finite value at most one.",call.=FALSE)
  .scs_start(h2_init,n_reweight)
  t0 <- proc.time()[["elapsed"]]
  x <- .scs_match(gwas,ldscore)
  paths <- file.path(path.expand(ld_dir),paste0("block",as.integer(x$ids),".eigen.bin"))
  t1 <- proc.time()[["elapsed"]]
  raw <- build(x$z,x$N,x$L,x$A,x$block,x$row,x$index,paths,thresh,h2_init,
               as.integer(n_reweight),control)
  raw$timing$table_read <- x$read
  raw$timing$match <- t1-t0-x$read
  raw$timing$cpp_total <- proc.time()[["elapsed"]]-t1
  settings <- list(anchors=anchors,h2_init=h2_init,n_reweight=n_reweight,control=control,
                   thresh=thresh, M=length(x$block))
  structure(list(version=9L,stats=raw,ids=x$ids,annotations=x$annotations,qc=x$qc,settings=settings,
                 timing=raw$timing),class="sldsc_cs_cache")
}

# Settings of a refit: those of the cache with the named changes.
.scs_settings <- function(cache, control) {
  if (!inherits(cache,"sldsc_cs_cache") || !identical(cache$version,9L) ||
      !is.list(cache$stats) || length(cache$ids)!=cache$stats$B || length(cache$annotations)!=cache$stats$p)
    stop("Supply an intact cache from ldsc_cs_prepare() or ldsc_cs_prepare_susie() of this version.",call.=FALSE)
  settings <- cache$settings
  if (!is.null(control)) {
    .scs_check(control)
    settings$control[names(control)] <- control
  }
  ctl <- .scs_check(settings$control)
  fixed <- c("ld_floor","max_signals","p_signal","min_cond_var",
             "susie_effects","susie_coverage","susie_min_r",
             "susie_iter","susie_tol","susie_grid","susie_vmax","init_lambda","init_cap")
  if (!identical(unlist(ctl[fixed]),unlist(cache$settings$control[fixed])))
    stop("Changing ",paste(fixed,collapse=", ")," requires a new cache.",call.=FALSE)
  settings$control <- ctl
  settings
}

#' Fit the S-LDSC-LMM from a cache
#'
#' Z^2/N = a/N + tau0 L2 + X'tau + d_b u_b + e by CS-REML, u_b in the open blocks only.
#' No GWAS, LD score or eigen file is read.
#' @param cache result of ldsc_cs_prepare() or ldsc_cs_prepare_susie().
#' @param control optional named changes to the settings stored in the cache.
#' @export
ldsc_cs_refit <- function(cache, control=NULL) {
  settings <- .scs_settings(cache,control)
  t0 <- proc.time()[["elapsed"]]
  fit <- ldsc_refit_cpp(cache$stats,settings$control)
  ans <- .scs_report(fit,cache$ids,cache$annotations,cache$qc,settings,cache$stats)
  ans$timing <- list(prepare=cache$timing,refit=proc.time()[["elapsed"]]-t0)
  ans
}

.scs_report <- function(fit,ids,an,qc,settings,raw) {
  control <- settings$control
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
  blocks$Lead_index <- as.integer(raw$signal_index[,1L])
  blocks$Lead_absZ <- raw$absZ
  blocks$N_signals <- as.integer(raw$n_signals)
  blocks$Open <- fit$open>0
  blocks$Local_h2 <- fit$u
  blocks$Local_SE <- ifelse(blocks$Open,fit$u_se,NA_real_)
  blocks$Residual_scale <- ifelse(active,fit$residual_scale,NA_real_)
  htab <- rbind(htab,data.frame(Category="Block_deviation",Estimate=fit$local_h2,SE=fit$local_se))
  if (fit$status!="converged")
    warning("CS-REML status = ",fit$status,". Inspect history before interpreting estimates.",call.=FALSE)
  if (any(blocks$M_reg==0))
    warning("Some reference blocks have no matched GWAS rows.",call.=FALSE)
  if (fit$h2<=0)
    warning("Nonpositive fitted h2. Enrichment is undefined.",call.=FALSE)
  list(Parameter_summary=params, H2_summary=htab, Annotation_summary=annotations,
       Block_summary=blocks, lambda=fit$lambda, Vg=fit$Vg, sigma2=fit$sigma2,
       total_h2=fit$h2, background_h2=fit$background_h2, local_h2=fit$local_h2,
       status=fit$status, converged=identical(fit$status,"converged"), iter=fit$iter, n_open=sum(blocks$Open),
       local_change=fit$change, history=as.data.frame(fit$history), qc=qc,
       init_h2=raw$init_h2,
       SE_method=paste("Background: LD-block CR0 sandwich.",
                       "Block deviations: Gaussian second-moment identity with signed LD (inst/SE_NOTE.md)."),
       se_decomposition=fit$se_decomposition, vcov=fit$vcov,
       working_logREML=fit$working_logREML, settings=settings)
}
