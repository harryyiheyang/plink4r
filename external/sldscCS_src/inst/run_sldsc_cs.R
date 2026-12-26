# Rscript run_sldsc_cs.R GWAS.tsv LD.tsv.gz output.rds --ld-dir=DIR [--cache=stats.rds] [--threads=N] [--n-reweight=1] [--anchors=cojo|susie]
# GWAS needs Block/Index (or SNP/A1/A2 to match the reference) plus Z and N.
suppressPackageStartupMessages({library(data.table); library(sldscCS)})
args <- commandArgs(trailingOnly=TRUE)
arg <- function(key) {
  values <- args[startsWith(args,key)]
  if (!length(values)) return(NULL)
  if (length(values)>1L || !nzchar(substring(values,nchar(key)+1L))) stop("Check ",key)
  substring(values,nchar(key)+1L)
}
ld_dir <- arg("--ld-dir="); cache_file <- arg("--cache=")
threads <- arg("--threads="); n_reweight <- arg("--n-reweight=")
threads <- if (is.null(threads)) 0L else as.integer(threads)
n_reweight <- if (is.null(n_reweight)) 1L else as.integer(n_reweight)
anchors <- arg("--anchors=")
prepare <- list(cojo=ldsc_cs_prepare,susie=ldsc_cs_prepare_susie)[[if (is.null(anchors)) "cojo" else anchors]]
if (is.null(prepare)) stop("--anchors must be cojo or susie.")
args <- args[!grepl("^--(ld-dir|cache|threads|n-reweight|anchors)=",args)]
if (length(args)!=3L || is.null(ld_dir))
  stop("Provide GWAS, LD scores, output.rds --ld-dir=DIR [--cache=stats.rds] [--threads=N] [--n-reweight=1] [--anchors=cojo|susie].")
if (!is.null(cache_file) && (file.exists(cache_file) ||
    identical(normalizePath(cache_file,mustWork=FALSE),normalizePath(args[3],mustWork=FALSE))))
  stop("Choose a new, distinct cache filename.")
if (file.exists(args[3])) stop("Output already exists. Choose a new output filename.")
read_input <- function(path) {
  if (grepl("[.]gz$",path,ignore.case=TRUE)) return(getFromNamespace(".scs_gzip","sldscCS")(path))
  if (grepl("[.]parquet$",path,ignore.case=TRUE)) return(as.data.table(arrow::read_parquet(path)))
  fread(file=path)
}
ld <- read_input(args[2])
if ("CHR" %in% names(ld)) ld <- ld[CHR %in% 1:22]
g <- read_input(args[1])
if (!all(c("Block","Index") %in% names(g))) {
  key <- c("SNP","A1","A2")
  if (!all(c(key,"N","Z") %in% names(g))) stop("GWAS requires Block/Index or SNP/A1/A2, plus Z/N.")
  if (!"SNP" %in% names(ld)) {
    if (!all(c("CHR","BP38","A1","A2") %in% names(ld))) stop("Cannot construct reference SNP.")
    ld[,SNP:=paste(CHR,BP38,A2,A1,sep=":")]
  }
  if (anyDuplicated(ld,by=key)) stop("Ambiguous reference SNP/A1/A2.")
  ix <- ld[g,on=key,which=TRUE]
  message(sum(!is.na(ix))," / ",length(ix)," GWAS SNPs match exactly on SNP/A1/A2.")
  g[, `:=`(Block=ld$Block[ix], Index=ld$Index[ix])]
  g <- g[!is.na(Block) & !is.na(Index)]
}
cache <- prepare(g,ld,ld_dir,n_reweight=n_reweight,control=list(threads=threads))
if (!is.null(cache_file)) saveRDS(cache,cache_file)
ans <- ldsc_cs_refit(cache)
saveRDS(ans,args[3])
print(ans$qc); print(unlist(ans$timing$prepare)); cat("refit seconds:", ans$timing$refit, "\n")
print(ans[c("status","iter","n_open","init_h2","lambda","Vg","sigma2","total_h2","background_h2","local_h2")])
print(ans$Parameter_summary); print(ans$H2_summary); print(ans$Annotation_summary)
if (!ans$converged) quit(status=2L)
