# Rscript run_sldsc_cs.R GWAS.tsv LD.tsv.gz output.rds [--ld-dir=DIR] [--cache=stats.rds] [--gamma-fixed=0] [--jackknife]
# Input conventions match the supplied plink4r tables or the exact SNP
# convention used by the earlier HDL and LDL analysis scripts.
suppressPackageStartupMessages({library(data.table); library(sldscCS)})
args <- commandArgs(trailingOnly=TRUE)
jk <- "--jackknife" %in% args
arg <- function(key) {
  values <- args[startsWith(args,key)]
  if (!length(values)) return(NULL)
  if (length(values)>1L || !nzchar(substring(values,nchar(key)+1L))) stop("Check ",key)
  substring(values,nchar(key)+1L)
}
ld_dir <- arg("--ld-dir=")
cache_file <- arg("--cache=")
gamma_fixed <- arg("--gamma-fixed=")
if (!is.null(gamma_fixed)) gamma_fixed <- as.numeric(gamma_fixed)
args <- args[args!="--jackknife" & !startsWith(args,"--ld-dir=") & !startsWith(args,"--cache=") &
             !startsWith(args,"--gamma-fixed=")]
if (length(args)!=3L || (!is.null(cache_file) && is.null(ld_dir)))
  stop("Provide GWAS, LD scores, output.rds [--ld-dir=DIR] [--cache=stats.rds] [--jackknife].")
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
if (is.null(ld_dir)) {
  ans <- ldsc_strat_cs(g,ld,jackknife=jk,gamma_fixed=gamma_fixed)
} else {
  cache <- ldsc_cs_prepare(g,ld,ld_dir)
  if (!is.null(cache_file)) saveRDS(cache,cache_file)
  ans <- ldsc_cs_refit(cache,jackknife=jk,gamma_fixed=gamma_fixed)
}
saveRDS(ans,args[3])
print(ans$qc)
print(ans[c("status","iter","gamma","lambda","Vg","sigma2")])
print(ans$Parameter_summary)
print(ans$Annotation_summary)
if (!ans$converged) quit(status=2L)
