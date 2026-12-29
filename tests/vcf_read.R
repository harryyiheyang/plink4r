library(plink4r)

# The VCF reader against the genotypes the file was written from. Needs bgzip, tabix and bcftools on the PATH. The file
# holds every kind of line and call: one or several ALT alleles (more than ten too, so an allele takes two characters),
# phased, unphased, missing, half missing and haploid calls, FORMAT GT and GT:DS and DS:GT, INFO longer than a block of
# bgzip, positions shared by several lines, two chromosomes.
set.seed(1)
dir <- tempfile("vcf"); dir.create(dir)
n <- 301L; m <- 900L
nt <- c("C", "G", "T", "CA", "CAA", "CAAA", "CC", "CG", "CT", "GG", "GT", "TT")
site <- data.frame(chr = rep(c("chr1", "chr2"), each = m / 2),
                   pos = c(replicate(2, 1000 + cumsum(sample(c(0, 1, 50, 700, 30000), m / 2, TRUE)))),
                   k = sample(c(1L, 1L, 1L, 2L, 3L, 12L), m, TRUE),
                   kind = sample(c("plain", "plain", "miss", "half", "unph", "hap", "GT:DS", "DS:GT"), m, TRUE))
a <- b <- st <- matrix(0L, n, m)      # the two alleles; st: 0 phased, 1 unphased heterozygote, 2 missing
txt <- character(m)
for (j in seq_len(m)) {
  f <- runif(1)^3
  al <- function() ifelse(runif(n) < f, sample.int(site$k[j], n, TRUE), 0L)
  x <- al(); y <- al(); r <- runif(n)
  g <- paste0(x, "|", y); s <- integer(n)
  if (site$kind[j] == "unph") { u <- r < 0.3; g[u] <- paste0(x, "/", y)[u]; s[u & x != y] <- 1L }
  if (site$kind[j] == "miss") { u <- r < 0.1; g[u] <- ".|."; s[u] <- 2L }
  if (site$kind[j] == "half") { u <- r < 0.1; g[u] <- paste0(".|", y)[u]; s[u] <- 2L }
  if (site$kind[j] == "hap") { u <- r < 0.5; g[u] <- x[u]; y[u] <- x[u]; u <- r < 0.05; g[u] <- "."; s[u] <- 2L }
  ds <- paste(rep("0.1", site$k[j]), collapse = ",")
  if (site$kind[j] == "GT:DS") g <- paste0(g, ":", ds)
  if (site$kind[j] == "DS:GT") g <- paste0(ds, ":", g)
  a[, j] <- x; b[, j] <- y; st[, j] <- s
  txt[j] <- paste(c(site$chr[j], site$pos[j], paste0("v", j), "A", paste(nt[seq_len(site$k[j])], collapse = ","), ".",
                    "PASS", paste0("X=", strrep("y", if (j %% 100 == 0) 90000 else sample(c(1, 300), 1))),
                    if (grepl(":", site$kind[j])) site$kind[j] else "GT", g), collapse = "\t")
}
header <- c("##fileformat=VCFv4.2", '##INFO=<ID=X,Number=1,Type=String,Description="x">',
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="g">', '##FORMAT=<ID=DS,Number=A,Type=Float,Description="d">',
            "##contig=<ID=chr1,length=248956422>", "##contig=<ID=chr2,length=242193529>",
            paste(c("#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", paste0("s", 1:n)), collapse = "\t"))
run <- function(...) stopifnot(system(paste(...)) == 0L)
write_vcf <- function(name, lines, index) {
  p <- file.path(dir, name)
  writeLines(c(header, lines), p)
  run("bgzip -f", p)
  if (index != "") run("bcftools index -f", index, paste0(p, ".gz"))
  paste0(p, ".gz")
}
files <- c(tbi = write_vcf("tbi.vcf", txt, "-t"), csi = write_vcf("csi.vcf", txt, "-c"), none = write_vcf("none.vcf", txt, ""))

line <- rep(seq_len(m), site$k); alt <- sequence(site$k)    # one variant per ALT allele
name <- paste(sub("chr", "", site$chr[line]), site$pos[line], nt[alt], "A", sep = ":")
count <- function(v, i) {
  g <- (a[i, line[v], drop = FALSE] == rep(alt[v], each = length(i))) + (b[i, line[v], drop = FALSE] == rep(alt[v], each = length(i)))
  g[st[i, line[v], drop = FALSE] == 2L] <- NA
  g
}
check <- function(gf, v, i, threads) {  # v: the variants gf must hold; i: the samples to read
  stopifnot(identical(paste(gf$variants$CHR, gf$variants$BP, gf$variants$A1, gf$variants$A2, sep = ":"), name[v]),
            identical(gf$samples$iid, paste0("s", 1:n)))
  g <- count(v, i)
  X <- geno_open(file = gf, sample_vec = i, threads = threads)
  stopifnot(all(X$n_miss == colSums(is.na(g))), isTRUE(all.equal(unname(X$A1Freq), unname(colMeans(g, na.rm = TRUE)) / 2)))
  M <- as.matrix(geno_open(file = gf, sample_vec = i, scale = FALSE, threads = threads))
  stopifnot(all(M == g, na.rm = TRUE))
  h <- geno_haplotype(file = gf, sample_vec = i, threads = threads)
  s <- st[i, line[v], drop = FALSE]; av <- rep(alt[v], each = length(i))
  x <- (a[i, line[v], drop = FALSE] == av) + 0L; y <- (b[i, line[v], drop = FALSE] == av) + 0L
  un <- s == 2L | (s == 1L & x + y > 0)
  x[un] <- NA; y[un] <- NA
  stopifnot(identical(unname(h$h1), unname(x)), identical(unname(h$h2), unname(y)),
            identical(h$n_missing, as.integer(colSums(s == 2L))), identical(h$n_unphased, as.integer(colSums(s == 1L & un))))
  H <- hap_open(file = gf, sample_vec = i, threads = threads)
  stopifnot(all(hap_table(H, matrix(seq_len(H$p)))[, 2L] == colSums(x, na.rm = TRUE) + colSums(y, na.rm = TRUE)))
}
all_v <- seq_along(line)
for (f in files) for (threads in c(1L, 4L)) check(geno_file(vcffile = f, threads = threads), all_v, seq_len(n), threads)
check(geno_file(vcffile = files[["tbi"]]), all_v, sample.int(n, 150L), 2L)

# regions, with each index and without one; several that overlap; a label without "chr"
pos <- site$pos[line]; chr <- site$chr[line]
for (r in 1:40) {
  k <- sample(c("chr1", "chr2"), 1); q <- sort(sample(pos[chr == k], 2)); q2 <- q + c(-50, 100)
  want <- which(chr == k & pos >= q[1] & pos <= q[2])
  want2 <- which(chr == k & pos >= q2[1] & pos <= q2[2] | chr == "chr2" & pos == pos[length(pos)])
  for (f in files) {
    check(geno_file(vcffile = f, region = sprintf("%s:%d-%d", if (r %% 2) k else sub("chr", "", k), q[1], q[2])), want, 1:20, 2L)
    check(geno_file(vcffile = f, region = c(sprintf("chr2:%d", pos[length(pos)]), sprintf("%s:%d-%d", k, q2[1], q2[2]),
                                            sprintf("%s:%d-%d", k, q[1], q[2]))), sort(unique(c(want, want2))), 1:20, 2L)
  }
}
check(geno_file(vcffile = files[["csi"]], region = "2"), which(chr == "chr2"), seq_len(n), 2L)

# what must stop
stops <- function(expr, text) {
  e <- tryCatch({ expr; "" }, error = conditionMessage)
  if (!grepl(text, e)) stop("expected '", text, "', got '", e, "'")
}
stops(geno_file(vcffile = files[["tbi"]], region = "chr7:1-100"), "No variant")
stops(geno_file(vcffile = files[["tbi"]], region = "chr1:9-3"), "ends before")
raw <- readBin(files[["none"]], "raw", file.size(files[["none"]]))
cut <- file.path(dir, "cut.vcf.gz"); writeBin(raw[seq_len(length(raw) %/% 2)], cut)
stops(geno_file(vcffile = cut), "ends inside")
plain <- file.path(dir, "gzip.vcf.gz"); con <- gzfile(plain, "w"); writeLines(c(header, txt[1:3]), con); close(con)
stops(geno_file(vcffile = plain), "bgzip")
bad <- function(l) write_vcf("bad.vcf", l, "")
stops(geno_open(file = geno_file(vcffile = bad(sub("\t[^\t]*$", "", txt[1])))), "fewer samples")
stops(geno_open(file = geno_file(vcffile = bad(paste0(txt[1], "\t0|0")))), "more samples")
stops(geno_open(file = geno_file(vcffile = bad(sub("\t[^\t]*$", "\t0|x", txt[1])))), "genotype")
unlink(dir, recursive = TRUE)
cat("vcf_read: all checks passed\n")
