# plink4r

Fast computation on compressed genotypes in R: PLINK BED and PGEN files and phased VCF files, held in memory at 2 bits a cell.

- **Computing interface**: X'X, X'M, XB, weighted products, correlations and haplotype tables of the genotype matrix, from R or
  from the C++ code of other packages (`inst/include/plink4r_api.h`).
- **GWAS and gene-environment interaction**: linear, logistic, Cox and transformation (Bernstein) models, with or without a sparse
  kinship; cis-xQTL scans of many outcomes.
- **Polygenic scores**, and their weights from summary statistics (SBayesRC, several traits together).
- **Editing**: subsetting, putting files on common alleles, merging, filling missing calls, writing BED, PGEN and VCF.
- **Summary statistics**: checks, detection of flipped alleles and imputation from an LD panel.

The computations are in C++ (`src/core`) and choose AVX2 or AVX-512 when the machine has them.

## Installation

```r
# install.packages("remotes")
remotes::install_github("harryyiheyang/plink4r")
```

A C++17 compiler and GNU make are needed (Windows: Rtools).

## Tutorial

A small file to work with: 1,000 people, 500 variants.

```r
library(plink4r)
library(data.table)
set.seed(1)
G <- sapply(runif(500, 0.05, 0.5), function(p) rbinom(1000, 2, p))
X <- geno_construct(G, snp = paste0("16:", 53700000 + 100 * 1:500, ":A:G"), sample = paste0("s", 1:1000))
file <- file.path(tempdir(), "toy")
geno_write(X, file, "pgen", hard_call = 0.1)
```

### Open a file

```r
f <- geno_file(pgenfile = file)       # or bedfile =, or vcffile = , region = "chr16:53700000-53800000"
f$variants[1:3]
f$samples[1:3]
X <- geno_open(file = f, snp_vec = which(f$variants$BP < 53710000))
X
```

`A1` is the counted allele: ALT of a PGEN or VCF, column 5 of a `.bim`.

### Products

```r
R   <- geno_cor(X)                      # LD
XtX <- geno_crossprod(X)                # X'X of the standardized genotypes
Xty <- geno_crossprod(X, rnorm(1000))   # X'y
Xb  <- geno_multiply(X, rnorm(ncol(X))) # X b
X[1:3, 1:4]                             # a part as an ordinary matrix
```

### GWAS and gene-environment interaction

```r
d <- data.frame(IID = f$samples$iid, age = rnorm(1000, 50, 10), smoke = rbinom(1000, 1, 0.3))
d$bmi <- 25 + 0.05 * d$age + 0.8 * G[, 7] + 1.5 * G[, 90] * d$smoke + rnorm(1000, 0, 3)

null <- null_fit(bmi ~ age + smoke, d)  # family = "binomial", "cox", "bernstein"; kinship = for relatives
gwas(null, file.path(tempdir(), "bmi.txt"), file = f)
head(fread(file.path(tempdir(), "bmi.txt"))[order(P)], 3)

gxe(null, "smoke", file.path(tempdir(), "bmi_smoke.txt"), file = f)
head(fread(file.path(tempdir(), "bmi_smoke.txt"))[order(P_INT)], 3)
```

A model fitted by `lm()`, `glm()`, `mgcv::gam()`, `survival::coxph()` or `tram::BoxCox()` can take the place of `null_fit()`:
see `?null_model`.

### Many outcomes, each with the variants around it

```r
genes <- data.frame(IID = f$samples$iid, geneA = rnorm(1000) + 0.5 * G[, 40], geneB = rnorm(1000))
where <- data.frame(Outcome = c("geneA", "geneB"), CHR = 16, Start = c(53703500, 53730000), End = c(53704500, 53731000))
xqtl(genes, where, out = file.path(tempdir(), "cis.parquet"), file = f, window = 5000)
arrow::read_parquet(file.path(tempdir(), "cis.parquet")) |> as.data.table() |> head(3)
```

### Polygenic scores

```r
w <- fread(file.path(tempdir(), "bmi.txt"))[, .(CHR, BP, A1, A2, A1Freq, BETA)]
prs <- geno_score(weights = w, score_cols = "BETA", file = f)
head(prs$sum)
```

`sbayesrc()` makes the weights of many traits at once from their summary statistics and an LD panel; see `?sbayesrc`.

### Several files

```r
A <- geno_open(file = f, sample_vec = 1:600, snp_vec = 1:300)
B <- geno_open(file = f, sample_vec = 601:1000, snp_vec = 1:300)
both <- geno_merge(geno_harmonise(list(A, B)))   # one counted allele per variant, then all samples and variants
geno_write(both, file.path(tempdir(), "both"), "bed", hard_call = 0.1)
```

## Related programs

plink4py is the Python package and plink4cpp the command-line program with the same core; each stands on its own.

## Licence

GPL-3 or later. `inst/COPYRIGHTS` lists the code of others in the package.
