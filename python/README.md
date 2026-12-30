# plink4py

Fast computation on PLINK BED / PGEN and phased VCF genotypes, for Python. It stands on the C++ core of the R package
plink4r, uses the same function names and gives the same numbers.

```
pip install .        # from the root of the repository: a C++17 compiler with OpenMP, zlib
```

```python
import numpy as np, pandas as pd, plink4py as p4

f = p4.geno_file(pgenfile="chr16")                       # or bedfile=, or vcffile=, region="chr16:53700000-53800000"
f.variants, f.samples                                    # pandas tables

# The computing interface: genotypes at 2 bits a cell, and their products
rows = f.variants.query("CHR == 16 and 53700000 <= BP <= 53800000").index
X = p4.geno_open(f, snp_vec=rows, scale=True)
XtX = p4.geno_crossprod(X)                               # X'X
Xty = p4.geno_crossprod(X, y)                            # X'y
Xb  = X @ b                                              # X b
R   = p4.geno_cor(X)                                     # LD
G   = X[:, :10]                                          # a part of it as a NumPy array

# Phased genotypes
H = p4.hap_open(f, snp_vec=rows)
p4.hap_table(H, [[0, 1], [0, 2]])                        # haplotype counts 00, 10, 01, 11 of pairs of variants

# Association
null = p4.null_fit(d["bmi"], d[["age", "sex", "smoke"]], id=d["IID"])        # family=, kinship=, status=
p4.gwas(null, f, "bmi.txt")
p4.gxe(null, "smoke", f, "bmi_smoke.txt")
pd.read_csv("bmi.txt", sep="\t")
```

Rows and columns are counted from 0. An unknown haplotype is -1. `null_model()` takes a fit of statsmodels in place of
`null_fit()`. `help(p4.gwas)` and so on describe the arguments.

Not here yet, use the R package: xQTL scans, scores, imputation, summary statistics, writing genotype files.
