# Build the gcorreml snp_table from SBayesRC snp.info, adding synthetic annotation columns
# for the genome-wide simulation: coding ~ Bernoulli(0.1), score ~ Uniform(0,1),
# nullbin ~ Bernoulli(0.2) (a true-zero annotation for the shrinkage check).
import sys

import numpy as np

info, out, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
rng = np.random.default_rng(seed)
with open(info) as f, open(out, "w") as o:
    header = f.readline().split()
    ci = {n: i for i, n in enumerate(header)}
    o.write("SNP\tBlock\tA1\tA2\tcoding\tscore\tnullbin\n")
    for line in f:
        r = line.split()
        a = rng.random(3)
        o.write(
            f"{r[ci['ID']]}\t{r[ci['Block']]}\t{r[ci['A1']]}\t{r[ci['A2']]}\t"
            f"{int(a[0] < 0.1)}\t{a[1]:.6f}\t{int(a[2] < 0.2)}\n"
        )
