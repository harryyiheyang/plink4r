"""plink4py: fast computation on PLINK BED / PGEN and phased VCF genotypes.

The functions carry the names they have in the R package plink4r and give the same numbers: both are thin layers on one
C++ core. Rows, columns and samples are counted from 0, as everywhere in Python.
"""

from .assoc import gwas, gxe
from .geno import Geno, geno_cor, geno_crossprod, geno_multiply, geno_open, geno_wcrossprod, geno_wcrossprod_bin
from .geno_file import GenoFile, geno_file
from .hap import Hap, geno_haplotype, hap_open, hap_table
from .null_model import NullModel, bernstein_para, null_fit, null_model, reml_tau_para
from .resources import plink4r_resources

__version__ = "1.1.0"
__all__ = ["GenoFile", "geno_file", "Geno", "geno_open", "geno_crossprod", "geno_multiply", "geno_wcrossprod",
           "geno_wcrossprod_bin", "geno_cor", "Hap", "hap_open", "hap_table", "geno_haplotype", "NullModel", "null_model",
           "null_fit", "reml_tau_para", "bernstein_para", "gwas", "gxe", "plink4r_resources"]
