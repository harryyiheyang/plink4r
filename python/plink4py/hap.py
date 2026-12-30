"""The haplotypes of a phased PGEN or VCF file."""

import numpy as np

from . import _core
from ._match import found, is_names, match
from .geno_file import variant_names
from .resources import n_threads


def _asked(file, snp_vec, sample_vec):
    if file.type == "bed":
        raise ValueError("A BED file holds no phase: give a PGEN or VCF.")
    v, s = file.variant_rows(snp_vec), file.sample_rows(sample_vec)
    table = file.variants.iloc[v].reset_index(drop=True)
    table.insert(0, "snp", variant_names(table))
    table["row"] = v
    return v, s, table, file.samples.iloc[s].reset_index(drop=True)


class Hap:
    """The haplotypes as bits (see hap_open). shape: haplotypes (2 per sample) x variants.

    variants: DataFrame snp, CHR, BP, A1 (the allele counted), A2, row, n_unphased, n_missing; samples: DataFrame fid, iid.
    """

    def __init__(self, store, variants, samples):
        self._store, self.samples, self.shape = store, samples, (store.n_hap, store.p)
        self.variants = variants.assign(n_unphased=store.n_unphased, n_missing=store.n_missing)

    def __repr__(self):
        return (f"haplotypes: {self.shape[0]} haplotypes x {self.shape[1]} variants "
                f"({int((self.variants['n_unphased'] > 0).sum())} with an unphased heterozygote)")


def hap_open(file, snp_vec=None, sample_vec=None, threads=0):
    """Read the haplotypes of a phased PGEN or VCF into memory at 2 bits a haplotype, for hap_table().

    A homozygote and a phased heterozygote are known on both haplotypes; a missing call (n_missing) and an unphased
    heterozygote that carries A1 (n_unphased) are unknown on both. Arguments as geno_open().
    """
    v, s, variants, samples = _asked(file, snp_vec, sample_vec)
    return Hap(_core.hap_open(file._table, v, s, n_threads(threads)), variants, samples)


def hap_table(H, snps):
    """Haplotype counts of tuples of k variants (1 <= k <= 30).

    snps: one tuple, or a matrix with one tuple per row; names, or columns of H. Returns one row per tuple with 2^k counts:
    column sum_v x_v 2^v counts the haplotypes, known at all k, that carry (x_v = 1) or do not carry (0) A1 of variant v;
    for k = 2 the columns are 00, 10, 01, 11.
    """
    snps = np.asarray(snps)
    tuples = snps.reshape(1, -1) if snps.ndim < 2 else snps
    if is_names(tuples):
        tuples = found(match(tuples.ravel(), H.variants["snp"]), tuples.ravel(), "snps").reshape(tuples.shape)
    elif tuples.dtype.kind not in "iu":
        raise TypeError("snps must be names or columns.")
    return _core.hap_table(H._store, tuples)


def geno_haplotype(file, snp_vec=None, sample_vec=None, threads=0):
    """The two haplotypes of every sample as matrices.

    Returns a dict: h1, h2 (samples x variants; 1 where the haplotype carries A1, 0 where not, -1 where unknown), variants
    (with n_unphased and n_missing, the samples of each kind of -1), samples, and phased (no heterozygote lacks its phase).
    """
    v, s, variants, samples = _asked(file, snp_vec, sample_vec)
    h1, h2, n_unphased, n_missing = _core.haplotypes(file._table, v, s, n_threads(threads))
    return {"h1": h1, "h2": h2, "variants": variants.assign(n_unphased=n_unphased, n_missing=n_missing), "samples": samples,
            "phased": bool((n_unphased == 0).all())}
