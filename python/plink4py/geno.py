"""Genotype matrices held in memory at 2 bits a cell, and their products."""

import numpy as np

from . import _core
from ._match import found, is_names, match, rows
from .geno_file import GenoFile, variant_names
from .resources import n_threads


class Geno:
    """A samples x variants genotype matrix in memory (see geno_open).

    X[i, j] gives a part of it as an ordinary array (j: columns or names), X @ B the product with a dense matrix or vector.

    variants: DataFrame snp (the name CHR:BP:A1:A2), CHR, BP, A1 (the counted allele), A2, row (its row in the file),
        A1Freq, mean, sd, n_miss, one row per column of X.
    samples: DataFrame fid, iid, one row per row of X.
    scale: whether X[i, j] and the products are those of the standardized matrix; dosage: whether the file holds dosages.
    """

    def __init__(self, store, variants, samples, scale, threads):
        self._store, self.variants, self.samples, self.scale, self.threads = store, variants, samples, scale, threads
        info = store.info()
        self.shape, self.dosage, self.nbytes = (info["n"], info["p"]), info["dosage"], int(info["bytes"])
        self.variants = variants.assign(A1Freq=info["af"], mean=info["mean"], sd=info["sd"], n_miss=info["n_miss"].astype(int))

    ndim = 2

    def __repr__(self):
        return (f"genotype matrix: {self.shape[0]} samples x {self.shape[1]} variants, {'dosages' if self.dosage else 'hard calls'}, "
                f"scale = {self.scale} ({self.nbytes / 1e9:.2f} GB in memory)")

    def __getitem__(self, key):
        i, j = key if isinstance(key, tuple) else (key, slice(None))
        if isinstance(j, str):
            j = [j]
            one_col = True
        else:
            one_col = isinstance(j, (int, np.integer))
        one_row = isinstance(i, (int, np.integer))
        r = rows(_axis(i, self.shape[0]), self.shape[0], "rows")
        c = found(match(j, self.variants["snp"]), j, "columns") if is_names(j) else rows(_axis(j, self.shape[1]), self.shape[1], "columns")
        G = _core.geno_dense(self._store, r, c, self.scale, self.threads)
        return G[0 if one_row else slice(None), 0 if one_col else slice(None)]

    def __array__(self, dtype=None, copy=None):
        G = self[:, :]
        return G if dtype is None else G.astype(dtype)

    def __matmul__(self, B):
        return geno_multiply(self, B)


def _axis(x, n):
    """An index of numpy's kind: one number, or numbers below 0 counted from the end, as an array."""
    if isinstance(x, slice):
        return x
    x = np.atleast_1d(np.asarray(x))
    return np.where(x < 0, x + n, x) if x.dtype.kind in "iu" else x


def geno_open(file, snp_vec=None, sample_vec=None, scale=True, threads=0):
    """Read genotypes of a file into memory at 2 bits a cell (dosages: and their part off the hard call).

    file: a geno_file() result. snp_vec, sample_vec: the variants (names CHR:BP:A1:A2) and samples (IIDs), or rows of
    file.variants and file.samples, in the order wanted; None: all. Values count A1. A missing hard call takes the variant's
    lower median, a missing dosage its mean.
    """
    if not isinstance(file, GenoFile):
        raise TypeError("file must be a geno_file() result.")
    v, s = file.variant_rows(snp_vec), file.sample_rows(sample_vec)
    threads = n_threads(threads)
    table = file.variants.iloc[v].reset_index(drop=True)
    table.insert(0, "snp", variant_names(table))
    table["row"] = v
    return Geno(_core.geno_open(file._table, v, s, threads), table, file.samples.iloc[s].reset_index(drop=True), bool(scale), threads)


def geno_crossprod(X, M=None):
    """X'X, or X'M for a dense M with one row per sample (a vector gives a vector)."""
    if M is None:
        return _core.geno_xtx(X._store, X.scale, X.threads)
    M = np.asarray(M, dtype=float)
    out = _core.geno_xtm(X._store, M.reshape(len(M), -1), X.scale, X.threads)
    return out[:, 0] if M.ndim == 1 else out


def geno_multiply(X, B):
    """X B for a dense B with one row per variant (a vector gives a vector)."""
    B = np.asarray(B, dtype=float)
    out = _core.geno_mx(X._store, B.reshape(len(B), -1), X.scale, X.threads)
    return out[:, 0] if B.ndim == 1 else out


def geno_wcrossprod(X, w):
    """X' diag(w) X for one finite weight per sample."""
    return _core.geno_xtwx(X._store, np.asarray(w, dtype=float), X.scale, X.threads)


def geno_wcrossprod_bin(X, w):
    """X' diag(u) X and u, the weights w averaged over groups of 64 samples with neighbouring weights: much faster than
    geno_wcrossprod() for hard calls."""
    return _core.geno_xtwx_bin(X._store, np.asarray(w, dtype=float), X.scale, X.threads)


def geno_cor(A, B=None):
    """The correlations of the columns of A with those of B (None: A), over the same samples; NaN for a constant column."""
    if B is not None and not A.samples["iid"].equals(B.samples["iid"]):
        raise ValueError("A and B must hold the same samples in the same order.")
    return _core.geno_cor(A._store, None if B is None else B._store, A.threads)
