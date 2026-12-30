"""Finding samples and variants in the tables of a file."""

import numpy as np
import pandas as pd


def match(x, table):
    """The first place of every x in table, -1 where there is none."""
    ix = pd.Index(table)
    first = np.flatnonzero(~ix.duplicated())
    at = ix[first].get_indexer(pd.Index(x))
    return np.where(at >= 0, first[at], -1).astype(np.int32)


def is_names(x):
    if isinstance(x, slice):
        return False
    x = np.asarray(x)
    return x.dtype.kind in "OUST" and x.size > 0


def rows(x, n, what):
    """x (None: all; a slice, a mask or row numbers from 0) as row numbers below n."""
    if x is None:
        return np.arange(n, dtype=np.int32)
    if isinstance(x, slice):
        return np.arange(n, dtype=np.int32)[x]
    x = np.asarray(x)
    if x.dtype == bool:
        if x.shape != (n,):
            raise IndexError(f"a mask of {what} must have {n} values.")
        return np.flatnonzero(x).astype(np.int32)
    if x.size == 0:
        return np.empty(0, np.int32)
    if x.dtype.kind not in "iu" or x.ndim != 1:
        raise IndexError(f"{what} must be names, whole numbers, a mask or a slice.")
    if x.min() < 0 or x.max() >= n:
        raise IndexError(f"{what} must lie between 0 and {n - 1}.")
    return x.astype(np.int32)


def found(at, x, what):
    """at, unless a name was not found."""
    miss = np.flatnonzero(at < 0)
    if miss.size:
        raise KeyError(f"{miss.size} entries of {what} are not in the file, e.g. {np.asarray(x)[miss[0]]}")
    return at
