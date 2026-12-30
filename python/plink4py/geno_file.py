"""Opening a genotype file: its variants and samples."""

import contextlib
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

from . import _core
from ._match import found, is_names, match, rows
from .resources import n_threads


class GenoFile:
    """An opened BED, PGEN or VCF file (see geno_file).

    type: "bed", "pgen" or "vcf"; path: the file.
    variants: DataFrame CHR, BP, A1 (the counted allele), A2; its index is the row by which a variant is asked for.
    samples: DataFrame fid, iid.
    """

    def __init__(self, table, type, path):
        self._table, self.type, self.path = table, type, path
        v = table.variants()
        fid, iid = table.samples()
        self.variants = pd.DataFrame({"CHR": _integers(v["CHR"]), "BP": _integers(v["BP"]),
                                      "A1": _alleles(v["A1"], v["alleles"]), "A2": _alleles(v["A2"], v["alleles"])})
        self.samples = pd.DataFrame({"fid": fid, "iid": iid})

    def __repr__(self):
        return f"{self.type} file {self.path}: {len(self.samples)} samples, {len(self.variants)} variants"

    def variant_rows(self, snp_vec=None):
        """The rows of the variants named CHR:BP:A1:A2, or given by row, mask or slice; None: all."""
        if snp_vec is None or not is_names(snp_vec):
            return rows(snp_vec, len(self.variants), "snp_vec")
        x = np.asarray(snp_vec).astype(str)
        # only the variants at the positions asked for are named
        bp = pd.to_numeric(pd.Series(x).str.split(":").str[1], errors="coerce")
        at = np.flatnonzero(self.variants["BP"].isin(bp.dropna()).to_numpy())
        place = match(x, variant_names(self.variants.iloc[at]))
        return found(np.where(place >= 0, at[place] if at.size else -1, -1).astype(np.int32), x, "snp_vec")

    def sample_rows(self, sample_vec=None):
        """The rows of the samples named by IID (or FID_IID), or given by row, mask or slice; None: all."""
        if sample_vec is None or not is_names(sample_vec):
            return rows(sample_vec, len(self.samples), "sample_vec")
        x = np.asarray(sample_vec).astype(str)
        at = match(x, self.samples["iid"])
        if (at < 0).any():
            at = np.where(at < 0, match(x, self.samples["fid"] + "_" + self.samples["iid"]), at)
        return found(at, x, "sample_vec")


def geno_file(bedfile=None, pgenfile=None, vcffile=None, region=None, field="GT", filter=None, threads=0):
    """Open a BED, PGEN or VCF file: its variant and sample tables, read once, without the genotypes.

    bedfile, pgenfile: path or prefix; the .bim / .fam, or the .pvar (or .pvar.zst) / .psam, stand beside it.
    vcffile: a VCF compressed with bgzip; with its .tbi or .csi beside it several threads read it and `region` goes straight
        to its part of the file.
    region: for a VCF, "16", "chr16:53700000", "chr16:53700000-53800000" (both ends included) or a list of them.
    field: for a VCF, "GT" (hard calls) or "DS" (dosages).
    filter: for a VCF, the value or values of its FILTER column to take, e.g. "PASS".

    A line with several ALT alleles is one variant per allele, each the count of that one. CHR is a number: 1 to 22, 23 = X
    (its pseudo-autosomal parts too), 24 = Y, 26 = MT, missing for any other label.
    """
    if sum(x is not None for x in (bedfile, pgenfile, vcffile)) != 1:
        raise ValueError("Give exactly one of bedfile, pgenfile and vcffile.")
    if vcffile is not None:
        if field not in ("GT", "DS"):
            raise ValueError('field must be "GT" or "DS".')
        path = _existing(vcffile)
        index = next((path + e for e in (".tbi", ".csi") if os.path.exists(path + e)), "")
        chrom, beg, end = _regions(region)
        filter = [filter] if isinstance(filter, str) else list(filter or [])
        return GenoFile(_core.open_vcf_table(path, index, chrom, beg, end, filter, field == "DS", n_threads(threads)), "vcf", path)
    if region is not None or field != "GT" or filter is not None:
        raise ValueError("region, field and filter are for a VCF.")
    if bedfile is not None:
        base = _prefix(bedfile, ".bed")
        path = _existing(base + ".bed")
        return GenoFile(_core.open_geno_table(path, True, _existing(base + ".bim"), _existing(base + ".fam")), "bed", path)
    base = _prefix(pgenfile, ".pgen")
    path = _existing(base + ".pgen")
    with _plain_text(base + ".pvar") as pvar:
        return GenoFile(_core.open_geno_table(path, False, pvar, _existing(base + ".psam")), "pgen", path)


def variant_names(v):
    """The names CHR:BP:A1:A2 of the rows of a variant table."""
    text = lambda x: x.astype("string").fillna("NA").astype(object)
    return (text(v["CHR"]) + ":" + text(v["BP"]) + ":" + text(v["A1"]) + ":" + text(v["A2"])).to_numpy(dtype=object)


def _integers(x):
    return pd.arrays.IntegerArray(x, x < 0)


def _alleles(code, alleles):
    text, place = np.unique(np.asarray(alleles, dtype=object), return_inverse=True)  # "a" and "A" are one allele here
    return pd.Categorical.from_codes(place[code], text)


def _existing(path):
    path = os.path.abspath(os.path.expanduser(os.fspath(path)))
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def _prefix(path, ending):
    path = os.path.expanduser(os.fspath(path))
    return path[:-len(ending)] if path.lower().endswith(ending) else path


def _regions(region):
    if region is None:
        return [], [], []
    chrom, beg, end = [], [], []
    for r in [region] if isinstance(region, str) else region:
        m = re.fullmatch(r"([^:]+)(?::(\d+)(?:-(\d+))?)?", r)
        if not m:
            raise ValueError('region must be written "chr16", "chr16:100" or "chr16:100-200".')
        b = float(m[2] or 1)
        e = min(float(m[3] or m[2] or 2**31 - 1), 2.0**31 - 1)
        if b > e:
            raise ValueError(f"region ends before it starts: {r}")
        chrom.append(m[1]); beg.append(b); end.append(e)
    return chrom, beg, end


@contextlib.contextmanager
def _plain_text(path):
    """path, or path + ".zst" expanded into a temporary file for as long as it is read."""
    if os.path.exists(path):
        yield _existing(path)
        return
    source = _existing(path + ".zst")
    with tempfile.TemporaryDirectory() as d:
        plain = os.path.join(d, "table.pvar")
        with open(plain, "wb") as out:
            _expand_zst(source, out)
        yield plain


def _expand_zst(source, out):
    try:
        from compression import zstd  # Python 3.14
    except ImportError:
        try:
            import zstandard as zstd
        except ImportError:
            if not shutil.which("zstdcat"):
                raise RuntimeError(f"To read {source} install the package zstandard, or the program zstd.") from None
            subprocess.run(["zstdcat", source], stdout=out, check=True)
            return
    with zstd.open(source, "rb") as f:
        shutil.copyfileobj(f, out, 1 << 24)
