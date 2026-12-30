"""Association scans of a genotype file."""

import os
import time


from . import _core
from ._match import match
from .geno_file import GenoFile
from .null_model import NullModel
from .resources import plink4r_resources


def gwas(null, file, out, robust=False, threads=0, mem_gb=0.0, block=256, rank_tol=1e-10, spa_p=0.05, anchor=None):
    """Test every variant of a file for association with one phenotype.

    null: a null_fit() or null_model() result; all its samples must be in the file. file: a geno_file() result.
    out: the tab-separated file to write, one row per variant in file order: CHR, BP, A1, A2, A1Freq, N, BETA (per copy of A1),
        SE, T or Z, P (and SE_ROBUST, P_ROBUST). Read it with pandas.read_csv(out, sep="\\t").
    robust: linear and Bernstein models of unrelated samples: add the sandwich standard errors.
    block: variants per thread at a time. rank_tol: a variant of which the covariates leave at most this part has no statistics.
    spa_p: logistic and Cox: P values of at most this are computed by the saddlepoint approximation (0: never).
    anchor: logistic: the number of imaginary samples that hold BETA there (None: the square root of the cases; 0: none).

    Returns a dict that describes the run.
    """
    run = _Run(null, file, out, robust, threads, mem_gb, block, rank_tol, spa_p, anchor)
    return run.report(_core.gwas_scan(file._table, run.out, "T" if null.family == "gaussian" else "Z", run.rows, null._null, run.set))


def gxe(null, exposure, file, out, int_covar=None, center=True, robust=None, threads=0, mem_gb=0.0, block=256, rank_tol=1e-10,
        spa_p=0.05, anchor=None):
    """Test the interaction of every variant with one or more exposures.

    exposure: covariates of the null model (columns of null.X), tested together. int_covar: covariates whose interaction with
    the variant is adjusted for, not tested. center: centre them, so that BETA_G is the effect at their mean. robust: None:
    for linear and Bernstein models of unrelated samples. The other arguments, and the value, as gwas().

    Columns of out after N: BETA_MARGINAL, BETA_G and BETA_GxE_<name> with their SE and P, P_INT (all interactions) and
    P_JOINT (the variant and its interactions).
    """
    exposure = [exposure] if isinstance(exposure, str) else list(exposure)
    int_covar = [int_covar] if isinstance(int_covar, str) else list(int_covar or [])
    if not exposure:
        raise ValueError("Give at least one exposure.")
    if set(exposure) & set(int_covar):
        raise ValueError("A covariate is given both as exposure and as int_covar.")
    terms = list(dict.fromkeys(exposure + int_covar))
    unknown = [t for t in terms if t not in null.X.columns]
    if unknown:
        raise ValueError(f"Not a covariate of the null model: {', '.join(map(str, unknown))}.")
    E = null.X[terms].to_numpy(float)
    if (E.min(axis=0) == E.max(axis=0)).any():
        raise ValueError("An exposure or interaction covariate is constant among the analysed samples.")
    if center:
        E = E - E.mean(axis=0)
    run = _Run(null, file, out, null.robust if robust is None else robust, threads, mem_gb, block, rank_tol, spa_p, anchor)
    return run.report(_core.gxe_scan(file._table, run.out, run.rows, null._null, E, [str(t) for t in terms],
                                     len(dict.fromkeys(exposure)), run.set))


class _Run:
    """What gwas() and gxe() share: the checked arguments, and the report."""

    def __init__(self, null, file, out, robust, threads, mem_gb, block, rank_tol, spa_p, anchor):
        self.start = time.perf_counter()
        if not isinstance(null, NullModel):
            raise TypeError("null must be a result of null_fit() or null_model().")
        if not isinstance(file, GenoFile):
            raise TypeError("file must be a geno_file() result.")
        self.null, self.out = null, os.path.abspath(os.path.expanduser(os.fspath(out)))
        if not os.path.isdir(os.path.dirname(self.out)):
            raise FileNotFoundError(f"No such directory: {os.path.dirname(self.out)}")
        self.rows = match(null.ids, file.samples["iid"])
        lost = int((self.rows < 0).sum())
        if lost:
            raise ValueError(f"{lost} of the {null.n} samples of the null model are not in the genotype file.")
        if anchor is not None and not 0 <= anchor < float("inf"):
            raise ValueError("anchor must be a number of samples, or None.")
        r = plink4r_resources(threads, mem_gb)
        self.set = _core.AssocSettings(bool(robust), rank_tol, spa_p, -1.0 if anchor is None else float(anchor), r["threads"],
                                       r["mem_gb"], int(block))

    def report(self, r):
        return {"out": self.out, "samples": self.null.n, "family": self.null.family,
                **{k: getattr(r, k) for k in ("variants", "bytes", "monomorphic", "singular", "block", "threads", "mem_gb", "simd",
                                              "dosage")},
                "seconds": time.perf_counter() - self.start}
