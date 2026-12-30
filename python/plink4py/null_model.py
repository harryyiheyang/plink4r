"""The null model of a scan: the phenotype on the covariates, without a variant."""

import math
import warnings

import numpy as np
import pandas as pd

from . import _core
from ._match import match

_MU_MIN = 1e-10  # fitted probabilities are held this far from 0 and 1, expected events from 0
_KIND = {"gaussian": "linear", "binomial": "logistic", "cox": "Cox", "bernstein": "transformation (Bernstein)"}


class NullModel:
    """What gwas() and gxe() test every variant against (see null_fit and null_model).

    ids: the samples; family; n; rank: of the covariates; est: dict of the estimates; X: DataFrame of the covariates without
    the intercept, whose columns gxe() can take as exposures.
    """

    def __init__(self, null, ids, family, X, est, robust):
        self._null, self.ids, self.family, self.X, self.est, self.robust = null, ids, family, X, est, robust
        self.n, self.rank = len(ids), len(est["beta"])

    def __repr__(self):
        return f"null model: {_KIND[self.family]}, {self.n} samples, covariates of rank {self.rank}: {', '.join(map(str, self.X.columns))}"


def reml_tau_para():
    """Defaults of null_fit() with a kinship and for the Cox model; their meaning is that of reml_tau_para() in R."""
    return dict(h_max=0.999, tol=1e-6, max_iter=50, max_eval=100, mu_eps=1e-10, start_iter=2, h_window=0.1, f_tol=1e-8,
                kin_scale=2.0, diag=1.0, rank_tol=1e-10, n_interval=10)


def bernstein_para():
    """Defaults of null_fit(family="bernstein"); their meaning is that of bernstein_para() in R."""
    return dict(order=6, tail=0.005, max_iter=100, tol=1e-5, rank_tol=1e-10, h_max=0.999, h_tol=1e-6, max_eval=100,
                kin_scale=2.0, diag=1.0)


def null_fit(y, X=None, id=None, family="gaussian", status=None, kinship=None, para=None):
    """Fit the null model of a scan.

    y: the phenotype, one value per sample (0/1 or 1/2 for a logistic model; the follow-up time of a Cox model, with status
        its 0/1 event indicator).
    X: the covariates, numeric, as a DataFrame or matrix, or None. An intercept is added. Expand a category yourself, e.g.
        with pandas.get_dummies(..., drop_first=True).
    id: the sample IDs (IID of the genotype file).
    family: "gaussian", "binomial", "cox" or "bernstein" (linear after an estimated increasing transformation of y).
    kinship: None, or the related pairs as a three-column DataFrame: ID, ID, kinship coefficient (0.25 for full siblings).
    para: dict overriding reml_tau_para() (with kinship, and for the Cox model) or bernstein_para().

    y, X, id and status are matched by place, not by index. Samples with a missing value in any of them are left out.
    """
    if family not in _KIND:
        raise ValueError(f"family must be one of {', '.join(_KIND)}.")
    if (family == "cox") != (status is not None):
        raise ValueError("status goes with the Cox model, and only with it.")
    ids, y, status, X = _samples(y, X, id, family, status)
    A = np.asfortranarray(np.column_stack([np.ones(len(y)), X.to_numpy(float)]))
    kin = None
    if family == "bernstein":
        P = _override(bernstein_para(), para)
        kin = _kin_pairs(kinship, ids, P["kin_scale"])
        shape = (P["order"], P["tail"], P["max_iter"], P["tol"])
        if kin is not None and len(kin[0]):
            f = _core.reml_tau_bernstein(y, A, *kin, P["diag"], *shape, P["h_max"], P["h_tol"], P["max_eval"], P["rank_tol"])
        else:
            f = _core.bernstein_null(y, A, *shape, P["rank_tol"])
    elif kinship is None and family != "cox":
        if para:
            raise ValueError("para is used with kinship, or for a Cox or Bernstein model, only.")
        if family == "gaussian":
            f = _core.linear_null(y, A)
        else:
            f = _core.logistic_null(y, A, 25, 1e-8, _MU_MIN)
    else:
        P = _override(reml_tau_para(), para)
        kin = _kin_pairs(kinship, ids, P["kin_scale"])
        search = (P["h_max"], P["tol"])
        if family == "gaussian":
            f = _core.reml_tau_gaussian(y, A, *kin, P["diag"], *search, P["max_eval"], P["rank_tol"])
        elif family == "binomial":
            f = _core.reml_tau_binomial(y, A, *kin, P["diag"], *search, P["max_iter"], P["max_eval"], P["mu_eps"],
                                        P["start_iter"], P["h_window"], P["f_tol"], P["rank_tol"])
        elif kin is None or not len(kin[0]):
            f = _core.cox_null(y, status, A, P["max_iter"], P["mu_eps"], P["f_tol"], P["rank_tol"])
        else:
            if P["diag"] != 1:
                raise ValueError("The Cox model with kinship takes diag = 1.")
            f = _core.reml_tau_cox(y, status, A, *kin, P["n_interval"], *search, P["max_iter"], P["max_eval"], P["mu_eps"],
                                   P["f_tol"], P["rank_tol"])
    if not f.get("converged", True):
        warnings.warn("The null model did not converge.")
    names = ["(Intercept)", *map(str, X.columns)]
    dropped = sorted(set(range(len(names))) - set(f["keep"].tolist()))
    if dropped:
        warnings.warn("Aliased covariate column(s) dropped: " + ", ".join(names[k] for k in dropped))
    null = f.pop("null")
    est = _estimates(f, family, [names[k] for k in f.pop("keep")])
    return NullModel(null, ids, family, X, est, robust=kinship is None and family in ("gaussian", "bernstein"))


def null_model(fit, id):
    """The null model of a scan from a model fitted by statsmodels: OLS, Logit, or GLM (Gaussian with the identity link,
    Binomial with the logit link), without weights. id: the ID of every sample of the fit."""
    kind, m = type(fit.model).__name__, fit.model
    y, A = np.asarray(m.endog, float), np.asfortranarray(np.asarray(m.exog, float))
    if kind == "OLS":
        family, mu = "gaussian", np.asarray(fit.fittedvalues, float)
    elif kind == "Logit":
        family, mu = "binomial", np.asarray(fit.predict(), float)
    elif kind == "GLM":
        link = (type(m.family).__name__, type(m.family.link).__name__)
        family = {("Gaussian", "Identity"): "gaussian", ("Binomial", "Logit"): "binomial"}.get(link)
        if family is None:
            raise ValueError(f"The null model must be Gaussian (identity link) or Binomial (logit link), not {link[0]} ({link[1]}).")
        if (np.asarray(m.freq_weights) != 1).any() or (np.asarray(m.var_weights) != 1).any() or (np.asarray(m.n_trials) != 1).any():
            raise ValueError("A fit with weights is not accepted.")
        mu = np.asarray(fit.mu, float)
    else:
        raise TypeError(f"The null model must be a fit of OLS, Logit or GLM, not of {kind}.")
    ids = np.asarray(id).astype(str)
    if ids.shape != y.shape:
        raise ValueError(f"id has {ids.size} values, the fit {y.size} samples.")
    if len(np.unique(ids)) < len(ids):
        raise ValueError("IDs repeated in id.")
    null = _core.null_unpenalised(A, y - mu, mu, family, _MU_MIN)
    X = pd.DataFrame(A, columns=m.exog_names)
    est = {"beta": pd.Series(np.asarray(fit.params, float), index=m.exog_names), "n": len(y)}
    out = NullModel(null, ids, family, X.loc[:, X.nunique() > 1], est, robust=family == "gaussian")
    out.rank = null.rank
    return out


def _samples(y, X, id, family, status):
    """The samples without a missing value: IDs, phenotype, event indicator and covariates."""
    if id is None:
        raise ValueError("Give the sample IDs (id).")
    ids = pd.Series(np.asarray(id, dtype=object))
    y = pd.to_numeric(pd.Series(np.asarray(y))).to_numpy(float, na_value=np.nan)
    n = len(ids)
    if X is None:
        X = pd.DataFrame(index=range(n))
    elif not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(np.asarray(X).reshape(len(X), -1)).rename(columns=lambda k: f"x{k}")
    status = None if status is None else np.asarray(status, float)
    if len(y) != n or len(X) != n or (status is not None and len(status) != n):
        raise ValueError("y, X, id and status must have one row per sample.")
    if not X.columns.is_unique:
        raise ValueError("Covariate names are repeated.")
    text = [str(c) for c in X if not pd.api.types.is_numeric_dtype(X[c])]
    if text:
        raise ValueError(f"Covariates that are not numeric: {', '.join(text)}. Expand them, e.g. with pandas.get_dummies().")
    X = X.astype(float).reset_index(drop=True)
    ok = ids.notna().to_numpy() & np.isfinite(y) & X.notna().all(axis=1).to_numpy()
    if status is not None:
        ok &= np.isfinite(status)
    if not ok.any():
        raise ValueError("No sample has complete data.")
    ids, y, X = ids[ok].astype(str).to_numpy(), y[ok], X[ok].reset_index(drop=True)
    if len(np.unique(ids)) < len(ids):
        raise ValueError("IDs repeated in id.")
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("A covariate is not finite in an analysed sample.")
    if family == "binomial":
        if np.isin(y, (1, 2)).all() and (y == 2).any():
            y = y - 1
        if not np.isin(y, (0, 1)).all():
            raise ValueError("A logistic phenotype must be coded 0/1 or 1/2.")
        if len(np.unique(y)) < 2:
            raise ValueError("The phenotype has one class only.")
    if family == "cox":
        status = status[ok]
        if not np.isin(status, (0, 1)).all():
            raise ValueError("The event indicator of a Cox model must be coded 0/1.")
        if not status.any():
            raise ValueError("No event among the analysed samples.")
        if (y < 0).any():
            raise ValueError("Follow-up times must not be negative.")
    return ids, y, status, X


def _kin_pairs(kinship, ids, scale):
    """The pairs of analysed samples (each once, 0-based) and scale x their kinship coefficient; None without a kinship."""
    if kinship is None:
        return None
    if not isinstance(kinship, pd.DataFrame) or kinship.shape[1] != 3:
        raise ValueError("kinship must be a DataFrame with three columns: ID, ID, kinship coefficient.")
    v = kinship.iloc[:, 2].to_numpy(float)
    if np.isnan(v).any():
        raise ValueError("kinship has missing coefficients.")
    i, j = (match(kinship.iloc[:, k].astype(str), ids) for k in (0, 1))
    ok = (i >= 0) & (j >= 0) & (i != j) & (v != 0)
    K = pd.DataFrame({"i": np.minimum(i, j)[ok], "j": np.maximum(i, j)[ok], "v": scale * v[ok]}).drop_duplicates(["i", "j"])
    return K["i"].to_numpy(np.int32), K["j"].to_numpy(np.int32), K["v"].to_numpy(float)


def _override(P, para):
    bad = set(para or {}) - set(P)
    if bad:
        raise ValueError(f"unknown para: {', '.join(sorted(bad))}")
    return {**P, **(para or {})}


def _estimates(f, family, names):
    est = {}
    if "h" in f:
        lrt = max(0.0, f["m2l_0"] - f["m2l"])
        if family == "gaussian":
            est.update(tau=f["s2g"], s2e=f["s2e"])
        elif family != "bernstein":
            est.update(tau=f["h"], s2e=1 - f["h"])
        est.update(h2=f["h"], lrt=lrt, p_lrt=0.5 * math.erfc(math.sqrt(lrt / 2)) if lrt > 0 else 1.0, h_bound=f["h_bound"],
                   n_related=f["n_related"], pairs=f["pairs"], evals=f["evals"])
    if "n_interval" in f:  # life table: the interval intercepts take the place of the intercept
        names = [f"(Interval {k + 1})" for k in range(f["n_interval"])] + names[1:]
    est["beta"] = pd.Series(f["beta"], index=names)
    if "base_time" in f:
        est["baseline"] = pd.DataFrame({"time": f["base_time"], "cumhaz": f["base_cumhaz"]})
    for k in ("delta", "support", "loglik", "iterations", "converged"):
        if k in f:
            est[k] = f[k]
    if "hy" in f:
        est["h"] = f["hy"]
    return est
