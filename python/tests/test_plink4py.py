"""plink4py against NumPy and statsmodels on files written here: a BED with missing calls and a phased VCF."""

import struct
import zlib

import numpy as np
import pandas as pd
import pytest

import plink4py as p4

N, M = 203, 60


def write_bgzip(path, text):
    """Blocks of gzip with their size in an extra field, and the empty block at the end."""
    data = text.encode()
    with open(path, "wb") as f:
        for part in [data[i:i + 60000] for i in range(0, len(data), 60000)] + [b""]:
            z = zlib.compressobj(6, zlib.DEFLATED, -15)
            body = z.compress(part) + z.flush()
            f.write(b"\x1f\x8b\x08\x04\0\0\0\0\0\xff\x06\0BC\x02\0" + struct.pack("<H", len(body) + 25) + body
                    + struct.pack("<II", zlib.crc32(part), len(part)))


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("geno")
    r = np.random.default_rng(1)
    freq = r.uniform(0.1, 0.6, M)
    h1, h2 = (r.random((N, M)) < freq).astype(int), (r.random((N, M)) < freq).astype(int)
    G = (h1 + h2).astype(float)
    G[r.random((N, M)) < 0.02] = np.nan
    iid = [f"s{i}" for i in range(N)]
    # .bed: 2 bits a sample, 00 = two A1, 10 = one, 11 = none, 01 = missing
    code = np.where(np.isnan(G), 1, np.choose(np.nan_to_num(G).astype(int), [3, 2, 0])).T
    code = np.pad(code, ((0, 0), (0, -N % 4)))
    packed = (code[:, 0::4] | code[:, 1::4] << 2 | code[:, 2::4] << 4 | code[:, 3::4] << 6).astype(np.uint8)
    (d / "a.bed").write_bytes(b"\x6c\x1b\x01" + packed.tobytes())
    (d / "a.bim").write_text("".join(f"{1 + (j >= 30)}\tv{j}\t0\t{1000 + 10 * j}\tG\tA\n" for j in range(M)))
    (d / "a.fam").write_text("".join(f"f{s} {s} 0 0 0 -9\n" for s in iid))
    lines = ["##fileformat=VCFv4.2", "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *iid])]
    unphased = np.zeros((N, M), bool)
    unphased[3, 5] = True
    h1[3, 5], h2[3, 5] = 1, 0
    for j in range(M):
        call = [f"{h1[i, j]}{'/' if unphased[i, j] else '|'}{h2[i, j]}" for i in range(N)]
        lines.append("\t".join([f"chr{1 + (j >= 30)}", str(1000 + 10 * j), ".", "A", "G", ".", "PASS", ".", "GT", *call]))
    write_bgzip(d / "a.vcf.gz", "\n".join(lines) + "\n")
    X = pd.DataFrame({"age": r.normal(50, 10, N), "sex": r.integers(0, 2, N)})
    return dict(dir=d, G=G, h1=h1, h2=h2, iid=iid, X=X, y=0.02 * X["age"].to_numpy() + r.normal(size=N),
                b=(r.random(N) < 0.4).astype(float))


@pytest.fixture(scope="module")
def bed(data):
    return p4.geno_file(bedfile=data["dir"] / "a")


def filled(G):
    """Missing calls at the lower median of their variant."""
    return np.where(np.isnan(G), np.nanpercentile(G, 50, axis=0, method="lower"), G)


def test_tables(data, bed):
    assert list(bed.samples["iid"]) == data["iid"]
    assert (bed.variants["A1"] == "G").all() and (bed.variants["A2"] == "A").all()
    assert list(bed.variants["CHR"]) == [1] * 30 + [2] * 30
    assert list(bed.variant_rows(["2:1300:G:A", "1:1000:G:A"])) == [30, 0]
    assert list(bed.sample_rows(["s4", "fs2_s2"])) == [4, 2]
    with pytest.raises(KeyError):
        bed.variant_rows(["1:1000:A:G"])
    with pytest.raises(IndexError):
        bed.variant_rows([M])


def test_vcf_region(data):
    f = p4.geno_file(vcffile=data["dir"] / "a.vcf.gz", region=["1:1100-1190", "chr2:1300"], filter="PASS")
    assert list(f.variants["BP"]) == [*range(1100, 1191, 10), 1300]
    assert np.array_equal(p4.geno_open(f, scale=False)[:, :], (data["h1"] + data["h2"])[:, [*range(10, 20), 30]])


@pytest.mark.parametrize("scale", [True, False])
def test_products(data, bed, scale):
    r = np.random.default_rng(2)
    rows, cols = r.permutation(N)[:150], r.permutation(M)[:40]
    X = p4.geno_open(bed, cols, rows, scale=scale)
    D = filled(data["G"][np.ix_(rows, cols)])
    if scale:
        D = (D - D.mean(0)) / D.std(0, ddof=1)
    close = lambda a, b: np.testing.assert_allclose(a, b, rtol=0, atol=1e-6 * np.abs(b).max())
    A, B, w = r.normal(size=(150, 3)), r.normal(size=(40, 2)), r.random(150)
    assert X.shape == D.shape and np.array_equal(X.variants["n_miss"], np.isnan(data["G"][np.ix_(rows, cols)]).sum(0))
    close(X[:, :], D)
    close(X[-1, 3:9], D[-1, 3:9])
    close(X[:, X.variants["snp"][4]], D[:, 4])
    close(p4.geno_crossprod(X), D.T @ D)
    close(p4.geno_crossprod(X, A), D.T @ A)
    close(p4.geno_crossprod(X, A[:, 0]), D.T @ A[:, 0])
    close(X @ B, D @ B)
    close(p4.geno_cor(X), np.corrcoef(D.T))
    if not scale:  # with scale the columns are centred by the weights
        close(p4.geno_wcrossprod(X, w), D.T @ (w[:, None] * D))
        S, u = p4.geno_wcrossprod_bin(X, w)
        close(S, D.T @ (u[:, None] * D))
    with pytest.raises(RuntimeError):
        X @ A


def test_haplotypes(data):
    f = p4.geno_file(vcffile=data["dir"] / "a.vcf.gz")
    h = p4.geno_haplotype(f)
    h1, h2 = data["h1"].copy(), data["h2"].copy()
    h1[3, 5] = h2[3, 5] = -1
    assert np.array_equal(h["h1"], h1) and np.array_equal(h["h2"], h2)
    assert not h["phased"] and h["variants"]["n_unphased"][5] == 1
    H = p4.hap_open(f)
    both = np.vstack([h1, h2])
    a, b = both[:, 5], both[:, 9]
    known = (a >= 0) & (b >= 0)
    want = [((a == x) & (b == y) & known).sum() for x, y in [(0, 0), (1, 0), (0, 1), (1, 1)]]
    assert p4.hap_table(H, [5, 9]).tolist() == [want]
    assert p4.hap_table(H, H.variants["snp"].to_numpy()[[5, 9]]).tolist() == [want]


def scan(call, *args, out, **kwargs):
    call(*args, out=out, **kwargs)
    return pd.read_csv(out, sep="\t")


def test_gwas_and_gxe_are_least_squares(data, bed, tmp_path):
    sm = pytest.importorskip("statsmodels.api")
    X, y, G = data["X"], data["y"], data["G"]
    null = p4.null_fit(y, X, data["iid"])
    r = scan(p4.gwas, null, bed, out=tmp_path / "g", threads=2)
    x = scan(p4.gxe, null, "sex", bed, out=tmp_path / "x", center=False, robust=False)
    G = np.where(np.isnan(G), np.nanmean(G, axis=0), G)
    for j in (0, 17, 59):
        D = sm.add_constant(np.column_stack([X, G[:, j]]))
        f = sm.OLS(y, D).fit()
        np.testing.assert_allclose(r.loc[j, ["BETA", "SE", "T", "P"]].astype(float), [f.params[-1], f.bse[-1], f.tvalues[-1], f.pvalues[-1]], rtol=1e-7)
        f = sm.OLS(y, np.column_stack([D, G[:, j] * X["sex"]])).fit()
        np.testing.assert_allclose(x.loc[j, ["BETA_G", "SE_G", "BETA_GxE_sex", "SE_GxE_sex"]].astype(float),
                                   [f.params[-2], f.bse[-2], f.params[-1], f.bse[-1]], rtol=1e-7)


@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_null_of_statsmodels(data, bed, tmp_path, family):
    sm = pytest.importorskip("statsmodels.api")
    y = data["y"] if family == "gaussian" else data["b"]
    D = sm.add_constant(data["X"])
    fits = [sm.OLS(y, D).fit()] if family == "gaussian" else [sm.Logit(y, D).fit(disp=0, tol=1e-12), sm.GLM(y, D, sm.families.Binomial()).fit(tol=1e-12)]
    want = scan(p4.gwas, p4.null_fit(y, data["X"], data["iid"], family), bed, out=tmp_path / "a")
    for fit in fits:
        null = p4.null_model(fit, data["iid"])
        np.testing.assert_allclose(null.est["beta"], p4.null_fit(y, data["X"], data["iid"], family).est["beta"], rtol=1e-6)
        got = scan(p4.gwas, null, bed, out=tmp_path / "b")
        np.testing.assert_allclose(got["BETA"], want["BETA"], rtol=1e-5)
        np.testing.assert_allclose(got["P"], want["P"], rtol=1e-5)


def test_other_null_models(data, bed, tmp_path):
    kin = pd.DataFrame({"a": data["iid"][:80:2], "b": data["iid"][1:80:2], "k": 0.25})
    time, status = np.exp(-0.1 * data["y"]) + 0.01, data["b"]
    for K in (None, kin):
        for y, family, s in ((data["y"], "gaussian", None), (data["b"], "binomial", None), (time, "cox", status),
                             (np.exp(data["y"]), "bernstein", None)):
            null = p4.null_fit(y, data["X"], data["iid"], family, status=s, kinship=K)
            assert K is None or null.est["n_related"] == 80
            r = scan(p4.gwas, null, bed, out=tmp_path / "r")
            assert len(r) == M and r["P"].between(0, 1).all()


def test_samples(data, bed, tmp_path):
    y, X = data["y"].copy(), data["X"].copy()
    y[3], X.loc[7, "age"] = np.nan, np.nan
    null = p4.null_fit(y, X, data["iid"])
    assert null.n == N - 2 and "s3" not in null.ids and "s7" not in null.ids
    with pytest.warns(UserWarning, match="twice"):
        assert p4.null_fit(y, X.assign(twice=2 * X["age"]), data["iid"]).rank == 3
    with pytest.raises(ValueError, match="not in the genotype file"):
        p4.gwas(p4.null_fit(data["y"], None, [f"x{i}" for i in range(N)]), bed, tmp_path / "o")
    with pytest.raises(ValueError, match="not numeric"):
        p4.null_fit(y, X.assign(c="a"), data["iid"])
