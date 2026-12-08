#!/usr/bin/env python3
# Checks of epr_panel_delta and epr_panel_h2 on a small synthetic panel (plink4r layout, NB blocks of one chromosome,
# H_<i>_<i+1> only), then, when gcorreml's build directory is given, an end-to-end run of the unchanged gcorreml_omega
# and gcorreml_full on the panel as is and on the corrected copy.
# usage: panel_delta_check.py EPR_BUILD_DIR WORK_DIR [GCORREML_BUILD_DIR] [N_REF=3000] [THRESH=0.995]
# Verifies: eigenvalues out = the formula computed here independently (numpy); eigenvectors and their scales unchanged;
# H_{i,i+1} out = diag(rho_i^-1/2) H diag(rho_j^-1/2) on the kept corner; H_{i,i+2} = H_{i,i+1} H_{i+1,i+2}.
import os, struct, subprocess, sys
import numpy as np

ebuild, work = sys.argv[1], sys.argv[2]
gbuild = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None
n_ref = float(sys.argv[4]) if len(sys.argv) > 4 else 3000.0
thresh = float(sys.argv[5]) if len(sys.argv) > 5 else 0.995
src, dst, unc = (os.path.join(work, d) for d in ("panel", "panel_delta", "panel_asis"))
for d in (src, unc):
    os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(1)
S5 = np.sqrt(5.0)


def run(*cmd):
    p = subprocess.run(list(cmd), capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("FAILED: " + " ".join(cmd) + "\n" + p.stdout + p.stderr)
    return p.stdout.strip()


def hk(x):
    out = np.empty_like(x)
    far = np.abs(x) > 10
    xf = x[far]
    s = np.zeros_like(xf)
    for m in range(40):
        s += 3.0 * (5.0 / xf**2) ** m / ((2 * m + 1.0) * (2 * m + 3.0))
    out[far] = -s / (np.pi * xf)
    xn = x[~far]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = -3 * xn / (10 * np.pi) + 3 / (4 * S5 * np.pi) * (1 - xn**2 / 5) * np.log(np.abs((S5 - xn) / (S5 + xn)))
    v[np.abs(xn) == S5] = (-3 * xn / (10 * np.pi))[np.abs(xn) == S5]
    out[~far] = v
    return out


def delta(lam, n):
    c = len(lam) / n
    h = lam * n ** (-1.0 / 3.0)
    x = (lam[:, None] - lam[None, :]) / h[None, :]
    f = (np.maximum(1 - x**2 / 5, 0) * 3 / (4 * S5) / h[None, :]).mean(axis=1)
    hf = (hk(x) / h[None, :]).mean(axis=1)
    return lam / ((np.pi * c * lam * f) ** 2 + (1 - c - np.pi * c * lam * hf) ** 2)


def read_h(path):
    raw = open(path, "rb").read()
    i, j, ki, kj = struct.unpack("<iiii", raw[:16])
    sc = np.frombuffer(raw, "<f4", kj, 16)
    q = np.frombuffer(raw, "<i2", ki * kj, 16 + 4 * kj).reshape(kj, ki).T
    return i, j, q * sc


# the population: NB blocks of m SNPs, LD decaying with distance (so adjacent blocks are in LD), a panel of n_ref people
NB, m = 5, 70
M = NB * m
pos = np.arange(M)
Rpop = 0.97 ** np.abs(pos[:, None] - pos[None, :])
G = rng.standard_normal((int(n_ref), M)) @ np.linalg.cholesky(Rpop).T
R = np.corrcoef(G, rowvar=False)
blocks = {}
for b in range(1, NB + 1):
    sl = slice((b - 1) * m, b * m)
    ev, U = np.linalg.eigh(R[sl, sl])
    ev, U = ev[::-1], U[:, ::-1]
    k = int(np.argmax(np.cumsum(ev) / m >= 0.999)) + 1       # stored: 0.999 of the trace
    lam, U = ev[:k], U[:, :k]
    scale = (np.abs(U).max(axis=0) / 32767).astype(np.float32)
    q = np.rint(U / scale).astype(np.int16)
    with open(os.path.join(src, f"block{b}.eigen.bin"), "wb") as fh:
        fh.write(struct.pack("<iidf", m, k, float(m), 0.999))
        fh.write(lam.astype("<f8").tobytes())
        fh.write(scale.tobytes())
        fh.write(q.T.astype("<i2").tobytes())                # column-major: eigenvector after eigenvector
    blocks[b] = dict(m=m, k=k, lam=lam, scale=scale, q=q, U=U, sl=sl)
H = {}
for i in range(1, NB):
    bi, bj = blocks[i], blocks[i + 1]
    Hm = (bi["U"] / np.sqrt(bi["lam"])).T @ R[bi["sl"], bj["sl"]] @ (bj["U"] / np.sqrt(bj["lam"]))
    scale = (np.abs(Hm).max(axis=0) / 32767).astype(np.float32)
    q = np.rint(Hm / scale).astype(np.int16)
    with open(os.path.join(src, f"H_{i}_{i + 1}.bin"), "wb") as fh:
        fh.write(struct.pack("<iiii", i, i + 1, bi["k"], bj["k"]))
        fh.write(scale.tobytes())
        fh.write(q.T.astype("<i2").tobytes())
    H[i] = q.astype(float) * scale

print(run(os.path.join(ebuild, "epr_panel_delta"), "--eigen", src, "--out-dir", dst, "--n-ref", str(n_ref), "--thresh", str(thresh)))
print(run(os.path.join(ebuild, "epr_panel_h2"), "--eigen", dst, "--out-dir", dst, "--thresh", "0"))
ok, isr, rk = True, {}, {}
for b, d in blocks.items():
    cum = np.cumsum(d["lam"]) / d["m"]
    r = int(np.argmax(cum >= thresh)) + 1 if (cum >= thresh).any() else d["k"]
    de = delta(d["lam"][:r], n_ref)
    isr[b], rk[b] = np.sqrt(d["lam"][:r] / de), r
    raw = open(os.path.join(dst, f"block{b}.eigen.bin"), "rb").read()
    mm, k, sl, th = struct.unpack("<iidf", raw[:20])
    lam_o = np.frombuffer(raw, "<f8", k, 20)
    sc_o = np.frombuffer(raw, "<f4", k, 20 + 8 * k)
    q_o = np.frombuffer(raw, "<i2", mm * k, 20 + 12 * k).reshape(k, mm).T
    e_lam = np.abs(lam_o / de - 1).max() if k == r else np.inf
    same_u = k == r and np.array_equal(q_o, d["q"][:, :r]) and np.array_equal(sc_o, d["scale"][:r])
    rho = de / d["lam"][:r]
    print(f"block {b}: m {mm}, kept {k} of {d['k']}, rho {rho.min():.4f} to {rho.max():.4f}; eigenvalues against numpy: "
          f"largest relative difference {e_lam:.1e}; eigenvectors unchanged: {same_u}")
    ok = ok and e_lam < 1e-10 and same_u and mm == d["m"] and sl == float(d["m"]) and len(raw) == 20 + 12 * k + 2 * mm * k
Hd = {}
for i in range(1, NB):
    fi, fj, Hq = read_h(os.path.join(dst, f"H_{i}_{i + 1}.bin"))
    want = isr[i][:, None] * H[i][: rk[i], : rk[i + 1]] * isr[i + 1][None, :]
    e = np.abs(Hq - want).max()
    print(f"H_{i}_{i + 1}: {Hq.shape[0]} x {Hq.shape[1]}; largest difference from the rescaled H {e:.1e} (entries up to {np.abs(want).max():.2f})")
    ok = ok and (fi, fj) == (i, i + 1) and Hq.shape == want.shape and e < 5e-5
    Hd[i] = Hq
for i in range(1, NB - 1):
    fi, fj, Hq = read_h(os.path.join(dst, f"H_{i}_{i + 2}.bin"))
    want = Hd[i] @ Hd[i + 1]
    e = np.abs(Hq - want).max()
    print(f"H_{i}_{i + 2}: largest difference from H_{i}_{i + 1} H_{i + 1}_{i + 2} {e:.1e} (entries up to {np.abs(want).max():.2f})")
    ok = ok and (fi, fj) == (i, i + 2) and e < 5e-5

if gbuild:
    # one trait from the population LD: z = sqrt(N) R beta + eps, eps ~ N(0, R); h2 0.3, N 20000
    N, h2 = 20000.0, 0.3
    L = np.linalg.cholesky(Rpop)
    snp = os.path.join(work, "snps.tsv")
    with open(snp, "w") as fh:
        fh.write("SNP\tBlock\tA1\tA2\n")
        for j in range(M):
            fh.write(f"s{j}\t{j // m + 1}\tA\tG\n")
    for f in os.listdir(src):                                   # the panel as is: links, plus its own H_{i,i+2}
        if not os.path.exists(os.path.join(unc, f)):
            os.symlink(os.path.join(os.path.abspath(src), f), os.path.join(unc, f))
    print(run(os.path.join(ebuild, "epr_panel_h2"), "--eigen", src, "--out-dir", unc, "--thresh", str(thresh)))
    res = {}
    for name, d, th in (("as is", unc, str(thresh)), ("corrected", dst, "0")):
        run(os.path.join(gbuild, "gcorreml_omega"), "--eigen", d, "--snps", snp, "--out-dir", d, "--thresh", th, "--threads", "2")
        est = []
        for rep in range(8):
            r2 = np.random.default_rng(100 + rep)
            beta = r2.standard_normal(M) * np.sqrt(h2 / M)
            z = np.sqrt(N) * Rpop @ beta + L @ r2.standard_normal(M)
            ss = os.path.join(work, "z.tsv")
            with open(ss, "w") as fh:
                fh.write("SNP\tA1\tA2\tN\tZ\n")
                for j in range(M):
                    fh.write(f"s{j}\tA\tG\t{int(N)}\t{z[j]:.6f}\n")
            out = os.path.join(work, "fit")
            run(os.path.join(gbuild, "gcorreml_full"), "--eigen", d, "--snps", snp, "--sumstats", ss, "--out", out, "--thresh", th, "--threads", "2")
            est.append(open(out + "_summary.tsv").read() if os.path.exists(out + "_summary.tsv") else "")
        res[name] = est
        print(f"gcorreml_full, panel {name}: 8 replicates ran; first output:\n{est[0][:600]}")
print("all checks passed" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
