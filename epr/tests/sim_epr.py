# Synthetic panel (plink4r eigen.bin layout), snp table and one trait's summary statistics under the EPR truth, for
# the end-to-end checks of epr (tests/run_checks.sh). Per block: w = P Y beta + sqrt(e_t) P^{1/2} g, beta_j ~ N(0, s_j),
# s_j = v_0 + sum_c A_jc v_c, e_t = a + nu (v_0 m + sum_c v_c n_tc), rho as in src/epr_terms.hpp; z = U Lambda^{1/2} w.
# usage: sim_epr.py OUT_DIR SEED N_EFF(0: no mismatch) [B=200] [m=300] [n_ref=200]
import os, struct, sys
import numpy as np

out, seed, n_eff = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
B = int(sys.argv[4]) if len(sys.argv) > 4 else 200
m = int(sys.argv[5]) if len(sys.argv) > 5 else 300
n_ref = int(sys.argv[6]) if len(sys.argv) > 6 else 200
thresh, stored, tail_start = 0.995, 0.999, 0.9
N, h2, a = 3e4, 0.4, 1.05
enrich = np.array([8.0, 2.0, 0.0])       # per-SNP variance of annotation c relative to the baseline's, added
nu = 1.0 / n_eff if n_eff > 0 else 0.0
rng = np.random.default_rng(seed)
os.makedirs(out + "/panel", exist_ok=True)
names = ["sparse", "broad", "null"]
A_all, blocks = [], []
for b in range(1, B + 1):
    X = np.empty((n_ref, m))
    prev = rng.standard_normal(n_ref)
    for j in range(m):
        prev = 0.9 * prev + np.sqrt(1 - 0.81) * rng.standard_normal(n_ref)
        X[:, j] = prev + 0.3 * rng.standard_normal(n_ref)
    X -= X.mean(0)
    X /= np.linalg.norm(X, axis=0)
    ev, U = np.linalg.eigh(X.T @ X)
    ev, U = ev[::-1].clip(min=0), U[:, ::-1]
    tr = ev.sum()
    kf = int(np.searchsorted(np.cumsum(ev), stored * tr) + 1)
    k = int(np.searchsorted(np.cumsum(ev), thresh * tr) + 1)
    lam, Uf = ev[:kf], U[:, :kf]
    scale = (np.abs(Uf).max(0) / 32767).astype(np.float32)
    q = np.rint(Uf / scale).astype(np.int16)
    with open(f"{out}/panel/block{b}.eigen.bin", "wb") as f:
        f.write(struct.pack("<iidf", m, kf, tr, stored))
        f.write(lam.astype("<f8").tobytes())
        f.write(scale.astype("<f4").tobytes())
        f.write(q.T.astype("<i2").tobytes())   # eigenvector c contiguous
    A = np.column_stack([rng.random(m) < 0.03, rng.random(m) < 0.25, rng.random(m) < 0.10]).astype(float)
    A_all.append(A)
    blocks.append((lam[:k], (q[:, :k] * scale[:k]).astype(float), tr, k))
A_cat = np.vstack(A_all)
M = B * m
# v on the w scale: v_0 chosen so that the total h2 is h2
base = N * h2 / (M + (A_cat * enrich).sum())
v = np.concatenate([[base], base * enrich])
L = -np.log(1 - thresh)
with open(out + "/snp_table.tsv", "w") as st, open(out + "/trait.tsv", "w") as ma:
    st.write("SNP\tBlock\tA1\tA2\t" + "\t".join(names) + "\n")
    ma.write("SNP\tA1\tA2\tN\tZ\n")
    for b in range(1, B + 1):
        lam, U, tr, k = blocks[b - 1]
        A = A_all[b - 1]
        s = v[0] + A @ v[1:]
        gam = max(0.0, 1 - 2 * nu * k / L)
        l0 = int(np.argmax(np.cumsum(lam) >= tail_start * tr))
        rho = np.ones(k)
        rho[l0 + 1:] = (lam[l0] / lam[l0 + 1:]) ** (1 - gam)
        e = a + nu * (v[0] * m + (A.sum(0) * v[1:]).sum())
        Y = np.sqrt(lam)[:, None] * U.T
        w = rho * (Y @ (np.sqrt(s) * rng.standard_normal(m))) + np.sqrt(e * rho) * rng.standard_normal(k)
        z = U @ (np.sqrt(lam) * w)
        for j in range(m):
            st.write(f"s{b}_{j}\t{b}\tA\tG\t" + "\t".join(str(int(x)) for x in A[j]) + "\n")
            ma.write(f"s{b}_{j}\tA\tG\t{int(N)}\t{z[j]:.8g}\n")
with open(out + "/truth.tsv", "w") as f:
    f.write("h2\ta\tnu\tn_eff\tv0\t" + "\t".join("v_" + x for x in names) + "\t" + "\t".join("h2_" + x for x in names) + "\n")
    f.write(f"{h2}\t{a}\t{nu}\t{n_eff}\t" + "\t".join(f"{x:.6g}" for x in v) + "\t" +
            "\t".join(f"{x:.6g}" for x in v[1:] * A_cat.sum(0) / N) + "\n")
