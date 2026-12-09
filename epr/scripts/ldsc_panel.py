#!/usr/bin/env python3
# LD scores from an eigen LD panel (plink4r layout: block<N>.eigen.bin and H_<i>_<j>.bin), for ordinary LD score
# regression with the panel as the reference. An analysis script, not part of the package.
#
#   ldsc_panel.py --eigen PANEL_DIR --out LD.tsv.gz [--band 1] [--n-ref 420531]
#
# With Y_t = Lam_t^{1/2} U_t' (k_t x m_t, every stored eigenpair), the block's LD is R_tt = Y_t' Y_t and the LD with a
# neighbouring block v is R_tv = Y_t' H_tv Y_v (H_tv the panel's whitened cross covariance). So for SNP j of block t
#   sum_{k in t} r_jk^2 = sum_c lam_c Y_cj^2,
#   sum_{k in v} r_jk^2 = [Y_t' (H_tv Lam_v H_tv') Y_t]_jj,   |v - t| <= band, when the panel holds H for the pair.
# The sum is corrected as ldsc does, r^2 - (1 - r^2) / (n_ref - 2) per pair: l - (W - l) / (n_ref - 2), W the number
# of SNPs in the window. Output per SNP: Block, Index (row in the block), ld (corrected, block and neighbours),
# ld_block (uncorrected, own block), ld_cross (uncorrected, neighbours), W.
# Check (synthetic panel, 80 blocks of 100 SNPs, LD strength varying by block): against the dense window sums the
# largest relative difference is 4.6e-5.
import argparse, glob, gzip, os, re, struct, sys
import numpy as np


def read_eigen(path):
    raw = open(path, "rb").read()
    m, k, _, _ = struct.unpack("<iidf", raw[:20])
    lam = np.frombuffer(raw, "<f8", k, 20)
    scale = np.frombuffer(raw, "<f4", k, 20 + 8 * k)
    q = np.frombuffer(raw, "<i2", m * k, 20 + 12 * k).reshape(k, m)
    return m, lam, (np.sqrt(lam) * scale).astype(np.float32)[:, None] * q.astype(np.float32)  # Y: k x m


def read_h(path):
    raw = open(path, "rb").read()
    i, j, ki, kj = struct.unpack("<iiii", raw[:16])
    sc = np.frombuffer(raw, "<f4", kj, 16)
    q = np.frombuffer(raw, "<i2", ki * kj, 16 + 4 * kj).reshape(kj, ki).T
    return q.astype(np.float32) * sc  # k_i x k_j


def eigen_head(path):
    with open(path, "rb") as fh:
        raw = fh.read(20)
        m, k, _, _ = struct.unpack("<iidf", raw)
        lam = np.frombuffer(fh.read(8 * k), "<f8", k)
    return m, lam


def ldscore(a):
    blocks = sorted(int(re.search(r"block(\d+)\.eigen\.bin$", f).group(1)) for f in glob.glob(os.path.join(a.eigen, "block*.eigen.bin")))
    if not blocks:
        sys.exit("no block<N>.eigen.bin in " + a.eigen)
    have = set(blocks)
    head = {}
    n_cross = 0
    with gzip.open(a.out, "wt") as out:
        out.write("Block\tIndex\tld\tld_block\tld_cross\tW\n")
        for t in blocks:
            m, lam, Y = read_eigen(os.path.join(a.eigen, f"block{t}.eigen.bin"))
            own = (lam[:, None] * Y.astype(np.float64) ** 2).sum(axis=0)
            cross = np.zeros(m)
            W = m
            for v in range(t - a.band, t + a.band + 1):
                if v == t or v not in have:
                    continue
                p = os.path.join(a.eigen, f"H_{min(t, v)}_{max(t, v)}.bin")
                if not os.path.exists(p):
                    continue  # other chromosome, or a pair the panel does not hold
                if v not in head:
                    head[v] = eigen_head(os.path.join(a.eigen, f"block{v}.eigen.bin"))
                mv, lamv = head[v]
                H = read_h(p)
                if t > v:
                    H = H.T  # the file holds H_vt
                if H.shape != (len(lam), len(lamv)):
                    sys.exit(f"{p}: {H.shape[0]} x {H.shape[1]}, blocks hold {len(lam)} and {len(lamv)} eigenpairs")
                A = (H * lamv.astype(np.float32)) @ H.T
                cross += (Y * (A @ Y)).astype(np.float64).sum(axis=0)
                W += mv
                n_cross += 1
            raw = own + cross
            ld = raw - (W - raw) / (a.n_ref - 2.0)
            for j in range(m):
                out.write(f"{t}\t{j}\t{ld[j]:.6g}\t{own[j]:.6g}\t{cross[j]:.6g}\t{W}\n")
            head.pop(t - a.band - 1, None)
    print(f"{len(blocks)} blocks, {n_cross} block pairs with cross-block LD (band {a.band}); written {a.out}")


ap = argparse.ArgumentParser()
ap.add_argument("--eigen", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--band", type=int, default=1)
ap.add_argument("--n-ref", type=float, default=420531.0)
ldscore(ap.parse_args())
