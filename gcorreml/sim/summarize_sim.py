# Summarize the genome-wide flat-calibration replicates against the truth:
# per trait pair, mean estimate vs truth (bias) and empirical SD vs mean jackknife SE
# (SE calibration), for gcov (diag = h2), rg and ecov; plus the stratified rep's tau table.
import glob
import os
import sys

import numpy as np

out = sys.argv[1]
Om = np.loadtxt(f"{out}/truth_gcov.tsv")
Et = np.loadtxt(f"{out}/truth_ecov.tsv")
T = Om.shape[0]
reps = sorted(glob.glob(f"{out}/flat_rep*_summary.tsv"))
rows = {}
for f in reps:
    d = np.genfromtxt(f, names=True)
    for r in d:
        key = (int(r["trait1"]), int(r["trait2"]))
        rows.setdefault(key, []).append(
            (r["gcov"], r["gcov_se"], r["rg"], r["rg_se"], r["ecov"], r["ecov_se"])
        )
R = len(reps)
with open(f"{out}/calibration.tsv", "w") as o:
    o.write(
        "trait1\ttrait2\tgcov_true\tgcov_mean\tgcov_sd\tgcov_se_mean\t"
        "rg_true\trg_mean\trg_sd\trg_se_mean\tecov_true\tecov_mean\tecov_sd\tecov_se_mean\n"
    )
    for (s, t), v in sorted(rows.items()):
        v = np.array(v)
        rg_true = Om[s - 1, t - 1] / np.sqrt(Om[s - 1, s - 1] * Om[t - 1, t - 1])
        o.write(
            f"{s}\t{t}\t{Om[s-1, t-1]:.4g}\t{v[:, 0].mean():.4g}\t{v[:, 0].std(ddof=1):.3g}\t"
            f"{v[:, 1].mean():.3g}\t{rg_true:.4g}\t{v[:, 2].mean():.4g}\t{v[:, 2].std(ddof=1):.3g}\t"
            f"{v[:, 3].mean():.3g}\t{Et[s-1, t-1]:.4g}\t{v[:, 4].mean():.4g}\t"
            f"{v[:, 4].std(ddof=1):.3g}\t{v[:, 5].mean():.3g}\n"
        )

# compact console digest
h2 = np.array([[v[0] for v in rows[(t, t)]] for t in range(1, T + 1)])
print(f"{R} flat replicates")
print("h2:   true", np.diag(Om).round(3))
print("      mean", h2.mean(axis=1).round(3))
rel = (h2.mean(axis=1) - np.diag(Om)) / np.diag(Om)
print("      rel bias %", (100 * rel).round(1))
# SE calibration pooled over off-diagonal gcov entries
ratios = []
for (s, t), v in rows.items():
    v = np.array(v)
    if v[:, 0].std(ddof=1) > 0:
        ratios.append(v[:, 1].mean() / v[:, 0].std(ddof=1))
print("gcov SE/SD ratio: median %.2f (IQR %.2f-%.2f)"
      % tuple(np.percentile(ratios, [50, 25, 75])))
if os.path.exists(f"{out}/strat_rep1_tau.tsv"):
    print("\nstratified rep 1 tau:")
    with open(f"{out}/strat_rep1_tau.tsv") as f:
        print(f.read())
    with open(f"{out}/truth_tau.tsv") as f:
        print("truth tau:\n" + f.read())
