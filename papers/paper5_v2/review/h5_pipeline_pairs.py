#!/usr/bin/env python3
"""H5 on the pipeline's own 507-pair list (pair_partner_strict in the pipeline's neuron table),
using the review's independently built connection table. Adds the homolog correlation of 3D
spread D_E and of the D_E-adjusted residual, which the manuscript lacked.
Output: review/h5_pipeline_pairs.json"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

C = Path("/var/tmp/paper5_review_cache")
old = pd.read_parquet("/var/tmp/l1em_winding2023_cache/neurons_winding2023.parquet")
cn = pd.read_parquet(C / "connections.parquet")
base = cn[(cn.DLpre > 1e-6) & (cn.DE > 1e-6)]
per = base.groupby("pre").agg(dl=("DLpre", "median"), de=("DE", "median"))
per["ldl"], per["lde"] = np.log2(per.dl), np.log2(per.de)
per["ltort"] = per.ldl - per.lde
b = np.polyfit(per.lde, per.ldl, 1)
per["resid"] = per.ldl - np.polyval(b, per.lde)
pairs, seen = [], set()
for sk, p, h, c in zip(old.skeleton_id, old.pair_partner_strict, old.hemisphere, old.cell_class):
    if p <= 0 or sk in seen or p in seen or sk not in per.index or p not in per.index:
        continue
    l, r = (sk, p) if h == "L" else (p, sk)
    pairs.append((l, r, c)); seen.update([sk, p])
P = pd.DataFrame(pairs, columns=["l", "r", "cls"])
rng = np.random.default_rng(5)
groups = [np.flatnonzero(P.cls.to_numpy() == c) for c in P.cls.unique()]
out = {"n_pairs": len(P), "slope_ldl_on_lde_across_neurons": float(b[0])}
for col in ["ldl", "lde", "ltort", "resid"]:
    xl, xr = per.loc[P.l, col].to_numpy(), per.loc[P.r, col].to_numpy()
    rho = stats.spearmanr(xl, xr).statistic
    nul = []
    for _ in range(5000):
        perm = np.arange(len(P))
        for g in groups:
            perm[g] = rng.permutation(g)
        nul.append(stats.spearmanr(xl, xr[perm]).statistic)
    nul = np.array(nul)
    out[col] = {"rho": float(rho), "null_mean": float(nul.mean()), "null_95": [float(np.percentile(nul, 2.5)), float(np.percentile(nul, 97.5))],
                "p_one_sided": float((np.sum(nul >= rho) + 1) / (len(nul) + 1))}
(Path(__file__).resolve().parent / "h5_pipeline_pairs.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
