#!/usr/bin/env python3
"""Supplementary referee checks: cluster-robust CI of mean rho_cov (k>=4), the 'extended'
left-right pair set (annotations containing 'pair' that name exactly two opposite-side
skeletons, added to the strict reciprocal pairs), and the ipsi/contra difference.
Uses the review's own tables. Output: review/supplementary_checks.json"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

C = Path("/var/tmp/paper5_review_cache")
nr = pd.read_parquet(C / "neurons.parquet")
cn = pd.read_parquet(C / "connections.parquet")
soma = set(nr.skid[nr.has_soma]); side = dict(zip(nr.skid, nr.side))
q = cn[(cn.k >= 4) & cn.pre.isin(soma) & cn.post.isin(soma) & ((cn.varLpre + cn.varLpost) > 1e-9) & (cn.varSum > 1e-9)].copy()
q["rho"] = 2 * q.covL / (q.varLpre + q.varLpost)
m = sm.OLS(q.rho.to_numpy(), np.ones((len(q), 1))).fit(cov_type="cluster", cov_kwds={"groups": q.pre.to_numpy()})
out = {"rho_cov_mean": float(m.params[0]), "rho_cov_ci95": list(map(float, m.conf_int()[0])), "n": int(len(q))}
q["contra"] = [float(side[a] != side[b]) for a, b in zip(q.pre, q.post)]
qq = q[[side[a] in "LR" and side[b] in "LR" for a, b in zip(q.pre, q.post)]]
md = sm.OLS(qq.rho.to_numpy(), sm.add_constant(qq[["contra"]])).fit(cov_type="cluster", cov_kwds={"groups": qq.pre.to_numpy()})
out["contra_minus_ipsi"] = float(md.params["contra"]); out["t"] = float(md.tvalues["contra"])

ann = json.loads((C / "annotations.json").read_text())
names = {int(k): v for k, v in ann["annotation_names"].items()}
by_ann = defaultdict(list)
for sk, a in ann["skeleton_annotations"].items():
    for x in set(a):
        by_ann[x].append(int(sk))
ext = {int(k): int(v) for k, v in zip(nr.skid, nr.partner) if v > 0}
for a, sks in by_ann.items():
    if len(sks) == 2 and "pair" in names[a].lower():
        s1, s2 = sks
        if {side.get(s1), side.get(s2)} == {"L", "R"}:
            ext.setdefault(s1, s2); ext.setdefault(s2, s1)
base = cn[(cn.DLpre > 1e-6) & (cn.DE > 1e-6)]
per = np.log2(base.groupby("pre").DLpre.median())
seen, xl, xr = set(), [], []
for sk in nr.skid:
    p = ext.get(sk, -1)
    if p <= 0 or sk in seen or p in seen or sk not in per.index or p not in per.index:
        continue
    l, r = (sk, p) if side[sk] == "L" else (p, sk)
    xl.append(per[l]); xr.append(per[r]); seen.update([sk, p])
out["extended_pairs"] = len(xl)
out["extended_rho"] = float(stats.spearmanr(xl, xr).statistic)
(Path(__file__).resolve().parent / "supplementary_checks.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
