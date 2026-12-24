"""Referee re-derivation 3: hemibrain synapse-position (PSD) opportunity model, exact kernel sums.

Written from scratch with a k-d tree (no gridding, no image filters), to check the pipeline's
Gaussian-grid numbers. Input: /var/tmp/paper1_3d_overlap_cache/hemibrain_eb_synapse_points.parquet
(intermediate: EB rows of the public hemibrain v1.2 synapse-point feather; raw 1.8 GB file not kept)
and the v3 extracts. Output: review/r3_psd_kernel.json

Expected ER5 synapses on body b: sum over ER5 T-bars t of f * sum_{p in PSD(b)} K(t,p) / sum_{q} K(t,q),
K = exp(-d^2 / 2 sigma^2) (cut at 4 sigma), f = ER5 EB output / number of ER5 T-bars.
Also a 'leave-near-out' variant that ignores PSDs within 1 um of the T-bar itself, as a crude
check of how much the prediction leans on the synapses being predicted.
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

C = "/var/tmp/paper1_3d_overlap_cache"
EXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../pipelines/paper1_controls_v3/extracts")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r3_psd_kernel.json")
SRC = sys.argv[1:] or ["ER5", "ER3m", "ER3a"]

nodes = pd.read_parquet(os.path.join(EXT, "nodes_hemibrain.parquet"))
typ = dict(zip(nodes["id"].astype(np.int64), nodes["type"].astype(str)))
known = set(typ)
pts = pd.read_parquet(os.path.join(C, "hemibrain_eb_synapse_points.parquet"), columns=["kind", "body", "x_um", "y_um", "z_um"])
pts = pts[pts.body.astype(np.int64).isin(known)]
pts["t"] = pts.body.astype(np.int64).map(typ)
psd = pts[pts.kind == "PostSyn"]
P = psd[["x_um", "y_um", "z_um"]].to_numpy()
is_el = (psd.t == "EL").to_numpy(); is_epg = (psd.t == "EPG").to_numpy()
tree = cKDTree(P)

e = pd.read_parquet(os.path.join(EXT, "edges_hemibrain.parquet"))
eb = e[e.roi == "EB"].copy()
eb["pt"] = eb.pre.map(typ); eb["qt"] = eb.post.map(typ)
tot_in = eb.groupby("qt").w.sum()          # total EB input of all EL / all EPG cells
res = {"n_psd": int(len(P)), "n_psd_EL": int(is_el.sum()), "n_psd_EPG": int(is_epg.sum())}
for src in SRC:
    tb = pts[(pts.kind == "PreSyn") & (pts.t == src)][["x_um", "y_um", "z_um"]].to_numpy()
    out_eb = eb[eb.pt == src].w.sum()
    f = out_eb / len(tb)
    obs = eb[eb.pt == src].groupby("qt").w.sum()
    R_obs = (obs.get("EL", 0) / tot_in["EL"]) / (obs.get("EPG", 0) / tot_in["EPG"])
    d = {"n_tbars": int(len(tb)), "EB_output": int(out_eb), "obs_EL": int(obs.get("EL", 0)), "obs_EPG": int(obs.get("EPG", 0)), "R_obs": float(R_obs)}
    for sig in (4.0, 2.0, 1.0):
        for excl in (0.0, 1.0):
            eEL = eEPG = 0.0
            for i in range(0, len(tb), 256):
                nb = tree.query_ball_point(tb[i:i + 256], r=4 * sig)
                for k, idx in enumerate(nb):
                    idx = np.asarray(idx, dtype=np.int64)
                    dd = np.sum((P[idx] - tb[i + k]) ** 2, axis=1)
                    K = np.exp(-dd / (2 * sig * sig))
                    if excl > 0:
                        K[dd < excl * excl] = 0.0
                    s = K.sum()
                    if s <= 0:
                        continue
                    eEL += f * K[is_el[idx]].sum() / s
                    eEPG += f * K[is_epg[idx]].sum() / s
            R_sp = (eEL / tot_in["EL"]) / (eEPG / tot_in["EPG"])
            key = f"sigma{sig:g}" + ("_exclude_within_1um" if excl else "")
            d[key] = {"exp_EL": eEL, "exp_EPG": eEPG, "R_spatial": R_sp, "residual": R_obs / R_sp,
                      "geometric_fraction_of_log_R_obs": float(np.log(R_sp) / np.log(R_obs))}
            print(src, key, {k: round(v, 3) for k, v in d[key].items()}, flush=True)
            res[src] = d
            json.dump(res, open(OUT, "w"), indent=1)   # written after every step
