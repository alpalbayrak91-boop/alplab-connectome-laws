"""Referee re-derivation 1: hemibrain membrane-contact shares (written from scratch).

Inputs
  raw:  /var/tmp/paper1_3d_overlap_cache/traced-uncropped-contact-sizes.csv.gz
        (public hemibrain v1.2 file, gs://hemibrain/v1.2/, read in full here)
  v3 extracts: nodes_hemibrain.parquet (cell types), edges_hemibrain.parquet
        (pair synapse counts; roi '*' = all synapses of the pair, roi 'EB' = subset)
Output: review/r1_membrane_contact.json
"""
import json, os, sys
import numpy as np
import pandas as pd

RAW = "/var/tmp/paper1_3d_overlap_cache/traced-uncropped-contact-sizes.csv.gz"
EXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../pipelines/paper1_controls_v3/extracts")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r1_membrane_contact.json")
rng = np.random.default_rng(7)

nodes = pd.read_parquet(os.path.join(EXT, "nodes_hemibrain.parquet"))
typ = dict(zip(nodes["id"].astype(np.int64), nodes["type"].astype(str)))
ER5 = {b for b, t in typ.items() if t == "ER5"}
EL = sorted(b for b, t in typ.items() if t == "EL")
EPG = sorted(b for b, t in typ.items() if t == "EPG")
TGT = set(EL) | set(EPG)
KEEP = TGT | ER5
print("cells: ER5", len(ER5), "EL", len(EL), "EPG", len(EPG))

parts = []
nrows = 0
for ch in pd.read_csv(RAW, usecols=["body_a", "body_b", "contact_voxels"], chunksize=2_000_000,
                      dtype={"body_a": np.int64, "body_b": np.int64, "contact_voxels": np.int64}):
    nrows += len(ch)
    m = ch["body_a"].isin(KEEP) | ch["body_b"].isin(KEEP)
    parts.append(ch[m])
cs = pd.concat(parts, ignore_index=True)
print("raw rows", nrows, "kept", len(cs))

# orientation check: is each unordered pair listed once?
lo = np.minimum(cs.body_a.values, cs.body_b.values)
hi = np.maximum(cs.body_a.values, cs.body_b.values)
pairs = pd.DataFrame({"lo": lo, "hi": hi})
dup_unordered = int(pairs.duplicated().sum())
self_rows = int((cs.body_a == cs.body_b).sum())

# undirected contact per unordered pair (sum if listed more than once)
pc = pd.DataFrame({"lo": lo, "hi": hi, "cv": cs.contact_voxels.values})
pc = pc[pc.lo != pc.hi].groupby(["lo", "hi"], as_index=False).cv.sum()

tot = {v: 0 for v in TGT}
er5c = {v: 0 for v in TGT}
pair_contact = {}  # (er5, target) -> voxels
for lo_, hi_, cv in pc.itertuples(index=False):
    for v, u in ((lo_, hi_), (hi_, lo_)):
        if v in TGT:
            tot[v] += cv
            if u in ER5:
                er5c[v] += cv
                pair_contact[(u, v)] = pair_contact.get((u, v), 0) + cv

share_el = np.array([er5c[v] / tot[v] for v in EL])
share_epg = np.array([er5c[v] / tot[v] for v in EPG])

def auc(x, y):
    x = np.asarray(x)[:, None]; y = np.asarray(y)[None, :]
    return float(((x > y).sum() + 0.5 * (x == y).sum()) / (x.size * y.size))

def boot_ratio(x, y, B=10000):
    r = np.empty(B)
    for i in range(B):
        r[i] = rng.choice(x, x.size).mean() / rng.choice(y, y.size).mean()
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]

# synapse counts (roi '*' only = all synapses of the pair; do NOT add the EB rows)
e = pd.read_parquet(os.path.join(EXT, "edges_hemibrain.parquet"))
e_all = e[e.roi == "*"]
syn = {(int(a), int(b)): int(w) for a, b, w in e_all[["pre", "post", "w"]].itertuples(index=False)}
e_eb = e[e.roi == "EB"]
syn_doubled = e.groupby(["pre", "post"]).w.sum()  # what one gets if '*' and 'EB' rows are summed

def syn_share(group):
    out = []
    tot_in = e_all.groupby("post").w.sum()
    for v in group:
        s = sum(syn.get((u, v), 0) for u in ER5)
        out.append(s / tot_in[v])
    return np.array(out)

ss_el, ss_epg = syn_share(EL), syn_share(EPG)

def per_pair(group, bidirectional=False):
    vals, C, S = [], 0, 0
    for u in ER5:
        for v in group:
            s = syn.get((u, v), 0) + (syn.get((v, u), 0) if bidirectional else 0)
            c = pair_contact.get((u, v), 0)
            C += c; S += s
            if s > 0 and c > 0:
                vals.append(c / s)
    return vals, C, S

res = {
    "raw_rows_read": nrows, "rows_touching_ER5_EL_EPG": int(len(cs)),
    "unordered_pairs_listed_twice": dup_unordered, "self_rows": self_rows,
    "n_ER5": len(ER5), "n_EL": len(EL), "n_EPG": len(EPG),
    "contact_share": {
        "mean_EL_pct": 100 * share_el.mean(), "mean_EPG_pct": 100 * share_epg.mean(),
        "ratio_of_means": share_el.mean() / share_epg.mean(),
        "ratio_ci95_boot": boot_ratio(share_el, share_epg),
        "auc": auc(share_el, share_epg),
        "min_EL_pct": 100 * share_el.min(), "max_EPG_pct": 100 * share_epg.max(),
        "gap_min_EL_over_max_EPG": share_el.min() / share_epg.max(),
    },
    "synapse_share_same_cells": {
        "mean_EL_pct": 100 * ss_el.mean(), "mean_EPG_pct": 100 * ss_epg.mean(),
        "ratio_of_means": ss_el.mean() / ss_epg.mean(), "auc": auc(ss_el, ss_epg),
    },
}
for lab, bid in (("directed_ER5_to_target", False), ("both_directions", True)):
    ve, Ce, Se = per_pair(EL, bid)
    vp, Cp, Sp = per_pair(EPG, bid)
    res["contact_voxels_per_synapse_" + lab] = {
        "n_pairs_EL": len(ve), "n_pairs_EPG": len(vp),
        "median_EL": float(np.median(ve)), "median_EPG": float(np.median(vp)),
        "median_ratio_EL_over_EPG": float(np.median(ve) / np.median(vp)),
        "pooled_EL": Ce / Se, "pooled_EPG": Cp / Sp, "pooled_ratio_EL_over_EPG": (Ce / Se) / (Cp / Sp),
        "pooled_synapses_per_contact_ratio_EL_over_EPG": (Se / Ce) / (Sp / Cp),
    }
# reproduce the pipeline's medians to diagnose them (summing '*' and 'EB' rows doubles counts)
ve2 = [pair_contact[(u, v)] / syn_doubled[(u, v)] for u in ER5 for v in EL if (u, v) in syn_doubled.index and pair_contact.get((u, v), 0) > 0]
vp2 = [pair_contact[(u, v)] / syn_doubled[(u, v)] for u in ER5 for v in EPG if (u, v) in syn_doubled.index and pair_contact.get((u, v), 0) > 0]
res["diagnostic_pipeline_style_medians_with_double_counted_synapses"] = {
    "median_EL": float(np.median(ve2)), "median_EPG": float(np.median(vp2)), "n_EL": len(ve2), "n_EPG": len(vp2)}
# ER5 pairs with no contact at all
res["ER5_target_pairs_without_contact"] = {
    "EL": sum(1 for u in ER5 for v in EL if (u, v) not in pair_contact),
    "EPG": sum(1 for u in ER5 for v in EPG if (u, v) not in pair_contact)}
res["ER5_target_pairs_with_synapse"] = {
    "EL": sum(1 for u in ER5 for v in EL if syn.get((u, v), 0) > 0),
    "EPG": sum(1 for u in ER5 for v in EPG if syn.get((u, v), 0) > 0)}

res["per_cell_contact_share_EL"] = share_el.tolist()
res["per_cell_contact_share_EPG"] = share_epg.tolist()
res["per_cell_synapse_share_EL"] = ss_el.tolist()
res["per_cell_synapse_share_EPG"] = ss_epg.tolist()
json.dump(res, open(OUT, "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if not k.startswith("per_cell")}, indent=1, default=float))
