"""Referee re-derivation 2: FlyWire skeleton cable overlap vs synapse counts (written from scratch).

Inputs (intermediate files written by the v4 pipeline from the public FlyWire CATMAID mirror,
https://fafb-flywire.catmaid.org, project 1; raw skeleton nodes were not re-downloaded):
  /var/tmp/paper1_3d_overlap_cache/flywire_eb_segments.parquet   (one row per skeleton edge)
  /var/tmp/paper1_3d_overlap_cache/flywire_eb_connectors.parquet (connector links, relation 0=pre, 1=post)
  v3 extract nodes_flywire.parquet (cell types)
Output: review/r2_cable_overlap.json

For source type u and target cell v, overlap O(u,v) = sum over voxels of L_u(vox) * L_v(vox)
(cable lengths in um). A Peters'-rule allocation of u's synapses in proportion to O gives the
predicted EL/EPG input-share ratio R_geom; the residual is R_obs / R_geom = pooled synapses per
unit overlap, EL over EPG. Everything is evaluated at several voxel sizes and grid offsets.
"""
import json, os, math
import numpy as np
import pandas as pd

C = "/var/tmp/paper1_3d_overlap_cache"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r2_cable_overlap.json")
RING = ["ER1", "ER2", "ER3a", "ER3d", "ER3m", "ER3p", "ER3w", "ER4d", "ER4m", "ER5", "ER6"]
COL = ["EL", "EPG", "EPGt", "PEG", "PEN_a", "PEN_b"]
SOURCES = ["ER5", "ER3a", "ER3m", "ER2", "ER4d"]

con = pd.read_parquet(os.path.join(C, "flywire_eb_connectors.parquet"))
pre = con[con.relation_id == 0][["connector_id", "root_id", "type", "x_um", "y_um", "z_um"]].drop_duplicates(["connector_id", "root_id"])
post = con[con.relation_id == 1][["connector_id", "root_id", "type"]]
links = pre.merge(post, on="connector_id", suffixes=("_pre", "_post"))
links = links[links.root_id_pre != links.root_id_post].drop_duplicates(["connector_id", "root_id_pre", "root_id_post"])
print("links", len(links))

# EB region A: bounding box of ring->columnar links (0.5-99.5 percentiles, +-3 um), as in the pipeline
anchor = links[links.type_pre.isin(RING) & links.type_post.isin(COL)]
xyz_a = anchor[["x_um", "y_um", "z_um"]].to_numpy()
box_lo = np.percentile(xyz_a, 0.5, axis=0) - 3.0
box_hi = np.percentile(xyz_a, 99.5, axis=0) + 3.0

def in_box(p):
    return np.all((p >= box_lo) & (p <= box_hi), axis=1)

# EB region B (sensitivity): 2-um voxels that contain >=1 ring->columnar link, dilated by one voxel
G = 2.0
ia = np.floor((xyz_a - box_lo) / G).astype(int)
occ = set(map(tuple, ia))
dil = set()
for (i, j, k) in occ:
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                dil.add((i + di, j + dj, k + dk))

def in_mask(p):
    q = np.floor((p - box_lo) / G).astype(int)
    return np.array([tuple(r) in dil for r in q])

nodes = pd.read_parquet(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../pipelines/paper1_controls_v3/extracts/nodes_flywire.parquet"))
EL = sorted(nodes[nodes.type == "EL"].id.astype(np.int64))
EPG = sorted(nodes[nodes.type == "EPG"].id.astype(np.int64))

seg = pd.read_parquet(os.path.join(C, "flywire_eb_segments.parquet"),
                      columns=["root_id", "type", "x1_um", "y1_um", "z1_um", "x2_um", "y2_um", "z2_um", "len_um"])
seg = seg[seg.type.isin(set(SOURCES) | {"EL", "EPG"})]
p1 = seg[["x1_um", "y1_um", "z1_um"]].to_numpy(); p2 = seg[["x2_um", "y2_um", "z2_um"]].to_numpy()
L = np.linalg.norm(p2 - p1, axis=1)
near = in_box(p1) | in_box(p2)
p1, p2, L = p1[near], p2[near], L[near]
rid = seg.root_id.to_numpy()[near]; tp = seg.type.to_numpy()[near]
# subdivide every skeleton edge into pieces of <= 0.1 um, each represented by its midpoint
n = np.maximum(1, np.ceil(L / 0.1).astype(int))
idx = np.repeat(np.arange(len(L)), n)
off = np.concatenate([(np.arange(k) + 0.5) / k for k in np.unique(n)]) if False else None
# position of piece j of edge i: (j + 0.5)/n_i along the edge
start = np.cumsum(n) - n
j = np.arange(idx.size) - start[idx]
t = (j + 0.5) / n[idx]
P = p1[idx] + t[:, None] * (p2[idx] - p1[idx])
W = (L / n)[idx]
R = rid[idx]; T = tp[idx]
keepA = in_box(P)
print("pieces", P.shape[0], "in box", int(keepA.sum()))

res = {"box_lo": box_lo.tolist(), "box_hi": box_hi.tolist(), "n_links_total": int(len(links))}

def analyse(mask_name, keep, voxels=(1.0, 2.0, 4.0, 8.0), offsets=4):
    Pk, Wk, Rk, Tk = P[keep], W[keep], R[keep], T[keep]
    lk = links[in_box(links[["x_um", "y_um", "z_um"]].to_numpy())]
    if mask_name == "occupancy_mask":
        lk = lk[in_mask(lk[["x_um", "y_um", "z_um"]].to_numpy())]
    tot_in = lk.groupby("root_id_post").size()
    out = {"ER5_cable_um": float(Wk[Tk == "ER5"].sum()),
           "mean_EL_cable_um": float(np.mean([Wk[Rk == v].sum() for v in EL])),
           "mean_EPG_cable_um": float(np.mean([Wk[Rk == v].sum() for v in EPG]))}
    for src in SOURCES:
        w = lk[lk.type_pre == src].groupby("root_id_post").size()
        wEL = np.array([w.get(v, 0) for v in EL], float); wEPG = np.array([w.get(v, 0) for v in EPG], float)
        tEL = np.array([tot_in.get(v, 0) for v in EL], float); tEPG = np.array([tot_in.get(v, 0) for v in EPG], float)
        R_obs = (wEL.sum() / tEL.sum()) / (wEPG.sum() / tEPG.sum())
        d = {"syn_EL": int(wEL.sum()), "syn_EPG": int(wEPG.sum()), "R_obs_pooled_share": R_obs}
        for vs in voxels:
            vals = []
            for o in range(offsets):
                shift = np.random.default_rng(100 + o).uniform(0, vs, 3) if o else np.zeros(3)
                q = np.floor((Pk - box_lo + shift) / vs).astype(np.int64)
                q -= q.min(axis=0)
                dims = q.max(axis=0) + 1
                flat = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
                ms = Tk == src
                Ls = pd.Series(Wk[ms]).groupby(flat[ms]).sum()
                lsrc = np.zeros(int(flat.max()) + 1); lsrc[Ls.index.values] = Ls.values
                O, Lv = {}, {}
                for v in EL + EPG:
                    mv = Rk == v
                    O[v] = float(np.sum(Wk[mv] * lsrc[flat[mv]])); Lv[v] = float(Wk[mv].sum())
                OEL = np.array([O[v] for v in EL]); OEPG = np.array([O[v] for v in EPG])
                resid = (wEL.sum() / OEL.sum()) / (wEPG.sum() / OEPG.sum())
                R_geom = R_obs / resid
                expo = np.mean([O[v] / Lv[v] for v in EL if Lv[v] > 0]) / np.mean([O[v] / Lv[v] for v in EPG if Lv[v] > 0])
                cm = np.mean(wEL / np.maximum(OEL, 1e-9)) / np.mean(wEPG / np.maximum(OEPG, 1e-9))
                vals.append((R_geom, resid, expo, cm))
            a = np.array(vals)
            d[f"{vs:g}um"] = {
                "R_geom_overlap_predicted": float(a[0, 0]), "residual_pooled": float(a[0, 1]),
                "exposure_ratio_cellmean": float(a[0, 2]), "syn_per_overlap_cellmean_ratio": float(a[0, 3]),
                "geometric_fraction_of_log_R_obs": float(math.log(a[0, 0]) / math.log(R_obs)) if R_obs > 0 and R_obs != 1 else None,
                "residual_range_over_grid_offsets": [float(a[:, 1].min()), float(a[:, 1].max())],
                "geomfrac_range_over_grid_offsets": [float(np.log(a[:, 0]).min() / math.log(R_obs)), float(np.log(a[:, 0]).max() / math.log(R_obs))],
            }
        out[src] = d
    return out

res["bounding_box"] = analyse("bounding_box", keepA)
keepB = keepA & in_mask(P)
res["occupancy_mask"] = analyse("occupancy_mask", keepB)
json.dump(res, open(OUT, "w"), indent=1)
for m in ("bounding_box", "occupancy_mask"):
    print("==", m, {k: round(v, 1) for k, v in res[m].items() if not isinstance(v, dict)})
    for src in SOURCES:
        d = res[m][src]
        print(src, "R_obs %.3f" % d["R_obs_pooled_share"], "syn", d["syn_EL"], d["syn_EPG"])
        for vs in ("1um", "2um", "4um", "8um"):
            e = d[vs]
            print("  ", vs, "R_geom %.2f resid %.3f expo %.2f cellmean %.2f geomfrac %.2f  resid[%.2f,%.2f] gf[%.2f,%.2f]" % (
                e["R_geom_overlap_predicted"], e["residual_pooled"], e["exposure_ratio_cellmean"], e["syn_per_overlap_cellmean_ratio"],
                e["geometric_fraction_of_log_R_obs"], *e["residual_range_over_grid_offsets"], *e["geomfrac_range_over_grid_offsets"]))
