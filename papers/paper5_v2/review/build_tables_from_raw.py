#!/usr/bin/env python3
"""Referee re-derivation, step 1: build synapse tables directly from the raw CATMAID
compact-detail JSON batches (cached download of the public VFB L1EM server) and the
anonymously fetched annotations. Written from scratch for the review; it does not import
or copy any function of the pipeline (pipelines/paper5_l1em_controls_v1/).

Geodesic distances are computed with scipy.sparse.csgraph.dijkstra on each skeleton tree
(the pipeline uses a hand-written breadth-first traversal), so agreement is a genuine check.

Outputs (in /var/tmp/paper5_review_cache/):
  neurons.parquet   one row per skeleton (class, side, soma, split, soma xyz, pair partner)
  contacts.parquet  one row per unique (pre, post, connector) contact
"""
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

RAW = Path("/var/tmp/l1em_winding2023_cache/raw_batches")
CACHE = Path("/var/tmp/paper5_review_cache")
ANN = CACHE / "annotations.json"


def parse_annotations():
    d = json.loads(ANN.read_text())
    names = {int(k): v for k, v in d["annotation_names"].items()}
    per_sk = {int(k): [names[a] for a in v] for k, v in d["skeleton_annotations"].items()}
    neuron_id = {int(k): v for k, v in d["neuron_ids"].items()}
    skids = set(d["skeleton_ids"])
    nid2sk = {v: k for k, v in neuron_id.items()}

    def to_sk(x):
        if x in skids:
            return x
        return nid2sk.get(x)

    rows = {}
    partner = {}
    for sk, anns in per_sk.items():
        s = set(anns)
        ctd = sorted(a[4:] for a in anns if a.startswith("ctd "))
        side = "L" if ("mw left" in s and "mw right" not in s) else ("R" if ("mw right" in s and "mw left" not in s) else "U")
        cands = set()
        for a in anns:
            m = re.fullmatch(r"hemilateral_pair_(\d+)_(\d+)", a)
            if m:
                a1, a2 = to_sk(int(m.group(1))), to_sk(int(m.group(2)))
                if a1 == sk and a2 is not None and a2 != sk:
                    cands.add(a2)
                elif a2 == sk and a1 is not None and a1 != sk:
                    cands.add(a1)
            m = re.fullmatch(r"paired with #(\d+)", a.strip())
            if m:
                p = to_sk(int(m.group(1)))
                if p is not None and p != sk:
                    cands.add(p)
        partner[sk] = cands
        rows[sk] = {
            "skid": sk,
            "cls": ctd[0] if len(ctd) == 1 else ("none" if not ctd else "multi"),
            "side": side,
            "in_brain_and_inputs": "mw brain and inputs" in s,
            "accessory": "mw brain accessory neurons" in s,
            "crosses_commissure": "mw brain crosses commissure" in s,
            "axon_lat": ("contra" if "mw contralateral axon" in s else
                         "bi" if "mw bilateral axon" in s else
                         "ipsi" if "mw ipsilateral axon" in s else "na"),
        }
    # strict reciprocal partner: each names exactly the other and they sit on opposite sides
    for sk, r in rows.items():
        p = -1
        c = partner[sk]
        if len(c) >= 1:
            for q in sorted(c):
                if sk in partner.get(q, set()) and {rows[sk]["side"], rows.get(q, {}).get("side")} == {"L", "R"}:
                    p = q
                    break
        r["partner"] = p
    return rows


def main():
    ann = parse_annotations()
    neuron_rows = []
    pre_rows = []   # connector, pre skid, treenode, L, E(soma->treenode), cx, cy, cz, Lsplit, on_axon_side
    post_rows = []  # connector, post skid, treenode, L, E
    files = sorted(RAW.glob("batch_*.json.gz"))
    n_multi_soma = 0
    for fp in files:
        with gzip.open(fp, "rt", encoding="utf-8") as fh:
            sks = json.load(fh)["skeletons"]
        for sk_s, v in sks.items():
            sk = int(sk_s)
            nodes = np.array([[n[0], -1 if n[1] is None else n[1], n[3], n[4], n[5]] for n in v[0]], dtype=float)
            ids = nodes[:, 0].astype(np.int64)
            par = nodes[:, 1].astype(np.int64)
            xyz = nodes[:, 2:5] / 1000.0  # nm -> um
            idx = {int(t): i for i, t in enumerate(ids)}
            child = np.array([i for i, p in enumerate(par) if p != -1 and int(p) in idx], dtype=np.int64)
            parent = np.array([idx[int(par[i])] for i in child], dtype=np.int64)
            w = np.linalg.norm(xyz[child] - xyz[parent], axis=1)
            n = len(ids)
            G = coo_matrix((w, (child, parent)), shape=(n, n)).tocsr()
            roots = [i for i, p in enumerate(par) if p == -1]
            root = roots[0] if roots else 0
            tags = v[2] if len(v) > 2 and isinstance(v[2], dict) else {}
            soma_nodes = sorted({idx[int(t)] for k, vals in tags.items() if k.strip().lower() == "soma" for t in vals if int(t) in idx})
            split_nodes = [idx[int(t)] for k, vals in tags.items() if k.strip().lower() in ("mw axon split", "axon split") for t in vals if int(t) in idx]
            if len(soma_nodes) > 1:
                n_multi_soma += 1
            if soma_nodes:
                if len(soma_nodes) == 1:
                    soma = soma_nodes[0]
                else:
                    dr = dijkstra(G, directed=False, indices=root)
                    soma = min(soma_nodes, key=lambda i: dr[i])
            else:
                soma = root
            dsoma = dijkstra(G, directed=False, indices=soma)
            connected = bool(np.all(np.isfinite(dsoma)))
            has_split = len(split_nodes) > 0
            if has_split:
                sp = split_nodes[0]
                dsplit = dijkstra(G, directed=False, indices=sp)
                # a node is 'beyond the split' (on the side away from the soma) iff
                # d_soma(node) == d_soma(split) + d_split(node)
                beyond = np.isclose(dsoma, dsoma[sp] + dsplit, atol=1e-6) & (np.arange(n) != sp)
            else:
                dsplit = np.full(n, np.nan)
                beyond = np.zeros(n, dtype=bool)
            soma_xyz = xyz[soma]
            npre = npost = 0
            for c in v[1]:
                tn, cid, rel = int(c[0]), int(c[1]), int(c[2])
                if tn not in idx:
                    continue
                i = idx[tn]
                E = float(np.linalg.norm(xyz[i] - soma_xyz))
                if rel == 0:
                    npre += 1
                    pre_rows.append((cid, sk, tn, dsoma[i], E, c[3] / 1000.0, c[4] / 1000.0, c[5] / 1000.0,
                                     dsplit[i], bool(beyond[i])))
                elif rel == 1:
                    npost += 1
                    post_rows.append((cid, sk, tn, dsoma[i], E))
            a = ann.get(sk, {})
            neuron_rows.append({
                "skid": sk, "has_soma": bool(soma_nodes), "has_split": has_split, "connected": connected,
                "n_nodes": n, "cable_um": float(w.sum()), "soma_x": soma_xyz[0], "soma_y": soma_xyz[1], "soma_z": soma_xyz[2],
                "n_pre_links": npre, "n_post_links": npost,
                **{k: a.get(k) for k in ("cls", "side", "partner", "in_brain_and_inputs", "accessory", "crosses_commissure", "axon_lat")},
            })
        print(fp.name, len(neuron_rows), flush=True)

    neurons = pd.DataFrame(neuron_rows)
    pre = pd.DataFrame(pre_rows, columns=["cid", "pre", "pre_tn", "L_pre", "E_pre", "cx", "cy", "cz", "L_pre_split", "pre_beyond_split"])
    post = pd.DataFrame(post_rows, columns=["cid", "post", "post_tn", "L_post", "E_post"])
    stats = {"n_skeletons": len(neurons), "n_soma": int(neurons.has_soma.sum()), "n_split": int(neurons.has_split.sum()),
             "n_connected": int(neurons.connected.sum()), "n_multi_soma_tag": n_multi_soma,
             "n_pre_link_rows": len(pre), "n_post_link_rows": len(post)}
    # a presynaptic neuron linked twice to the same connector: keep the first link (counted)
    dup_pre = pre.duplicated(["cid", "pre"])
    stats["n_duplicate_pre_links_same_connector"] = int(dup_pre.sum())
    pre = pre[~dup_pre]
    links = pre.merge(post, on="cid", how="inner")
    stats["n_autaptic_links"] = int((links.pre == links.post).sum())
    links = links[links.pre != links.post]
    stats["n_directed_links"] = len(links)
    g = links.groupby(["pre", "post", "cid"], sort=True)
    contacts = g.agg(L_pre=("L_pre", "first"), E_pre=("E_pre", "first"), cx=("cx", "first"), cy=("cy", "first"), cz=("cz", "first"),
                     L_pre_split=("L_pre_split", "first"), pre_beyond_split=("pre_beyond_split", "first"),
                     L_post=("L_post", "mean"), E_post=("E_post", "mean"), n_twigs=("post_tn", "size")).reset_index()
    stats["n_unique_contacts"] = len(contacts)
    stats["n_twig_duplicates_collapsed"] = stats["n_directed_links"] - len(contacts)
    # connections that would have a zero median 3D spread without deduplication
    kk = links.groupby(["pre", "post"]).size()
    stats["n_raw_multilink_pairs"] = int((kk >= 2).sum())
    neurons.to_parquet(CACHE / "neurons.parquet", index=False)
    contacts.to_parquet(CACHE / "contacts.parquet", index=False)
    links[["pre", "post", "cid", "cx", "cy", "cz"]].to_parquet(CACHE / "links_raw.parquet", index=False)
    (CACHE / "build_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
