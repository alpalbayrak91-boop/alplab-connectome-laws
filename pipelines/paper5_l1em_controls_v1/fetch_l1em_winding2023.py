import os, sys, json, gzip, time, math, hashlib, re
from collections import deque, defaultdict
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

BASE_URL = "https://l1em.catmaid.virtualflybrain.org"
# Public VFB server: no token is needed. Set CATMAID_API_TOKEN only if you have your own.
TOKEN = os.environ.get("CATMAID_API_TOKEN", "")
UA = "alplab-connectome-laws research script (python-requests)"
CACHE_DIR = "/var/tmp/l1em_winding2023_cache"
RAW_DIR = os.path.join(CACHE_DIR, "raw_batches")

def bfs_tree_distances(adj, start_node):
    dist = {start_node: 0.0}
    parent_from_start = {start_node: None}
    first_branch = {start_node: 0}
    q = deque([start_node])
    b_idx = 0
    while q:
        u = q.popleft()
        du = dist[u]
        for v, w in adj[u]:
            if v not in dist:
                dist[v] = du + w
                parent_from_start[v] = u
                if u == start_node:
                    b_idx += 1
                    first_branch[v] = b_idx
                else:
                    first_branch[v] = first_branch[u]
                q.append(v)
    return dist, first_branch

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1048576)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def main():
    t0 = time.time()
    os.makedirs(RAW_DIR, exist_ok=True)
    sess = requests.Session()
    sess.headers.update({"User-Agent": UA})
    if TOKEN:
        sess.headers.update({"X-Authorization": "Token " + TOKEN})

    r = sess.post(BASE_URL + "/1/annotations/query-targets", data={"annotated_with": "22372397"}, timeout=30)
    r.raise_for_status()
    entities = r.json().get("entities", [])
    nid_to_skid = {}
    skid_to_meta = {}
    for e in entities:
        if e.get("type") == "neuron" and e.get("skeleton_ids"):
            sk = int(e["skeleton_ids"][0])
            nid = int(e["id"])
            nid_to_skid[nid] = sk
            skid_to_meta[sk] = {"neuron_id": nid, "name": str(e.get("name", ""))}
    all_skids = sorted(skid_to_meta.keys())
    print("Winding2023 neurons:", len(all_skids), flush=True)

    sk_anns = defaultdict(list)
    ann_id_to_name = {}
    for i in range(0, len(all_skids), 400):
        chunk = all_skids[i:i+400]
        payload = {f"skeleton_ids[{j}]": sk for j, sk in enumerate(chunk)}
        ra = sess.post(BASE_URL + "/1/skeleton/annotationlist", data=payload, timeout=30)
        ra.raise_for_status()
        da = ra.json()
        for k, v in da.get("annotations", {}).items():
            ann_id_to_name[int(k)] = str(v)
        for sk_str, obj in da.get("skeletons", {}).items():
            sk = int(sk_str)
            for item in obj.get("annotations", []):
                sk_anns[sk].append(int(item["id"]))

    ann_to_skids = defaultdict(list)
    for sk in all_skids:
        for aid in set(sk_anns[sk]):
            ann_to_skids[aid].append(sk)

    sk_cell_class = {}
    sk_hemi = {}
    strict_partner = {}
    for sk in all_skids:
        names = [ann_id_to_name.get(aid, "") for aid in set(sk_anns[sk])]
        ctds = sorted([n[4:] for n in names if n.startswith("ctd ")])
        sk_cell_class[sk] = ctds[0] if ctds else "unclassified"
        has_l = ("mw left" in names) or any(n in ("left", "sw;brainpair;L", "sw:brain_paired:L") for n in names)
        has_r = ("mw right" in names) or any(n in ("right", "sw;brainpair;R", "sw:brain_paired:R") for n in names)
        if "mw left" in names and "mw right" not in names:
            sk_hemi[sk] = "L"
        elif "mw right" in names and "mw left" not in names:
            sk_hemi[sk] = "R"
        elif has_l and not has_r:
            sk_hemi[sk] = "L"
        elif has_r and not has_l:
            sk_hemi[sk] = "R"
        else:
            sk_hemi[sk] = "U"

        for n in names:
            if n.startswith("hemilateral_pair_"):
                parts = n.replace("hemilateral_pair_", "").split("_")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    a, b = int(parts[0]), int(parts[1])
                    a_sk = a if a in skid_to_meta else nid_to_skid.get(a, -1)
                    b_sk = b if b in skid_to_meta else nid_to_skid.get(b, -1)
                    if a_sk == sk and b_sk in skid_to_meta and b_sk != sk:
                        strict_partner[sk] = b_sk
                    elif b_sk == sk and a_sk in skid_to_meta and a_sk != sk:
                        strict_partner[sk] = a_sk
            elif n.startswith("paired with #"):
                num_s = n.replace("paired with #", "").strip()
                if num_s.isdigit():
                    val = int(num_s)
                    p_sk = val if val in skid_to_meta else nid_to_skid.get(val, -1)
                    if p_sk in skid_to_meta and p_sk != sk:
                        strict_partner.setdefault(sk, p_sk)

    recip_strict = {}
    for sk, p_sk in strict_partner.items():
        if strict_partner.get(p_sk) == sk and sk_hemi.get(sk) in ("L", "R") and sk_hemi.get(p_sk) in ("L", "R") and sk_hemi[sk] != sk_hemi[p_sk]:
            recip_strict[sk] = p_sk

    mw_pair_partner = dict(recip_strict)
    for aid, sk_list in ann_to_skids.items():
        nm = ann_id_to_name.get(aid, "").lower()
        if len(sk_list) == 2 and ("pair" in nm):
            s1, s2 = sk_list[0], sk_list[1]
            if sk_hemi.get(s1) in ("L", "R") and sk_hemi.get(s2) in ("L", "R") and sk_hemi[s1] != sk_hemi[s2]:
                mw_pair_partner.setdefault(s1, s2)
                mw_pair_partner.setdefault(s2, s1)

    print("Annotations parsed. Strict reciprocal L-R pairs:", len(recip_strict)//2, "Extended L-R pairs:", len(mw_pair_partner)//2, flush=True)

    batch_size = 60
    batch_hashes = []
    neuron_rows = []
    pre_links = []
    post_links = []

    for b_idx, start in enumerate(range(0, len(all_skids), batch_size)):
        chunk = all_skids[start:start+batch_size]
        b_path = os.path.join(RAW_DIR, f"batch_{b_idx:03d}.json.gz")
        if os.path.exists(b_path) and os.path.getsize(b_path) > 100:
            with gzip.open(b_path, "rt", encoding="utf-8") as gz:
                data_sk = json.load(gz)["skeletons"]
        else:
            payload = {"with_connectors": "true", "with_tags": "true"}
            for j, sk in enumerate(chunk):
                payload[f"skeleton_ids[{j}]"] = sk
            for attempt in range(4):
                try:
                    rb = sess.post(BASE_URL + "/1/skeletons/compact-detail", data=payload, timeout=45)
                    rb.raise_for_status()
                    raw_txt = rb.text
                    data_sk = json.loads(raw_txt)["skeletons"]
                    with gzip.open(b_path, "wt", encoding="utf-8") as gz:
                        gz.write(raw_txt)
                    break
                except Exception as ex:
                    if attempt == 3:
                        raise
                    time.sleep(1.5 * (attempt + 1))
        batch_hashes.append({"batch": f"batch_{b_idx:03d}.json.gz", "sha256": sha256_file(b_path), "bytes": os.path.getsize(b_path)})

        for sk in chunk:
            v = data_sk.get(str(sk))
            if not v:
                continue
            nodes = v[0]
            conns = v[1]
            tags = v[2] if len(v) > 2 and isinstance(v[2], dict) else {}

            coords = {}
            adj = defaultdict(list)
            catmaid_roots = []
            for nd in nodes:
                nid = int(nd[0])
                pid = int(nd[1]) if nd[1] is not None else None
                coords[nid] = (float(nd[3]) / 1000.0, float(nd[4]) / 1000.0, float(nd[5]) / 1000.0)
                if pid is None:
                    catmaid_roots.append(nid)

            total_cable = 0.0
            for nd in nodes:
                nid = int(nd[0])
                pid = int(nd[1]) if nd[1] is not None else None
                if pid is not None and pid in coords:
                    x1, y1, z1 = coords[nid]
                    x2, y2, z2 = coords[pid]
                    w = math.sqrt((x1 - x2)**2 + (y1 - y2)**2 + (z1 - z2)**2)
                    adj[nid].append((pid, w))
                    adj[pid].append((nid, w))
                    total_cable += w

            cat_root = catmaid_roots[0] if catmaid_roots else int(nodes[0][0])
            soma_candidates = []
            for tk, tv in tags.items():
                if tk.strip().lower() == "soma":
                    soma_candidates.extend([int(x) for x in tv if int(x) in coords])
            has_soma = len(soma_candidates) > 0
            if has_soma:
                if cat_root in soma_candidates:
                    soma_nid = cat_root
                else:
                    d_cat, _ = bfs_tree_distances(adj, cat_root)
                    soma_candidates_conn = [x for x in soma_candidates if x in d_cat]
                    soma_nid = min(soma_candidates_conn, key=lambda x: d_cat[x]) if soma_candidates_conn else soma_candidates[0]
            else:
                soma_nid = cat_root

            dist_soma, _ = bfs_tree_distances(adj, soma_nid)
            is_conn = (len(dist_soma) == len(coords))

            split_candidates = []
            for tk, tv in tags.items():
                if tk.strip().lower() in ("mw axon split", "axon split"):
                    split_candidates.extend([int(x) for x in tv if int(x) in coords])
            has_split = len(split_candidates) > 0
            split_nid = split_candidates[0] if has_split else -1
            if has_split:
                dist_split, branch_split = bfs_tree_distances(adj, split_nid)
                soma_branch = branch_split.get(soma_nid, -1)
                br_pre = defaultdict(int)
                br_post = defaultdict(int)
                for cn in conns:
                    tn = int(cn[0])
                    rel = int(cn[2])
                    b = branch_split.get(tn, 0)
                    if rel == 0:
                        br_pre[b] += 1
                    elif rel == 1:
                        br_post[b] += 1
            else:
                dist_split = {}
                branch_split = {}
                soma_branch = -1
                br_pre = {}
                br_post = {}

            n_pre = 0
            n_post = 0
            for cn in conns:
                tn = int(cn[0])
                cid = int(cn[1])
                rel = int(cn[2])
                cx, cy, cz = float(cn[3]) / 1000.0, float(cn[4]) / 1000.0, float(cn[5]) / 1000.0
                if tn not in dist_soma:
                    continue
                ls = dist_soma[tn]
                lsp = dist_split.get(tn, float("nan")) if has_split else float("nan")
                if has_split:
                    b = branch_split.get(tn, 0)
                    if b == 0:
                        comp = "split"
                    elif b == soma_branch and br_post.get(b, 0) >= br_pre.get(b, 0):
                        comp = "dendrite"
                    else:
                        comp = "axon" if br_pre.get(b, 0) >= br_post.get(b, 0) else "dendrite"
                else:
                    comp = "unsplit"

                if rel == 0:
                    n_pre += 1
                    pre_links.append((cid, sk, tn, cx, cy, cz, ls, lsp, has_soma, has_split, comp))
                elif rel == 1:
                    n_post += 1
                    post_links.append((cid, sk, tn, ls, lsp, has_soma, has_split, comp))

            neuron_rows.append({
                "skeleton_id": sk,
                "neuron_id": skid_to_meta[sk]["neuron_id"],
                "name": skid_to_meta[sk]["name"],
                "cell_class": sk_cell_class[sk],
                "hemisphere": sk_hemi[sk],
                "pair_partner_strict": recip_strict.get(sk, -1),
                "pair_partner_extended": mw_pair_partner.get(sk, -1),
                "has_soma_tag": has_soma,
                "soma_node_id": soma_nid,
                "has_axon_split": has_split,
                "axon_split_node_id": split_nid,
                "n_nodes": len(coords),
                "is_connected_tree": is_conn,
                "total_cable_um": total_cable,
                "n_pre_links": n_pre,
                "n_post_links": n_post,
            })
        if (b_idx + 1) % 10 == 0 or start + batch_size >= len(all_skids):
            print(f"Fetched batch {b_idx+1}/{math.ceil(len(all_skids)/batch_size)} ({time.time()-t0:.1f}s)", flush=True)

    df_neurons = pd.DataFrame(neuron_rows)
    df_pre = pd.DataFrame(pre_links, columns=[
        "connector_id", "pre_skid", "pre_treenode_id", "conn_x_um", "conn_y_um", "conn_z_um",
        "L_pre_soma_um", "L_pre_split_um", "pre_has_soma", "pre_has_split", "pre_comp"
    ])
    df_post = pd.DataFrame(post_links, columns=[
        "connector_id", "post_skid", "post_treenode_id",
        "L_post_soma_um", "L_post_split_um", "post_has_soma", "post_has_split", "post_comp"
    ])
    df_pre_dedup = df_pre.drop_duplicates(subset=["connector_id", "pre_skid"])
    df_raw = df_pre_dedup.merge(df_post, on="connector_id", how="inner")
    n_autapses = int((df_raw["pre_skid"] == df_raw["post_skid"]).sum())
    df_raw_no_aut = df_raw[df_raw["pre_skid"] != df_raw["post_skid"]].copy()

    def mode_first(s):
        return s.iloc[0]

    df_unique = df_raw_no_aut.groupby(["pre_skid", "post_skid", "connector_id"], as_index=False).agg(
        pre_treenode_id=("pre_treenode_id", "first"),
        post_treenode_id=("post_treenode_id", "first"),
        n_post_twigs_at_tbar=("post_treenode_id", "count"),
        conn_x_um=("conn_x_um", "first"),
        conn_y_um=("conn_y_um", "first"),
        conn_z_um=("conn_z_um", "first"),
        L_pre_soma_um=("L_pre_soma_um", "first"),
        L_pre_split_um=("L_pre_split_um", "first"),
        L_post_soma_um=("L_post_soma_um", "mean"),
        L_post_split_um=("L_post_split_um", "mean"),
        pre_has_soma=("pre_has_soma", "first"),
        post_has_soma=("post_has_soma", "first"),
        pre_has_split=("pre_has_split", "first"),
        post_has_split=("post_has_split", "first"),
        pre_comp=("pre_comp", mode_first),
        post_comp=("post_comp", mode_first),
    )

    p_neu = os.path.join(CACHE_DIR, "neurons_winding2023.parquet")
    p_raw = os.path.join(CACHE_DIR, "raw_synaptic_links_winding2023.parquet")
    p_uni = os.path.join(CACHE_DIR, "unique_tbar_contacts_winding2023.parquet")
    df_neurons.to_parquet(p_neu, index=False)
    df_raw_no_aut.to_parquet(p_raw, index=False)
    df_unique.to_parquet(p_uni, index=False)

    manifest = {
        "source_url": BASE_URL,
        "project_id": 1,
        "canonical_annotation_id": 22372397,
        "canonical_annotation_name": "Winding, Pedigo et al. 2023",
        "license": "CC-BY-SA-4.0",
        "n_neurons": int(len(df_neurons)),
        "n_soma_tagged_neurons": int(df_neurons["has_soma_tag"].sum()),
        "n_axon_split_neurons": int(df_neurons["has_axon_split"].sum()),
        "n_connected_trees": int(df_neurons["is_connected_tree"].sum()),
        "n_strict_lr_pairs": int((df_neurons["pair_partner_strict"] > 0).sum() // 2),
        "n_extended_lr_pairs": int((df_neurons["pair_partner_extended"] > 0).sum() // 2),
        "n_pre_links_total": int(len(df_pre)),
        "n_post_links_total": int(len(df_post)),
        "n_autapses_excluded": n_autapses,
        "n_raw_directed_links": int(len(df_raw_no_aut)),
        "n_unique_tbar_contacts": int(len(df_unique)),
        "n_same_tbar_duplicate_twigs_collapsed": int(len(df_raw_no_aut) - len(df_unique)),
        "elapsed_sec": round(time.time() - t0, 2),
        "parquet_sha256": {
            "neurons_winding2023.parquet": sha256_file(p_neu),
            "raw_synaptic_links_winding2023.parquet": sha256_file(p_raw),
            "unique_tbar_contacts_winding2023.parquet": sha256_file(p_uni),
        },
        "raw_batches": batch_hashes,
    }
    p_man = os.path.join(CACHE_DIR, "fetch_manifest_sha256.json")
    with open(p_man, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
    print("DONE:", json.dumps({k: v for k, v in manifest.items() if k != "raw_batches"}, indent=2), flush=True)

if __name__ == "__main__":
    main()
