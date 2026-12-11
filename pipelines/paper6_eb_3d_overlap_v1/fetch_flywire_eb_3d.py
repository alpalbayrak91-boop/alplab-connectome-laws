import os, re, json, time, math
import numpy as np
import pandas as pd
import pyarrow as pa
import requests

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

CACHE_DIR = "/var/tmp/paper1_3d_overlap_cache"
NODES_FW = "/home/alp/workspace/alplab-connectome-laws/pipelines/paper1_controls_v3/extracts/nodes_flywire.parquet"
BASE = "https://fafb-flywire.catmaid.org"
UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
COL = ["EL", "EPG", "EPGt", "PEG", "PEN_a", "PEN_b"]

def in_S(c):
    s = str(c)
    if s in COL:
        return True
    return bool(re.match(r"^(ER[0-9][a-z]?|ExR[0-9])\Z", s))

def main():
    t0 = time.time()
    nfw = pd.read_parquet(NODES_FW)
    sub = nfw[nfw["type"].apply(in_S)].copy()
    target_roots = set(sub["id"].astype(np.int64).tolist())
    root_to_type = dict(zip(sub["id"].astype(np.int64), sub["type"].astype(str)))
    print("Target FW S root_ids:", len(target_roots), flush=True)

    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Referer": BASE + "/"})
    s.get(BASE + "/", timeout=15)
    ck = [v for k, v in s.cookies.items() if k.startswith("csrftoken")][0]
    s.headers.update({"X-CSRFToken": ck})

    anns = s.get(BASE + "/1/annotations/", timeout=20).json()["annotations"]
    cand_aids = []
    for a in anns:
        nm = a["name"]
        if nm.startswith(("cell_type:", "hemibrain_type:")):
            val = nm.split(":", 1)[1]
            val0 = val.split(",")[0].strip()
            if val0 in ("EL", "EPG", "EPGt", "PEG") or val0.startswith(("ER", "ExR", "PEN")):
                cand_aids.append((a["id"], nm))
    print("Querying", len(cand_aids), "CATMAID type annotations...", flush=True)

    root_to_skid = {}
    for aid, nm in cand_aids:
        qt = s.post(BASE + "/1/annotations/query-targets", data={"annotated_with": aid}, timeout=20).json()
        for e in qt.get("entities", []):
            ename = str(e.get("name", ""))
            m = re.search(r"([0-9]{15,20})", ename)
            if m and e.get("skeleton_ids"):
                rid = int(m.group(1))
                if rid in target_roots:
                    root_to_skid[rid] = int(e["skeleton_ids"][0])
    print("Matched target FW S root_ids in CATMAID:", len(root_to_skid), "/", len(target_roots), flush=True)

    skid_to_root = {sk: rid for rid, sk in root_to_skid.items()}
    all_skids = sorted(skid_to_root.keys())

    seg_rows = []
    conn_rows = []
    batch_size = 55
    for b_idx, st in enumerate(range(0, len(all_skids), batch_size)):
        chunk = all_skids[st:st+batch_size]
        payload = {"with_connectors": "true", "with_tags": "false"}
        for j, sk in enumerate(chunk):
            payload[f"skeleton_ids[{j}]"] = sk
        rb = s.post(BASE + "/1/skeletons/compact-detail", data=payload, timeout=45)
        rb.raise_for_status()
        dsk = rb.json()["skeletons"]
        for sk in chunk:
            v = dsk.get(str(sk))
            if not v:
                continue
            rid = skid_to_root[sk]
            ctype = root_to_type[rid]
            nodes = v[0]
            conns = v[1]
            coords = {}
            for nd in nodes:
                coords[int(nd[0])] = (float(nd[3]) / 1000.0, float(nd[4]) / 1000.0, float(nd[5]) / 1000.0)
            for nd in nodes:
                nid = int(nd[0])
                pid = int(nd[1]) if nd[1] is not None else None
                if pid is not None and pid in coords:
                    x1, y1, z1 = coords[nid]
                    x2, y2, z2 = coords[pid]
                    seg_len = math.sqrt((x1 - x2)**2 + (y1 - y2)**2 + (z1 - z2)**2)
                    if seg_len > 0:
                        seg_rows.append((rid, sk, ctype, x1, y1, z1, x2, y2, z2, seg_len))
            for cn in conns:
                cid = int(cn[1])
                rel = int(cn[2])
                cx, cy, cz = float(cn[3]) / 1000.0, float(cn[4]) / 1000.0, float(cn[5]) / 1000.0
                conn_rows.append((rid, sk, ctype, cid, rel, cx, cy, cz))
        print(f"Batch {b_idx+1}/{math.ceil(len(all_skids)/batch_size)} ({time.time()-t0:.1f}s)", flush=True)

    df_seg = pd.DataFrame(seg_rows, columns=["root_id", "skeleton_id", "type", "x1_um", "y1_um", "z1_um", "x2_um", "y2_um", "z2_um", "len_um"])
    df_con = pd.DataFrame(conn_rows, columns=["root_id", "skeleton_id", "type", "connector_id", "relation_id", "x_um", "y_um", "z_um"])
    df_seg.to_parquet(os.path.join(CACHE_DIR, "flywire_eb_segments.parquet"), index=False)
    df_con.to_parquet(os.path.join(CACHE_DIR, "flywire_eb_connectors.parquet"), index=False)
    print("Saved FW segments:", len(df_seg), "connectors:", len(df_con), f"in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
