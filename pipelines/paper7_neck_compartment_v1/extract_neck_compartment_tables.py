#!/usr/bin/env python3
import hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc

pa.set_cpu_count(2)
pa.set_io_thread_count(2)

WAVE10 = Path("/var/tmp/frontier_pilot_wave10_data")
CACHE = Path("/var/tmp/paper7_neck_compartment_cache")
OUT = CACHE / "extracted"
OUT.mkdir(parents=True, exist_ok=True)

VALS_PA = pa.array(["axon", "dendrite", "primary_dendrite", "primary.dendrite", "primary_neurite", "primary.neurite", "soma", "unknown"])
CODES_NP = np.array([0, 1, 2, 2, 3, 3, 4, 5, 5], dtype=np.int8)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def encode_comp(arr_pa) -> np.ndarray:
    idx = pc.fill_null(pc.index_in(pc.cast(arr_pa, pa.string()), value_set=VALS_PA), 8).to_numpy(zero_copy_only=False)
    return CODES_NP[idx]

def extract_banc():
    t0 = time.time()
    m = pd.read_feather(
        WAVE10 / "banc_888_meta.feather",
        columns=[
            "banc_888_id", "root_id", "super_class", "region", "hemilineage",
            "neuromere", "side", "cell_type", "malecns_cell_type", "manc_cell_type",
            "sexually_dimorphic", "neurotransmitter_predicted",
            "neurotransmitter_score", "neurotransmitter_verified",
        ],
    )
    m = m.dropna(subset=["banc_888_id"]).copy()
    m["node_id"] = m["banc_888_id"].astype(np.int64)
    m = m.drop_duplicates("node_id").sort_values("node_id").reset_index(drop=True)
    N = len(m)
    sc = m["super_class"].fillna("").to_numpy()
    reg = m["region"].fillna("").to_numpy()
    cls = np.full(N, "OTHER", dtype=object)
    cls[sc == "descending"] = "DN"
    cls[sc == "ascending"] = "AN"
    cls[sc == "motor"] = "MN"
    cls[sc == "sensory_ascending"] = "SA"
    cls[sc == "ventral_nerve_cord_intrinsic"] = "INT"
    cls[(sc == "sensory") & (reg == "ventral_nerve_cord")] = "VSENS"
    m["role_cls"] = cls

    s_ids = m["node_id"].to_numpy(dtype=np.int64)
    keep_src = np.isin(cls, ["DN", "SA", "VSENS", "INT"])
    keep_tgt = np.isin(cls, ["INT", "AN", "MN", "VSENS"])

    tot_in = np.zeros(N, dtype=np.int64)
    comp_in = np.zeros((N, 6), dtype=np.int64)
    U, V, CP, CQ, W, NTP = [], [], [], [], [], []

    fpath = CACHE / "banc_888_edgelist_split_v3.feather"
    with pa.memory_map(str(fpath)) as src:
        rdr = ipc.open_file(src)
        for b in range(rdr.num_record_batches):
            bt = rdr.get_batch(b)
            pre = pc.cast(bt.column("pre"), pa.int64()).to_numpy(zero_copy_only=False)
            post = pc.cast(bt.column("post"), pa.int64()).to_numpy(zero_copy_only=False)
            cnt = pc.cast(bt.column("count"), pa.int32()).to_numpy(zero_copy_only=False)
            c_pre = encode_comp(bt.column("pre_label"))
            c_post = encode_comp(bt.column("post_label"))
            ntp = bt.column("pre_conf_nt_p").to_numpy(zero_copy_only=False).astype(np.float32)

            ip = np.searchsorted(s_ids, pre)
            iq = np.searchsorted(s_ids, post)
            ok = (ip < N) & (iq < N) & (s_ids[np.minimum(ip, N - 1)] == pre) & (s_ids[np.minimum(iq, N - 1)] == post) & (pre != post)
            u = ip[ok].astype(np.int32)
            v = iq[ok].astype(np.int32)
            w = cnt[ok]
            cp_ok = c_pre[ok]
            cq_ok = c_post[ok]
            ntp_ok = ntp[ok]

            tot_in += np.bincount(v, weights=w, minlength=N).astype(np.int64)
            for cc in range(6):
                mk = (cq_ok == cc)
                if np.any(mk):
                    comp_in[:, cc] += np.bincount(v[mk], weights=w[mk], minlength=N).astype(np.int64)

            rel = keep_src[u] & keep_tgt[v]
            if np.any(rel):
                U.append(u[rel])
                V.append(v[rel])
                CP.append(cp_ok[rel])
                CQ.append(cq_ok[rel])
                W.append(w[rel])
                NTP.append(ntp_ok[rel])

    m["tot_in"] = tot_in
    for cc, cname in enumerate(["axon", "dendrite", "primary_dendrite", "primary_neurite", "soma", "unknown"]):
        m[f"in_{cname}"] = comp_in[:, cc]
    m.to_parquet(OUT / "banc_nodes.parquet", index=False)

    edf = pd.DataFrame({
        "u": np.concatenate(U),
        "v": np.concatenate(V),
        "pre_comp": np.concatenate(CP),
        "post_comp": np.concatenate(CQ),
        "count": np.concatenate(W),
        "pre_conf_nt_p": np.concatenate(NTP),
    })
    edf.to_parquet(OUT / "banc_compartment_edges.parquet", index=False)
    print(f"BANC extracted in {time.time()-t0:.1f}s: nodes={len(m)}, edges={len(edf)}", flush=True)

def extract_mcns():
    t0 = time.time()
    mm = pd.read_feather(
        CACHE / "malecns_09_meta.feather",
        columns=[
            "malecns_09_id", "super_class", "region", "neuromere", "side",
            "hemilineage", "cell_type", "manc_cell_type", "neurotransmitter_predicted",
            "neurotransmitter_score", "sexually_dimorphic",
        ],
    )
    mm = mm.dropna(subset=["malecns_09_id"]).copy()
    mm["node_id"] = mm["malecns_09_id"].astype(np.int64)
    mm = mm.drop_duplicates("node_id")

    ja = pd.read_feather(
        WAVE10 / "mcns_v09_annot.feather",
        columns=["bodyId", "superclass", "type", "trumanHl", "itoleeHl", "somaNeuromere", "mancType", "dimorphism"],
    ).rename(columns={"bodyId": "node_id"})
    ja["node_id"] = ja["node_id"].astype(np.int64)
    ja = ja.drop_duplicates("node_id")

    jn = pd.read_feather(
        WAVE10 / "mcns_v09_nt.feather",
        columns=["body", "consensus_nt", "ground_truth", "predicted_nt_confidence"],
    ).rename(columns={"body": "node_id"})
    jn["node_id"] = jn["node_id"].astype(np.int64)
    jn = jn.drop_duplicates("node_id")

    m = ja.merge(jn, on="node_id", how="left").merge(mm, on="node_id", how="outer").sort_values("node_id").reset_index(drop=True)
    N = len(m)

    jsc = m["superclass"].fillna("").to_numpy()
    cls_j = np.full(N, "OTHER", dtype=object)
    cls_j[jsc == "descending_neuron"] = "DN"
    cls_j[jsc == "ascending_neuron"] = "AN"
    cls_j[jsc == "vnc_motor"] = "MN"
    cls_j[jsc == "sensory_ascending"] = "SA"
    cls_j[jsc == "vnc_intrinsic"] = "INT"
    cls_j[jsc == "vnc_sensory"] = "VSENS"
    m["role_cls_janelia"] = cls_j

    usc = m["super_class"].fillna("").to_numpy()
    ureg = m["region"].fillna("").to_numpy()
    cls_u = np.full(N, "OTHER", dtype=object)
    cls_u[usc == "descending"] = "DN"
    cls_u[usc == "ascending"] = "AN"
    cls_u[usc == "motor"] = "MN"
    cls_u[usc == "sensory_ascending"] = "SA"
    cls_u[usc == "ventral_nerve_cord_intrinsic"] = "INT"
    cls_u[(usc == "sensory") & (ureg == "ventral_nerve_cord")] = "VSENS"
    m["role_cls_unified"] = cls_u

    s_ids = m["node_id"].to_numpy(dtype=np.int64)
    keep_src = np.isin(cls_j, ["DN", "SA", "VSENS", "INT"]) | np.isin(cls_u, ["DN", "SA", "VSENS", "INT"])
    keep_tgt = np.isin(cls_j, ["INT", "AN", "MN", "VSENS"]) | np.isin(cls_u, ["INT", "AN", "MN", "VSENS"])

    tot_in = np.zeros(N, dtype=np.int64)
    comp_in = np.zeros((N, 6), dtype=np.int64)
    U, V, CP, CQ, W = [], [], [], [], []

    fpath = CACHE / "malecns_09_split_edgelist.feather"
    with pa.memory_map(str(fpath)) as src:
        rdr = ipc.open_file(src)
        for b in range(rdr.num_record_batches):
            bt = rdr.get_batch(b)
            pre = pc.cast(bt.column("pre"), pa.int64()).to_numpy(zero_copy_only=False)
            post = pc.cast(bt.column("post"), pa.int64()).to_numpy(zero_copy_only=False)
            cnt = pc.cast(bt.column("count"), pa.int32()).to_numpy(zero_copy_only=False)
            c_pre = encode_comp(bt.column("pre_label"))
            c_post = encode_comp(bt.column("post_label"))

            ip = np.searchsorted(s_ids, pre)
            iq = np.searchsorted(s_ids, post)
            ok = (ip < N) & (iq < N) & (s_ids[np.minimum(ip, N - 1)] == pre) & (s_ids[np.minimum(iq, N - 1)] == post) & (pre != post)
            u = ip[ok].astype(np.int32)
            v = iq[ok].astype(np.int32)
            w = cnt[ok]
            cp_ok = c_pre[ok]
            cq_ok = c_post[ok]

            tot_in += np.bincount(v, weights=w, minlength=N).astype(np.int64)
            for cc in range(6):
                mk = (cq_ok == cc)
                if np.any(mk):
                    comp_in[:, cc] += np.bincount(v[mk], weights=w[mk], minlength=N).astype(np.int64)

            rel = keep_src[u] & keep_tgt[v]
            if np.any(rel):
                U.append(u[rel])
                V.append(v[rel])
                CP.append(cp_ok[rel])
                CQ.append(cq_ok[rel])
                W.append(w[rel])

    m["tot_in"] = tot_in
    for cc, cname in enumerate(["axon", "dendrite", "primary_dendrite", "primary_neurite", "soma", "unknown"]):
        m[f"in_{cname}"] = comp_in[:, cc]
    m.to_parquet(OUT / "mcns_nodes.parquet", index=False)

    edf = pd.DataFrame({
        "u": np.concatenate(U),
        "v": np.concatenate(V),
        "pre_comp": np.concatenate(CP),
        "post_comp": np.concatenate(CQ),
        "count": np.concatenate(W),
    })
    edf.to_parquet(OUT / "mcns_compartment_edges.parquet", index=False)
    print(f"MCNS extracted in {time.time()-t0:.1f}s: nodes={len(m)}, edges={len(edf)}", flush=True)

if __name__ == "__main__":
    digests = {
        "banc_888_edgelist_split_v3.feather": sha256_file(CACHE / "banc_888_edgelist_split_v3.feather"),
        "banc_888_meta.feather": sha256_file(WAVE10 / "banc_888_meta.feather"),
        "malecns_09_split_edgelist.feather": sha256_file(CACHE / "malecns_09_split_edgelist.feather"),
        "malecns_09_meta.feather": sha256_file(CACHE / "malecns_09_meta.feather"),
        "mcns_v09_annot.feather": sha256_file(WAVE10 / "mcns_v09_annot.feather"),
        "mcns_v09_nt.feather": sha256_file(WAVE10 / "mcns_v09_nt.feather"),
        "banc_malecns_reviewed_matches.csv": sha256_file(CACHE / "banc_malecns_reviewed_matches.csv.gz"),
    }
    (OUT / "upstream_sha256.json").write_text(json.dumps(digests, indent=2) + chr(10))
    print("SHA256 digests recorded.", flush=True)
    extract_banc()
    extract_mcns()
    print("EXTRACTION_COMPLETE", flush=True)
