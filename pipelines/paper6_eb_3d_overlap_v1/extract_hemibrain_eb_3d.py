import os, time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

CACHE_DIR = "/var/tmp/paper1_3d_overlap_cache"
NODES_HB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../paper1_controls_v3/extracts/nodes_hemibrain.parquet")

def main():
    t0 = time.time()
    nhb = pd.read_parquet(NODES_HB)
    traced_bodies = set(nhb["id"].astype(np.int64).tolist())
    el_epg_bodies = set(nhb[nhb["type"].isin(["EL", "EPG"])]["id"].astype(np.int64).tolist())
    body_to_coarse = dict(zip(nhb["id"].astype(np.int64), nhb["type"].astype(str)))

    fp_pts = os.path.join(CACHE_DIR, "hemibrain-v1.2-synapse-points-with-body-roi-type-status.feather")
    rd = pa.ipc.open_file(pa.memory_map(fp_pts))
    chunks = []
    for i in range(rd.num_record_batches):
        b = rd.get_batch(i)
        m = pc.equal(b.column("roi"), "EB")
        if pc.any(m).as_py():
            sub = b.filter(m).select(["x", "y", "z", "kind", "conf", "body", "status", "type"]).to_pandas()
            chunks.append(sub)
    df_eb = pd.concat(chunks, ignore_index=True)
    df_eb["x_um"] = df_eb["x"].astype(float) * 0.008
    df_eb["y_um"] = df_eb["y"].astype(float) * 0.008
    df_eb["z_um"] = df_eb["z"].astype(float) * 0.008
    df_eb["type_coarse"] = df_eb["body"].astype(np.int64).map(lambda bid: body_to_coarse.get(bid, ""))
    df_eb.to_parquet(os.path.join(CACHE_DIR, "hemibrain_eb_synapse_points.parquet"), index=False)
    print("EB synapse points extracted:", len(df_eb), "in", round(time.time() - t0, 2), "s", flush=True)

    fp_cs = os.path.join(CACHE_DIR, "traced-uncropped-contact-sizes.csv.gz")
    cs_chunks = []
    for ch in pd.read_csv(fp_cs, chunksize=500000):
        m = ch["body_a"].isin(el_epg_bodies) | ch["body_b"].isin(el_epg_bodies)
        if m.any():
            cs_chunks.append(ch[m].copy())
    df_cs = pd.concat(cs_chunks, ignore_index=True)
    df_cs.to_parquet(os.path.join(CACHE_DIR, "hemibrain_el_epg_contact_sizes.parquet"), index=False)
    print("EL/EPG contact size rows:", len(df_cs), "total elapsed:", round(time.time() - t0, 2), "s", flush=True)

if __name__ == "__main__":
    main()
