#!/usr/bin/env python3
"""Referee check: are the 'ground-truth' transmitter labels of VNC interneurons assigned per hemilineage?"""
import json, os
import numpy as np, pandas as pd
X = "/var/tmp/paper7_neck_compartment_cache/extracted/"
out = {}
n = pd.read_parquet(X + "mcns_nodes.parquet")
b = pd.read_parquet(X + "banc_nodes.parquet")
for ds, df, intmask, gt, hl in [
    ("MaleCNS", n, n["superclass"].eq("vnc_intrinsic"), "ground_truth", n["trumanHl"].where(n["trumanHl"].notna(), n["hemilineage"])),
    ("BANC", b, b["super_class"].eq("ventral_nerve_cord_intrinsic"), "neurotransmitter_verified", b["hemilineage"])]:
    d = pd.DataFrame({"lab": df[gt].where(df[gt].notna(), "").astype(str), "hl": hl.where(hl.notna(), "").astype(str)})[intmask.to_numpy()]
    d = d[~d.hl.isin(["", "nan", "unknown", "0"])]
    lab = d[d["lab"] != ""]
    # coverage of the label within each hemilineage, and purity of the label within each hemilineage
    cov = d.groupby("hl")["lab"].apply(lambda s: (s != "").mean())
    pur = lab.groupby("hl")["lab"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    out[ds] = {"int_with_hl": int(len(d)), "int_with_hl_and_label": int(len(lab)),
               "hemilineages": int(d.hl.nunique()),
               "frac_hl_with_all_or_none_labelled": float(((cov == 0) | (cov == 1)).mean()),
               "median_within_hl_coverage": float(cov.median()),
               "frac_labelled_int_matching_hl_majority": float((lab.groupby("hl")["lab"].transform(lambda s: s.value_counts().index[0]) == lab["lab"]).mean()),
               "frac_hl_pure": float((pur == 1).mean())}
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gt_label_structure.json"), "w"), indent=1)
