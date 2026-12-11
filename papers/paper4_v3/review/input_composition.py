#!/usr/bin/env python3
"""Referee check: where does the synaptic input of ascending neurons come from? (intermediate layer)"""
import json, os, sys
import numpy as np, pandas as pd
X = "/var/tmp/paper7_neck_compartment_cache/extracted/"
out = {}
for ds, nf, ef, col, mp in [("MaleCNS", "mcns_nodes", "mcns_compartment_edges", "superclass",
                             {"descending_neuron": "DN", "ascending_neuron": "AN", "vnc_intrinsic": "INT", "vnc_sensory": "VSENS", "sensory_ascending": "SA"}),
                            ("BANC_v3syn", "banc_nodes", "banc_compartment_edges", "super_class",
                             {"descending": "DN", "ascending": "AN", "ventral_nerve_cord_intrinsic": "INT", "sensory_ascending": "SA"})]:
    n = pd.read_parquet(X + nf + ".parquet"); e = pd.read_parquet(X + ef + ".parquet", columns=["u", "v", "count"])
    cls = n[col].map(mp).fillna("OTHER").to_numpy()
    if ds.startswith("BANC"):
        cls[(n["super_class"] == "sensory").to_numpy() & (n["region"] == "ventral_nerve_cord").to_numpy()] = "VSENS"
    an = cls == "AN"
    tot = n["tot_in"].to_numpy()[an].sum()
    e = e[an[e.v.to_numpy()]]
    s = e.groupby(cls[e.u.to_numpy()])["count"].sum()
    out[ds] = {k: float(v / tot) for k, v in s.items()}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "input_composition.json"), "w"), indent=1)
