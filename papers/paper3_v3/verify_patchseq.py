"""Independent donor-level verification and sensitivity analyses for the Layer 5 preprint."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy import stats

parser = argparse.ArgumentParser()
parser.add_argument("data", type=Path)
data = parser.parse_args().data
rng = np.random.default_rng(20261208)

def load(name):
    return pd.read_csv(data / name, low_memory=False)

RIN = "combined_input_resistance_SS"
TAU = "combined_tau"
FREQ = "combined_peak_freq_chirp"
SAG = "combined_sag"
UDR = "combined_updown_ratio"

human = load("exc2026_cross_species_ephys.csv")
macaque = load("exc2026_macaque_ephys.csv")
mouse = load("exc2026_mouse_ephys.csv")
hm = load("exc2026_human_meta.csv")
he = load("exc2026_human_ephys.csv")
mm = load("exc2026_macaque_meta.csv")
for frame in (human, macaque, mouse, he, mm):
    assert frame.specimen_id.is_unique
assert hm.cell_specimen_name.is_unique

for frame in (human, macaque):
    frame["donor"] = frame.cell_specimen_name.str.upper().str.split(".").str[:3].str.join(".")
mouse["donor"] = mouse.cell_specimen_name.str.split(".").str[0]
matched_h = human.merge(hm[["cell_specimen_name", "donor_name", "medical_conditions_simple", "age(yrs)"]],
                       validate="one_to_one", on="cell_specimen_name", how="left")
assert matched_h.donor_name.notna().all()
assert matched_h.groupby("donor").donor_name.nunique().max() == 1
assert matched_h.groupby("donor_name").donor.nunique().max() == 1
matched_m = macaque.merge(mm[["specimen_id", "Donor", "Brain_Region"]],
                          validate="one_to_one", on="specimen_id", how="inner")
mapped_m = matched_m.dropna(subset=["Donor"])
assert mapped_m.groupby("Donor").donor.nunique().max() == 1
assert mapped_m.groupby("donor").Donor.nunique().max() == 1
print("verified donor identity mapping human, macaque linked/total",
      len(matched_h), len(mapped_m), len(macaque),
      "macaque linked regions", matched_m.Brain_Region.value_counts(dropna=False).to_dict())

def vector(frame, col, reducer="mean"):
    return frame.groupby("donor")[col].agg(reducer).dropna().to_numpy()

def contrast(a, b):
    aa = rng.choice(a, (20000, len(a)), replace=True).mean(axis=1)
    bb = rng.choice(b, (20000, len(b)), replace=True).mean(axis=1)
    return dict(n=[len(a), len(b)], means=[round(a.mean(), 4), round(b.mean(), 4)],
                delta=round(a.mean() - b.mean(), 4),
                bootstrap_95=np.quantile(aa - bb, [.025, .975]).round(4).tolist(),
                p=float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue))

def pick(frame, label):
    if label == "pooled":
        return frame
    return frame[frame.cross_subclass.eq(label)]

def log_tost(a, b, margin):
    la, lb = np.log2(a), np.log2(b)
    va, vb = la.var(ddof=1)/len(la), lb.var(ddof=1)/len(lb)
    se = np.sqrt(va + vb)
    df = (va + vb)**2/(va**2/(len(la)-1) + vb**2/(len(lb)-1))
    estimate = la.mean() - lb.mean()
    half = stats.t.ppf(.95, df)*se
    return dict(estimate=float(estimate), ci90=[float(estimate-half), float(estimate+half)],
                margin=margin, p=float(max(stats.t.sf((estimate+margin)/se, df),
                                            stats.t.sf((margin-estimate)/se, df))))

for label in ["pooled", "L5 IT", "L5 ET"]:
    for frame in [human, macaque, mouse]:
        subset = pick(frame, label)
        print("coverage", frame.cross_species.iloc[0], label, len(subset), subset.donor.nunique(),
              {f: [int(subset[f].notna().sum()),len(vector(subset,f))] for f in (RIN,SAG,FREQ,TAU,UDR)})
    for left, right in [(human,macaque), (human,mouse), (macaque,mouse)]:
        a, b = vector(pick(left, label), RIN), vector(pick(right, label), RIN)
        print("contrast",label,left.cross_species.iloc[0],right.cross_species.iloc[0],json.dumps(contrast(a,b)))

ht, mt = pick(human, "L5 IT"), pick(macaque, "L5 IT")
print("human labels", human.structure.value_counts().to_dict())
for region in ("MTG", "TemL", "STG", "ITG"):
    a = vector(ht[ht.structure.eq(region)], RIN)
    if len(a) >= 5:
        print("region", region, json.dumps(contrast(a,vector(mt,RIN))))
for feat in (FREQ,SAG):
    a, b = vector(pick(human,"L5 ET"),feat), vector(pick(macaque,"L5 ET"),feat)
    print("ET", feat, json.dumps(contrast(a,b)),
          "TOST",json.dumps(log_tost(a,b,.25)))
kalmbach = pd.read_excel(data/"kalmbach2021_human_l5_ephys.xls", sheet_name="Ephys.csv", engine="xlrd")
kalmbach["donor"] = kalmbach.cell_name.str.upper().str.split(".").str[:3].str.join(".")
overlap = set(kalmbach.donor) & set(human.donor)
print("overlapping donor and cell names", len(overlap),
      len(set(kalmbach.cell_name.str.upper()) & set(human.cell_specimen_name.str.upper())))
print("L5 IT excluding overlapping human donors",
      json.dumps(contrast(vector(ht[~ht.donor.isin(overlap)], RIN), vector(mt,RIN))))
print("IT UDR TOST", json.dumps(log_tost(vector(ht,UDR),vector(mt,UDR),.25)))

h = pick(matched_h,"L5 IT").merge(
    he[["specimen_id", "cluster_label_Hierarchical", "depth_from_pia_norm", RIN, TAU]],
    on="specimen_id", validate="one_to_one", suffixes=("", "_full"))
print("cross-release IT feature agreement", {
    col: [int(h[col].notna().sum()), int(h[col+"_full"].notna().sum()),
          int((h[col].notna() & h[col+"_full"].notna() & ~np.isclose(h[col],h[col+"_full"])).sum())]
    for col in (RIN,TAU)})
h = h.dropna(subset=[RIN]).copy()
for diagnosis, cells in h.groupby("medical_conditions_simple"):
    print("diagnosis", diagnosis, len(cells), json.dumps(contrast(vector(cells,RIN,"median"),vector(mt,RIN,"median"))))
for feature in ("depth_from_pia_norm","age(yrs)"):
    h[feature] = pd.to_numeric(h[feature], errors="coerce")
    cells = h.dropna(subset=[feature])
    donors = cells.groupby("donor")[[feature,RIN]].median()
    test = stats.spearmanr(donors[feature],donors[RIN])
    print("human donor association",feature,len(donors),float(test.statistic),float(test.pvalue))
fine = h.cluster_label_Hierarchical.str.extract(r"^(L[0-9/]+ [A-Z]+)",expand=False)
print("labels among available Rin",fine.value_counts(dropna=False).to_dict())
print("L5 IT under both labels",json.dumps(contrast(vector(h[fine.eq("L5 IT")],RIN,"median"),vector(mt,RIN,"median"))))
for feat in (TAU, "apparent_capacitance_pF"):
    if feat == "apparent_capacitance_pF":
        h = h.assign(apparent_capacitance_pF=1e6*h[TAU]/h[RIN])
        mt = mt.assign(apparent_capacitance_pF=1e6*mt[TAU]/mt[RIN])
    scale = 1000 if feat == TAU else 1
    print("passive proxy",feat,json.dumps(contrast(scale*vector(h,feat,"median"),scale*vector(mt,feat,"median"))))

