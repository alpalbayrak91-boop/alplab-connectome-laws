#!/usr/bin/env python3
"""Referee re-analysis for Paper 3 version 2 (written from scratch for the review).

Re-derives the central same-cell morphology claims directly from the primary
Allen Institute / Berg et al. 2021 / Scala et al. 2021 tables, using statsmodels
(cluster-robust OLS, t inference with G-1 df) instead of the pipeline's own code.

Inputs (SHA-256 checked against pipelines/paper8_patchseq_morpho_v1/data_sources_paper8.json):
  /var/tmp/frontier_pilot_wave10_data/*.csv
  /var/tmp/paper8_patchseq_morpho_cache/cut_depth_{human,macaque,mouse}.csv
     (= AllenInstitute/human_patchseq_excitatory data/<species>/slice_surface_depth/20260921/
        cell_depth_from_cut_surface.csv)
Output: review/reanalysis_results.json (+ printed summary)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

D = Path("/var/tmp/frontier_pilot_wave10_data")
C = Path("/var/tmp/paper8_patchseq_morpho_cache")
OUT = Path(__file__).resolve().parent / "reanalysis_results.json"
RNG = np.random.default_rng(11122026)
NBOOT = 20000
R = {}


def cl_ols(df, y, xcols, group, fe=None):
    """OLS of df[y] on xcols (+ optional fixed-effect dummies), donor-clustered SE, t(G-1)."""
    X = df[xcols].astype(float)
    if fe is not None:
        X = pd.concat([X, pd.get_dummies(df[fe], prefix="fe", drop_first=True, dtype=float)], axis=1)
    X = sm.add_constant(X, has_constant="add")
    g = pd.factorize(df[group])[0]
    res = sm.OLS(df[y].astype(float).to_numpy(), X.to_numpy()).fit(
        cov_type="cluster", cov_kwds={"groups": g}, use_t=True)
    names = ["const"] + list(X.columns[1:])
    out = {"n": int(len(df)), "G": int(len(np.unique(g))), "r2": float(res.rsquared)}
    ci = res.conf_int(0.05)
    for i, nm in enumerate(names):
        if nm in xcols:
            out[nm] = {"b": float(res.params[i]), "se": float(res.bse[i]), "p": float(res.pvalues[i]),
                       "ci": [float(ci[i, 0]), float(ci[i, 1])]}
    out["df_inference"] = float(getattr(res, "df_resid_inference", np.nan))
    return out


def donor_means(df, col, donor="donor"):
    s = df.dropna(subset=[col]).groupby(donor)[col].mean()
    return s.to_numpy(float)


def boot_ratio(a, b, log=True):
    """Donor-bootstrap 95% CI of mean(a)/mean(b) (resampling donors within group)."""
    ia = RNG.integers(0, len(a), (NBOOT, len(a)))
    ib = RNG.integers(0, len(b), (NBOOT, len(b)))
    r = a[ia].mean(1) / b[ib].mean(1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def summ(df, col, donor="donor"):
    v = donor_means(df, col, donor)
    return {"cells": int(df[col].notna().sum()), "donors": int(len(v)), "donor_mean": float(v.mean()),
            "cell_median": float(df[col].median())}


# ---------------------------------------------------------------- human all-layer cohort
ep = pd.read_csv(D / "exc2026_human_ephys.csv")
mt = pd.read_csv(D / "exc2026_human_meta.csv")
dd = pd.read_csv(D / "exc2026_human_dendrite.csv")
cd = pd.read_csv(C / "cut_depth_human.csv")
mt = mt.dropna(subset=["cell_id"]).copy()
mt["specimen_id"] = mt["cell_id"].astype(np.int64)
H = (ep.merge(mt[["specimen_id", "donor_name", "cell_specimen_name", "depth_from_pia_um", "cortical_thickness_um"]]
              .drop_duplicates("specimen_id"), on="specimen_id", how="left")
       .merge(dd.drop_duplicates("specimen_id"), on="specimen_id", how="inner")
       .merge(cd[["specimen_id", "cell_depth", "method"]].drop_duplicates("specimen_id"), on="specimen_id", how="inner"))
H["donor"] = H["donor_name"]
miss = H["donor"].isna()
H.loc[miss, "donor"] = H.loc[miss, "cell_specimen_name"].astype(str).str.upper().str.split(".").str[:3].str.join(".")
H["sub"] = H["subclass_label_Hierarchical"]
H["Rin"] = H["combined_input_resistance_SS"]
H["tau"] = H["combined_tau"] * 1e3
H["sag"] = H["combined_sag"]
H["A"] = H["soma_surface_area"].fillna(0) + H["basal_dendrite_total_surface_area"] + H["apical_dendrite_total_surface_area"]
H["Z"] = H["cell_depth"]
H["RA"] = H["Rin"] * H["A"] * 1e-5          # kOhm cm^2
H["Capp"] = 1e3 * H["tau"] / H["Rin"]       # pF
for c in ["A", "Rin", "RA"]:
    H["l2" + c] = np.log2(H[c])
H["Z100"] = H["Z"] / 100.0
R["human_merge"] = {"merged_rows": int(len(H)), "method_counts": H["method"].value_counts().to_dict()}

# Pipeline convention: keep A>0, Z>0 (no upper bound)
h1 = H.dropna(subset=["A", "Z", "sub", "donor"])
h1 = h1[(h1["A"] > 0) & (h1["Z"] > 0)].copy()
R["human_cut_depth_pipeline_convention"] = {
    "n": int(len(h1)), "donors": int(h1["donor"].nunique()), "subclasses": int(h1["sub"].nunique()),
    "n_Z_over_350": int((h1["Z"] > 350).sum()), "Z_max": float(h1["Z"].max()),
    "n_estimated": int((h1["method"] == "estimated").sum()),
    "area_on_Z_within_subclass": cl_ols(h1, "l2A", ["Z100"], "donor", fe="sub"),
}
h1r = h1.dropna(subset=["Rin"]).copy()
h1r = h1r[h1r["Rin"] > 0]
R["human_cut_depth_pipeline_convention"]["Z_median"] = float(h1["Z"].median())
R["human_cut_depth_pipeline_convention"]["Z_IQR"] = [float(h1["Z"].quantile(.25)), float(h1["Z"].quantile(.75))]
R["human_cut_depth_pipeline_convention"]["n_Rin"] = int(len(h1r))
R["human_cut_depth_pipeline_convention"]["Rin_on_Z_within_subclass"] = cl_ols(h1r, "l2Rin", ["Z100"], "donor", fe="sub")
R["human_cut_depth_pipeline_convention"]["RA_on_Z_within_subclass"] = cl_ols(h1r, "l2RA", ["Z100"], "donor", fe="sub")

# Data providers' convention (Allen notebook 0_slice_surface_depth): |depth|, keep <= 350 um
h2 = H.dropna(subset=["A", "Z", "sub", "donor"]).copy()
h2["Z"] = h2["Z"].abs()
h2 = h2[(h2["A"] > 0) & (h2["Z"] <= 350)].copy()
h2["Z100"] = h2["Z"] / 100
h2r = h2.dropna(subset=["Rin"])
h2r = h2r[h2r["Rin"] > 0].copy()
blk = {"n": int(len(h2)), "donors": int(h2["donor"].nunique()), "n_Rin": int(len(h2r)),
       "Z_median": float(h2["Z"].median()), "Z_IQR": [float(h2["Z"].quantile(.25)), float(h2["Z"].quantile(.75))],
       "area_on_Z_within_subclass": cl_ols(h2, "l2A", ["Z100"], "donor", fe="sub"),
       "Rin_on_Z_within_subclass": cl_ols(h2r, "l2Rin", ["Z100"], "donor", fe="sub"),
       "RA_on_Z_within_subclass": cl_ols(h2r, "l2RA", ["Z100"], "donor", fe="sub")}
lims = h2[h2["method"] == "lims"]
limsr = h2r[h2r["method"] == "lims"]
blk["lims_only"] = {"n": int(len(lims)), "area": cl_ols(lims, "l2A", ["Z100"], "donor", fe="sub"),
                    "Rin": cl_ols(limsr, "l2Rin", ["Z100"], "donor", fe="sub")}
# donor fixed effects in addition to subclass (within-donor association)
h2["sub_donor"] = h2["sub"]
Xd = h2.copy()
blk["area_on_Z_subclass_plus_donor_FE"] = None
try:
    dfe = pd.get_dummies(Xd["donor"], prefix="d", drop_first=True, dtype=float)
    sfe = pd.get_dummies(Xd["sub"], prefix="s", drop_first=True, dtype=float)
    Xm = sm.add_constant(pd.concat([Xd[["Z100"]], sfe, dfe], axis=1))
    fit = sm.OLS(Xd["l2A"].to_numpy(), Xm.to_numpy()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(Xd["donor"])[0]}, use_t=True)
    blk["area_on_Z_subclass_plus_donor_FE"] = {"b": float(fit.params[1]), "p": float(fit.pvalues[1]),
                                               "ci": [float(x) for x in fit.conf_int()[1]]}
    Xr = h2r.copy()
    dfe = pd.get_dummies(Xr["donor"], prefix="d", drop_first=True, dtype=float)
    sfe = pd.get_dummies(Xr["sub"], prefix="s", drop_first=True, dtype=float)
    Xm = sm.add_constant(pd.concat([Xr[["Z100"]], sfe, dfe], axis=1))
    fit = sm.OLS(Xr["l2Rin"].to_numpy(), Xm.to_numpy()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(Xr["donor"])[0]}, use_t=True)
    blk["Rin_on_Z_subclass_plus_donor_FE"] = {"b": float(fit.params[1]), "p": float(fit.pvalues[1]),
                                              "ci": [float(x) for x in fit.conf_int()[1]]}
except Exception as e:  # pragma: no cover
    blk["donor_FE_error"] = str(e)
# rank-based check: Spearman of within-subclass residualised ranks
res_A = h2["l2A"] - h2.groupby("sub")["l2A"].transform("mean")
res_Z = h2["Z"] - h2.groupby("sub")["Z"].transform("mean")
blk["spearman_within_subclass_centered_area_Z"] = [float(x) for x in stats.spearmanr(res_A, res_Z)]
# is Z_cut associated with subclass / pial depth?
blk["kruskal_Z_by_subclass_p"] = float(stats.kruskal(*[g["Z"].to_numpy() for _, g in h2.groupby("sub") if len(g) >= 3]).pvalue)
R["human_cut_depth_provider_convention"] = blk

# ---------------------------------------------------------------- R_in vs A_3D scaling (human)
s = H.dropna(subset=["Rin", "A", "sub", "donor"]).copy()
s = s[(s["Rin"] > 0) & (s["A"] > 0) & (s["apical_dendrite_total_surface_area"] > 0)]
sc = {"n": int(len(s)), "donors": int(s["donor"].nunique()),
      "pooled": cl_ols(s, "l2Rin", ["l2A"], "donor"),
      "within_subclass": cl_ols(s, "l2Rin", ["l2A"], "donor", fe="sub")}
b, se = sc["pooled"]["l2A"]["b"], sc["pooled"]["l2A"]["se"]
sc["pooled_vs_minus1_p"] = float(2 * stats.t.sf(abs((b + 1) / se), sc["pooled"]["G"] - 1))
# reverse regression (errors-in-variables bracket): slope of l2A on l2Rin, inverted
rev = cl_ols(s, "l2A", ["l2Rin"], "donor")
sc["reverse_regression_implied_slope"] = float(1.0 / rev["l2Rin"]["b"])
rev_w = cl_ols(s, "l2A", ["l2Rin"], "donor", fe="sub")
sc["reverse_regression_within_subclass_implied_slope"] = float(1.0 / rev_w["l2Rin"]["b"])
# subclass-median table (human hierarchical taxonomy, cell medians)
tab = []
for k, g in s.groupby("sub"):
    tab.append({"subclass": k, "cells": int(len(g)), "donors": int(g["donor"].nunique()),
                "Rin_med": float(g["Rin"].median()), "A_med": float(g["A"].median()),
                "Z_med": float(g["Z"].abs().median()), "RA_med": float(g["RA"].median()),
                "Capp_med": float(g["Capp"].median()), "sag_med": float(g["sag"].median())})
sc["subclass_table"] = tab
R["human_scaling"] = sc

# ---------------------------------------------------------------- sag: definitional coupling check
q = s.dropna(subset=["sag", "Z"]).copy()
q["Z100"] = q["Z"] / 100
q["l2Rpeak_implied"] = np.log2(q["Rin"] / (1 - q["sag"]))
R["sag_check"] = {
    "n": int(len(q)),
    "SS_Rin_within_subclass": cl_ols(q, "l2Rin", ["l2A", "sag", "Z100"], "donor", fe="sub"),
    "SS_Rin_no_subclass": cl_ols(q, "l2Rin", ["l2A", "sag", "Z100"], "donor"),
    "implied_peak_Rin_within_subclass": cl_ols(q, "l2Rpeak_implied", ["l2A", "sag", "Z100"], "donor", fe="sub"),
    "note": "If sag=(Vpeak-Vss)/(Vpeak-Vbase) on the same step, R_SS = R_peak*(1-sag): "
            "d log2 R_SS / d sag = -1/((1-sag) ln 2) ~ -1.44 to -1.9 by construction.",
}
fit_wo = cl_ols(q, "l2Rin", ["l2A", "Z100"], "donor", fe="sub")
R["sag_check"]["r2_within_subclass_without_sag"] = fit_wo["r2"]

# ---------------------------------------------------------------- Berg et al. 2021 L2/3 IT
be = pd.read_csv(D / "berg2021_human_mouse_ephys.csv")
bh = pd.read_csv(D / "berg2021_human_L23_raw.csv")
bmo = pd.read_csv(D / "berg2021_mouse_L23_raw.csv")
mh = pd.read_csv(D / "patchseq_meta_human_berg2021.csv")
mm = pd.read_csv(D / "patchseq_meta_mouse_gouwens2020.csv")
def berg(morph, meta, tag):
    x = be.merge(morph, on="specimen_id", how="inner")
    x = x.merge(meta[["cell_specimen_id", "donor_id", "structure", "apical_dendrite_status", "neuron_reconstruction_type"]]
                .rename(columns={"cell_specimen_id": "specimen_id"}).drop_duplicates("specimen_id"), on="specimen_id", how="inner")
    x["donor"] = tag + x["donor_id"].astype(str)
    x["Rin"] = x["input_resistance"]
    x["tau"] = x["tau"] * 1e3
    x["A"] = (x["basal_dendrite_soma_surface_none"].fillna(0) + x["basal_dendrite_total_surface_none"]
              + x["apical_dendrite_total_surface_none"])
    x["RA"] = x["Rin"] * x["A"] * 1e-5
    x["Capp"] = 1e3 * x["tau"] / x["Rin"]
    x = x.dropna(subset=["Rin", "tau", "A"])
    x = x[(x["Rin"] > 0) & (x["A"] > 0)].copy()
    x["sp"] = tag
    return x
BH, BM = berg(bh, mh, "H"), berg(bmo, mm, "M")
bb = {"human_structures": BH["structure"].value_counts().to_dict(), "mouse_structures": BM["structure"].value_counts().to_dict(),
      "human_apical_status": BH["apical_dendrite_status"].value_counts().to_dict(),
      "mouse_apical_status": BM["apical_dendrite_status"].value_counts().to_dict(),
      "human_recon_type": BH["neuron_reconstruction_type"].value_counts().to_dict(),
      "mouse_recon_type": BM["neuron_reconstruction_type"].value_counts().to_dict()}
for col in ["Rin", "A", "RA", "tau", "Capp"]:
    a, m = donor_means(BH, col), donor_means(BM, col)
    bb[col] = {"human": summ(BH, col), "mouse": summ(BM, col), "ratio": float(a.mean() / m.mean()),
               "ratio_ci95_donor_boot": boot_ratio(a, m),
               "mw_p": float(stats.mannwhitneyu(a, m, alternative="two-sided").pvalue)}
both = pd.concat([BH, BM], ignore_index=True)
both["human"] = (both["sp"] == "H").astype(float)
both["l2RA"] = np.log2(both["RA"])
bb["RA_cr1_log2"] = cl_ols(both, "l2RA", ["human"], "donor")
# complete-apical only sensitivity
cH = BH[BH["apical_dendrite_status"].astype(str).str.contains("intact", case=False)]
cM = BM[BM["apical_dendrite_status"].astype(str).str.contains("intact", case=False)]
if len(cH) and len(cM):
    a, m = donor_means(cH, "RA"), donor_means(cM, "RA")
    bb["RA_intact_apical_only"] = {"human": summ(cH, "RA"), "mouse": summ(cM, "RA"), "ratio": float(a.mean() / m.mean()),
                                   "mw_p": float(stats.mannwhitneyu(a, m).pvalue)}
R["berg_L23"] = bb

# ---------------------------------------------------------------- Dalley L5 three-species 3D subset
frames = []
for sp, fn in [("human", "exc2026_cross_species_ephys.csv"), ("macaque", "exc2026_macaque_ephys.csv"), ("mouse", "exc2026_mouse_ephys.csv")]:
    e = pd.read_csv(D / fn)
    if sp == "mouse":
        e["donor"] = sp + "_" + e["cell_specimen_name"].astype(str).str.split(".").str[0]
    else:
        e["donor"] = sp + "_" + e["cell_specimen_name"].astype(str).str.upper().str.split(".").str[:3].str.join(".")
    d = pd.read_csv(D / f"exc2026_{sp}_dendrite.csv")
    c = pd.read_csv(C / f"cut_depth_{sp}.csv")[["specimen_id", "cell_depth", "method"]]
    x = e.merge(d.drop_duplicates("specimen_id"), on="specimen_id", how="inner").merge(c.drop_duplicates("specimen_id"), on="specimen_id", how="left")
    x["sp"] = sp
    frames.append(x)
L = pd.concat(frames, ignore_index=True)
L["Rin"] = L["combined_input_resistance_SS"]
L["tau"] = L["combined_tau"] * 1e3
L["A"] = L["soma_surface_area"].fillna(0) + L["basal_dendrite_total_surface_area"] + L["apical_dendrite_total_surface_area"]
L["RA"] = L["Rin"] * L["A"] * 1e-5
L["Capp"] = 1e3 * L["tau"] / L["Rin"]
L["Z"] = L["cell_depth"]
L = L.dropna(subset=["Rin", "A"])
L = L[(L["Rin"] > 0) & (L["A"] > 0)].copy()
dl = {"counts": L.groupby(["cross_subclass", "sp"]).agg(cells=("Rin", "size"), donors=("donor", "nunique")).reset_index().to_dict("records"),
      "macaque_depth_methods": L[L.sp == "macaque"]["method"].value_counts(dropna=False).to_dict()}
for subc in ["L5 IT", "L5 ET"]:
    blk = {}
    for sp in ["human", "macaque", "mouse"]:
        g = L[(L.cross_subclass == subc) & (L.sp == sp)]
        if len(g):
            blk[sp] = {c: summ(g, c) for c in ["Rin", "A", "RA", "Capp", "tau", "Z"]}
    dl[subc] = blk
IT = L[L.cross_subclass == "L5 IT"]
hRA, mRA, uRA = (donor_means(IT[IT.sp == s_], "RA") for s_ in ["human", "macaque", "mouse"])
dl["IT_RA_human_vs_macaque"] = {"ratio": float(hRA.mean() / mRA.mean()), "ratio_ci95": boot_ratio(hRA, mRA),
                                "mw_p": float(stats.mannwhitneyu(hRA, mRA).pvalue)}
dl["IT_RA_human_vs_mouse"] = {"ratio": float(hRA.mean() / uRA.mean()), "ratio_ci95": boot_ratio(hRA, uRA),
                              "mw_p": float(stats.mannwhitneyu(hRA, uRA).pvalue)}
dl["IT_RA_macaque_vs_mouse"] = {"ratio": float(mRA.mean() / uRA.mean()), "ratio_ci95": boot_ratio(mRA, uRA),
                                "mw_p": float(stats.mannwhitneyu(mRA, uRA).pvalue)}
hA, mA = donor_means(IT[IT.sp == "human"], "A"), donor_means(IT[IT.sp == "macaque"], "A")
dl["IT_A_human_vs_macaque"] = {"ratio": float(hA.mean() / mA.mean()), "ratio_ci95": boot_ratio(hA, mA),
                               "mw_p": float(stats.mannwhitneyu(hA, mA).pvalue)}
# multivariable three-species model (pipeline convention: raw Z, cells with Z)
mv = L.dropna(subset=["Z", "cross_subclass"]).copy()
mv["hum"] = (mv.sp == "human").astype(float)
mv["mou"] = (mv.sp == "mouse").astype(float)
mv["IT"] = (mv.cross_subclass == "L5 IT").astype(float)
mv["l2A"] = np.log2(mv["A"])
mv["l2Rin"] = np.log2(mv["Rin"])
mv["Z100"] = mv["Z"] / 100
dl["mv_model"] = cl_ols(mv, "l2Rin", ["hum", "mou", "IT", "l2A", "Z100"], "donor")
mv2 = mv.copy()
mv2["Z100"] = mv2["Z"].abs() / 100
mv2 = mv2[mv2["Z"].abs() <= 350]
dl["mv_model_provider_convention"] = cl_ols(mv2, "l2Rin", ["hum", "mou", "IT", "l2A", "Z100"], "donor")
R["dalley_L5_3D"] = dl

# ---------------------------------------------------------------- Scala et al. 2021 temperature cohorts
rt = pd.read_csv(D / "scala_m1_meta.csv", sep="\t")
pt = pd.read_csv(D / "scala_m1_phys_temp_meta.csv", sep="\t")
R["scala_cohorts"] = {
    "room_temp": {"cells": int(len(rt)), "mice": int(rt.Mouse.nunique()), "dates": [rt.Date.min(), rt.Date.max()],
                  "age_median_days": float(rt["Mouse age"].median()), "layers": rt["Targeted layer"].astype(str).value_counts().to_dict()},
    "phys_temp": {"cells": int(len(pt)), "mice": int(pt.Mouse.nunique()), "dates": [pt.Date.min(), pt.Date.max()],
                  "age_median_days": float(pt["Mouse age"].median()), "layers": pt["Targeted layer"].astype(str).value_counts().to_dict(),
                  "recording_temperature_field": pt.iloc[:, -1].astype(str).value_counts().to_dict(),
                  "cre": pt.Cre.value_counts().to_dict()},
}


def jdefault(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


OUT.write_text(json.dumps(R, indent=1, default=jdefault) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- printed summary
def f(x):
    return f"{x['b']:+.3f} [{x['ci'][0]:+.3f},{x['ci'][1]:+.3f}] p={x['p']:.3g}"
pc = R["human_cut_depth_pipeline_convention"]
pv = R["human_cut_depth_provider_convention"]
print("Human cut-depth, pipeline convention: n=%d donors=%d sub=%d  Z>350: %d (max %.0f)" % (pc["n"], pc["donors"], pc["subclasses"], pc["n_Z_over_350"], pc["Z_max"]))
print("  log2A ~ Z/100:", f(pc["area_on_Z_within_subclass"]["Z100"]), " log2Rin ~ Z/100:", f(pc["Rin_on_Z_within_subclass"]["Z100"]), " n_Rin", pc["Rin_on_Z_within_subclass"]["n"])
print("  log2(Rin*A) ~ Z/100:", f(pc["RA_on_Z_within_subclass"]["Z100"]))
print("Provider convention |Z|<=350: n=%d donors=%d n_Rin=%d  Zmed=%.1f" % (pv["n"], pv["donors"], pv["n_Rin"], pv["Z_median"]))
print("  area:", f(pv["area_on_Z_within_subclass"]["Z100"]), " Rin:", f(pv["Rin_on_Z_within_subclass"]["Z100"]), " RA:", f(pv["RA_on_Z_within_subclass"]["Z100"]))
print("  lims only n=%d area:" % pv["lims_only"]["n"], f(pv["lims_only"]["area"]["Z100"]), " Rin:", f(pv["lims_only"]["Rin"]["Z100"]))
print("  + donor FE: area", pv["area_on_Z_subclass_plus_donor_FE"], " Rin", pv.get("Rin_on_Z_subclass_plus_donor_FE"))
print("  spearman centred", pv["spearman_within_subclass_centered_area_Z"], " KW Z by subclass p", pv["kruskal_Z_by_subclass_p"])
hs = R["human_scaling"]
print("Scaling n=%d donors=%d pooled:" % (hs["n"], hs["donors"]), f(hs["pooled"]["l2A"]), "R2=%.3f" % hs["pooled"]["r2"], " vs -1 p=%.3g" % hs["pooled_vs_minus1_p"])
print("  within-subclass:", f(hs["within_subclass"]["l2A"]), " reverse-regression implied slope pooled %.3f within %.3f" % (hs["reverse_regression_implied_slope"], hs["reverse_regression_within_subclass_implied_slope"]))
sg = R["sag_check"]
print("Sag n=%d SS within-sub:" % sg["n"], f(sg["SS_Rin_within_subclass"]["sag"]), "R2=%.3f (w/o sag %.3f)" % (sg["SS_Rin_within_subclass"]["r2"], sg["r2_within_subclass_without_sag"]))
print("  SS no-subclass:", f(sg["SS_Rin_no_subclass"]["sag"]), " implied-peak within-sub:", f(sg["implied_peak_Rin_within_subclass"]["sag"]))
b = R["berg_L23"]
for col in ["Rin", "A", "RA", "tau", "Capp"]:
    print("Berg %s: H %.2f (%d c/%d d) M %.2f (%d c/%d d) ratio %.2f CI %s p=%.3g" % (col, b[col]["human"]["donor_mean"], b[col]["human"]["cells"], b[col]["human"]["donors"],
          b[col]["mouse"]["donor_mean"], b[col]["mouse"]["cells"], b[col]["mouse"]["donors"], b[col]["ratio"], np.round(b[col]["ratio_ci95_donor_boot"], 2), b[col]["mw_p"]))
print("  Berg structures", b["human_structures"], b["mouse_structures"])
print("  apical status", b["human_apical_status"], b["mouse_apical_status"])
print("  RA intact-only", b.get("RA_intact_apical_only"))
dl = R["dalley_L5_3D"]
print("Dalley counts", dl["counts"], " macaque depth methods", dl["macaque_depth_methods"])
for subc in ["L5 IT", "L5 ET"]:
    for sp, v in dl[subc].items():
        print(" ", subc, sp, {k: (round(v[k]["donor_mean"], 2), v[k]["cells"], v[k]["donors"]) for k in v})
print("  IT RA hum/mac", dl["IT_RA_human_vs_macaque"], "\n  IT RA hum/mou", dl["IT_RA_human_vs_mouse"], "\n  IT RA mac/mou", dl["IT_RA_macaque_vs_mouse"], "\n  IT A hum/mac", dl["IT_A_human_vs_macaque"])
m = dl["mv_model"]
print("  MV model n=%d G=%d R2=%.3f hum:" % (m["n"], m["G"], m["r2"]), f(m["hum"]), "mou:", f(m["mou"]), "Z:", f(m["Z100"]), "A:", f(m["l2A"]))
m = dl["mv_model_provider_convention"]
print("  MV model provider conv n=%d G=%d hum:" % (m["n"], m["G"]), f(m["hum"]), "Z:", f(m["Z100"]))
print("Scala", json.dumps(R["scala_cohorts"], default=jdefault))


# ---------------------------------------------------------------- figures for the manuscript (written to ..)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555555", "axes.labelcolor": "#222222", "xtick.color": "#444444",
                     "ytick.color": "#444444", "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
COL = {"human": "#257de0", "macaque": "#f47230", "mouse": "#00b894"}
PAPER = Path(__file__).resolve().parent.parent

# Figure 3: slice-surface depth coefficients and R_in-area relation (human, all layers)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
rows = [("Reconstructed area $A_{3D}$", pc["area_on_Z_within_subclass"]["Z100"]),
        ("Input resistance $R_{in}$", pc["Rin_on_Z_within_subclass"]["Z100"]),
        ("Product $R_{in} A_{3D}$", pc["RA_on_Z_within_subclass"]["Z100"])]
for i, (lab, v) in enumerate(rows):
    y = len(rows) - 1 - i
    ax[0].errorbar(v["b"], y, xerr=[[v["b"] - v["ci"][0]], [v["ci"][1] - v["b"]]], fmt="o", ms=5,
                   color="#257de0", ecolor="#257de0", elinewidth=1.5, capsize=0)
ax[0].axvline(0, color="#888888", lw=0.8, ls="--")
ax[0].set_yticks(range(len(rows)))
ax[0].set_yticklabels([r[0] for r in rows][::-1])
ax[0].set_ylim(-0.6, len(rows) - 0.4)
ax[0].set_xlabel("Change per 100 µm deeper below slice surface\n(octaves, log$_2$ units; 95% CI)")
ax[0].set_title("A  Depth below the cut surface", loc="left", fontsize=8.5, fontweight="bold")
la, lr = np.log2(s["A"].to_numpy()), np.log2(s["Rin"].to_numpy())
ax[1].scatter(s["A"], s["Rin"], s=9, color="#257de0", alpha=0.45, linewidths=0)
xs = np.linspace(la.min(), la.max(), 50)
bo = sc["pooled"]["l2A"]["b"]
br = sc["reverse_regression_implied_slope"]
ax[1].plot(2 ** xs, 2 ** (lr.mean() + bo * (xs - la.mean())), color="#222222", lw=1.6,
           label=f"OLS of $R_{{in}}$ on $A_{{3D}}$ (slope {bo:.2f})")
ax[1].plot(2 ** xs, 2 ** (lr.mean() + br * (xs - la.mean())), color="#222222", lw=1.2, ls="--",
           label=f"OLS of $A_{{3D}}$ on $R_{{in}}$ (slope {br:.2f})")
ax[1].plot(2 ** xs, 2 ** (lr.mean() - 1.0 * (xs - la.mean())), color="#999999", lw=1.0, ls=":",
           label="slope $-1$ (reference)")
ax[1].set_xscale("log"); ax[1].set_yscale("log")
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
ax[1].xaxis.set_major_locator(FixedLocator([5000, 10000, 20000, 50000]))
ax[1].xaxis.set_minor_locator(NullLocator())
ax[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax[1].yaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500]))
ax[1].yaxis.set_minor_locator(NullLocator())
ax[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
ax[1].set_xlabel("Reconstructed surface area $A_{3D}$ (µm$^2$)")
ax[1].set_ylabel("Input resistance $R_{in}$ (MΩ)")
ax[1].set_title(f"B  $R_{{in}}$ versus $A_{{3D}}$ ({sc['n']} cells)", loc="left", fontsize=8.5, fontweight="bold")
ax[1].legend(frameon=False, fontsize=6.8, loc="lower left")
fig.tight_layout()
fig.savefig(PAPER / "fig3_depth_and_area.pdf")
plt.close(fig)

# Figure 4: donor means of A_3D, R_in and R_in*A_3D in the reconstructed L2/3 IT and L5 IT subsets
groups = [("L2/3 IT\nhuman", BH, "human"), ("L2/3 IT\nmouse", BM, "mouse"),
          ("L5 IT\nhuman", IT[IT.sp == "human"], "human"), ("L5 IT\nmacaque", IT[IT.sp == "macaque"], "macaque"),
          ("L5 IT\nmouse", IT[IT.sp == "mouse"], "mouse")]
panels = [("A", "A  Reconstructed area $A_{3D}$ (10$^3$ µm$^2$)", 1e-3), ("Rin", "B  Input resistance $R_{in}$ (MΩ)", 1.0),
          ("RA", "C  $R_{in} A_{3D}$ (kΩ cm$^2$)", 1.0)]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
rng_j = np.random.default_rng(3)
for k, (col, title, scale) in enumerate(panels):
    for i, (lab, g, spc) in enumerate(groups):
        v = donor_means(g, col) * scale
        x = i + rng_j.uniform(-0.18, 0.18, len(v))
        ax[k].scatter(x, v, s=10, color=COL[spc], alpha=0.75, linewidths=0)
        ax[k].plot([i - 0.28, i + 0.28], [v.mean()] * 2, color="#222222", lw=1.6)
    ax[k].axvline(1.5, color="#bbbbbb", lw=0.8, ls="--")
    ax[k].set_xticks(range(len(groups)))
    ax[k].set_xticklabels([g[0] for g in groups], fontsize=6.6)
    ax[k].set_title(title, loc="left", fontsize=8, fontweight="bold")
    ax[k].set_ylim(bottom=0)
fig.text(0.5, 0.005, "Points: donor means (L2/3 IT: 30 human donors, 39 mice; L5 IT: 26 human, 7 macaque, 10 mouse donors). Bars: mean across donors.",
         ha="center", fontsize=6.6, color="#444444")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(PAPER / "fig4_species_area_rin.pdf")
plt.close(fig)
print("figures written")
