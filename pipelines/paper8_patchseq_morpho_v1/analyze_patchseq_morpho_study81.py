#!/usr/bin/env python3
import argparse, csv, hashlib, json, math, os, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import stdtr

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

SEED = 20261211

def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    rmax = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        rmax = max(rmax, val)
        adj[idx] = rmax
    return adj.tolist()

def ols_cr1(y_arr: np.ndarray, X_mat: np.ndarray, clusters: np.ndarray, col_names: list[str]) -> dict:
    y = np.asarray(y_arr, dtype=np.float64)
    X = np.asarray(X_mat, dtype=np.float64)
    cl = np.asarray(clusters, dtype=str)
    N, K = X.shape
    uniq = np.unique(cl)
    G = len(uniq)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    yhat = X @ beta
    resid = y - yhat
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ss_res = float(np.sum(resid ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    meat = np.zeros((K, K), dtype=np.float64)
    for g in uniq:
        m = cl == g
        sc = X[m].T @ resid[m]
        meat += np.outer(sc, sc)
    dof = (G / max(1.0, G - 1.0)) * ((N - 1.0) / max(1.0, N - K))
    cov = dof * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(0.0, np.diag(cov)))
    df_t = max(1, G - 1)
    t_stat = beta / np.maximum(se, 1e-15)
    p_t = [float(2.0 * stdtr(df_t, -abs(tv))) for tv in t_stat]
    t_crit = float(stats.t.ppf(0.975, df_t))
    terms = {}
    for i, cname in enumerate(col_names):
        terms[cname] = {
            "beta": float(beta[i]),
            "se_cr1": float(se[i]),
            "ci95": [float(beta[i] - t_crit * se[i]), float(beta[i] + t_crit * se[i])],
            "t_cr1": float(t_stat[i]),
            "p_two_sided": float(p_t[i]),
        }
    return {"n_cells": int(N), "n_clusters": int(G), "df_t": int(df_t), "r2": float(r2), "terms": terms}

def boot_diff_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int = 10000):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    diffs = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return [float(lo), float(hi)]

def donor_summary(df: pd.DataFrame, donor_col: str, val_col: str):
    sub = df.dropna(subset=[donor_col, val_col]).copy()
    dm = sub.groupby(donor_col)[val_col].mean().to_numpy(dtype=float)
    return {
        "n_cells": int(len(sub)),
        "n_donors": int(len(dm)),
        "cell_mean": float(sub[val_col].mean()) if len(sub) else float("nan"),
        "cell_median": float(sub[val_col].median()) if len(sub) else float("nan"),
        "donor_mean": float(np.mean(dm)) if len(dm) else float("nan"),
        "donor_median": float(np.median(dm)) if len(dm) else float("nan"),
        "donor_sd": float(np.std(dm, ddof=1)) if len(dm) > 1 else 0.0,
        "_vec": dm,
    }

def strip_vec(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}

def read_scala_meta(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        rdr = csv.reader(f, delimiter=chr(9))
        hdr = next(rdr)
        idx_cell = hdr.index("Cell")
        idx_mouse = hdr.index("Mouse")
        idx_tlay = hdr.index("Targeted layer")
        idx_ilay = hdr.index("Inferred layer")
        idx_cre = hdr.index("Cre")
        for r in rdr:
            if len(r) > max(idx_cell, idx_mouse, idx_cre):
                rows.append({
                    "cell_id": r[idx_cell].strip(),
                    "mouse_id": r[idx_mouse].strip(),
                    "targeted_layer": r[idx_tlay].strip(),
                    "inferred_layer": r[idx_ilay].strip(),
                    "cre": r[idx_cre].strip(),
                })
    return pd.DataFrame(rows)

def run_study81(data_dir: Path, cut_dir: Path, out_json: Path, n_boot: int = 10000):
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    # --- PART 1: Dalley et al. 2026 All-Layer Human Triple-Matched Cohort (N=283) ---
    h_ep = pd.read_csv(data_dir / "exc2026_human_ephys.csv")
    h_mt = pd.read_csv(data_dir / "exc2026_human_meta.csv")[["cell_id", "donor_name", "cell_specimen_name", "cortex_layer", "depth_from_pia_um"]]
    h_dd = pd.read_csv(data_dir / "exc2026_human_dendrite.csv")
    h_cd = pd.read_csv(cut_dir / "cut_depth_human.csv")[["specimen_id", "cell_depth", "method"]]

    for df_x, col_x in [(h_ep, "specimen_id"), (h_mt, "cell_id"), (h_dd, "specimen_id"), (h_cd, "specimen_id")]:
        df_x["sid"] = pd.to_numeric(df_x[col_x], errors="coerce").dropna().astype(np.int64)

    h_all = (
        h_ep.merge(h_mt.drop_duplicates("sid"), on="sid", how="left")
        .merge(h_dd.drop_duplicates("sid"), on="sid", how="inner")
        .merge(h_cd.drop_duplicates("sid"), on="sid", how="inner")
    )
    h_all["donor"] = h_all["donor_name"].fillna("").astype(str)
    miss_d = h_all["donor"] == ""
    if miss_d.any():
        h_all.loc[miss_d, "donor"] = [".".join(str(x).upper().split(".")[:3]) for x in h_all.loc[miss_d, "cell_specimen_name"].fillna("UNK")]

    h_all["R_in_MOhm"] = pd.to_numeric(h_all["combined_input_resistance_SS"], errors="coerce")
    h_all["tau_ms"] = pd.to_numeric(h_all["combined_tau"], errors="coerce") * 1000.0
    h_all["C_app_pF"] = 1000.0 * h_all["tau_ms"] / h_all["R_in_MOhm"]
    h_all["A_soma_um2"] = pd.to_numeric(h_all["soma_surface_area"], errors="coerce").fillna(0.0)
    h_all["A_basal_um2"] = pd.to_numeric(h_all["basal_dendrite_total_surface_area"], errors="coerce")
    h_all["A_apical_um2"] = pd.to_numeric(h_all["apical_dendrite_total_surface_area"], errors="coerce")
    h_all["A_3D_um2"] = h_all["A_soma_um2"] + h_all["A_basal_um2"] + h_all["A_apical_um2"]
    h_all["A_perisom_um2"] = h_all["A_soma_um2"] + h_all["A_basal_um2"]
    h_all["C_anat_pF"] = 0.01 * h_all["A_3D_um2"]
    h_all["eta_vis"] = h_all["C_app_pF"] / h_all["C_anat_pF"]
    h_all["Rm_eff_kOhm_cm2"] = h_all["R_in_MOhm"] * h_all["A_3D_um2"] * 1e-5
    h_all["Z_cut_um"] = pd.to_numeric(h_all["cell_depth"], errors="coerce")
    h_all["sag"] = pd.to_numeric(h_all["combined_sag"], errors="coerce")

    # H1: Vibratome slice-cut depth Z_cut vs reconstructed 3D surface area log2(A_3D) and log2(R_in)
    h1_sub = h_all.dropna(subset=["A_3D_um2", "Z_cut_um", "subclass_label_Hierarchical", "donor"]).copy()
    h1_sub = h1_sub[(h1_sub["A_3D_um2"] > 0) & (h1_sub["Z_cut_um"] > 0)]
    sc_dummies = pd.get_dummies(h1_sub["subclass_label_Hierarchical"], drop_first=True, dtype=float)
    X_h1_area = np.column_stack([np.ones(len(h1_sub)), h1_sub["Z_cut_um"].to_numpy() / 100.0, sc_dummies.to_numpy()])
    h1_area_cr1 = ols_cr1(
        np.log2(h1_sub["A_3D_um2"].to_numpy()),
        X_h1_area,
        h1_sub["donor"].to_numpy(),
        ["intercept", "Z_cut_per_100um"] + [f"sc_{c}" for c in sc_dummies.columns],
    )
    h1_rin_sub = h1_sub.dropna(subset=["R_in_MOhm"]).copy()
    h1_rin_sub = h1_rin_sub[h1_rin_sub["R_in_MOhm"] > 0]
    sc_d_rin = pd.get_dummies(h1_rin_sub["subclass_label_Hierarchical"], drop_first=True, dtype=float)
    X_h1_rin = np.column_stack([np.ones(len(h1_rin_sub)), h1_rin_sub["Z_cut_um"].to_numpy() / 100.0, sc_d_rin.to_numpy()])
    h1_rin_cr1 = ols_cr1(
        np.log2(h1_rin_sub["R_in_MOhm"].to_numpy()),
        X_h1_rin,
        h1_rin_sub["donor"].to_numpy(),
        ["intercept", "Z_cut_per_100um"] + [f"sc_{c}" for c in sc_d_rin.columns],
    )

    # H2: Same-cell 3D surface area log2(A_3D) vs log2(R_in) cable scaling
    h2_sub = h_all.dropna(subset=["R_in_MOhm", "A_3D_um2", "A_perisom_um2", "A_apical_um2", "donor", "subclass_label_Hierarchical"]).copy()
    h2_sub = h2_sub[(h2_sub["R_in_MOhm"] > 0) & (h2_sub["A_3D_um2"] > 0) & (h2_sub["A_apical_um2"] > 0)]
    X_h2_biv = np.column_stack([np.ones(len(h2_sub)), np.log2(h2_sub["A_3D_um2"].to_numpy())])
    h2_biv_cr1 = ols_cr1(np.log2(h2_sub["R_in_MOhm"].to_numpy()), X_h2_biv, h2_sub["donor"].to_numpy(), ["intercept", "log2_A_3D"])
    # Test departure from isopotential sphere slope (-1.00)
    b_a3d = h2_biv_cr1["terms"]["log2_A_3D"]["beta"]
    se_a3d = h2_biv_cr1["terms"]["log2_A_3D"]["se_cr1"]
    t_vs_isopot = (b_a3d - (-1.0)) / max(se_a3d, 1e-15)
    p_vs_isopot = float(2.0 * stdtr(h2_biv_cr1["df_t"], -abs(t_vs_isopot)))

    sc_d2 = pd.get_dummies(h2_sub["subclass_label_Hierarchical"], drop_first=True, dtype=float)
    X_h2_within = np.column_stack([np.ones(len(h2_sub)), np.log2(h2_sub["A_3D_um2"].to_numpy()), sc_d2.to_numpy()])
    h2_within_cr1 = ols_cr1(
        np.log2(h2_sub["R_in_MOhm"].to_numpy()),
        X_h2_within,
        h2_sub["donor"].to_numpy(),
        ["intercept", "log2_A_3D"] + [f"sc_{c}" for c in sc_d2.columns],
    )
    X_h2_comp = np.column_stack([np.ones(len(h2_sub)), np.log2(h2_sub["A_perisom_um2"].to_numpy()), np.log2(h2_sub["A_apical_um2"].to_numpy())])
    h2_comp_cr1 = ols_cr1(np.log2(h2_sub["R_in_MOhm"].to_numpy()), X_h2_comp, h2_sub["donor"].to_numpy(), ["intercept", "log2_A_perisomatic", "log2_A_apical"])

    # H4: Multivariable log2(R_in) ~ log2(A_3D) + combined_sag + Z_cut (+ subclass sensitivity)
    h4_sub = h2_sub.dropna(subset=["sag", "Z_cut_um"]).copy()
    X_h4 = np.column_stack([
        np.ones(len(h4_sub)),
        np.log2(h4_sub["A_3D_um2"].to_numpy()),
        h4_sub["sag"].to_numpy(),
        h4_sub["Z_cut_um"].to_numpy() / 100.0,
    ])
    h4_cr1 = ols_cr1(np.log2(h4_sub["R_in_MOhm"].to_numpy()), X_h4, h4_sub["donor"].to_numpy(), ["intercept", "log2_A_3D", "combined_sag", "Z_cut_per_100um"])
    sc_d4 = pd.get_dummies(h4_sub["subclass_label_Hierarchical"], drop_first=True, dtype=float)
    X_h4_sc = np.column_stack([X_h4, sc_d4.to_numpy()])
    h4_sc_cr1 = ols_cr1(
        np.log2(h4_sub["R_in_MOhm"].to_numpy()),
        X_h4_sc,
        h4_sub["donor"].to_numpy(),
        ["intercept", "log2_A_3D", "combined_sag", "Z_cut_per_100um"] + [f"sc_{c}" for c in sc_d4.columns],
    )

    # Per-subclass human morpho-electric table
    human_subclass_table = []
    for sc_name, grp in h_all.dropna(subset=["R_in_MOhm", "tau_ms", "A_3D_um2"]).groupby("subclass_label_Hierarchical"):
        human_subclass_table.append({
            "subclass": str(sc_name),
            "n_cells": int(len(grp)),
            "n_donors": int(grp["donor"].nunique()),
            "R_in_median_MOhm": float(grp["R_in_MOhm"].median()),
            "A_3D_median_um2": float(grp["A_3D_um2"].median()),
            "C_anat_median_pF": float(grp["C_anat_pF"].median()),
            "C_app_median_pF": float(grp["C_app_pF"].median()),
            "eta_vis_median": float(grp["eta_vis"].median()),
            "Rm_eff_median_kOhm_cm2": float(grp["Rm_eff_kOhm_cm2"].median()),
            "sag_median": float(grp["sag"].median()),
        })

    # --- PART 2: Cross-Species Same-Cell 3D Morpho-Electric Cohorts (H3) ---
    # Cohort A (Primary high-power cross-species same-cell 3D cohort): Berg et al. 2021 Human vs Mouse L2/3 IT
    b_ep = pd.read_csv(data_dir / "berg2021_human_mouse_ephys.csv")
    b_hm = pd.read_csv(data_dir / "berg2021_human_L23_raw.csv")
    b_mm = pd.read_csv(data_dir / "berg2021_mouse_L23_raw.csv")
    pmh = pd.read_csv(data_dir / "patchseq_meta_human_berg2021.csv")[["cell_specimen_id", "donor_id"]]
    pmm = pd.read_csv(data_dir / "patchseq_meta_mouse_gouwens2020.csv")
    m_dcol = "donor_id" if "donor_id" in pmm.columns else "donor_name"

    for dfx, cx in [(b_ep, "specimen_id"), (b_hm, "specimen_id"), (b_mm, "specimen_id"), (pmh, "cell_specimen_id"), (pmm, "cell_specimen_id")]:
        dfx["sid"] = pd.to_numeric(dfx[cx], errors="coerce").dropna().astype(np.int64)

    bh = b_ep.merge(b_hm.drop_duplicates("sid"), on="sid", how="inner").merge(pmh.drop_duplicates("sid"), on="sid", how="inner")
    bh["species"] = "human"
    bh["donor"] = "H_" + bh["donor_id"].astype(str)
    bm = b_ep.merge(b_mm.drop_duplicates("sid"), on="sid", how="inner").merge(pmm[["sid", m_dcol]].drop_duplicates("sid").rename(columns={m_dcol: "donor_id"}), on="sid", how="inner")
    bm["species"] = "mouse"
    bm["donor"] = "M_" + bm["donor_id"].astype(str)

    berg_3d = pd.concat([bh, bm], ignore_index=True)
    berg_3d["R_in_MOhm"] = pd.to_numeric(berg_3d["input_resistance"], errors="coerce")
    berg_3d["tau_ms"] = pd.to_numeric(berg_3d["tau"], errors="coerce") * 1000.0
    berg_3d["C_app_pF"] = 1000.0 * berg_3d["tau_ms"] / berg_3d["R_in_MOhm"]
    berg_3d["A_soma_um2"] = pd.to_numeric(berg_3d["basal_dendrite_soma_surface_none"], errors="coerce").fillna(0.0)
    berg_3d["A_basal_um2"] = pd.to_numeric(berg_3d["basal_dendrite_total_surface_none"], errors="coerce")
    berg_3d["A_apical_um2"] = pd.to_numeric(berg_3d["apical_dendrite_total_surface_none"], errors="coerce")
    berg_3d["A_3D_um2"] = berg_3d["A_soma_um2"] + berg_3d["A_basal_um2"] + berg_3d["A_apical_um2"]
    berg_3d["A_dend_only_um2"] = berg_3d["A_basal_um2"] + berg_3d["A_apical_um2"]
    berg_3d["C_anat_pF"] = 0.01 * berg_3d["A_3D_um2"]
    berg_3d["eta_vis"] = berg_3d["C_app_pF"] / berg_3d["C_anat_pF"]
    berg_3d["Rm_eff_kOhm_cm2"] = berg_3d["R_in_MOhm"] * berg_3d["A_3D_um2"] * 1e-5
    berg_3d = berg_3d.dropna(subset=["R_in_MOhm", "tau_ms", "A_3D_um2", "donor"]).copy()
    berg_3d = berg_3d[(berg_3d["R_in_MOhm"] > 0) & (berg_3d["A_3D_um2"] > 0)]

    berg_metrics = {}
    for mcol in ["R_in_MOhm", "tau_ms", "A_3D_um2", "C_anat_pF", "C_app_pF", "eta_vis", "Rm_eff_kOhm_cm2"]:
        sh = donor_summary(berg_3d[berg_3d["species"] == "human"], "donor", mcol)
        sm = donor_summary(berg_3d[berg_3d["species"] == "mouse"], "donor", mcol)
        p_mw = float(stats.mannwhitneyu(sh["_vec"], sm["_vec"], alternative="two-sided").pvalue)
        ci_diff = boot_diff_ci(sh["_vec"], sm["_vec"], rng, n_boot)
        X_sp = np.column_stack([np.ones(len(berg_3d)), (berg_3d["species"] == "human").astype(float).to_numpy()])
        cr1_log2 = ols_cr1(np.log2(berg_3d[mcol].to_numpy()), X_sp, berg_3d["donor"].to_numpy(), ["intercept_mouse", "human_vs_mouse_octaves"])
        berg_metrics[mcol] = {
            "human": strip_vec(sh),
            "mouse": strip_vec(sm),
            "donor_diff_human_minus_mouse": float(sh["donor_mean"] - sm["donor_mean"]),
            "donor_ratio_human_over_mouse": float(sh["donor_mean"] / max(sm["donor_mean"], 1e-30)),
            "donor_diff_ci95": ci_diff,
            "donor_mannwhitney_p_two_sided": p_mw,
            "cr1_log2_human_shift": cr1_log2["terms"]["human_vs_mouse_octaves"],
        }

    # Cohort B: Dalley et al. 2026 Three-Species Layer-5 Triple-Matched Morpho-Electric Cohort
    cs_h = pd.read_csv(data_dir / "exc2026_cross_species_ephys.csv")
    cs_mac = pd.read_csv(data_dir / "exc2026_macaque_ephys.csv")
    cs_ms = pd.read_csv(data_dir / "exc2026_mouse_ephys.csv")
    cs_h["donor"] = ["H_" + ".".join(str(n).upper().split(".")[:3]) for n in cs_h["cell_specimen_name"]]
    cs_mac["donor"] = ["MAC_" + ".".join(str(n).upper().split(".")[:3]) for n in cs_mac["cell_specimen_name"]]
    cs_ms["donor"] = ["MS_" + str(n).split(".")[0] for n in cs_ms["cell_specimen_name"]]

    l5_frames = []
    for sp_lbl, ep_df in [("human", cs_h), ("macaque", cs_mac), ("mouse", cs_ms)]:
        dd_sp = pd.read_csv(data_dir / f"exc2026_{sp_lbl}_dendrite.csv")
        cd_sp = pd.read_csv(cut_dir / f"cut_depth_{sp_lbl}.csv")[["specimen_id", "cell_depth"]]
        ep_df = ep_df.copy()
        ep_df["sid"] = pd.to_numeric(ep_df["specimen_id"], errors="coerce").dropna().astype(np.int64)
        dd_sp["sid"] = pd.to_numeric(dd_sp["specimen_id"], errors="coerce").dropna().astype(np.int64)
        cd_sp["sid"] = pd.to_numeric(cd_sp["specimen_id"], errors="coerce").dropna().astype(np.int64)
        m_sp = ep_df.merge(dd_sp.drop_duplicates("sid"), on="sid", how="inner").merge(cd_sp.drop_duplicates("sid"), on="sid", how="left")
        m_sp["sp"] = sp_lbl
        l5_frames.append(m_sp)
    l5_3d = pd.concat(l5_frames, ignore_index=True)
    l5_3d["R_in_MOhm"] = pd.to_numeric(l5_3d["combined_input_resistance_SS"], errors="coerce")
    l5_3d["tau_ms"] = pd.to_numeric(l5_3d["combined_tau"], errors="coerce") * 1000.0
    l5_3d["C_app_pF"] = 1000.0 * l5_3d["tau_ms"] / l5_3d["R_in_MOhm"]
    l5_3d["A_3D_um2"] = (
        pd.to_numeric(l5_3d["soma_surface_area"], errors="coerce").fillna(0.0)
        + pd.to_numeric(l5_3d["basal_dendrite_total_surface_area"], errors="coerce")
        + pd.to_numeric(l5_3d["apical_dendrite_total_surface_area"], errors="coerce")
    )
    l5_3d["C_anat_pF"] = 0.01 * l5_3d["A_3D_um2"]
    l5_3d["eta_vis"] = l5_3d["C_app_pF"] / l5_3d["C_anat_pF"]
    l5_3d["Rm_eff_kOhm_cm2"] = l5_3d["R_in_MOhm"] * l5_3d["A_3D_um2"] * 1e-5
    l5_3d["Z_cut_um"] = pd.to_numeric(l5_3d["cell_depth"], errors="coerce")

    l5_strata_summary = {}
    for sc_lbl in ["L5 IT", "L5 ET"]:
        sub_sc = l5_3d[l5_3d["cross_subclass"] == sc_lbl].dropna(subset=["R_in_MOhm", "A_3D_um2"])
        by_sp = {}
        dvecs_rm = {}
        dvecs_eta = {}
        for sp_lbl in ["human", "macaque", "mouse"]:
            g = sub_sc[sub_sc["sp"] == sp_lbl]
            if len(g) == 0:
                continue
            s_rin = donor_summary(g, "donor", "R_in_MOhm")
            s_a3d = donor_summary(g, "donor", "A_3D_um2")
            s_capp = donor_summary(g, "donor", "C_app_pF")
            s_canat = donor_summary(g, "donor", "C_anat_pF")
            s_eta = donor_summary(g, "donor", "eta_vis")
            s_rm = donor_summary(g, "donor", "Rm_eff_kOhm_cm2")
            s_z = donor_summary(g, "donor", "Z_cut_um")
            dvecs_rm[sp_lbl] = s_rm["_vec"]
            dvecs_eta[sp_lbl] = s_eta["_vec"]
            by_sp[sp_lbl] = {
                "n_cells": s_rin["n_cells"],
                "n_donors": s_rin["n_donors"],
                "R_in_donor_mean_MOhm": s_rin["donor_mean"],
                "A_3D_donor_mean_um2": s_a3d["donor_mean"],
                "C_anat_donor_mean_pF": s_canat["donor_mean"],
                "C_app_donor_mean_pF": s_capp["donor_mean"],
                "eta_vis_donor_mean": s_eta["donor_mean"],
                "Rm_eff_donor_mean_kOhm_cm2": s_rm["donor_mean"],
                "Z_cut_donor_mean_um": s_z["donor_mean"],
            }
        p_tests = {}
        for s1, s2 in [("human", "macaque"), ("human", "mouse")]:
            if s1 in dvecs_rm and s2 in dvecs_rm and len(dvecs_rm[s1]) >= 2 and len(dvecs_rm[s2]) >= 2:
                p_tests[f"{s1}_vs_{s2}_Rm_eff_mw_p"] = float(stats.mannwhitneyu(dvecs_rm[s1], dvecs_rm[s2], alternative="two-sided").pvalue)
                p_tests[f"{s1}_vs_{s2}_eta_vis_mw_p"] = float(stats.mannwhitneyu(dvecs_eta[s1], dvecs_eta[s2], alternative="two-sided").pvalue)
        l5_strata_summary[sc_lbl] = {"by_species": by_sp, "donor_tests": p_tests}

    # Multivariable three-species L5 CR1 regression controlling simultaneously for subclass, log2(A_3D), and Z_cut!
    l5_mv = l5_3d.dropna(subset=["R_in_MOhm", "A_3D_um2", "Z_cut_um", "cross_subclass", "donor"]).copy()
    l5_mv = l5_mv[(l5_mv["R_in_MOhm"] > 0) & (l5_mv["A_3D_um2"] > 0)]
    X_l5_mv = np.column_stack([
        np.ones(len(l5_mv)),
        (l5_mv["sp"] == "human").astype(float).to_numpy(),
        (l5_mv["sp"] == "mouse").astype(float).to_numpy(),
        (l5_mv["cross_subclass"] == "L5 IT").astype(float).to_numpy(),
        np.log2(l5_mv["A_3D_um2"].to_numpy()),
        l5_mv["Z_cut_um"].to_numpy() / 100.0,
    ])
    l5_mv_cr1 = ols_cr1(
        np.log2(l5_mv["R_in_MOhm"].to_numpy()),
        X_l5_mv,
        l5_mv["donor"].to_numpy(),
        ["intercept_macaque_ET", "human_vs_macaque_oct", "mouse_vs_macaque_oct", "L5_IT_vs_ET_oct", "log2_A_3D", "Z_cut_per_100um"],
    )

    # --- PART 3: H5 Recording Temperature Calibration (Scala et al. 2021 M1 Patch-seq 34C vs 25C) ---
    sc_rt_ep = pd.read_csv(data_dir / "scala_m1_ephys.csv").rename(columns={"cell id": "cell_id"})
    sc_rt_mt = read_scala_meta(data_dir / "scala_m1_meta.csv")
    sc_pt_ep = pd.read_csv(data_dir / "scala_m1_phys_temp_ephys.csv").rename(columns={"cell id": "cell_id"})
    sc_pt_mt = read_scala_meta(data_dir / "scala_m1_phys_temp_meta.csv")

    rt = sc_rt_ep.merge(sc_rt_mt, on="cell_id", how="inner")
    rt["temp_34C"] = 0.0
    rt["mouse_cluster"] = "RT_" + rt["mouse_id"].astype(str)
    pt = sc_pt_ep.merge(sc_pt_mt, on="cell_id", how="inner")
    pt["temp_34C"] = 1.0
    pt["mouse_cluster"] = "PT_" + pt["mouse_id"].astype(str)

    sc_all = pd.concat([rt, pt], ignore_index=True)
    sc_all["R_in_MOhm"] = pd.to_numeric(sc_all["Input resistance (MOhm)"], errors="coerce")
    sc_all["tau_ms"] = pd.to_numeric(sc_all["Membrane time constant (ms)"], errors="coerce")
    sc_all["C_app_pF"] = 1000.0 * sc_all["tau_ms"] / sc_all["R_in_MOhm"]
    sc_all["UDR"] = pd.to_numeric(sc_all["Upstroke-to-downstroke ratio"], errors="coerce")
    sc_all["AP_width_ms"] = pd.to_numeric(sc_all["AP width (ms)"], errors="coerce")

    h5_temp_models = {}
    for feat_key in ["UDR", "AP_width_ms", "R_in_MOhm", "tau_ms", "C_app_pF"]:
        sub_t = sc_all.dropna(subset=[feat_key, "mouse_cluster", "cre", "targeted_layer"]).copy()
        sub_t = sub_t[sub_t[feat_key] > 0]
        cre_d = pd.get_dummies(sub_t["cre"], drop_first=True, dtype=float)
        lay_d = pd.get_dummies(sub_t["targeted_layer"], drop_first=True, dtype=float)
        X_t = np.column_stack([np.ones(len(sub_t)), sub_t["temp_34C"].to_numpy(), cre_d.to_numpy(), lay_d.to_numpy()])
        m_t = ols_cr1(
            np.log2(sub_t[feat_key].to_numpy()),
            X_t,
            sub_t["mouse_cluster"].to_numpy(),
            ["intercept", "temp_34C_vs_25C_octaves"] + [f"cre_{c}" for c in cre_d.columns] + [f"lay_{c}" for c in lay_d.columns],
        )
        # Also summarize excitatory pyramidal subset (cre in PV-, SST-, VIP- or non-positive)
        rt_animals = sub_t[sub_t["temp_34C"] == 0.0].groupby("mouse_cluster")[feat_key].mean()
        pt_animals = sub_t[sub_t["temp_34C"] == 1.0].groupby("mouse_cluster")[feat_key].mean()
        h5_temp_models[feat_key] = {
            "n_cells_25C": int((sub_t["temp_34C"] == 0.0).sum()),
            "n_animals_25C": int(len(rt_animals)),
            "animal_mean_25C": float(rt_animals.mean()),
            "n_cells_34C": int((sub_t["temp_34C"] == 1.0).sum()),
            "n_animals_34C": int(len(pt_animals)),
            "animal_mean_34C": float(pt_animals.mean()),
            "cr1_log2_shift_34C_minus_25C": m_t["terms"]["temp_34C_vs_25C_octaves"],
            "fold_34C_over_25C_adjusted": float(2.0 ** m_t["terms"]["temp_34C_vs_25C_octaves"]["beta"]),
        }

    # --- Primary Holm-Bonferroni m=5 family (exact pre-registered tests H1..H5) ---
    p_h1 = h1_area_cr1["terms"]["Z_cut_per_100um"]["p_two_sided"]
    p_h2 = h2_biv_cr1["terms"]["log2_A_3D"]["p_two_sided"]
    p_h3 = berg_metrics["Rm_eff_kOhm_cm2"]["donor_mannwhitney_p_two_sided"]
    p_h4 = h4_cr1["terms"]["combined_sag"]["p_two_sided"]
    p_h5 = h5_temp_models["UDR"]["cr1_log2_shift_34C_minus_25C"]["p_two_sided"]

    raw_p = [p_h1, p_h2, p_h3, p_h4, p_h5]
    holm_p = holm_bonferroni(raw_p)

    out = {
        "study": "KONU-16 Study 81 / Paper 8 v1.0: Same-Cell 3D Morphology, Apparent Capacitance Visibility, Vibratome Cut-Depth & Temperature Controls for Zenodo Paper 3 (10.5281/zenodo.24984722)",
        "seed": SEED,
        "n_boot": n_boot,
        "elapsed_sec": round(time.time() - t0, 2),
        "holm_bonferroni_family_m5": [
            {"id": "H1_slice_cut_depth_vs_3D_surface_area", "beta_oct_per_100um": h1_area_cr1["terms"]["Z_cut_per_100um"]["beta"], "p_raw": raw_p[0], "p_holm5": holm_p[0], "significant_0p05": bool(holm_p[0] < 0.05)},
            {"id": "H2_same_cell_3D_surface_area_vs_R_in_scaling", "beta_log2_A3D": b_a3d, "p_raw": raw_p[1], "p_holm5": holm_p[1], "significant_0p05": bool(holm_p[1] < 0.05)},
            {"id": "H3_human_vs_mouse_area_normalized_Rm_eff_and_visibility", "ratio_human_over_mouse_Rm_eff": berg_metrics["Rm_eff_kOhm_cm2"]["donor_ratio_human_over_mouse"], "p_raw": raw_p[2], "p_holm5": holm_p[2], "significant_0p05": bool(holm_p[2] < 0.05)},
            {"id": "H4_independent_subthreshold_sag_conductance_at_fixed_A3D_and_Zcut", "beta_sag": h4_cr1["terms"]["combined_sag"]["beta"], "p_raw": raw_p[3], "p_holm5": holm_p[3], "significant_0p05": bool(holm_p[3] < 0.05)},
            {"id": "H5_physiological_34C_vs_25C_recording_temperature_calibration", "beta_oct_UDR": h5_temp_models["UDR"]["cr1_log2_shift_34C_minus_25C"]["beta"], "p_raw": raw_p[4], "p_holm5": holm_p[4], "significant_0p05": bool(holm_p[4] < 0.05)},
        ],
        "H1_vibratome_cut_depth_audit": {
            "human_log2_A3D_on_Zcut_within_subclass_CR1": {
                "n_cells": h1_area_cr1["n_cells"],
                "n_donors": h1_area_cr1["n_clusters"],
                "r2": h1_area_cr1["r2"],
                "Z_cut_per_100um": h1_area_cr1["terms"]["Z_cut_per_100um"],
            },
            "human_log2_Rin_on_Zcut_within_subclass_CR1": {
                "n_cells": h1_rin_cr1["n_cells"],
                "n_donors": h1_rin_cr1["n_clusters"],
                "r2": h1_rin_cr1["r2"],
                "Z_cut_per_100um": h1_rin_cr1["terms"]["Z_cut_per_100um"],
            },
            "three_species_L5_multivariable_Rin_with_A3D_and_Zcut_CR1": l5_mv_cr1,
        },
        "H2_same_cell_3D_cable_scaling": {
            "bivariate_log2_Rin_on_log2_A3D_CR1": h2_biv_cr1,
            "departure_from_isopotential_minus1_slope": {
                "beta_observed": b_a3d,
                "se_cr1": se_a3d,
                "t_vs_minus1": t_vs_isopot,
                "p_vs_minus1_two_sided": p_vs_isopot,
            },
            "within_subclass_log2_Rin_on_log2_A3D_CR1": {
                "n_cells": h2_within_cr1["n_cells"],
                "n_donors": h2_within_cr1["n_clusters"],
                "r2": h2_within_cr1["r2"],
                "log2_A_3D": h2_within_cr1["terms"]["log2_A_3D"],
            },
            "perisomatic_vs_apical_surface_area_decomposition_CR1": h2_comp_cr1,
            "human_9_subclasses_morphoelectric_summary": human_subclass_table,
        },
        "H3_capacitance_visibility_and_Rm_eff": {
            "berg2021_L23_IT_same_cell_3D_human_vs_mouse": berg_metrics,
            "dalley2026_L5_three_species_same_cell_3D": l5_strata_summary,
        },
        "H4_joint_morphology_and_sag_conductance": {
            "multivariable_A3D_plus_sag_plus_Zcut_CR1": h4_cr1,
            "within_subclass_A3D_plus_sag_plus_Zcut_CR1": {
                "n_cells": h4_sc_cr1["n_cells"],
                "n_donors": h4_sc_cr1["n_clusters"],
                "r2": h4_sc_cr1["r2"],
                "log2_A_3D": h4_sc_cr1["terms"]["log2_A_3D"],
                "combined_sag": h4_sc_cr1["terms"]["combined_sag"],
                "Z_cut_per_100um": h4_sc_cr1["terms"]["Z_cut_per_100um"],
            },
        },
        "H5_recording_temperature_34C_vs_25C_scala2021": h5_temp_models,
    }
    out_txt = json.dumps(out, indent=2) + chr(10)
    assert chr(36) not in out_txt
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(out_txt, encoding="utf-8")
    print("Wrote", out_json, "in", out["elapsed_sec"], "s")
    print(json.dumps(out["holm_bonferroni_family_m5"], indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/var/tmp/frontier_pilot_wave10_data"))
    ap.add_argument("--cut-dir", type=Path, default=Path("/var/tmp/paper8_patchseq_morpho_cache"))
    ap.add_argument("--out-json", type=Path, default=Path("/home/alp/workspace/agent-hub/projects/noroloji/patchseq_3d_morphology_capacitance_cutdepth_temp_controls_study81/study81_patchseq_morpho_results.json"))
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    run_study81(args.data_dir, args.cut_dir, args.out_json, args.n_boot)
