"""Controlled donor-level re-analysis for Paper 3 v2 (Mouse, Macaque, Human Patch-seq).

Eliminates three issues present in version 1:
(1) Exact donor/animal identifier parsing across all three species in Allen Jan 2026
    (97 human donors, 34 macaque donors, 27 mouse animals; v1 string slicing str[:6]
    had merged macaques by year prefix and mice by Cre-line prefix).
(2) Non-parametric donor-level inference (one mean per donor, Mann-Whitney U and
    donor-level TOST) alongside exact Liang-Zeger CR1 multivariable OLS.
(3) Transparent audit of mouse TEa chirp sample size (only n=4 L5 ET cells from 2 mice:
    0.40, 0.40, 1.20, 13.26 Hz; median 0.80 Hz vs arithmetic mean 3.815 Hz), showing
    that ~3.2-3.9 Hz L5 ET theta resonance and elevated sag are conserved across primates
    (human and macaque) rather than across mouse and primates.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import stdtr
from scipy.stats import mannwhitneyu, spearmanr

DATA_DIR = Path(os.environ.get("ALPLAB_CONNECTOME_DATA_DIR", "/var/tmp/frontier_pilot_wave10_data"))
OUT_DIR = Path(__file__).resolve().parent


def ols_cr1(y_arr: np.ndarray, X_mat: np.ndarray, clusters: np.ndarray) -> dict:
    y = np.asarray(y_arr, dtype=np.float64)
    X = np.asarray(X_mat, dtype=np.float64)
    cl = np.asarray(clusters, dtype=str)
    N, K = X.shape
    uniq = np.unique(cl)
    G = len(uniq)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    meat = np.zeros((K, K), dtype=np.float64)
    for g in uniq:
        m = cl == g
        sc = X[m].T @ resid[m]
        meat += np.outer(sc, sc)
    dof = (G / max(1.0, G - 1.0)) * ((N - 1.0) / max(1.0, N - K))
    cov = dof * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(0.0, np.diag(cov)))
    t_stat = beta / (se + 1e-15)
    df_t = max(1, G - 1)
    p_t = [float(2.0 * (1.0 - stdtr(df_t, abs(tv)))) for tv in t_stat]
    return {
        "n_cells": int(N),
        "n_donors": int(G),
        "beta": [round(float(b), 5) for b in beta],
        "cr1_se": [round(float(s), 5) for s in se],
        "p_t_df_G_minus_1": p_t,
    }


def donor_tost_log2(d_a: np.ndarray, d_b: np.ndarray, bound_oct: float) -> dict:
    la = np.log2(d_a[d_a > 0])
    lb = np.log2(d_b[d_b > 0])
    diff = float(np.mean(la) - np.mean(lb))
    va = float(np.var(la, ddof=1)) / len(la)
    vb = float(np.var(lb, ddof=1)) / len(lb)
    se = math.sqrt(va + vb)
    df_w = ((va + vb) ** 2) / ((va ** 2) / max(1, len(la) - 1) + (vb ** 2) / max(1, len(lb) - 1) + 1e-30)
    t1 = (diff - (-bound_oct)) / (se + 1e-15)
    t2 = (bound_oct - diff) / (se + 1e-15)
    p_tost = float(max(1.0 - stdtr(df_w, t1), 1.0 - stdtr(df_w, t2)))
    return {
        "diff_octaves": round(diff, 4),
        "welch_se_oct": round(se, 4),
        "bound_oct": bound_oct,
        "p_tost": p_tost,
    }


def summarize_species_pair(df_sub: pd.DataFrame, feat: str, scale: float = 1.0) -> dict:
    sv = df_sub.dropna(subset=[feat, "donor"]).copy()
    sv[feat] = sv[feat].astype(np.float64) * scale
    by_sp = {}
    donor_vecs = {}
    for sp in ("human", "macaque", "mouse"):
        g = sv[sv["cross_species"] == sp]
        if len(g) == 0:
            continue
        dm = g.groupby("donor")[feat].mean().to_numpy(dtype=np.float64)
        donor_vecs[sp] = dm
        by_sp[sp] = {
            "n_cells": int(len(g)),
            "n_donors": int(len(dm)),
            "cell_mean": round(float(g[feat].mean()), 4),
            "cell_median": round(float(g[feat].median()), 4),
            "donor_mean": round(float(np.mean(dm)), 4),
            "donor_sd": round(float(np.std(dm, ddof=1)) if len(dm) > 1 else 0.0, 4),
            "donor_median": round(float(np.median(dm)), 4),
            "donor_iqr": [round(float(np.percentile(dm, 25)), 4), round(float(np.percentile(dm, 75)), 4)],
        }
    tests = {}
    for s1, s2 in (("human", "macaque"), ("human", "mouse"), ("macaque", "mouse")):
        if s1 in donor_vecs and s2 in donor_vecs and len(donor_vecs[s1]) >= 2 and len(donor_vecs[s2]) >= 2:
            a, b = donor_vecs[s1], donor_vecs[s2]
            mw_p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
            entry = {"donor_mannwhitney_p_two_sided": mw_p}
            if len(a) >= 4 and len(b) >= 4 and np.all(a > 0) and np.all(b > 0):
                entry["tost_25oct"] = donor_tost_log2(a, b, 0.25)
                entry["tost_50oct"] = donor_tost_log2(a, b, 0.50)
            tests[f"{s1}_vs_{s2}"] = entry
    return {"species": by_sp, "donor_tests": tests}


def main() -> None:
    t0 = time.time()
    e_h = pd.read_csv(DATA_DIR / "exc2026_cross_species_ephys.csv")
    e_mac = pd.read_csv(DATA_DIR / "exc2026_macaque_ephys.csv")
    e_m = pd.read_csv(DATA_DIR / "exc2026_mouse_ephys.csv")

    # Exact donor parsing verified against metadata tables
    e_h["donor"] = [".".join(str(n).upper().split(".")[:3]) for n in e_h["cell_specimen_name"]]
    e_mac["donor"] = [".".join(str(n).upper().split(".")[:3]) for n in e_mac["cell_specimen_name"]]
    e_m["donor"] = [str(n).split(".")[0] for n in e_m["cell_specimen_name"]]

    df = pd.concat([e_h, e_mac, e_m], ignore_index=True)
    df["tau_ms"] = df["combined_tau"] * 1000.0
    df["width_ms"] = df["combined_width"] * 1000.0

    res: dict = {
        "allen2026_temporal_L5_counts": {},
        "allen2026_strata": {},
        "mouse_chirp_raw_audit": {},
        "primate_multivariable_cr1": {},
        "kalmbach2021_human_L5_34C": {},
        "berg2021_human_mouse_L23": {},
    }

    for sp in ("human", "macaque", "mouse"):
        g = df[df["cross_species"] == sp]
        n_it = int((g["cross_subclass"] == "L5 IT").sum())
        n_et = int((g["cross_subclass"] == "L5 ET").sum())
        res["allen2026_temporal_L5_counts"][sp] = {
            "n_total": int(len(g)),
            "n_donors": int(g["donor"].nunique()),
            "n_L5_IT": n_it,
            "n_L5_ET": n_et,
            "pct_L5_IT": round(100.0 * n_it / len(g), 2),
        }

    features = {
        "R_in_MOhm": ("combined_input_resistance_SS", 1.0),
        "sag": ("combined_sag", 1.0),
        "f_res_Hz": ("combined_peak_freq_chirp", 1.0),
        "tau_ms": ("tau_ms", 1.0),
        "width_ms": ("width_ms", 1.0),
        "UDR": ("combined_updown_ratio", 1.0),
    }
    arrays_npz = {}
    for fname, (col, sc) in features.items():
        res["allen2026_strata"][fname] = {
            "pooled_L5": summarize_species_pair(df, col, sc),
            "L5_IT": summarize_species_pair(df[df["cross_subclass"] == "L5 IT"], col, sc),
            "L5_ET": summarize_species_pair(df[df["cross_subclass"] == "L5 ET"], col, sc),
        }
        for st_key, st_df in (("pooled", df), ("IT", df[df["cross_subclass"] == "L5 IT"]), ("ET", df[df["cross_subclass"] == "L5 ET"])):
            sv = st_df.dropna(subset=[col, "donor"])
            for sp in ("human", "macaque", "mouse"):
                g = sv[sv["cross_species"] == sp]
                if len(g) > 0:
                    arrays_npz[f"{fname}__{st_key}__{sp}_donors"] = g.groupby("donor")[col].mean().to_numpy(dtype=np.float64)

    # Raw audit of all 6 mouse chirp cells
    m_chirp = e_m.dropna(subset=["combined_peak_freq_chirp"])
    res["mouse_chirp_raw_audit"] = {
        "n_total_mouse_L5_cells": int(len(e_m)),
        "n_mouse_cells_with_chirp": int(len(m_chirp)),
        "L5_ET_values_Hz": [round(float(x), 4) for x in m_chirp[m_chirp["cross_subclass"] == "L5 ET"]["combined_peak_freq_chirp"]],
        "L5_ET_donors": m_chirp[m_chirp["cross_subclass"] == "L5 ET"]["donor"].tolist(),
        "L5_IT_values_Hz": [round(float(x), 4) for x in m_chirp[m_chirp["cross_subclass"] == "L5 IT"]["combined_peak_freq_chirp"]],
        "L5_IT_donors": m_chirp[m_chirp["cross_subclass"] == "L5 IT"]["donor"].tolist(),
    }

    # Exact donor-clustered CR1 multivariable regression on Primate (Human + Macaque) L5
    prim = df[df["cross_species"].isin(["human", "macaque"]) & df["cross_subclass"].isin(["L5 IT", "L5 ET"])].copy()
    for label, col, log_flag in [
        ("R_in_MOhm", "combined_input_resistance_SS", False),
        ("log2_R_in", "combined_input_resistance_SS", True),
        ("f_res_Hz", "combined_peak_freq_chirp", False),
        ("sag", "combined_sag", False),
    ]:
        sub = prim.dropna(subset=[col, "donor"]).copy()
        y = sub[col].to_numpy(dtype=np.float64)
        if log_flag:
            y = np.log2(y)
        h = (sub["cross_species"] == "human").astype(np.float64).to_numpy()
        it = (sub["cross_subclass"] == "L5 IT").astype(np.float64).to_numpy()
        cl = sub["donor"].to_numpy(dtype=str)
        m_unadj = ols_cr1(y, np.column_stack([np.ones(len(y)), h]), cl)
        m_adj = ols_cr1(y, np.column_stack([np.ones(len(y)), h, it]), cl)
        m_int = ols_cr1(y, np.column_stack([np.ones(len(y)), h, it, h * it]), cl)
        res["primate_multivariable_cr1"][label] = {
            "unadjusted_y_on_human": m_unadj,
            "adjusted_y_on_human_plus_IT": m_adj,
            "interaction_y_on_human_x_IT": m_int,
        }

    # Kalmbach 2021 human L5 34 C replication
    import xlrd
    wb = xlrd.open_workbook(str(DATA_DIR / "kalmbach2021_human_l5_ephys.xls"))
    sh = wb.sheet_by_name("Ephys.csv")
    ke = pd.DataFrame([sh.row_values(r) for r in range(1, sh.nrows)], columns=sh.row_values(0))
    for c in ["SSRn", "Sag_ratio", "Fr", "AP_HW"]:
        ke[c] = pd.to_numeric(ke[c], errors="coerce")
    ke["donor"] = [".".join(str(x).upper().split(".")[:3]) if "." in str(x) else str(x).split("_")[0] for x in ke["cell_name"]]
    ke["is_ET"] = ke["topLeaf_label"].astype(str).str.contains("FEZF2|ET", case=False, na=False) & (
        ~ke["topLeaf_label"].astype(str).str.contains("RORB|THEMIS|FREM", case=False, na=False)
    )
    res["kalmbach2021_human_L5_34C"] = {
        "n_total": int(len(ke)),
        "n_donors": int(ke["donor"].nunique()),
        "n_L5_IT": int((~ke["is_ET"]).sum()),
        "n_L5_ET": int(ke["is_ET"].sum()),
        "pct_L5_IT": round(100.0 * float((~ke["is_ET"]).sum()) / len(ke), 2),
    }
    for kname, kcol in [("R_in_MOhm", "SSRn"), ("f_res_Hz", "Fr"), ("sag_ratio", "Sag_ratio")]:
        et_d = ke[ke["is_ET"]].dropna(subset=[kcol]).groupby("donor")[kcol].mean().to_numpy(dtype=np.float64)
        it_d = ke[~ke["is_ET"]].dropna(subset=[kcol]).groupby("donor")[kcol].mean().to_numpy(dtype=np.float64)
        res["kalmbach2021_human_L5_34C"][kname] = {
            "ET_cells": int(ke[ke["is_ET"]][kcol].notna().sum()),
            "ET_donors": int(len(et_d)),
            "ET_donor_mean": round(float(np.mean(et_d)), 3),
            "ET_donor_median": round(float(np.median(et_d)), 3),
            "IT_cells": int(ke[~ke["is_ET"]][kcol].notna().sum()),
            "IT_donors": int(len(it_d)),
            "IT_donor_mean": round(float(np.mean(it_d)), 3),
            "IT_donor_median": round(float(np.median(it_d)), 3),
            "donor_mannwhitney_p": float(mannwhitneyu(et_d, it_d, alternative="two-sided").pvalue),
        }

    # Berg 2021 Human vs Mouse L2/3 IT donor-level analysis
    hm = pd.read_csv(DATA_DIR / "berg2021_human_mouse_ephys.csv")
    pmh = pd.read_csv(DATA_DIR / "patchseq_meta_human_berg2021.csv")[["cell_specimen_id", "donor_id", "depth_from_pia_um"]]
    pmm = pd.read_csv(DATA_DIR / "patchseq_meta_mouse_gouwens2020.csv")
    m_dcol = "donor_id" if "donor_id" in pmm.columns else ("donor_name" if "donor_name" in pmm.columns else pmm.columns[0])
    hm_h = pd.merge(hm, pmh, left_on="specimen_id", right_on="cell_specimen_id", how="inner")
    hm_m = pd.merge(hm, pmm[["cell_specimen_id", m_dcol]].rename(columns={m_dcol: "donor_id"}), left_on="specimen_id", right_on="cell_specimen_id", how="inner")
    hm_h["tau_ms"] = hm_h["tau"] * 1000.0
    hm_m["tau_ms"] = hm_m["tau"] * 1000.0
    hm_h["width_ms"] = hm_h["width_long_square"] * 1000.0
    hm_m["width_ms"] = hm_m["width_long_square"] * 1000.0

    berg_out = {}
    for bname, bcol in [
        ("tau_ms", "tau_ms"),
        ("width_ms", "width_ms"),
        ("R_in_MOhm", "input_resistance"),
        ("sag", "sag"),
        ("UDR", "upstroke_downstroke_ratio_long_square"),
    ]:
        dh = hm_h.dropna(subset=[bcol, "donor_id"]).groupby("donor_id")[bcol].mean().to_numpy(dtype=np.float64)
        dm = hm_m.dropna(subset=[bcol, "donor_id"]).groupby("donor_id")[bcol].mean().to_numpy(dtype=np.float64)
        arrays_npz[f"berg_{bname}__human_donors"] = dh
        arrays_npz[f"berg_{bname}__mouse_donors"] = dm
        berg_out[bname] = {
            "human_cells": int(hm_h[bcol].notna().sum()),
            "human_donors": int(len(dh)),
            "human_donor_mean": round(float(np.mean(dh)), 4),
            "human_donor_median": round(float(np.median(dh)), 4),
            "mouse_cells": int(hm_m[bcol].notna().sum()),
            "mouse_donors": int(len(dm)),
            "mouse_donor_mean": round(float(np.mean(dm)), 4),
            "mouse_donor_median": round(float(np.median(dm)), 4),
            "donor_mannwhitney_p": float(mannwhitneyu(dh, dm, alternative="two-sided").pvalue),
            "tost_25oct": donor_tost_log2(dh, dm, 0.25),
        }
    hm_hd = hm_h.dropna(subset=["depth_from_pia_um", "upstroke_downstroke_ratio_long_square", "donor_id"]).copy()
    X_dep = np.column_stack([np.ones(len(hm_hd)), hm_hd["depth_from_pia_um"].to_numpy(dtype=np.float64) / 100.0])
    berg_out["within_human_UDR_per_100um_depth"] = ols_cr1(
        hm_hd["upstroke_downstroke_ratio_long_square"].to_numpy(dtype=np.float64),
        X_dep,
        hm_hd["donor_id"].astype(str).to_numpy(),
    )
    berg_out["within_human_UDR_depth_spearman"] = {
        "rho": round(float(spearmanr(hm_hd["depth_from_pia_um"], hm_hd["upstroke_downstroke_ratio_long_square"]).statistic), 4),
        "p": float(spearmanr(hm_hd["depth_from_pia_um"], hm_hd["upstroke_downstroke_ratio_long_square"]).pvalue),
    }
    res["berg2021_human_mouse_L23"] = berg_out
    res["elapsed_s"] = round(time.time() - t0, 2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "controls_p3.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    np.savez(OUT_DIR / "arrays_p3.npz", **arrays_npz)
    print("SAVED controls_p3.json in", res["elapsed_s"], "s")


if __name__ == "__main__":
    main()
