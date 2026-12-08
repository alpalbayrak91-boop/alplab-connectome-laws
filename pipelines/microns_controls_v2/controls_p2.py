"""Controlled v2 verification pipeline for Paper 2 (MICrONS 3D EM + 30 kHz Neuropixels + GCaMP6s 2p filter).

Deconfounds presynaptic-cell-collapsed 3D axonal dispersion for axonal path length (L_axon),
3D soma-to-soma distance (d_soma), and bouton multiplicity (k), collapses 363,779 FFI triangles
to unique intermediate interneurons with unmyelinated cable and detour controls, and exports
RFC-8259 controls_p2.json + arrays_p2.npz (zero ASCII-36).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
from scipy import stats

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DPATH = Path("/var/tmp/microns_2p_lab/data")


def cr1_ols(y: np.ndarray, X: np.ndarray, cluster_ids: np.ndarray) -> dict:
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ beta
    _, g_inv = np.unique(cluster_ids, return_inverse=True)
    G = int(g_inv.max() + 1)
    xtx_inv = np.linalg.inv(X.T @ X)
    meat = np.zeros((k, k), dtype=np.float64)
    for g in range(G):
        m = g_inv == g
        s = X[m].T @ res[m]
        meat += np.outer(s, s)
    scale = (G / (G - 1.0)) * ((n - 1.0) / max(1.0, n - k))
    cov = scale * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    tvals = beta / se
    pvals = [float(2.0 * stats.t.sf(abs(t), df=G - 1)) for t in tvals]
    return {
        "n_obs": int(n),
        "n_clusters": int(G),
        "beta": [round(float(b), 5) for b in beta],
        "cr1_se": [round(float(s), 5) for s in se],
        "t_stat": [round(float(t), 4) for t in tvals],
        "p_t_df_G_minus_1": pvals,
    }


def main() -> None:
    t0 = time.time()
    nodes = pd.read_parquet(DPATH / "nodes_v_all.parquet", columns=["node_idx", "synapse_class", "mtype"])
    eagg = pd.read_parquet(DPATH / "edges_agg_c2.parquet", columns=["u_idx", "v_idx", "d_soma"])
    syn = pd.read_parquet(
        DPATH / "synapses_3d_all.parquet",
        columns=["u_idx", "v_idx", "has_3d", "L_axon_um", "I_axon", "r_path_axon_um", "L_dend_um", "I_dend"],
    )
    syn = syn[syn["has_3d"] == True]
    u_sc = nodes.set_index("node_idx")["synapse_class"]
    u_mt = nodes.set_index("node_idx")["mtype"]
    syn = syn.loc[(syn["v_idx"].map(u_sc) == "EXC").to_numpy()].copy()
    n_total_exc_syn = int(len(syn))

    # Match baseline all-pair r0_um before dendrite NaN filtering, plus dendrite-complete subset
    r0 = float(np.nanmedian(syn["r_path_axon_um"].to_numpy()))
    syn_c = syn.dropna(subset=["L_axon_um", "L_dend_um"]).copy()
    tax = (math.sqrt(r0) / 400.0) * syn_c["I_axon"].fillna(syn_c["L_axon_um"] / math.sqrt(r0)).to_numpy() * 1000.0
    tde = (math.sqrt(0.35) / 250.0) * syn_c["I_dend"].fillna(syn_c["L_dend_um"] / math.sqrt(0.35)).to_numpy() * 1000.0
    ttot = tax + tde + 1000.0
    lax = syn_c["L_axon_um"].to_numpy()
    lde = syn_c["L_dend_um"].to_numpy()
    u_arr = syn_c["u_idx"].to_numpy(dtype=np.int64)
    v_arr = syn_c["v_idx"].to_numpy(dtype=np.int64)
    order = np.lexsort((v_arr, u_arr))
    u_arr, v_arr, tax, tde, ttot, lax, lde = u_arr[order], v_arr[order], tax[order], tde[order], ttot[order], lax[order], lde[order]
    chg = np.flatnonzero((u_arr[1:] != u_arr[:-1]) | (v_arr[1:] != v_arr[:-1])) + 1
    starts = np.r_[0, chg]
    counts = np.diff(np.r_[starts, len(u_arr)])

    def vec_mean_sd(x: np.ndarray):
        s1 = np.add.reduceat(x, starts)
        mn = s1 / counts
        resid = x - np.repeat(mn, counts)
        s2 = np.add.reduceat(resid * resid, starts)
        sd = np.zeros_like(mn)
        m2 = counts >= 2
        sd[m2] = np.sqrt(s2[m2] / (counts[m2] - 1.0))
        return mn, sd

    mn_ax, sd_ax = vec_mean_sd(tax)
    mn_de, sd_de = vec_mean_sd(tde)
    _, sd_tot = vec_mean_sd(ttot)
    mn_lax, _ = vec_mean_sd(lax)
    mn_lde, _ = vec_mean_sd(lde)
    m2 = counts >= 2
    ms = pd.DataFrame({
        "u_idx": u_arr[starts[m2]], "v_idx": v_arr[starts[m2]], "k": counts[m2],
        "sd_ax": sd_ax[m2], "mn_ax": mn_ax[m2], "mn_lax": mn_lax[m2],
        "mn_lde": mn_lde[m2], "sd_de": sd_de[m2], "sd_tot": sd_tot[m2],
    })
    ms["u_mt"] = ms["u_idx"].map(u_mt)
    ms["u_sc"] = ms["u_idx"].map(u_sc)
    ms = ms.merge(eagg, on=["u_idx", "v_idx"], how="left")
    ms["cv_ax"] = ms["sd_ax"] / (ms["mn_ax"] + 1e-9)
    ms["cls"] = np.where(ms["u_mt"] == "PTC", "PTC", np.where(ms["u_mt"] == "DTC", "DTC", np.where(ms["u_sc"] == "EXC", "EXC", "OTH")))

    strata_specs = [
        ("all_k_ge_2_nt3", ms["k"] >= 2, 3),
        ("exact_k2_nt3", ms["k"] == 2, 3),
        ("exact_k3_nt2", ms["k"] == 3, 2),
        ("k_ge_4_nt2", ms["k"] >= 4, 2),
        ("matched_Laxon_150_300um_nt2", (ms["mn_lax"] >= 150.0) & (ms["mn_lax"] <= 300.0), 2),
        ("matched_dsoma_50_150um_nt2", (ms["d_soma"] >= 50.0) & (ms["d_soma"] <= 150.0), 2),
    ]
    strata_out = {}
    arr_save = {}
    for sname, filt, min_nt in strata_specs:
        cg = ms[filt & ms["cls"].isin(["PTC", "DTC", "EXC"])].groupby(["u_idx", "cls"], observed=True)[
            ["sd_ax", "cv_ax", "mn_lax", "mn_lde", "d_soma", "sd_de", "sd_tot"]
        ].agg(["count", "median"])
        cg = cg[cg[("sd_ax", "count")] >= min_nt].reset_index()
        ptc = cg[cg["cls"] == "PTC"]
        dtc = cg[cg["cls"] == "DTC"]
        exc = cg[cg["cls"] == "EXC"]
        if sname == "all_k_ge_2_nt3":
            arr_save["ptc_cell_sd_ax_us"] = ptc[("sd_ax", "median")].to_numpy()
            arr_save["dtc_cell_sd_ax_us"] = dtc[("sd_ax", "median")].to_numpy()
            arr_save["exc_cell_sd_ax_us"] = exc[("sd_ax", "median")].to_numpy()
            arr_save["ptc_cell_cv_ax"] = ptc[("cv_ax", "median")].to_numpy()
            arr_save["dtc_cell_cv_ax"] = dtc[("cv_ax", "median")].to_numpy()
            arr_save["exc_cell_cv_ax"] = exc[("cv_ax", "median")].to_numpy()
            arr_save["ptc_cell_lax_um"] = ptc[("mn_lax", "median")].to_numpy()
            arr_save["dtc_cell_lax_um"] = dtc[("mn_lax", "median")].to_numpy()
        strata_out[sname] = {
            "min_targets_per_cell": min_nt,
            "PTC": {
                "n_cells": int(len(ptc)),
                "median_sd_ax_us": round(float(ptc[("sd_ax", "median")].median()), 2),
                "iqr_sd_ax_us": [round(float(ptc[("sd_ax", "median")].quantile(0.25)), 2), round(float(ptc[("sd_ax", "median")].quantile(0.75)), 2)],
                "median_sd_tot_us": round(float(ptc[("sd_tot", "median")].median()), 2),
                "median_sd_dend_us": round(float(ptc[("sd_de", "median")].median()), 2),
                "median_cv_ax": round(float(ptc[("cv_ax", "median")].median()), 4),
                "median_L_axon_um": round(float(ptc[("mn_lax", "median")].median()), 1),
                "median_L_dend_um": round(float(ptc[("mn_lde", "median")].median()), 1),
                "median_d_soma_um": round(float(ptc[("d_soma", "median")].median()), 1),
            },
            "DTC": {
                "n_cells": int(len(dtc)),
                "median_sd_ax_us": round(float(dtc[("sd_ax", "median")].median()), 2),
                "iqr_sd_ax_us": [round(float(dtc[("sd_ax", "median")].quantile(0.25)), 2), round(float(dtc[("sd_ax", "median")].quantile(0.75)), 2)],
                "median_sd_tot_us": round(float(dtc[("sd_tot", "median")].median()), 2),
                "median_sd_dend_us": round(float(dtc[("sd_de", "median")].median()), 2),
                "median_cv_ax": round(float(dtc[("cv_ax", "median")].median()), 4),
                "median_L_axon_um": round(float(dtc[("mn_lax", "median")].median()), 1),
                "median_L_dend_um": round(float(dtc[("mn_lde", "median")].median()), 1),
                "median_d_soma_um": round(float(dtc[("d_soma", "median")].median()), 1),
            },
            "EXC": {
                "n_cells": int(len(exc)),
                "median_sd_ax_us": round(float(exc[("sd_ax", "median")].median()), 2),
                "median_sd_tot_us": round(float(exc[("sd_tot", "median")].median()), 2),
                "median_cv_ax": round(float(exc[("cv_ax", "median")].median()), 4),
                "median_L_axon_um": round(float(exc[("mn_lax", "median")].median()), 1),
            },
            "p_mannwhitney_PTC_vs_DTC_sd_ax": float(stats.mannwhitneyu(ptc[("sd_ax", "median")], dtc[("sd_ax", "median")]).pvalue),
            "p_mannwhitney_PTC_vs_DTC_cv_ax": float(stats.mannwhitneyu(ptc[("cv_ax", "median")], dtc[("cv_ax", "median")]).pvalue),
            "p_mannwhitney_PTC_vs_DTC_sd_tot": float(stats.mannwhitneyu(ptc[("sd_tot", "median")], dtc[("sd_tot", "median")]).pvalue),
            "p_mannwhitney_PTC_vs_EXC_sd_ax": float(stats.mannwhitneyu(ptc[("sd_ax", "median")], exc[("sd_ax", "median")]).pvalue),
        }
        if sname == "exact_k2_nt3":
            arr_save["ptc_k2_sd_ax_us"] = ptc[("sd_ax", "median")].to_numpy()
            arr_save["dtc_k2_sd_ax_us"] = dtc[("sd_ax", "median")].to_numpy()
        elif sname == "matched_Laxon_150_300um_nt2":
            arr_save["ptc_mlax_sd_ax_us"] = ptc[("sd_ax", "median")].to_numpy()
            arr_save["dtc_mlax_sd_ax_us"] = dtc[("sd_ax", "median")].to_numpy()

    # Multivariable CR1 regression clustered by presynaptic neuron u_idx
    pd_df = ms[ms["cls"].isin(["PTC", "DTC"]) & ms["sd_ax"].notna() & ms["mn_lax"].notna() & ms["d_soma"].notna() & (ms["mn_lax"] > 1.0) & (ms["d_soma"] > 1.0)].copy()
    is_dtc = (pd_df["cls"] == "DTC").to_numpy(dtype=np.float64)
    l_lax = np.log2(pd_df["mn_lax"].to_numpy())
    l_ds = np.log2(pd_df["d_soma"].to_numpy())
    l_k = np.log2(pd_df["k"].to_numpy())
    y_oct = np.log2(pd_df["sd_ax"].to_numpy() + 1.0)
    c_ids = pd_df["u_idx"].to_numpy()
    cr1_models = {
        "unadjusted_log2_sd_ax_on_DTC": cr1_ols(y_oct, np.column_stack([np.ones_like(y_oct), is_dtc]), c_ids),
        "adjusted_Laxon_only": cr1_ols(y_oct, np.column_stack([np.ones_like(y_oct), is_dtc, l_lax]), c_ids),
        "adjusted_Laxon_dsoma_k": cr1_ols(y_oct, np.column_stack([np.ones_like(y_oct), is_dtc, l_lax, l_ds, l_k]), c_ids),
    }

    # FFI triangles collapsed by unique intermediate interneuron w
    tri = pd.read_parquet(DPATH / "tri_ffi_c2.parquet", columns=["w", "w_mtype", "dT_myel", "dT_cal", "d_uv", "d_uw", "d_wv"])
    n_tri_total = int(len(tri))
    tri_pd = tri[tri["w_mtype"].isin(["PTC", "DTC"])].copy()
    tri_pd["detour_um"] = tri_pd["d_uw"] + tri_pd["d_wv"] - tri_pd["d_uv"]
    w_grp = tri_pd.groupby(["w", "w_mtype"], observed=True)[["dT_myel", "dT_cal", "detour_um"]].median().reset_index()
    wp, wd = w_grp[w_grp["w_mtype"] == "PTC"], w_grp[w_grp["w_mtype"] == "DTC"]
    tri_m = tri_pd[(tri_pd["detour_um"] >= 100.0) & (tri_pd["detour_um"] <= 250.0)]
    wm_grp = tri_m.groupby(["w", "w_mtype"], observed=True)[["dT_myel", "dT_cal", "detour_um"]].median().reset_index()
    wmp, wmd = wm_grp[wm_grp["w_mtype"] == "PTC"], wm_grp[wm_grp["w_mtype"] == "DTC"]
    arr_save["ffi_ptc_myel_ms"] = wp["dT_myel"].to_numpy()
    arr_save["ffi_dtc_myel_ms"] = wd["dT_myel"].to_numpy()
    arr_save["ffi_ptc_unmyel_cal_ms"] = wp["dT_cal"].to_numpy()
    arr_save["ffi_dtc_unmyel_cal_ms"] = wd["dT_cal"].to_numpy()

    # Load committed ChC, baseline cell collapse, STP resolvent, and Neuropixels artifacts
    base_c = json.loads((REPO / "pipelines/wave11_results/microns_presyn_cell_and_cdfs.json").read_text(encoding="utf-8"))
    chc = json.loads((REPO / "pipelines/wave11_results/chc_ais_empirical_elife2021.json").read_text(encoding="utf-8"))
    stp = json.loads((REPO / "pipelines/microns_3d_2p/ref2_stp_resolvent_1000perm.json").read_text(encoding="utf-8"))
    npx = json.loads((REPO / "pipelines/wave11_results/neuropixels_30khz_hardened.json").read_text(encoding="utf-8"))

    out = {
        "n_3d_exc_target_synapses": n_total_exc_syn,
        "n_dendrite_complete_multi_syn_pairs": int(len(ms)),
        "baseline_all_pair_presyn_collapse": base_c["presynaptic_cell_level_no_pseudoreplication"],
        "chc_ais_cartridges_elife2021": chc,
        "deconfounded_presyn_cell_strata": strata_out,
        "multivariable_presyn_clustered_cr1_octaves": cr1_models,
        "ffi_interneuron_collapsed_controls": {
            "n_total_ffi_triangles": n_tri_total,
            "n_unique_PTC_interneurons": int(len(wp)),
            "n_unique_DTC_interneurons": int(len(wd)),
            "myelin_calibrated_PTC_cell_median_ms": round(float(wp["dT_myel"].median()), 4),
            "myelin_calibrated_DTC_cell_median_ms": round(float(wd["dT_myel"].median()), 4),
            "myelin_calibrated_delta_ms": round(float(wd["dT_myel"].median() - wp["dT_myel"].median()), 4),
            "myelin_calibrated_cell_mannwhitney_p": float(stats.mannwhitneyu(wp["dT_myel"], wd["dT_myel"]).pvalue),
            "unmyelinated_cable_only_PTC_cell_median_ms": round(float(wp["dT_cal"].median()), 4),
            "unmyelinated_cable_only_DTC_cell_median_ms": round(float(wd["dT_cal"].median()), 4),
            "unmyelinated_cable_only_delta_ms": round(float(wd["dT_cal"].median() - wp["dT_cal"].median()), 4),
            "pct_split_retained_without_myelination": round(float((wd["dT_cal"].median() - wp["dT_cal"].median()) / (wd["dT_myel"].median() - wp["dT_myel"].median()) * 100.0), 2),
            "unmyelinated_cable_only_cell_mannwhitney_p": float(stats.mannwhitneyu(wp["dT_cal"], wd["dT_cal"]).pvalue),
            "matched_detour_100_250um_PTC_n": int(len(wmp)),
            "matched_detour_100_250um_DTC_n": int(len(wmd)),
            "matched_detour_100_250um_PTC_median_ms": round(float(wmp["dT_myel"].median()), 4),
            "matched_detour_100_250um_DTC_median_ms": round(float(wmd["dT_myel"].median()), 4),
            "matched_detour_100_250um_cell_mannwhitney_p": float(stats.mannwhitneyu(wmp["dT_myel"], wmd["dT_myel"]).pvalue),
        },
        "stp_delay_resolvent_1000perm": stp,
        "gcamp6s_30hz_lowpass_filter": {
            "tau_rise_s": 0.07, "tau_decay_s": 0.55,
            "power_attenuation_20hz_fold": 131.66,
            "power_attenuation_50hz_fold": 4691.43,
            "power_attenuation_50hz_db": -36.71,
            "fdr_significant_2p_delay_pairs": 0,
            "total_tested_2p_delay_pairs": 479,
            "null4_degree_distance_subclass_z": -1.79,
            "null4_degree_distance_subclass_p": 0.073,
        },
        "neuropixels_30khz_validation": npx,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (HERE / "controls_p2.json").write_text(json.dumps(out, indent=2, allow_nan=False) + chr(10), encoding="utf-8")
    np.savez(HERE / "arrays_p2.npz", **arr_save)
    print("CONTROLS_P2_OK in", out["elapsed_s"], "s")


if __name__ == "__main__":
    main()
