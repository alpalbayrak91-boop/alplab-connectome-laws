"""Reproducible MICrONS 3D Cable Dispersion & Presynaptic-Cell Collapse Pipeline (Paper #2).

Supports both lightweight committed subsample CSV (`--subsample-input`) for end-to-end
CI/unit testing and full 451,923-synapse Parquet reproduction (`--full-data-dir`).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


def evaluate_microns_3d_table(sub_exc: pd.DataFrame, r0_um: float | None = None) -> dict:
    df = sub_exc.copy()
    if r0_um is None:
        if "r0_um" in df.columns and df["r0_um"].notna().any():
            r0_um = float(df["r0_um"].dropna().iloc[0])
        else:
            r0_um = float(np.nanmedian(df["r_path_axon_um"]))
    i_ax = df["I_axon"].fillna(df["L_axon_um"] / math.sqrt(r0_um))
    i_de = df["I_dend"].fillna(df["L_dend_um"] / math.sqrt(0.35))
    df["tau_ax"] = (math.sqrt(r0_um) / 400.0) * i_ax
    df["tau_de"] = (math.sqrt(0.35) / 250.0) * i_de
    df["tau_tot"] = df["tau_ax"] + df["tau_de"] + 1.0

    grp = df.groupby(["u_idx", "v_idx"], sort=False).agg(
        k=("syn_id", "count"),
        sd_ax=("tau_ax", "std"),
        sd_tot=("tau_tot", "std"),
        u_mtype=("u_mtype", "first"),
        u_sclass=("u_sclass", "first"),
    ).reset_index()
    ms = grp[grp["k"] >= 2].copy()
    ms["cls3"] = np.where(
        ms["u_mtype"] == "PTC",
        "PTC",
        np.where(ms["u_mtype"] == "DTC", "DTC", np.where(ms["u_sclass"] == "EXC", "EXC", "OTHER")),
    )
    cell_g = (
        ms[ms["cls3"].isin(["PTC", "DTC", "EXC"])]
        .groupby(["u_idx", "cls3"])
        .agg(n_t=("v_idx", "count"), med_ax=("sd_ax", "median"), med_tot=("sd_tot", "median"))
        .reset_index()
    )
    cell_g3 = cell_g[cell_g["n_t"] >= 3].copy()
    ptc = cell_g3[cell_g3["cls3"] == "PTC"]
    dtc = cell_g3[cell_g3["cls3"] == "DTC"]
    exc = cell_g3[cell_g3["cls3"] == "EXC"]

    p_ax_pd = float(stats.mannwhitneyu(ptc["med_ax"].dropna(), dtc["med_ax"].dropna(), alternative="two-sided").pvalue)
    p_ax_pe = float(stats.mannwhitneyu(ptc["med_ax"].dropna(), exc["med_ax"].dropna(), alternative="two-sided").pvalue)
    p_tot_pd = float(stats.mannwhitneyu(ptc["med_tot"].dropna(), dtc["med_tot"].dropna(), alternative="two-sided").pvalue)
    p_tot_pe = float(stats.mannwhitneyu(ptc["med_tot"].dropna(), exc["med_tot"].dropna(), alternative="two-sided").pvalue)

    grid_us = [0, 20, 40, 60, 80, 100, 120, 150, 180, 220, 260, 300, 350, 400]
    cdfs = {}
    for cls_name in ("PTC", "DTC", "EXC"):
        g_pairs = ms[ms["cls3"] == cls_name]
        ax_us = g_pairs["sd_ax"].dropna().to_numpy() * 1000.0
        tot_us = g_pairs["sd_tot"].dropna().to_numpy() * 1000.0
        cdfs[f"{cls_name}_ax"] = [round(float(np.mean(ax_us <= thr)), 4) for thr in grid_us]
        cdfs[f"{cls_name}_tot"] = [round(float(np.mean(tot_us <= thr)), 4) for thr in grid_us]

    return {
        "presynaptic_cell_level_no_pseudoreplication": {
            "PTC_cells_n": int(len(ptc)),
            "PTC_valid_cells_n": int(ptc["med_ax"].notna().sum()),
            "PTC_cell_med_sd_ax_us": round(float(ptc["med_ax"].median() * 1000.0), 2),
            "PTC_cell_med_sd_tot_us": round(float(ptc["med_tot"].median() * 1000.0), 2),
            "DTC_cells_n": int(len(dtc)),
            "DTC_valid_cells_n": int(dtc["med_ax"].notna().sum()),
            "DTC_cell_med_sd_ax_us": round(float(dtc["med_ax"].median() * 1000.0), 2),
            "DTC_cell_med_sd_tot_us": round(float(dtc["med_tot"].median() * 1000.0), 2),
            "EXC_cells_n": int(len(exc)),
            "EXC_valid_ax_cells_n": int(exc["med_ax"].notna().sum()),
            "EXC_valid_tot_cells_n": int(exc["med_tot"].notna().sum()),
            "EXC_cell_med_sd_ax_us": round(float(exc["med_ax"].median() * 1000.0), 2),
            "EXC_cell_med_sd_tot_us": round(float(exc["med_tot"].median() * 1000.0), 2),
            "p_mannwhitney_presyn_cell_PTC_vs_DTC_ax": p_ax_pd,
            "p_mannwhitney_presyn_cell_PTC_vs_EXC_ax": p_ax_pe,
            "p_mannwhitney_presyn_cell_PTC_vs_DTC_tot": p_tot_pd,
            "p_mannwhitney_presyn_cell_PTC_vs_EXC_tot": p_tot_pe,
        },
        "cdf_grid_us": grid_us,
        "cdfs": cdfs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsample-input", default="", help="Path to CSV subsample fixture")
    ap.add_argument("--full-data-dir", default="", help="Path to /var/tmp/microns_2p_lab/data")
    ap.add_argument("--output", default="", help="Optional JSON output path")
    args = ap.parse_args()

    if args.subsample_input:
        df = pd.read_csv(args.subsample_input)
        res = evaluate_microns_3d_table(df)
    elif args.full_data_dir:
        dpath = Path(args.full_data_dir)
        nodes = pd.read_parquet(dpath / "nodes_v_all.parquet", columns=["node_idx", "synapse_class", "mtype"])
        syn = pd.read_parquet(
            dpath / "synapses_3d_all.parquet",
            columns=["syn_id", "u_idx", "v_idx", "has_3d", "L_axon_um", "I_axon", "r_path_axon_um", "L_dend_um", "I_dend"],
        )
        syn = syn[syn["has_3d"] == True].copy()
        u_sclass = nodes.set_index("node_idx")["synapse_class"].to_dict()
        u_mtype = nodes.set_index("node_idx")["mtype"].to_dict()
        syn["v_sclass"] = syn["v_idx"].map(u_sclass)
        sub_exc = syn[syn["v_sclass"] == "EXC"].copy()
        sub_exc["u_sclass"] = sub_exc["u_idx"].map(u_sclass)
        sub_exc["u_mtype"] = sub_exc["u_idx"].map(u_mtype)
        res = evaluate_microns_3d_table(sub_exc)
    else:
        raise SystemExit("Provide either --subsample-input or --full-data-dir")

    if args.output:
        Path(args.output).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
