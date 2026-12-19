#!/usr/bin/env python3
"""Verify all 18 Allen source CSVs (SHA-256 + provenance) and compute P18 v2.1 audit metrics.

Recomputes from raw local Allen tables in --data-dir and --cut-dir:
  1. SHA-256 parity of all 10 files from papers/paper3_v3/data_sources.json and
     all 8 files from papers/paper3_v4/data_sources_v2.json -> writes data_sources_v2_1.json
  2. Exact specimen_id == cell_id join between exc2026_human_ephys.csv and exc2026_human_meta.csv:
     - agreement rate of subclass_label_Hierarchical and cluster_label_Hierarchical
     - exact mapping of all 224 total and 162 measured human cross-species L5 IT cells
       to authoritative human hierarchical subclasses and L5 IT_1..7 clusters
  3. Acute slice vs organotypic culture stratification (cross_paradigm) for human & macaque L5 IT
     (reporting BOTH mean of donor means AND mean of donor medians, plus 20,000 donor bootstrap CIs)
  4. Z_cut depth regression stratified by acute vs organotypic paradigm in the reconstructed
     human excitatory cohort (joining paradigm from exc2026_human_meta.csv, QR CR1 SEs)
  5. Check whether source/pipeline (IVSCC/HCT) metadata exists for cross-species L5 cells
  6. Pre-sag Rin,peak = Rin / (1 - sag) sensitivity check on human vs macaque L5 IT (if sag present)

Outputs data_sources_v2_1.json, v2_1_audit.json, and numbers_v2_1.tex in the same directory.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
N_BOOT = 20000
SEED = 20261220


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def qr_cluster_cr1(y: np.ndarray, X: np.ndarray, cluster_ids: np.ndarray):
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    N, K = X.shape
    Q, R = np.linalg.qr(X, mode="reduced")
    beta = np.linalg.solve(R, Q.T @ y)
    res = y - X @ beta
    _, inv = np.unique(np.asarray(cluster_ids, dtype=str), return_inverse=True)
    G = int(inv.max()) + 1
    scores = np.zeros((G, K), dtype=np.float64)
    np.add.at(scores, inv, X * res[:, None])
    R_inv = np.linalg.solve(R, np.eye(K))
    scale = (G / (G - 1.0)) * ((N - 1.0) / (N - K))
    xtx_inv = R_inv @ R_inv.T
    vcov = scale * (xtx_inv @ (scores.T @ scores) @ xtx_inv)
    se = np.sqrt(np.maximum(0.0, np.diag(vcov)))
    t_vals = beta / np.maximum(se, 1e-15)
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=G - 1)
    return beta, se, p_vals, G


def donor_diff_boot(a: np.ndarray, b: np.ndarray, rng, n_boot=N_BOOT):
    diffs = np.empty(n_boot, dtype=np.float64)
    na, nb = a.size, b.size
    chunk = 2000
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        ia = rng.integers(0, na, size=(m, na))
        ib = rng.integers(0, nb, size=(m, nb))
        diffs[s:s + m] = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/var/tmp/frontier_pilot_wave10_data"))
    ap.add_argument("--cut-dir", type=Path, default=Path("/var/tmp/paper8_patchseq_morpho_cache"))
    args = ap.parse_args()

    # 1. Verify all 18 Allen source files
    v1_src = json.loads((REPO / "papers" / "paper3_v3" / "data_sources.json").read_text(encoding="utf-8"))
    v2_src = json.loads((REPO / "papers" / "paper3_v4" / "data_sources_v2.json").read_text(encoding="utf-8"))["files"]
    all_entries = {}
    verified_date = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")

    for src_group, entries in (("v1", v1_src), ("v2", v2_src)):
        for fname, info in entries.items():
            p = (args.cut_dir / fname) if fname.startswith("cut_depth_") else (args.data_dir / fname)
            if not p.is_file():
                raise FileNotFoundError(f"Missing Allen source file: {p}")
            actual = sha256_file(p)
            exp = info["sha256"]
            if actual != exp:
                raise ValueError(f"SHA-256 mismatch for {fname}: got {actual}, expected {exp}")
            mtime_date = dt.datetime.fromtimestamp(p.stat().st_mtime, tz=dt.timezone.utc).strftime("%Y-%m-%d")
            all_entries[fname] = {
                "group": src_group,
                "url": info["url"],
                "sha256": actual,
                "size_bytes": int(p.stat().st_size),
                "local_acquired_date": mtime_date,
                "sha256_reverified_date": verified_date,
                "verified_match": True,
            }

    ds_v21 = {
        "note": (
            "Consolidated provenance for all 18 public Allen Institute source files used in Paper 3 "
            "(version 2.1). All SHA-256 digests match the pinned upstream snapshots in "
            "papers/paper3_v3/data_sources.json and papers/paper3_v4/data_sources_v2.json. "
            "No cell-level source tables are redistributed."
        ),
        "total_files": len(all_entries),
        "all_verified": all(v["verified_match"] for v in all_entries.values()),
        "files": all_entries,
    }
    (HERE / "data_sources_v2_1.json").write_text(json.dumps(ds_v21, indent=2) + "\n", encoding="utf-8")

    # 2. Subclass & cluster label join audit (Section 3.4 erratum)
    ep = pd.read_csv(args.data_dir / "exc2026_human_ephys.csv")
    mt = pd.read_csv(args.data_dir / "exc2026_human_meta.csv", low_memory=False)
    cs = pd.read_csv(args.data_dir / "exc2026_cross_species_ephys.csv")
    mac = pd.read_csv(args.data_dir / "exc2026_macaque_ephys.csv")
    mse = pd.read_csv(args.data_dir / "exc2026_mouse_ephys.csv")

    j = ep.merge(
        mt[["cell_id", "subclass_label_Hierarchical", "cluster_label_Hierarchical", "paradigm", "donor_name", "source"]],
        left_on="specimen_id", right_on="cell_id", how="inner", suffixes=("_ephys", "_meta"),
    )
    n_join = int(len(j))
    sub_agree = int((j["subclass_label_Hierarchical_ephys"] == j["subclass_label_Hierarchical_meta"]).sum())
    clu_agree = int((j["cluster_label_Hierarchical_ephys"] == j["cluster_label_Hierarchical_meta"]).sum())

    # Cross-species human L5 IT
    l5_all = cs[cs["cross_subclass"] == "L5 IT"].copy()
    l5_meas = l5_all[l5_all["combined_input_resistance_SS"].notna()].copy()

    def map_l5(df):
        m = df.merge(
            mt[["cell_id", "subclass_label_Hierarchical", "cluster_label_Hierarchical", "paradigm", "donor_name", "source"]],
            left_on="specimen_id", right_on="cell_id", how="left",
        )
        m_ep = df.merge(
            ep[["specimen_id", "subclass_label_Hierarchical", "cluster_label_Hierarchical"]],
            on="specimen_id", how="left",
        )
        return m, m_ep

    l5_all_m, l5_all_ep = map_l5(l5_all)
    l5_meas_m, l5_meas_ep = map_l5(l5_meas)

    meas_sub_counts = {str(k): int(v) for k, v in l5_meas_m["subclass_label_Hierarchical"].value_counts(dropna=False).items()}
    meas_clu_counts = {str(k): int(v) for k, v in sorted(l5_meas_m["cluster_label_Hierarchical"].value_counts(dropna=False).items())}
    all_sub_counts = {str(k): int(v) for k, v in l5_all_m["subclass_label_Hierarchical"].value_counts(dropna=False).items()}
    all_clu_counts = {str(k): int(v) for k, v in sorted(l5_all_m["cluster_label_Hierarchical"].value_counts(dropna=False).items())}

    # Misaligned feature-export cluster labels on the 162 measured L5 IT cells (for transparent erratum note)
    ep_misaligned_l5it = int(l5_meas_ep["cluster_label_Hierarchical"].astype(str).str.startswith("L5 IT").sum())
    ep_misaligned_top = {
        str(k): int(v)
        for k, v in l5_meas_ep["subclass_label_Hierarchical"].value_counts(dropna=False).items()
    }
    ep_misaligned_clu_prefix = {
        str(k): int(v)
        for k, v in l5_meas_ep["cluster_label_Hierarchical"].astype(str).str.split("_").str[0].value_counts().items()
    }

    # Check source column (IVSCC vs HCT etc.)
    hum_source_counts = {str(k): int(v) for k, v in l5_meas_m["source"].value_counts(dropna=False).items()}
    hum_paradigm_meta_counts = {str(k): int(v) for k, v in l5_meas_m["paradigm"].value_counts(dropna=False).items()}
    hum_paradigm_cs_counts = {str(k): int(v) for k, v in l5_meas["cross_paradigm"].value_counts(dropna=False).items()}
    mac_l5_meas = mac[(mac["cross_subclass"] == "L5 IT") & mac["combined_input_resistance_SS"].notna()].copy()
    mac_paradigm_counts = {str(k): int(v) for k, v in mac_l5_meas["cross_paradigm"].value_counts(dropna=False).items()}
    mse_l5_meas = mse[(mse["cross_subclass"] == "L5 IT") & mse["combined_input_resistance_SS"].notna()].copy()
    mse_paradigm_counts = {str(k): int(v) for k, v in mse_l5_meas["cross_paradigm"].value_counts(dropna=False).items()}

    # 3. Acute vs culture stratification for human & macaque L5 IT
    rng = np.random.default_rng(SEED)
    l5_meas["donor"] = l5_meas["cell_specimen_name"].str.upper().str.split(".").str[:3].str.join(".")
    mac_l5_meas["donor"] = mac_l5_meas["cell_specimen_name"].str.upper().str.split(".").str[:3].str.join(".")

    paradigm_stats = {}
    for sp, df in (("human", l5_meas), ("macaque", mac_l5_meas)):
        paradigm_stats[sp] = {}
        for par in sorted(df["cross_paradigm"].dropna().unique()):
            sub = df[df["cross_paradigm"] == par]
            dm_mean = sub.groupby("donor")["combined_input_resistance_SS"].mean()
            dm_med = sub.groupby("donor")["combined_input_resistance_SS"].median()
            paradigm_stats[sp][str(par)] = {
                "cells": int(len(sub)),
                "donors": int(dm_mean.size),
                "mean_of_donor_means": float(dm_mean.mean()),
                "mean_of_donor_medians": float(dm_med.mean()),
                "cell_mean": float(sub["combined_input_resistance_SS"].mean()),
                "cell_median": float(sub["combined_input_resistance_SS"].median()),
            }

    # Acute human vs acute macaque (primary: mean of donor means; sensitivity: mean of donor medians)
    h_ac_mean = l5_meas[l5_meas["cross_paradigm"] == "acute"].groupby("donor")["combined_input_resistance_SS"].mean()
    m_ac_mean = mac_l5_meas[mac_l5_meas["cross_paradigm"] == "acute"].groupby("donor")["combined_input_resistance_SS"].mean()
    h_ac_med = l5_meas[l5_meas["cross_paradigm"] == "acute"].groupby("donor")["combined_input_resistance_SS"].median()
    m_ac_med = mac_l5_meas[mac_l5_meas["cross_paradigm"] == "acute"].groupby("donor")["combined_input_resistance_SS"].median()

    ac_diff_mean = float(h_ac_mean.mean() - m_ac_mean.mean())
    ac_ci_mean = donor_diff_boot(h_ac_mean.to_numpy(), m_ac_mean.to_numpy(), rng)
    ac_p_mean = float(stats.mannwhitneyu(h_ac_mean, m_ac_mean, alternative="two-sided").pvalue)

    ac_diff_med = float(h_ac_med.mean() - m_ac_med.mean())
    ac_ci_med = donor_diff_boot(h_ac_med.to_numpy(), m_ac_med.to_numpy(), rng)
    ac_p_med = float(stats.mannwhitneyu(h_ac_med, m_ac_med, alternative="two-sided").pvalue)

    # Human acute vs human culture
    h_cu_mean = l5_meas[l5_meas["cross_paradigm"] == "culture"].groupby("donor")["combined_input_resistance_SS"].mean()
    h_cu_med = l5_meas[l5_meas["cross_paradigm"] == "culture"].groupby("donor")["combined_input_resistance_SS"].median()
    h_ac_cu_p_mean = float(stats.mannwhitneyu(h_ac_mean, h_cu_mean, alternative="two-sided").pvalue)
    h_ac_cu_p_med = float(stats.mannwhitneyu(h_ac_med, h_cu_med, alternative="two-sided").pvalue)

    # 4. Z_cut depth regression stratified by paradigm (acute vs culture) in reconstructed human cohort
    dd = pd.read_csv(args.data_dir / "exc2026_human_dendrite.csv")
    cd = pd.read_csv(args.cut_dir / "cut_depth_human.csv")[["specimen_id", "cell_depth"]]
    for d, c in ((ep, "specimen_id"), (mt, "cell_id"), (dd, "specimen_id"), (cd, "specimen_id")):
        d["sid"] = pd.to_numeric(d[c], errors="coerce").astype("Int64")
    df_z = (
        ep.dropna(subset=["sid"])
        .merge(mt.dropna(subset=["sid"]).drop_duplicates("sid")[["sid", "donor_name", "cell_specimen_name", "paradigm"]], on="sid", how="left")
        .merge(dd.dropna(subset=["sid"]).drop_duplicates("sid"), on="sid", how="inner")
        .merge(cd.dropna(subset=["sid"]).drop_duplicates("sid"), on="sid", how="inner")
    )
    donors = df_z["donor_name"].fillna("").astype(str).tolist()
    specs = df_z["cell_specimen_name"].fillna("UNK").astype(str).tolist()
    df_z["donor"] = [d if d != "" else ".".join(s.upper().split(".")[:3]) for d, s in zip(donors, specs)]
    df_z["rin"] = pd.to_numeric(df_z["combined_input_resistance_SS"], errors="coerce")
    df_z["a3d"] = (
        pd.to_numeric(df_z["soma_surface_area"], errors="coerce").fillna(0.0)
        + pd.to_numeric(df_z["basal_dendrite_total_surface_area"], errors="coerce")
        + pd.to_numeric(df_z["apical_dendrite_total_surface_area"], errors="coerce")
    )
    df_z["zcut"] = pd.to_numeric(df_z["cell_depth"], errors="coerce")
    h1r = df_z.dropna(subset=["a3d", "rin", "zcut", "subclass_label_Hierarchical", "donor", "paradigm"]).copy()
    h1r = h1r[(h1r["a3d"] > 0) & (h1r["rin"] > 0) & (h1r["zcut"] > 0)]

    zcut_by_paradigm = {}
    for par in sorted(h1r["paradigm"].unique()):
        sub = h1r[h1r["paradigm"] == par].copy()
        d_sub = pd.get_dummies(sub["subclass_label_Hierarchical"], drop_first=True, dtype=float)
        # Drop any constant dummy column
        d_sub = d_sub.loc[:, d_sub.nunique() > 1].to_numpy()
        X = np.column_stack([np.ones(len(sub)), sub["zcut"].to_numpy() / 100.0] + ([d_sub] if d_sub.size else []))
        b_a, se_a, p_a, g = qr_cluster_cr1(np.log2(sub["a3d"].to_numpy()), X, sub["donor"].to_numpy())
        b_r, se_r, p_r, _ = qr_cluster_cr1(np.log2(sub["rin"].to_numpy()), X, sub["donor"].to_numpy())
        b_p, se_p, p_p, _ = qr_cluster_cr1(np.log2((sub["rin"] * sub["a3d"]).to_numpy()), X, sub["donor"].to_numpy())
        zcut_by_paradigm[str(par)] = {
            "cells": int(len(sub)),
            "donors": int(g),
            "area_beta": float(b_a[1]),
            "area_se": float(se_a[1]),
            "area_p": float(p_a[1]),
            "rin_beta": float(b_r[1]),
            "rin_se": float(se_r[1]),
            "rin_p": float(p_r[1]),
            "ra_beta": float(b_p[1]),
            "ra_se": float(se_p[1]),
            "ra_p": float(p_p[1]),
        }

    # 5. Pre-sag Rin,peak = Rin / (1 - sag) sensitivity on human vs macaque L5 IT
    sag_sens = {}
    for label, df in (("all_L5IT", (l5_meas, mac_l5_meas)), ("acute_L5IT", (l5_meas[l5_meas["cross_paradigm"] == "acute"], mac_l5_meas[mac_l5_meas["cross_paradigm"] == "acute"]))):
        hh, mm = df
        hh = hh.dropna(subset=["combined_sag"]).copy()
        mm = mm.dropna(subset=["combined_sag"]).copy()
        hh = hh[(hh["combined_sag"] >= 0) & (hh["combined_sag"] < 0.9)]
        mm = mm[(mm["combined_sag"] >= 0) & (mm["combined_sag"] < 0.9)]
        hh["rin_peak"] = hh["combined_input_resistance_SS"] / (1.0 - hh["combined_sag"])
        mm["rin_peak"] = mm["combined_input_resistance_SS"] / (1.0 - mm["combined_sag"])
        hd_ss = hh.groupby("donor")["combined_input_resistance_SS"].mean()
        md_ss = mm.groupby("donor")["combined_input_resistance_SS"].mean()
        hd_pk = hh.groupby("donor")["rin_peak"].mean()
        md_pk = mm.groupby("donor")["rin_peak"].mean()
        sag_sens[label] = {
            "human_cells": int(len(hh)),
            "human_donors": int(hd_pk.size),
            "macaque_cells": int(len(mm)),
            "macaque_donors": int(md_pk.size),
            "human_rin_ss_dm": float(hd_ss.mean()),
            "macaque_rin_ss_dm": float(md_ss.mean()),
            "human_rin_peak_dm": float(hd_pk.mean()),
            "macaque_rin_peak_dm": float(md_pk.mean()),
            "diff_ss": float(hd_ss.mean() - md_ss.mean()),
            "diff_peak": float(hd_pk.mean() - md_pk.mean()),
            "p_peak_mw": float(stats.mannwhitneyu(hd_pk, md_pk, alternative="two-sided").pvalue),
        }

    # Check source (IVSCC vs HCT) in human L5 IT acute/culture
    h_source_cross = {}
    for (src, par), g in l5_meas_m.groupby(["source", "cross_paradigm"], dropna=False):
        dm = g.assign(donor=g["cell_specimen_name"].str.upper().str.split(".").str[:3].str.join(".")).groupby("donor")["combined_input_resistance_SS"].mean()
        h_source_cross[f"{src}|{par}"] = {
            "cells": int(len(g)),
            "donors": int(dm.size),
            "mean_of_donor_means": float(dm.mean()),
        }

    audit = {
        "version": "2.1",
        "seed": SEED,
        "n_boot": N_BOOT,
        "allen_files_verified": len(all_entries),
        "ephys_meta_join_audit": {
            "joined_cells": n_join,
            "subclass_agree_count": sub_agree,
            "subclass_agree_frac": float(sub_agree / n_join),
            "cluster_agree_count": clu_agree,
            "cluster_agree_frac": float(clu_agree / n_join),
        },
        "human_l5_it_authoritative_mapping": {
            "measured_total": int(len(l5_meas)),
            "measured_subclass_counts": meas_sub_counts,
            "measured_cluster_counts": meas_clu_counts,
            "all_total": int(len(l5_all)),
            "all_subclass_counts": all_sub_counts,
            "all_cluster_counts": all_clu_counts,
            "misaligned_ephys_export_cluster_l5it_count": ep_misaligned_l5it,
            "misaligned_ephys_export_cluster_prefixes": ep_misaligned_clu_prefix,
            "misaligned_ephys_export_subclass_counts": ep_misaligned_top,
        },
        "paradigm_counts_measured_l5it": {
            "human_cs": hum_paradigm_cs_counts,
            "human_meta": hum_paradigm_meta_counts,
            "human_source": hum_source_counts,
            "macaque_cs": mac_paradigm_counts,
            "mouse_cs": mse_paradigm_counts,
        },
        "human_source_by_paradigm_l5it": h_source_cross,
        "l5_it_rin_by_paradigm": paradigm_stats,
        "acute_human_vs_macaque_l5it": {
            "diff_donor_means": ac_diff_mean,
            "ci_95_donor_means": list(ac_ci_mean),
            "p_mw_donor_means": ac_p_mean,
            "diff_donor_medians": ac_diff_med,
            "ci_95_donor_medians": list(ac_ci_med),
            "p_mw_donor_medians": ac_p_med,
            "human_acute_vs_culture_p_donor_means": h_ac_cu_p_mean,
            "human_acute_vs_culture_p_donor_medians": h_ac_cu_p_med,
        },
        "zcut_by_paradigm_reconstructed_human": zcut_by_paradigm,
        "sag_peak_sensitivity_l5it": sag_sens,
    }
    (HERE / "v2_1_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    # Write numbers_v2_1.tex
    h_ac = paradigm_stats["human"]["acute"]
    h_cu = paradigm_stats["human"]["culture"]
    m_ac = paradigm_stats["macaque"]["acute"]
    lines = ["% Auto-generated by compute_v2_1_audit.py (seed 20261220, 20000 resamples)"]
    def macdef(k, v):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")

    macdef("vTwoOneJoinN", f"{n_join:,}")
    macdef("vTwoOneSubAgree", f"{sub_agree:,}")
    macdef("vTwoOneCluAgreePct", f"{100.0 * clu_agree / n_join:.2f}")
    macdef("vTwoOneMeasN", f"{len(l5_meas)}")
    macdef("vTwoOneAllN", f"{len(l5_all)}")
    macdef("vTwoOneMeasLFiveIT", f"{meas_sub_counts.get('L5 IT', 0)}")
    macdef("vTwoOneAllLFiveIT", f"{all_sub_counts.get('L5 IT', 0)}")
    macdef("vTwoOneMisalignedLFiveIT", f"{ep_misaligned_l5it}")
    macdef("vTwoOneHumAcuteCells", f"{h_ac['cells']}")
    macdef("vTwoOneHumAcuteDonors", f"{h_ac['donors']}")
    macdef("vTwoOneHumAcuteDM", f"{h_ac['mean_of_donor_means']:.1f}")
    macdef("vTwoOneHumAcuteDMed", f"{h_ac['mean_of_donor_medians']:.1f}")
    macdef("vTwoOneHumCultCells", f"{h_cu['cells']}")
    macdef("vTwoOneHumCultDonors", f"{h_cu['donors']}")
    macdef("vTwoOneHumCultDM", f"{h_cu['mean_of_donor_means']:.1f}")
    macdef("vTwoOneHumCultDMed", f"{h_cu['mean_of_donor_medians']:.1f}")
    macdef("vTwoOneMacAcuteCells", f"{m_ac['cells']}")
    macdef("vTwoOneMacAcuteDonors", f"{m_ac['donors']}")
    macdef("vTwoOneMacAcuteDM", f"{m_ac['mean_of_donor_means']:.1f}")
    macdef("vTwoOneMacAcuteDMed", f"{m_ac['mean_of_donor_medians']:.1f}")
    macdef("vTwoOneAcDiffDM", f"{ac_diff_mean:.1f}")
    macdef("vTwoOneAcPDM", f"{ac_p_mean:.4f}")
    macdef("vTwoOneAcDiffDMed", f"{ac_diff_med:.1f}")
    macdef("vTwoOneAcPDMed", f"{ac_p_med:.4f}")
    def fmt_sci(x):
        m, e = f"{x:.2e}".split("e")
        return f"{m}\\times 10^{{{int(e)}}}"
    macdef("vTwoOneHAcCuPDM", fmt_sci(h_ac_cu_p_mean))
    if "acute" in zcut_by_paradigm:
        za = zcut_by_paradigm["acute"]
        macdef("vTwoOneZAcN", f"{za['cells']}")
        macdef("vTwoOneZAcD", f"{za['donors']}")
        macdef("vTwoOneZAcArea", f"{za['area_beta']:+.3f}")
        macdef("vTwoOneZAcAreaP", f"{za['area_p']:.4f}")
        macdef("vTwoOneZAcRin", f"{za['rin_beta']:+.3f}")
        macdef("vTwoOneZAcRinP", f"{za['rin_p']:.4f}")
    if "culture" in zcut_by_paradigm:
        zc = zcut_by_paradigm["culture"]
        macdef("vTwoOneZCuN", f"{zc['cells']}")
        macdef("vTwoOneZCuD", f"{zc['donors']}")
        macdef("vTwoOneZCuArea", f"{zc['area_beta']:+.3f}")
        macdef("vTwoOneZCuAreaP", f"{zc['area_p']:.2f}")
        macdef("vTwoOneZCuRin", f"{zc['rin_beta']:+.3f}")
        macdef("vTwoOneZCuRinP", f"{zc['rin_p']:.2f}")
    (HERE / "numbers_v2_1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
