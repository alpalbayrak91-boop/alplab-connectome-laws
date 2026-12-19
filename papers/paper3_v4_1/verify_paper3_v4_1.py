#!/usr/bin/env python3
"""Independent recomputation of the number macros of Paper 3 (version 2).

Recomputes the deterministic macros in numbers.tex (counts, means, ratios, regression slopes)
directly from the primary CSV tables, using QR-decomposition OLS and its own cluster-robust
variance code (no code shared with the analysis pipeline or with review/reanalysis.py).
Bootstrap intervals are not recomputed here (they come from review/reanalysis.py).
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent


def parse_numbers_tex(path: Path) -> dict[str, str]:
    out = {}
    pfx = chr(92) + "newcommand{" + chr(92)
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith(pfx) and s.endswith("}") and "}{" in s:
            k, v = s[len(pfx):-1].split("}{", 1)
            out[k] = v
    return out


def qr_cluster_cr1(y: np.ndarray, X: np.ndarray, cluster_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    N, K = X.shape
    Q, R = np.linalg.qr(X, mode="reduced")
    beta = np.linalg.solve(R, Q.T @ y)
    res = y - X @ beta
    r2 = 1.0 - float(np.dot(res, res) / np.dot(y - y.mean(), y - y.mean()))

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
    return beta, se, p_vals, r2, G


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/var/tmp/frontier_pilot_wave10_data"))
    ap.add_argument("--cut-dir", type=Path, default=Path("/var/tmp/paper8_patchseq_morpho_cache"))
    args = ap.parse_args()

    macros = parse_numbers_tex(HERE / "numbers.tex")
    if (HERE / "numbers_v2_1.tex").is_file():
        macros.update(parse_numbers_tex(HERE / "numbers_v2_1.tex"))

    # 1. Dalley et al. 2026 all-layer human triple-matched cohort
    ep = pd.read_csv(args.data_dir / "exc2026_human_ephys.csv")
    mt = pd.read_csv(args.data_dir / "exc2026_human_meta.csv")[["cell_id", "donor_name", "cell_specimen_name"]]
    dd = pd.read_csv(args.data_dir / "exc2026_human_dendrite.csv")
    cd = pd.read_csv(args.cut_dir / "cut_depth_human.csv")[["specimen_id", "cell_depth"]]
    for d, c in [(ep, "specimen_id"), (mt, "cell_id"), (dd, "specimen_id"), (cd, "specimen_id")]:
        d["sid"] = pd.to_numeric(d[c], errors="coerce").astype("Int64")
    df = (
        ep.dropna(subset=["sid"])
        .merge(mt.dropna(subset=["sid"]).drop_duplicates("sid"), on="sid", how="left")
        .merge(dd.dropna(subset=["sid"]).drop_duplicates("sid"), on="sid", how="inner")
        .merge(cd.dropna(subset=["sid"]).drop_duplicates("sid"), on="sid", how="inner")
    )
    donors = df["donor_name"].fillna("").astype(str).tolist()
    specs = df["cell_specimen_name"].fillna("UNK").astype(str).tolist()
    df["donor"] = [d if d != "" else ".".join(s.upper().split(".")[:3]) for d, s in zip(donors, specs)]
    df["rin"] = pd.to_numeric(df["combined_input_resistance_SS"], errors="coerce")
    df["a_soma"] = pd.to_numeric(df["soma_surface_area"], errors="coerce").fillna(0.0)
    df["a_bas"] = pd.to_numeric(df["basal_dendrite_total_surface_area"], errors="coerce")
    df["a_api"] = pd.to_numeric(df["apical_dendrite_total_surface_area"], errors="coerce")
    df["a3d"] = df["a_soma"] + df["a_bas"] + df["a_api"]
    df["aperi"] = df["a_soma"] + df["a_bas"]
    df["zcut"] = pd.to_numeric(df["cell_depth"], errors="coerce")
    df["sag"] = pd.to_numeric(df["combined_sag"], errors="coerce")

    h1 = df.dropna(subset=["a3d", "zcut", "subclass_label_Hierarchical", "donor"]).copy()
    h1 = h1[(h1["a3d"] > 0) & (h1["zcut"] > 0)]
    d_h1 = pd.get_dummies(h1["subclass_label_Hierarchical"], drop_first=True, dtype=float).to_numpy()
    b_za, _, _, _, g_h1 = qr_cluster_cr1(np.log2(h1["a3d"].to_numpy()), np.column_stack([np.ones(len(h1)), h1["zcut"].to_numpy() / 100.0, d_h1]), h1["donor"].to_numpy())

    h1r = h1.dropna(subset=["rin"])
    h1r = h1r[h1r["rin"] > 0]
    d_h1r = pd.get_dummies(h1r["subclass_label_Hierarchical"], drop_first=True, dtype=float).to_numpy()
    b_zr, _, _, _, _ = qr_cluster_cr1(np.log2(h1r["rin"].to_numpy()), np.column_stack([np.ones(len(h1r)), h1r["zcut"].to_numpy() / 100.0, d_h1r]), h1r["donor"].to_numpy())

    h2 = df.dropna(subset=["rin", "a3d", "aperi", "a_api", "donor", "subclass_label_Hierarchical"]).copy()
    h2 = h2[(h2["rin"] > 0) & (h2["a3d"] > 0) & (h2["a_api"] > 0)]
    b_biv, _, _, r2_biv, _ = qr_cluster_cr1(np.log2(h2["rin"].to_numpy()), np.column_stack([np.ones(len(h2)), np.log2(h2["a3d"].to_numpy())]), h2["donor"].to_numpy())
    d_h2 = pd.get_dummies(h2["subclass_label_Hierarchical"], drop_first=True, dtype=float).to_numpy()
    b_win, _, _, _, _ = qr_cluster_cr1(np.log2(h2["rin"].to_numpy()), np.column_stack([np.ones(len(h2)), np.log2(h2["a3d"].to_numpy()), d_h2]), h2["donor"].to_numpy())
    b_cmp, _, _, _, _ = qr_cluster_cr1(np.log2(h2["rin"].to_numpy()), np.column_stack([np.ones(len(h2)), np.log2(h2["aperi"].to_numpy()), np.log2(h2["a_api"].to_numpy())]), h2["donor"].to_numpy())

    # product R_in*A_3D on depth (within subclass) and reverse regression of log2 A on log2 R_in
    b_zp, _, _, _, _ = qr_cluster_cr1(np.log2((h1r["rin"] * h1r["a3d"]).to_numpy()), np.column_stack([np.ones(len(h1r)), h1r["zcut"].to_numpy() / 100.0, d_h1r]), h1r["donor"].to_numpy())
    b_rev, _, _, _, _ = qr_cluster_cr1(np.log2(h2["a3d"].to_numpy()), np.column_stack([np.ones(len(h2)), np.log2(h2["rin"].to_numpy())]), h2["donor"].to_numpy())
    b_revw, _, _, _, _ = qr_cluster_cr1(np.log2(h2["a3d"].to_numpy()), np.column_stack([np.ones(len(h2)), np.log2(h2["rin"].to_numpy()), d_h2]), h2["donor"].to_numpy())

    # 2. Berg et al. 2021 Human vs Mouse L2/3 IT
    bep = pd.read_csv(args.data_dir / "berg2021_human_mouse_ephys.csv")
    bhm = pd.read_csv(args.data_dir / "berg2021_human_L23_raw.csv")
    bmm = pd.read_csv(args.data_dir / "berg2021_mouse_L23_raw.csv")
    pmh = pd.read_csv(args.data_dir / "patchseq_meta_human_berg2021.csv")[["cell_specimen_id", "donor_id"]]
    pmm = pd.read_csv(args.data_dir / "patchseq_meta_mouse_gouwens2020.csv")
    mdcol = "donor_id" if "donor_id" in pmm.columns else "donor_name"
    for d, c in [(bep, "specimen_id"), (bhm, "specimen_id"), (bmm, "specimen_id"), (pmh, "cell_specimen_id"), (pmm, "cell_specimen_id")]:
        d["sid"] = pd.to_numeric(d[c], errors="coerce").astype("Int64")
    bh = bep.dropna(subset=["sid"]).merge(bhm.dropna(subset=["sid"]).drop_duplicates("sid"), on="sid").merge(pmh.dropna(subset=["sid"]).drop_duplicates("sid"), on="sid")
    bh["sp"] = "H"; bh["dn"] = "H_" + bh["donor_id"].astype(str)
    bm = bep.dropna(subset=["sid"]).merge(bmm.dropna(subset=["sid"]).drop_duplicates("sid"), on="sid").merge(pmm.dropna(subset=["sid"])[["sid", mdcol]].drop_duplicates("sid").rename(columns={mdcol: "donor_id"}), on="sid")
    bm["sp"] = "M"; bm["dn"] = "M_" + bm["donor_id"].astype(str)
    bg = pd.concat([bh, bm], ignore_index=True)
    bg["rin"] = pd.to_numeric(bg["input_resistance"], errors="coerce")
    bg["tau"] = pd.to_numeric(bg["tau"], errors="coerce") * 1000.0
    bg["a3d"] = (
        pd.to_numeric(bg["basal_dendrite_soma_surface_none"], errors="coerce").fillna(0.0)
        + pd.to_numeric(bg["basal_dendrite_total_surface_none"], errors="coerce")
        + pd.to_numeric(bg["apical_dendrite_total_surface_none"], errors="coerce")
    )
    bg = bg.dropna(subset=["rin", "tau", "a3d", "dn"])
    bg = bg[(bg["rin"] > 0) & (bg["a3d"] > 0)].copy()
    bg["rm"] = bg["rin"] * bg["a3d"] * 1e-5
    bg["capp"] = 1000.0 * bg["tau"] / bg["rin"]
    bg_h = bg[bg["sp"] == "H"]; bg_m = bg[bg["sp"] == "M"]
    dh = bg_h.groupby("dn")[["a3d", "rin", "rm", "tau", "capp"]].mean()
    dm = bg_m.groupby("dn")[["a3d", "rin", "rm", "tau", "capp"]].mean()

    # 3. Dalley et al. 2026 3-species L5
    csh = pd.read_csv(args.data_dir / "exc2026_cross_species_ephys.csv")
    csmac = pd.read_csv(args.data_dir / "exc2026_macaque_ephys.csv")
    csms = pd.read_csv(args.data_dir / "exc2026_mouse_ephys.csv")
    csh["dn"] = ["H_" + ".".join(str(x).upper().split(".")[:3]) for x in csh["cell_specimen_name"]]
    csmac["dn"] = ["MAC_" + ".".join(str(x).upper().split(".")[:3]) for x in csmac["cell_specimen_name"]]
    csms["dn"] = ["MS_" + str(x).split(".")[0] for x in csms["cell_specimen_name"]]
    frames = []
    for sp_k, edf in [("human", csh), ("macaque", csmac), ("mouse", csms)]:
        ddf = pd.read_csv(args.data_dir / f"exc2026_{sp_k}_dendrite.csv")
        cdf_s = pd.read_csv(args.cut_dir / f"cut_depth_{sp_k}.csv")[["specimen_id", "cell_depth"]]
        for t in (edf, ddf, cdf_s):
            t["sid"] = pd.to_numeric(t["specimen_id"], errors="coerce").astype("Int64")
        m = edf.dropna(subset=["sid"]).merge(ddf.dropna(subset=["sid"]).drop_duplicates("sid"), on="sid", how="inner").merge(cdf_s.dropna(subset=["sid"]).drop_duplicates("sid"), on="sid", how="left")
        m = m.copy(); m["sp"] = sp_k
        frames.append(m)
    l5 = pd.concat(frames, ignore_index=True).copy()
    l5["rin"] = pd.to_numeric(l5["combined_input_resistance_SS"], errors="coerce")
    l5["a3d"] = (
        pd.to_numeric(l5["soma_surface_area"], errors="coerce").fillna(0.0)
        + pd.to_numeric(l5["basal_dendrite_total_surface_area"], errors="coerce")
        + pd.to_numeric(l5["apical_dendrite_total_surface_area"], errors="coerce")
    )
    l5["rm"] = l5["rin"] * l5["a3d"] * 1e-5
    l5["zcut"] = pd.to_numeric(l5["cell_depth"], errors="coerce")
    l5_it = l5[l5["cross_subclass"] == "L5 IT"].dropna(subset=["rin", "a3d"])
    l5_it_d = {s: l5_it[l5_it["sp"] == s].groupby("dn")[["rm", "a3d", "rin"]].mean().mean() for s in ["human", "macaque", "mouse"]}

    l5_mv = l5.dropna(subset=["rin", "a3d", "zcut", "cross_subclass", "dn"])
    l5_mv = l5_mv[(l5_mv["rin"] > 0) & (l5_mv["a3d"] > 0)]
    X_l5 = np.column_stack([
        np.ones(len(l5_mv)),
        (l5_mv["sp"] == "human").to_numpy(dtype=float),
        (l5_mv["sp"] == "mouse").to_numpy(dtype=float),
        (l5_mv["cross_subclass"] == "L5 IT").to_numpy(dtype=float),
        np.log2(l5_mv["a3d"].to_numpy()),
        l5_mv["zcut"].to_numpy() / 100.0,
    ])
    b_l5, _, p_l5, _, _ = qr_cluster_cr1(np.log2(l5_mv["rin"].to_numpy()), X_l5, l5_mv["dn"].to_numpy())

    # 5. Independent donor-level Paper 3 cross-species L5 checks
    p3_h = pd.read_csv(args.data_dir / "exc2026_cross_species_ephys.csv")
    p3_m = pd.read_csv(args.data_dir / "exc2026_macaque_ephys.csv")
    p3_s = pd.read_csv(args.data_dir / "exc2026_mouse_ephys.csv")
    p3_h["donor"] = p3_h["cell_specimen_name"].str.upper().str.split(".").str[:3].str.join(".")
    p3_m["donor"] = p3_m["cell_specimen_name"].str.upper().str.split(".").str[:3].str.join(".")
    p3_s["donor"] = p3_s["cell_specimen_name"].str.split(".").str[0]
    rin_col = "combined_input_resistance_SS"
    h_pool = p3_h.groupby("donor")[rin_col].mean().dropna()
    m_pool = p3_m.groupby("donor")[rin_col].mean().dropna()
    h_it = p3_h[p3_h["cross_subclass"] == "L5 IT"].groupby("donor")[rin_col].mean().dropna()
    m_it = p3_m[p3_m["cross_subclass"] == "L5 IT"].groupby("donor")[rin_col].mean().dropna()
    s_it = p3_s[p3_s["cross_subclass"] == "L5 IT"].groupby("donor")[rin_col].mean().dropna()
    checks = [
        ("pThreeHumCells", f"{len(p3_h)}", macros["pThreeHumCells"]),
        ("pThreeHumDonors", f"{p3_h['donor'].nunique()}", macros["pThreeHumDonors"]),
        ("pThreeMacCells", f"{len(p3_m)}", macros["pThreeMacCells"]),
        ("pThreeMacDonors", f"{p3_m['donor'].nunique()}", macros["pThreeMacDonors"]),
        ("pThreeMseCells", f"{len(p3_s)}", macros["pThreeMseCells"]),
        ("pThreeMseDonors", f"{p3_s['donor'].nunique()}", macros["pThreeMseDonors"]),
        ("pThreeHumITPct", f"{100.0 * (p3_h['cross_subclass'] == 'L5 IT').mean():.1f}", macros["pThreeHumITPct"]),
        ("pThreeMacITPct", f"{100.0 * (p3_m['cross_subclass'] == 'L5 IT').mean():.1f}", macros["pThreeMacITPct"]),
        ("pThreePoolHumRin", f"{h_pool.mean():.1f}", macros["pThreePoolHumRin"]),
        ("pThreePoolMacRin", f"{m_pool.mean():.1f}", macros["pThreePoolMacRin"]),
        ("pThreeITHumRin", f"{h_it.mean():.1f}", macros["pThreeITHumRin"]),
        ("pThreeITMacRin", f"{m_it.mean():.1f}", macros["pThreeITMacRin"]),
        ("pThreeITMseRin", f"{s_it.mean():.1f}", macros["pThreeITMseRin"]),
        ("pThreeITDiff", f"{h_it.mean() - m_it.mean():.1f}", macros["pThreeITDiff"]),

        ("hOneN", f"{len(h1)}", macros["hOneN"]),
        ("hOneDonors", f"{g_h1}", macros["hOneDonors"]),
        ("zCutAreaBeta", f"{b_za[1]:+.3f}", macros["zCutAreaBeta"]),
        ("zCutRinBeta", f"{b_zr[1]:+.3f}", macros["zCutRinBeta"]),
        ("cableBivBeta", f"{b_biv[1]:.3f}", macros["cableBivBeta"]),
        ("cableBivRsq", f"{r2_biv:.3f}", macros["cableBivRsq"]),
        ("cableWithinBeta", f"{b_win[1]:.3f}", macros["cableWithinBeta"]),
        ("hOneRinN", f"{len(h1r)}", macros["hOneRinN"]),
        ("zCutRABeta", f"{b_zp[1]:+.3f}", macros["zCutRABeta"]),
        ("cableN", f"{len(h2)}", macros["cableN"]),
        ("cableRevBeta", f"{1.0 / b_rev[1]:.2f}", macros["cableRevBeta"]),
        ("cableRevWithinBeta", f"{1.0 / b_revw[1]:.2f}", macros["cableRevWithinBeta"]),
        ("bergHumN", f"{len(bg_h)}", macros["bergHumN"]),
        ("bergHumD", f"{len(dh)}", macros["bergHumD"]),
        ("bergMseN", f"{len(bg_m)}", macros["bergMseN"]),
        ("bergMseD", f"{len(dm)}", macros["bergMseD"]),
        ("bergAreaRatio", f"{dh['a3d'].mean() / dm['a3d'].mean():.2f}", macros["bergAreaRatio"]),
        ("bergRinRatio", f"{dh['rin'].mean() / dm['rin'].mean():.2f}", macros["bergRinRatio"]),
        ("bergRmHum", f"{dh['rm'].mean():.2f}", macros["bergRmHum"]),
        ("bergRmMse", f"{dm['rm'].mean():.2f}", macros["bergRmMse"]),
        ("bergRmRatio", f"{dh['rm'].mean() / dm['rm'].mean():.2f}", macros["bergRmRatio"]),
        ("bergTauRatio", f"{dh['tau'].mean() / dm['tau'].mean():.2f}", macros["bergTauRatio"]),
        ("bergCappRatio", f"{dh['capp'].mean() / dm['capp'].mean():.2f}", macros["bergCappRatio"]),
        ("lFiveHumRm", f"{l5_it_d['human']['rm']:.2f}", macros["lFiveHumRm"]),
        ("lFiveMacRm", f"{l5_it_d['macaque']['rm']:.2f}", macros["lFiveMacRm"]),
        ("lFiveMseRm", f"{l5_it_d['mouse']['rm']:.2f}", macros["lFiveMseRm"]),
        ("lFiveHumArea", f"{l5_it_d['human']['a3d']:,.0f}", macros["lFiveHumArea"]),
        ("lFiveMacArea", f"{l5_it_d['macaque']['a3d']:,.0f}", macros["lFiveMacArea"]),
        ("lFiveHumRin", f"{l5_it_d['human']['rin']:.1f}", macros["lFiveHumRin"]),
        ("lFiveMacRin", f"{l5_it_d['macaque']['rin']:.1f}", macros["lFiveMacRin"]),
        ("lFiveRmHM", f"{l5_it_d['human']['rm'] / l5_it_d['macaque']['rm']:.2f}", macros["lFiveRmHM"]),
        ("lFiveRmHU", f"{l5_it_d['human']['rm'] / l5_it_d['mouse']['rm']:.2f}", macros["lFiveRmHU"]),
        ("lFiveRmMU", f"{l5_it_d['macaque']['rm'] / l5_it_d['mouse']['rm']:.2f}", macros["lFiveRmMU"]),
        ("lFiveAreaHM", f"{l5_it_d['human']['a3d'] / l5_it_d['macaque']['a3d']:.2f}", macros["lFiveAreaHM"]),
        ("lFiveMvN", f"{len(l5_mv)}", macros["lFiveMvN"]),
        ("lFiveHumMacAdjOct", f"{b_l5[1]:+.3f}", macros["lFiveHumMacAdjOct"]),
        ("lFiveHumMacAdjP", f"{p_l5[1]:.2f}", macros["lFiveHumMacAdjP"]),
    ]

    # 6. Version 2.1 checks: 18 Allen SHA-256 digests + Section 3.4 erratum + acute/culture + Z_cut
    ds21 = json.loads((HERE / "data_sources_v2_1.json").read_text(encoding="utf-8"))
    assert ds21["total_files"] == 18 and ds21["all_verified"] is True
    for fname, info in ds21["files"].items():
        fp = (args.cut_dir / fname) if fname.startswith("cut_depth_") else (args.data_dir / fname)
        h = hashlib.sha256()
        with fp.open("rb") as fh:
            for ch in iter(lambda: fh.read(1 << 20), b""):
                h.update(ch)
        assert h.hexdigest() == info["sha256"], f"SHA-256 mismatch: {fname}"
    mt_full = pd.read_csv(args.data_dir / "exc2026_human_meta.csv", low_memory=False)
    jj = ep.merge(mt_full[["cell_id", "subclass_label_Hierarchical", "cluster_label_Hierarchical", "paradigm"]], left_on="specimen_id", right_on="cell_id", how="inner", suffixes=("_ep", "_mt"))
    sub_ok = int((jj["subclass_label_Hierarchical_ep"] == jj["subclass_label_Hierarchical_mt"]).sum())
    clu_ok = int((jj["cluster_label_Hierarchical_ep"] == jj["cluster_label_Hierarchical_mt"]).sum())
    l5_all_cs = csh[csh["cross_subclass"] == "L5 IT"]
    l5_meas_cs = l5_all_cs[l5_all_cs["combined_input_resistance_SS"].notna()]
    l5_all_j = l5_all_cs.merge(mt_full[["cell_id", "subclass_label_Hierarchical"]], left_on="specimen_id", right_on="cell_id", how="left")
    l5_meas_j = l5_meas_cs.merge(mt_full[["cell_id", "subclass_label_Hierarchical"]], left_on="specimen_id", right_on="cell_id", how="left")
    h_ac_df = l5_meas_cs[l5_meas_cs["cross_paradigm"] == "acute"]
    h_cu_df = l5_meas_cs[l5_meas_cs["cross_paradigm"] == "culture"]
    m_ac_df = csmac[(csmac["cross_subclass"] == "L5 IT") & csmac["combined_input_resistance_SS"].notna() & (csmac["cross_paradigm"] == "acute")]
    h_ac_dm = h_ac_df.groupby("dn")["combined_input_resistance_SS"].mean()
    h_ac_dmed = h_ac_df.groupby("dn")["combined_input_resistance_SS"].median()
    h_cu_dm = h_cu_df.groupby("dn")["combined_input_resistance_SS"].mean()
    h_cu_dmed = h_cu_df.groupby("dn")["combined_input_resistance_SS"].median()
    m_ac_dm = m_ac_df.groupby("dn")["combined_input_resistance_SS"].mean()
    m_ac_dmed = m_ac_df.groupby("dn")["combined_input_resistance_SS"].median()
    checks.extend([
        ("vTwoOneJoinN", f"{len(jj):,}", macros["vTwoOneJoinN"]),
        ("vTwoOneSubAgree", f"{sub_ok:,}", macros["vTwoOneSubAgree"]),
        ("vTwoOneCluAgreePct", f"{100.0 * clu_ok / len(jj):.2f}", macros["vTwoOneCluAgreePct"]),
        ("vTwoOneMeasN", f"{len(l5_meas_cs)}", macros["vTwoOneMeasN"]),
        ("vTwoOneAllN", f"{len(l5_all_cs)}", macros["vTwoOneAllN"]),
        ("vTwoOneMeasLFiveIT", f"{int((l5_meas_j['subclass_label_Hierarchical'] == 'L5 IT').sum())}", macros["vTwoOneMeasLFiveIT"]),
        ("vTwoOneAllLFiveIT", f"{int((l5_all_j['subclass_label_Hierarchical'] == 'L5 IT').sum())}", macros["vTwoOneAllLFiveIT"]),
        ("vTwoOneHumAcuteCells", f"{len(h_ac_df)}", macros["vTwoOneHumAcuteCells"]),
        ("vTwoOneHumAcuteDonors", f"{h_ac_dm.size}", macros["vTwoOneHumAcuteDonors"]),
        ("vTwoOneHumAcuteDM", f"{h_ac_dm.mean():.1f}", macros["vTwoOneHumAcuteDM"]),
        ("vTwoOneHumAcuteDMed", f"{h_ac_dmed.mean():.1f}", macros["vTwoOneHumAcuteDMed"]),
        ("vTwoOneHumCultCells", f"{len(h_cu_df)}", macros["vTwoOneHumCultCells"]),
        ("vTwoOneHumCultDonors", f"{h_cu_dm.size}", macros["vTwoOneHumCultDonors"]),
        ("vTwoOneHumCultDM", f"{h_cu_dm.mean():.1f}", macros["vTwoOneHumCultDM"]),
        ("vTwoOneHumCultDMed", f"{h_cu_dmed.mean():.1f}", macros["vTwoOneHumCultDMed"]),
        ("vTwoOneMacAcuteCells", f"{len(m_ac_df)}", macros["vTwoOneMacAcuteCells"]),
        ("vTwoOneMacAcuteDonors", f"{m_ac_dm.size}", macros["vTwoOneMacAcuteDonors"]),
        ("vTwoOneMacAcuteDM", f"{m_ac_dm.mean():.1f}", macros["vTwoOneMacAcuteDM"]),
        ("vTwoOneMacAcuteDMed", f"{m_ac_dmed.mean():.1f}", macros["vTwoOneMacAcuteDMed"]),
        ("vTwoOneAcDiffDM", f"{h_ac_dm.mean() - m_ac_dm.mean():.1f}", macros["vTwoOneAcDiffDM"]),
        ("vTwoOneAcPDM", f"{stats.mannwhitneyu(h_ac_dm, m_ac_dm, alternative='two-sided').pvalue:.4f}", macros["vTwoOneAcPDM"]),
        ("vTwoOneAcDiffDMed", f"{h_ac_dmed.mean() - m_ac_dmed.mean():.1f}", macros["vTwoOneAcDiffDMed"]),
        ("vTwoOneAcPDMed", f"{stats.mannwhitneyu(h_ac_dmed, m_ac_dmed, alternative='two-sided').pvalue:.4f}", macros["vTwoOneAcPDMed"]),
        ("vTwoOneHAcCuPDM", (lambda v: f"{v.split('e')[0]}\\times 10^{{{int(v.split('e')[1])}}}")(f"{stats.mannwhitneyu(h_ac_dm, h_cu_dm, alternative='two-sided').pvalue:.2e}"), macros["vTwoOneHAcCuPDM"]),
    ])
    # Paradigm-stratified Z_cut check
    df_zp = df.merge(mt_full[["cell_id", "paradigm"]], left_on="sid", right_on="cell_id", how="left")
    h1rp = df_zp.dropna(subset=["a3d", "rin", "zcut", "subclass_label_Hierarchical", "donor", "paradigm"]).copy()
    h1rp = h1rp[(h1rp["a3d"] > 0) & (h1rp["rin"] > 0) & (h1rp["zcut"] > 0)]
    for par_name, pfx in (("acute", "vTwoOneZAc"), ("culture", "vTwoOneZCu")):
        sub = h1rp[h1rp["paradigm"] == par_name].copy()
        dsub = pd.get_dummies(sub["subclass_label_Hierarchical"], drop_first=True, dtype=float)
        dsub = dsub.loc[:, dsub.nunique() > 1].to_numpy()
        X_s = np.column_stack([np.ones(len(sub)), sub["zcut"].to_numpy() / 100.0] + ([dsub] if dsub.size else []))
        ba, _, pa, _, ga = qr_cluster_cr1(np.log2(sub["a3d"].to_numpy()), X_s, sub["donor"].to_numpy())
        br, _, pr, _, _ = qr_cluster_cr1(np.log2(sub["rin"].to_numpy()), X_s, sub["donor"].to_numpy())
        p_fmt = "{:.4f}" if par_name == "acute" else "{:.2f}"
        checks.extend([
            (f"{pfx}N", f"{len(sub)}", macros[f"{pfx}N"]),
            (f"{pfx}D", f"{ga}", macros[f"{pfx}D"]),
            (f"{pfx}Area", f"{ba[1]:+.3f}", macros[f"{pfx}Area"]),
            (f"{pfx}AreaP", p_fmt.format(pa[1]), macros[f"{pfx}AreaP"]),
            (f"{pfx}Rin", f"{br[1]:+.3f}", macros[f"{pfx}Rin"]),
            (f"{pfx}RinP", p_fmt.format(pr[1]), macros[f"{pfx}RinP"]),
        ])
    checks.append(("vTwoOneAllenFiles", "18", str(ds21["total_files"])))

    lines = ["Paper 3 version 2.1: independent recomputation of numbers.tex + numbers_v2_1.tex macros and 18 Allen SHA-256 digests:"]
    for name, got, exp in checks:
        assert got == exp, f"MISMATCH on {name}: got {got} != numbers.tex {exp}"
        lines.append(f"PASS {name}: independent={got} == numbers.tex={exp}")
    lines.append(f"ALL {len(checks)}/{len(checks)} MACRO CHECKS PASSED.")
    report = chr(10).join(lines) + chr(10)
    assert chr(36) not in report
    (HERE / "verification.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
