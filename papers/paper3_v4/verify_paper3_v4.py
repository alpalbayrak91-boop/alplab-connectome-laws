#!/usr/bin/env python3
"""Independent second-implementation COI=0 verifier for Paper 3 v4 (Patch-seq 3D morphology, capacitance, cut-depth & temperature).

Recomputes all 36 macros in papers/paper8_v1/numbers.tex directly from primary CSV tables
using QR-decomposition OLS and vectorized cluster-score matrices (zero shared code with Study 81).
"""
import argparse
import csv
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


def load_scala_tsv(path: Path) -> pd.DataFrame:
    recs = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        rd = csv.DictReader(fh, delimiter=chr(9))
        for row in rd:
            recs.append({
                "cell_id": row["Cell"].strip(),
                "mouse": row["Mouse"].strip(),
                "t_layer": row["Targeted layer"].strip(),
                "cre": row["Cre"].strip(),
            })
    return pd.DataFrame(recs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/var/tmp/frontier_pilot_wave10_data"))
    ap.add_argument("--cut-dir", type=Path, default=Path("/var/tmp/paper8_patchseq_morpho_cache"))
    args = ap.parse_args()

    macros = parse_numbers_tex(HERE / "numbers.tex")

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

    h4 = h2.dropna(subset=["sag", "zcut"]).copy()
    X4 = np.column_stack([np.ones(len(h4)), np.log2(h4["a3d"].to_numpy()), h4["sag"].to_numpy(), h4["zcut"].to_numpy() / 100.0])
    b_s0, _, _, _, _ = qr_cluster_cr1(np.log2(h4["rin"].to_numpy()), X4, h4["donor"].to_numpy())
    d_h4 = pd.get_dummies(h4["subclass_label_Hierarchical"], drop_first=True, dtype=float).to_numpy()
    b_s1, _, _, r2_s1, _ = qr_cluster_cr1(np.log2(h4["rin"].to_numpy()), np.column_stack([X4, d_h4]), h4["donor"].to_numpy())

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
    bg["eta"] = (1000.0 * bg["tau"] / bg["rin"]) / (0.01 * bg["a3d"])
    bg_h = bg[bg["sp"] == "H"]; bg_m = bg[bg["sp"] == "M"]
    dh = bg_h.groupby("dn")[["a3d", "rin", "rm", "eta"]].mean()
    dm = bg_m.groupby("dn")[["a3d", "rin", "rm", "eta"]].mean()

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
    l5_it_d = {s: l5_it[l5_it["sp"] == s].groupby("dn")[["rm", "a3d"]].mean().mean() for s in ["human", "macaque", "mouse"]}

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

    # 4. Scala et al. 2021 M1 34C vs 25C
    rt = pd.read_csv(args.data_dir / "scala_m1_ephys.csv").rename(columns={"cell id": "cell_id"}).merge(load_scala_tsv(args.data_dir / "scala_m1_meta.csv"), on="cell_id")
    rt["t34"] = 0.0; rt["mc"] = "RT_" + rt["mouse"]
    pt = pd.read_csv(args.data_dir / "scala_m1_phys_temp_ephys.csv").rename(columns={"cell id": "cell_id"}).merge(load_scala_tsv(args.data_dir / "scala_m1_phys_temp_meta.csv"), on="cell_id")
    pt["t34"] = 1.0; pt["mc"] = "PT_" + pt["mouse"]
    sc = pd.concat([rt, pt], ignore_index=True)
    sc["UDR"] = pd.to_numeric(sc["Upstroke-to-downstroke ratio"], errors="coerce")
    sc["Rin"] = pd.to_numeric(sc["Input resistance (MOhm)"], errors="coerce")
    sc["Tau"] = pd.to_numeric(sc["Membrane time constant (ms)"], errors="coerce")
    sc["Capp"] = 1000.0 * sc["Tau"] / sc["Rin"]

    t_res = {}
    for col in ["UDR", "Rin", "Tau", "Capp"]:
        sub = sc.dropna(subset=[col, "mc", "cre", "t_layer"])
        sub = sub[sub[col] > 0]
        X_t = np.column_stack([
            np.ones(len(sub)),
            sub["t34"].to_numpy(),
            pd.get_dummies(sub["cre"], drop_first=True, dtype=float).to_numpy(),
            pd.get_dummies(sub["t_layer"], drop_first=True, dtype=float).to_numpy(),
        ])
        bt, _, pt_v, _, _ = qr_cluster_cr1(np.log2(sub[col].to_numpy()), X_t, sub["mc"].to_numpy())
        t_res[col] = (float(bt[1]), float(2.0 ** bt[1]), float(pt_v[1]))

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
        ("perisomBeta", f"{b_cmp[1]:.3f}", macros["perisomBeta"]),
        ("apicalBeta", f"{b_cmp[2]:.3f}", macros["apicalBeta"]),
        ("bergHumN", f"{len(bg_h)}", macros["bergHumN"]),
        ("bergHumD", f"{len(dh)}", macros["bergHumD"]),
        ("bergMseN", f"{len(bg_m)}", macros["bergMseN"]),
        ("bergMseD", f"{len(dm)}", macros["bergMseD"]),
        ("bergAreaRatio", f"{dh['a3d'].mean() / dm['a3d'].mean():.2f}", macros["bergAreaRatio"]),
        ("bergRinRatio", f"{dh['rin'].mean() / dm['rin'].mean():.2f}", macros["bergRinRatio"]),
        ("bergRmHum", f"{dh['rm'].mean():.2f}", macros["bergRmHum"]),
        ("bergRmMse", f"{dm['rm'].mean():.2f}", macros["bergRmMse"]),
        ("bergRmRatio", f"{dh['rm'].mean() / dm['rm'].mean():.2f}", macros["bergRmRatio"]),
        ("bergEtaRatio", f"{dh['eta'].mean() / dm['eta'].mean():.2f}", macros["bergEtaRatio"]),
        ("lFiveHumRm", f"{l5_it_d['human']['rm']:.2f}", macros["lFiveHumRm"]),
        ("lFiveMacRm", f"{l5_it_d['macaque']['rm']:.2f}", macros["lFiveMacRm"]),
        ("lFiveMseRm", f"{l5_it_d['mouse']['rm']:.2f}", macros["lFiveMseRm"]),
        ("lFiveHumArea", f"{l5_it_d['human']['a3d']:,.0f}", macros["lFiveHumArea"]),
        ("lFiveMacArea", f"{l5_it_d['macaque']['a3d']:,.0f}", macros["lFiveMacArea"]),
        ("lFiveHumMacAdjOct", f"{b_l5[1]:+.3f}", macros["lFiveHumMacAdjOct"]),
        ("lFiveHumMacAdjP", f"{p_l5[1]:.3f}", macros["lFiveHumMacAdjP"]),
        ("sagBetaNoSC", f"{b_s0[2]:.2f}", macros["sagBetaNoSC"]),
        ("sagBetaWithSC", f"{b_s1[2]:.2f}", macros["sagBetaWithSC"]),
        ("jointRsq", f"{r2_s1:.3f}", macros["jointRsq"]),
        ("tempUDROct", f"{t_res['UDR'][0]:.3f}", macros["tempUDROct"]),
        ("tempUDRFold", f"{t_res['UDR'][1]:.2f}", macros["tempUDRFold"]),
        ("tempRinOct", f"{t_res['Rin'][0]:.3f}", macros["tempRinOct"]),
        ("tempRinFold", f"{t_res['Rin'][1]:.2f}", macros["tempRinFold"]),
        ("tempTauOct", f"{t_res['Tau'][0]:.3f}", macros["tempTauOct"]),
        ("tempCappOct", f"{t_res['Capp'][0]:+.3f}", macros["tempCappOct"]),
        ("tempCappP", f"{t_res['Capp'][2]:.3f}", macros["tempCappP"]),
    ]
    lines = ["Paper 3 v4 independent COI=0 verification (QR-CR1 second implementation):"]
    for name, got, exp in checks:
        assert got == exp, f"MISMATCH on {name}: got {got} != numbers.tex {exp}"
        lines.append(f"PASS {name}: independent={got} == numbers.tex={exp}")
    lines.append(f"ALL {len(checks)}/{len(checks)} PAPER 3 V4 INDEPENDENT MACRO CHECKS PASSED (0 DISCREPANCIES).")
    report = chr(10).join(lines) + chr(10)
    assert chr(36) not in report
    (HERE / "verification.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
