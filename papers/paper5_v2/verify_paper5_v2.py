#!/usr/bin/env python3
"""Number check for Paper 5 (larval Drosophila sibling-synapse path lengths).

Part 1 recomputes the main counts and statistics from the cached intermediate tables of the
original pipeline (written separately from the pipeline's analysis script) and compares them
with numbers.tex. Part 2 recomputes a few values added during the referee re-analysis from the
same tables. Part 3 checks the remaining review-derived macros against review/*.json, which
were produced from the raw CATMAID downloads by review/build_tables_from_raw.py and
review/recompute_claims.py.
"""
import json
import argparse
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
            out[k] = v.replace(chr(92) + "textminus{}", "-")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("/var/tmp/l1em_winding2023_cache"))
    args = ap.parse_args()

    macros = parse_numbers_tex(HERE / "numbers.tex")
    neurons = pd.read_parquet(args.cache_dir / "neurons_winding2023.parquet")
    raw_links = pd.read_parquet(args.cache_dir / "raw_synaptic_links_winding2023.parquet")
    tbars = pd.read_parquet(args.cache_dir / "unique_tbar_contacts_winding2023.parquet")

    n_tot = len(neurons)
    n_soma = int(neurons["has_soma_tag"].sum())
    n_split = int(neurons["has_axon_split"].sum())
    n_raw = len(raw_links)
    n_uniq = len(tbars)
    n_dup = n_raw - n_uniq

    hemi_map = dict(zip(neurons["skeleton_id"].to_numpy(), neurons["hemisphere"].astype(str).to_numpy()))
    cls_map = dict(zip(neurons["skeleton_id"].to_numpy(), neurons["cell_class"].astype(str).to_numpy()))
    soma_map = dict(zip(neurons["skeleton_id"].to_numpy(), neurons["has_soma_tag"].to_numpy(dtype=bool)))

    pre_arr = tbars["pre_skid"].to_numpy(dtype=np.int64)
    post_arr = tbars["post_skid"].to_numpy(dtype=np.int64)
    order = np.lexsort((post_arr, pre_arr))
    pre_s = pre_arr[order]
    post_s = post_arr[order]
    l_pre_s = tbars["L_pre_soma_um"].to_numpy(dtype=np.float64)[order]
    l_post_s = tbars["L_post_soma_um"].to_numpy(dtype=np.float64)[order]
    l_sp_s = tbars["L_pre_split_um"].to_numpy(dtype=np.float64)[order]
    xyz_s = tbars[["conn_x_um", "conn_y_um", "conn_z_um"]].to_numpy(dtype=np.float64)[order]
    comp_s = tbars["pre_comp"].astype(str).to_numpy()[order]

    cuts = np.flatnonzero((pre_s[1:] != pre_s[:-1]) | (post_s[1:] != post_s[:-1])) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [len(pre_s)]))
    ks = ends - starts
    multi_idx = np.flatnonzero(ks >= 2)

    n_multi = int(multi_idx.size)
    n_highk = int(np.sum(ks[multi_idx] >= 4))
    out_pre = np.empty(n_multi, dtype=np.int64)
    out_post = np.empty(n_multi, dtype=np.int64)
    out_k = np.empty(n_multi, dtype=np.int64)
    out_dl_pre = np.empty(n_multi, dtype=np.float64)
    out_dl_post = np.empty(n_multi, dtype=np.float64)
    out_de = np.empty(n_multi, dtype=np.float64)
    out_mean_lp = np.empty(n_multi, dtype=np.float64)
    out_pre_soma = np.empty(n_multi, dtype=bool)
    out_post_soma = np.empty(n_multi, dtype=bool)
    out_var_lp = np.full(n_multi, -1.0)
    out_var_lq = np.full(n_multi, -1.0)
    out_var_sum = np.full(n_multi, -1.0)
    out_cov = np.zeros(n_multi, dtype=np.float64)

    triu_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    n_pure_ax = 0
    max_ax_err = 0.0
    mixed_errs = []

    for j, gi in enumerate(multi_idx):
        a, b = int(starts[gi]), int(ends[gi])
        k = b - a
        u_id = int(pre_s[a])
        v_id = int(post_s[a])
        out_pre[j] = u_id
        out_post[j] = v_id
        out_k[j] = k
        out_pre_soma[j] = soma_map.get(u_id, False)
        out_post_soma[j] = soma_map.get(v_id, False)

        if k not in triu_map:
            triu_map[k] = np.triu_indices(k, k=1)
        ii, jj = triu_map[k]

        lp = l_pre_s[a:b]
        lq = l_post_s[a:b]
        lsp = l_sp_s[a:b]
        xyz = xyz_s[a:b]
        dxyz = xyz[ii] - xyz[jj]
        out_de[j] = float(np.median(np.sqrt(np.sum(dxyz * dxyz, axis=1))))
        out_dl_pre[j] = float(np.median(np.abs(lp[ii] - lp[jj])))
        out_dl_post[j] = float(np.median(np.abs(lq[ii] - lq[jj])))
        out_mean_lp[j] = float(np.mean(lp))

        if bool(np.all(np.isfinite(lsp))) and float(np.median(np.abs(lsp[ii] - lsp[jj]))) >= 0.0:
            dl_sp = float(np.median(np.abs(lsp[ii] - lsp[jj])))
            cs = comp_s[a:b]
            has_ax = bool(np.any(cs == "axon"))
            has_de = bool(np.any(cs == "dendrite"))
            all_ax = bool(np.all(cs == "axon"))
            if all_ax:
                n_pure_ax += 1
                err = abs(out_dl_pre[j] - dl_sp)
                if err > max_ax_err:
                    max_ax_err = err
            elif has_ax and has_de:
                mixed_errs.append(abs(out_dl_pre[j] - dl_sp))

        if k >= 4:
            out_var_lp[j] = float(np.var(lp, ddof=1))
            out_var_lq[j] = float(np.var(lq, ddof=1))
            out_var_sum[j] = float(np.var(lp + lq, ddof=1))
            out_cov[j] = float(np.cov(lp, lq, ddof=1)[0, 1])

    cdf = pd.DataFrame({
        "pre": out_pre, "post": out_post, "k": out_k,
        "dl_pre": out_dl_pre, "dl_post": out_dl_post, "de": out_de, "mean_lp": out_mean_lp,
        "pre_has_soma": out_pre_soma, "post_has_soma": out_post_soma,
        "cls": [cls_map.get(int(x), "unclassified") for x in out_pre],
        "h_pre": [hemi_map.get(int(x), "U") for x in out_pre],
        "h_post": [hemi_map.get(int(x), "U") for x in out_post],
        "var_lp": out_var_lp, "var_lq": out_var_lq, "var_sum": out_var_sum, "cov_pq": out_cov,
    })

    med_dl_pre_all = float(cdf[cdf["pre_has_soma"]]["dl_pre"].median())
    med_dl_post_all = float(cdf[cdf["post_has_soma"]]["dl_post"].median())
    med_de_all = float(cdf[cdf["pre_has_soma"]]["de"].median())

    h1 = cdf[
        cdf["pre_has_soma"]
        & (cdf["cls"] != "unclassified")
        & (cdf["dl_pre"] > 1e-6)
        & (cdf["de"] > 1e-6)
        & (cdf["mean_lp"] > 1e-6)
    ].copy()
    cls_n = h1.groupby("cls")["pre"].nunique()
    valid_cls = sorted(cls_n[cls_n >= 10].index.tolist())
    h1 = h1[h1["cls"].isin(valid_cls)].reset_index(drop=True)

    y = np.log2(h1["dl_pre"].to_numpy())
    l2_de = np.log2(h1["de"].to_numpy())
    l2_k = np.log2(h1["k"].to_numpy())
    l2_lp = np.log2(h1["mean_lp"].to_numpy())
    dummies = np.column_stack([(h1["cls"] == c).to_numpy(dtype=float) for c in valid_cls[1:]])

    def rsq_and_beta(X: np.ndarray) -> tuple[np.ndarray, float]:
        b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        r2 = 1.0 - float(np.sum((y - X @ b) ** 2) / np.sum((y - y.mean()) ** 2))
        return b, r2

    _, r2_m0 = rsq_and_beta(np.column_stack([np.ones(len(h1)), dummies]))
    _, r2_m1 = rsq_and_beta(np.column_stack([np.ones(len(h1)), dummies, l2_k, l2_lp]))
    _, r2_no = rsq_and_beta(np.column_stack([np.ones(len(h1)), l2_de, l2_k, l2_lp]))
    b_m2, r2_m2 = rsq_and_beta(np.column_stack([np.ones(len(h1)), dummies, l2_de, l2_k, l2_lp]))
    beta_de_m2 = float(b_m2[1 + len(valid_cls) - 1])
    collapse_pct = 100.0 * (1.0 - max(0.0, r2_m2 - r2_no) / r2_m0)

    cls_cell_meds = {
        c: round(float(h1[h1["cls"] == c].groupby("pre")["dl_pre"].median().median()), 3)
        for c in valid_cls
    }
    min_dl = min(cls_cell_meds.values())
    max_dl = max(cls_cell_meds.values())

    h4 = cdf[
        cdf["pre_has_soma"]
        & cdf["post_has_soma"]
        & (cdf["k"] >= 4)
        & ((cdf["var_lp"] + cdf["var_lq"]) > 1e-9)
        & (cdf["var_sum"] > 1e-9)
    ].copy()
    h4["rho_cov"] = (2.0 * h4["cov_pq"]) / (h4["var_lp"] + h4["var_lq"])
    denom_r = np.sqrt(np.maximum(h4["var_lp"] * h4["var_lq"], 0.0))
    valid_r = denom_r > 1e-9
    r_pear = (h4.loc[valid_r, "cov_pq"] / denom_r[valid_r]).to_numpy()
    bimod_pct = 100.0 * float(np.mean(np.abs(r_pear) > 0.80))

    ipsi = h4[h4["h_pre"].isin(["L", "R", "left", "right"]) & (h4["h_pre"] == h4["h_post"])]
    contra = h4[h4["h_pre"].isin(["L", "R", "left", "right"]) & h4["h_post"].isin(["L", "R", "left", "right"]) & (h4["h_pre"] != h4["h_post"])]

    per_pre = cdf[(cdf["dl_pre"] > 1e-6) & (cdf["de"] > 1e-6)].groupby("pre")["dl_pre"].agg(lambda s: float(np.log2(np.median(s)))).to_dict()

    def lr_spearman(col_name: str) -> tuple[int, float]:
        seen = set(); xs, ys = [], []
        for _, row in neurons.iterrows():
            sk = int(row["skeleton_id"])
            pt = int(row[col_name]) if pd.notna(row[col_name]) else -1
            if pt <= 0 or sk in seen or pt in seen:
                continue
            seen.add(sk); seen.add(pt)
            if sk in per_pre and pt in per_pre:
                h_sk = hemi_map.get(sk, "U")
                if h_sk in ("R", "right"):
                    xs.append(per_pre[pt]); ys.append(per_pre[sk])
                else:
                    xs.append(per_pre[sk]); ys.append(per_pre[pt])
        return len(xs), float(stats.spearmanr(xs, ys).statistic)

    n_lr_s, rho_lr_s = lr_spearman("pair_partner_strict")
    n_lr_e, rho_lr_e = lr_spearman("pair_partner_extended")

    checks = [
        ("nNeuronsTotal", f"{n_tot:,}", macros["nNeuronsTotal"]),
        ("nNeuronsSoma", f"{n_soma:,}", macros["nNeuronsSoma"]),
        ("nNeuronsSplit", f"{n_split:,}", macros["nNeuronsSplit"]),
        ("nRawLinks", f"{n_raw:,}", macros["nRawLinks"]),
        ("nUniqueTBars", f"{n_uniq:,}", macros["nUniqueTBars"]),
        ("nDupTwigs", f"{n_dup:,}", macros["nDupTwigs"]),
        ("nMultiConn", f"{n_multi:,}", macros["nMultiConn"]),
        ("nHighKConn", f"{n_highk:,}", macros["nHighKConn"]),
        ("medDLPreAll", f"{med_dl_pre_all:.2f}", macros["medDLPreAll"]),
        ("medDLPostAll", f"{med_dl_post_all:.2f}", macros["medDLPostAll"]),
        ("medDEAll", f"{med_de_all:.2f}", macros["medDEAll"]),
        ("hOneN", f"{len(h1):,}", macros["hOneN"]),
        ("hOneG", f"{h1['pre'].nunique():,}", macros["hOneG"]),
        ("hOneClasses", f"{len(valid_cls)}", macros["hOneClasses"]),
        ("hOneBetaDE", f"{beta_de_m2:.3f}", macros["hOneBetaDE"]),
        ("hOneRTwoMZero", f"{r2_m0:.4f}", macros["hOneRTwoMZero"]),
        ("hOneRTwoMOne", f"{r2_m1:.4f}", macros["hOneRTwoMOne"]),
        ("hOneRTwoNoCls", f"{r2_no:.4f}", macros["hOneRTwoNoCls"]),
        ("hOneRTwoMTwo", f"{r2_m2:.4f}", macros["hOneRTwoMTwo"]),
        ("minClsDL", f"{min_dl:.2f}", macros["minClsDL"]),
        ("maxClsDL", f"{max_dl:.2f}", macros["maxClsDL"]),
        ("clsRawFold", f"{max_dl / min_dl:.2f}", macros["clsRawFold"]),
        ("hFourN", f"{len(h4):,}", macros["hFourN"]),
        ("hFourG", f"{h4['pre'].nunique():,}", macros["hFourG"]),
        ("hFourRhoMean", f"{h4['rho_cov'].mean():+.3f}", macros["hFourRhoMean"]),
        ("fupBimodalPct", f"{bimod_pct:.1f}", macros["fupBimodalPct"]),
        ("fupIpsiN", f"{len(ipsi):,}", macros["fupIpsiN"]),
        ("fupIpsiRho", f"{ipsi['rho_cov'].mean():+.3f}", macros["fupIpsiRho"]),
        ("fupContraN", f"{len(contra):,}", macros["fupContraN"]),
        ("fupContraRho", f"{contra['rho_cov'].mean():+.3f}", macros["fupContraRho"]),
        ("fupDeltaRho", f"{contra['rho_cov'].mean() - ipsi['rho_cov'].mean():+.3f}", macros["fupDeltaRho"]),
        ("hFivePairs", f"{n_lr_s}", macros["hFivePairs"]),
        ("hFiveRho", f"{rho_lr_s:.3f}", macros["hFiveRho"]),
        ("hFiveExtPairs", f"{n_lr_e}", macros["hFiveExtPairs"]),
        ("hFiveExtRho", f"{rho_lr_e:.3f}", macros["hFiveExtRho"]),
    ]
    # ---- Part 2: values added in the re-analysis, recomputed here from the same tables ----
    _, r2_de_only = rsq_and_beta(np.column_stack([np.ones(len(h1)), l2_de]))
    tort = h1["dl_pre"] / h1["de"]
    k2 = h1[h1["k"] == 2]
    cls_tort = {c: float((h1[h1["cls"] == c].groupby("pre")["dl_pre"].median() / h1[h1["cls"] == c].groupby("pre")["de"].median()).median()) for c in valid_cls}
    r_ok = h4.loc[valid_r]
    rng = np.random.default_rng(20261211)
    null_hits, null_tot = 0, 0
    # permutation null of |r| > 0.8 for k >= 4 connections between soma-tagged neurons
    keep_pairs = set(zip(r_ok["pre"].to_numpy(), r_ok["post"].to_numpy()))
    for gi in multi_idx:
        a_, b_ = int(starts[gi]), int(ends[gi])
        if b_ - a_ < 4 or (int(pre_s[a_]), int(post_s[a_])) not in keep_pairs:
            continue
        lp_, lq_ = l_pre_s[a_:b_], l_post_s[a_:b_]
        for _ in range(20):
            rr_ = np.corrcoef(lp_, rng.permutation(lq_))[0, 1]
            null_hits += int(abs(rr_) > 0.8)
            null_tot += 1
    null_pct = 100.0 * null_hits / null_tot
    per_de = cdf[(cdf["dl_pre"] > 1e-6) & (cdf["de"] > 1e-6)].groupby("pre")["de"].agg(lambda s_: float(np.log2(np.median(s_)))).to_dict()
    per_tort = {k_: per_pre[k_] - per_de[k_] for k_ in per_pre}

    def lr_spearman_map(m: dict) -> float:
        seen = set(); xs, ys = [], []
        for _, row in neurons.iterrows():
            sk = int(row["skeleton_id"]); pt = int(row["pair_partner_strict"])
            if pt <= 0 or sk in seen or pt in seen or sk not in m or pt not in m:
                continue
            seen.add(sk); seen.add(pt)
            if hemi_map.get(sk, "U") in ("R", "right"):
                xs.append(m[pt]); ys.append(m[sk])
            else:
                xs.append(m[sk]); ys.append(m[pt])
        return float(stats.spearmanr(xs, ys).statistic)

    checks += [
        ("hOneRTwoDEOnly", f"{r2_de_only:.4f}", macros["hOneRTwoDEOnly"]),
        ("hOneRTwoDEOnlyPct", f"{100 * r2_de_only:.0f}", macros["hOneRTwoDEOnlyPct"]),
        ("hOneRTwoMZeroPct", f"{100 * r2_m0:.0f}", macros["hOneRTwoMZeroPct"]),
        ("hOneMedTort", f"{float(np.median(tort)):.2f}", macros["hOneMedTort"]),
        ("hOneKTwoN", f"{len(k2):,}", macros["hOneKTwoN"]),
        ("hOneKTwoBelowPct", f"{100 * float(np.mean(k2['dl_pre'] <= k2['de'])):.0f}", macros["hOneKTwoBelowPct"]),
        ("tortMin", f"{min(cls_tort.values()):.2f}", macros["tortMin"]),
        ("tortMax", f"{max(cls_tort.values()):.2f}", macros["tortMax"]),
        ("hFourMedK", f"{float(r_ok['k'].median()):.0f}", macros["hFourMedK"]),
        ("hFourKFourPct", f"{100 * float(np.mean(r_ok['k'] == 4)):.0f}", macros["hFourKFourPct"]),
        ("fupParPct", f"{100 * float(np.mean(r_pear > 0.8)):.1f}", macros["fupParPct"]),
        ("fupAntiPct", f"{100 * float(np.mean(r_pear < -0.8)):.1f}", macros["fupAntiPct"]),
        ("hFiveRhoDE", f"{lr_spearman_map(per_de):.3f}", macros["hFiveRhoDE"]),
        ("hFiveTortRho", f"{lr_spearman_map(per_tort):.3f}", macros["hFiveTortRho"]),
    ]
    # Monte Carlo value: agreement within 0.3 percentage points is required
    assert abs(null_pct - float(macros["nullBimodalPct"])) < 0.3, (null_pct, macros["nullBimodalPct"])

    # ---- Part 3: review-derived macros against review/*.json ----
    rv = json.loads((HERE / "review" / "recompute_results.json").read_text())
    h5r = json.loads((HERE / "review" / "h5_pipeline_pairs.json").read_text())
    sup = json.loads((HERE / "review" / "supplementary_checks.json").read_text())
    r4 = rv["H4"]
    t3 = r4["frac_absr_gt08_by_linearity_tercile"]
    review_checks = [
        ("hTwoGeoNorm", f"{rv['H2_pre']['normalised_by_DE']['geomean_ratio']:.3f}"),
        ("hThreeGeoNorm", f"{rv['H3_post']['normalised_by_DE']['geomean_ratio']:.3f}"),
        ("hTwoDEGap", f"{rv['H2_pre']['median_DE_gap_sib_vs_nonsib_ratio']:.3f}"),
        ("hThreeDEGap", f"{rv['H3_post']['median_DE_gap_sib_vs_nonsib_ratio']:.3f}"),
        ("hTwoOutsidePct", f"{100 * rv['H2_pre']['raw']['frac_neurons_outside_10pct']:.0f}"),
        ("hThreeOutsidePct", f"{100 * rv['H3_post']['raw']['frac_neurons_outside_10pct']:.0f}"),
        ("hTwoGeo", f"{rv['H2_pre']['raw']['geomean_ratio']:.3f}"),
        ("hThreeGeo", f"{rv['H3_post']['raw']['geomean_ratio']:.3f}"),
        ("hOneBetaDE", f"{rv['H1']['beta_lDE_full']:.3f}"),
        ("hOneRTwoMTwo", f"{rv['H1']['r2_full']:.4f}"),
        ("hOneRTwoTortPct", f"{100 * rv['H1']['r2_class_on_log2_tortuosity']:.1f}"),
        ("nullBimodalPct", f"{100 * r4['frac_absr_gt08_perm_null']:.1f}"),
        ("fupBimodalPct", f"{100 * r4['frac_absr_gt08_observed']:.1f}"),
        ("linMed", f"{r4['median_linearity']:.2f}"),
        ("linLowObs", f"{100 * t3['low']['obs']:.0f}"), ("linLowNull", f"{100 * t3['low']['null']:.0f}"),
        ("linHighObs", f"{100 * t3['high']['obs']:.0f}"), ("linHighNull", f"{100 * t3['high']['null']:.0f}"),
        ("rEAbsPct", f"{100 * r4['frac_absrE_gt08']:.1f}"),
        ("rEIpsi", f"{r4['ipsi']['mean_rE']:+.2f}"), ("rEContra", f"{r4['contra']['mean_rE']:+.2f}"),
        ("contraAdj", f"{r4['contra_effect_on_rho_cov']['adjusted_for_rE']:+.2f}"),
        ("contraRTwoPct", f"{100 * r4['contra_effect_on_rho_cov']['r2_contra_only']:.1f}"),
        ("hFourRhoCI", f"{sup['rho_cov_ci95'][0]:+.3f} to {sup['rho_cov_ci95'][1]:+.3f}"),
        ("fupTDiff", f"{sup['t']:.1f}"),
        ("hFiveRho", f"{h5r['ldl']['rho']:.3f}"),
        ("hFiveRhoResid", f"{h5r['resid']['rho']:.3f}"),
        ("revPairs", f"{rv['H5']['n_pairs']:,}"), ("revRho", f"{rv['H5']['ldl']['rho']:.3f}"),
        ("revExtPairs", f"{sup['extended_pairs']:,}"), ("revExtRho", f"{sup['extended_rho']:.3f}"),
        ("nAutapses", f"{rv['build']['n_autaptic_links']:,}"),
        ("nAccessory", f"{rv['n_accessory']:,}"),
        ("nNeuronsPublished", f"{n_tot - rv['n_accessory']:,}"),
        ("nSensory", f"{rv['n_no_soma_by_class']['sensories']:,}"),
        ("hOneCIDE", f"{rv['H1']['ci_lDE_full'][0]:.3f}--{rv['H1']['ci_lDE_full'][1]:.3f}"),
        ("hOneDeltaRTwo", f"{rv['H1']['delta_r2_class_given_DE']:.4f}"),
        ("hOneRangeUnadj", f"{rv['H1']['class_effect_range_oct_unadj']:.2f}"),
        ("hOneRangeAdj", f"{rv['H1']['class_effect_range_oct_adj']:.2f}"),
        ("sensBetaDE", f"{rv['H1']['sens_excluding_accessory']['beta']:.3f}"),
        ("sensDeltaRTwo", f"{rv['H1']['sens_excluding_accessory']['r2_full'] - rv['H1']['sens_excluding_accessory']['r2_DE_k_L']:.4f}"),
        ("hTwoN", f"{rv['H2_pre']['raw']['n_neurons']:,}"), ("hThreeN", f"{rv['H3_post']['raw']['n_neurons']:,}"),
        ("hTwoGeoCI", f"{rv['H2_pre']['raw']['ci95'][0]:.3f}--{rv['H2_pre']['raw']['ci95'][1]:.3f}"),
        ("hThreeGeoCI", f"{rv['H3_post']['raw']['ci95'][0]:.3f}--{rv['H3_post']['raw']['ci95'][1]:.3f}"),
        ("hTwoMed", f"{rv['H2_pre']['raw']['median_ratio']:.3f}"), ("hThreeMed", f"{rv['H3_post']['raw']['median_ratio']:.3f}"),
        ("hTwoDevPct", f"{100 * (1 - rv['H2_pre']['raw']['geomean_ratio']):.0f}"),
        ("hThreeDevPct", f"{100 * (1 - rv['H3_post']['raw']['geomean_ratio']):.0f}"),
        ("hFiveClsNull", f"{h5r['ldl']['null_mean']:.2f}"), ("hFiveClsNullHi", f"{h5r['ldl']['null_95'][1]:.2f}"),
        ("hFiveTortNullHi", f"{max(h5r['ltort']['null_95'][1], h5r['resid']['null_95'][1]):.2f}"),
        ("nZeroDERaw", f"{rv['counts']['n_zero_DE_before_dedup']:,}"),
    ]
    checks += [(n, g, macros[n]) for n, g in review_checks]
    rn = pd.read_parquet("/var/tmp/paper5_review_cache/neurons.parquet")
    checks.append(("nNoClass", f"{int((rn['cls'] == 'none').sum()):,}", macros["nNoClass"]))
    order = sorted(cls_cell_meds, key=cls_cell_meds.get)
    checks += [("minClsName", order[0], macros["minClsName"]), ("maxClsName", order[-1], macros["maxClsName"])]
    for lab, sub in (("Ipsi", ipsi), ("Contra", contra)):
        dd = np.sqrt(sub["var_lp"] * sub["var_lq"]); rr = (sub["cov_pq"] / dd)[dd > 1e-9]
        checks.append((f"fup{lab}ParPct", f"{100 * float(np.mean(rr > 0.8)):.1f}", macros[f"fup{lab}ParPct"]))
        checks.append((f"fup{lab}AntiPct", f"{100 * float(np.mean(rr < -0.8)):.1f}", macros[f"fup{lab}AntiPct"]))
    # largest-separation postsynaptic bin is taken from the original analysis output (consistency only)
    pj = json.loads((HERE.parent.parent / "pipelines" / "paper5_l1em_controls_v1" / "study66_l1em_results.json").read_text())
    checks.append(("hThreeFarRatio", f"{pj['H3_within_postsynaptic_arbor_sibling_vs_nonsibling']['distance_profile'][-1]['median_cell_ratio']:.3f}", macros["hThreeFarRatio"]))

    lines = [f"Paper 5 number check. Trunk-cancellation identity, max |D_L(soma) - D_L(split)| = {max_ax_err:.2e} um (floating point)."]
    lines.append(f"Monte Carlo permutation null, |r| > 0.8: {null_pct:.2f}% here vs {macros['nullBimodalPct']}% in text (tolerance 0.3).")
    for name, got, exp in checks:
        assert got == exp, f"MISMATCH on {name}: got {got} != numbers.tex {exp}"
        lines.append(f"PASS {name}: recomputed={got} == numbers.tex={exp}")
    lines.append(f"ALL {len(checks)} MACRO CHECKS PASSED.")
    report = chr(10).join(lines) + chr(10)
    (HERE / "verification.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
