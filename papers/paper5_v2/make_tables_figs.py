#!/usr/bin/env python3
"""Build numbers.tex, the two tables and the three figures of Paper 5.

Inputs
  pipelines/paper5_l1em_controls_v1/study66_l1em_results.json            (original analysis)
  pipelines/paper5_l1em_controls_v1/study66_fasciculation_bimodality_followup.json
  review/recompute_results.json, review/h5_pipeline_pairs.json             (referee re-derivation)
  /var/tmp/paper5_review_cache/{connections,neurons}.parquet               (built by review/*.py)
  /var/tmp/l1em_winding2023_cache/neurons_winding2023.parquet              (pipeline pair list)
"""
import json
import math
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PIPE = os.path.join(REPO, "pipelines", "paper5_l1em_controls_v1")
CACHE = "/var/tmp/paper5_review_cache"
PIPE_NEURONS = "/var/tmp/l1em_winding2023_cache/neurons_winding2023.parquet"
BS, NL = chr(92), chr(10)


def fint(n):
    return f"{int(round(n)):,}"


def pct(x, d=1):
    return f"{100.0 * x:.{d}f}"


def main():
    res = json.load(open(os.path.join(PIPE, "study66_l1em_results.json")))
    fup = json.load(open(os.path.join(PIPE, "study66_fasciculation_bimodality_followup.json")))
    rev = json.load(open(os.path.join(HERE, "review", "recompute_results.json")))
    h5r = json.load(open(os.path.join(HERE, "review", "h5_pipeline_pairs.json")))
    sup = json.load(open(os.path.join(HERE, "review", "supplementary_checks.json")))
    ds = res["dataset_summary"]
    h1 = res["H1_spatial_spread_and_class_collapse"]
    h2 = res["H2_within_presynaptic_arbor_sibling_vs_nonsibling"]
    h3 = res["H3_within_postsynaptic_arbor_sibling_vs_nonsibling"]
    h4 = res["H4_pre_plus_post_cable_variance_k_ge_4"]
    h5 = res["H5_bilateral_left_right_homolog_stereotypy"]["strict_reciprocal_pairs"]
    r1, r4 = rev["H1"], rev["H4"]
    cls_rows = sorted(h1["per_class_table"], key=lambda r: r["cell_median_D_L_pre_um"])
    torts = [r["cell_median_tortuosity_DL_over_DE"] for r in cls_rows]
    terc = r4["frac_absr_gt08_by_linearity_tercile"]

    macros = [
        # data set
        ("nNeuronsTotal", fint(ds["n_neurons_total"])),
        ("nNeuronsPublished", fint(ds["n_neurons_total"] - rev["n_accessory"])),
        ("nAccessory", fint(rev["n_accessory"])),
        ("nNeuronsSoma", fint(ds["n_soma_tagged_neurons"])),
        ("nNoClass", fint(int((pd.read_parquet(os.path.join(CACHE, "neurons.parquet")).cls == "none").sum()))),
        ("nSensory", fint(rev["n_no_soma_by_class"]["sensories"])),
        ("nNeuronsSplit", fint(ds["n_axon_split_neurons"])),
        ("nAutapses", fint(rev["build"]["n_autaptic_links"])),
        ("nRawLinks", fint(ds["n_raw_directed_links"])),
        ("nUniqueTBars", fint(ds["n_unique_tbar_contacts"])),
        ("nDupTwigs", fint(ds["n_same_tbar_duplicate_twigs_collapsed"])),
        ("nMultiConn", fint(ds["n_multisynapse_connections_k_ge_2"])),
        ("nHighKConn", fint(ds["n_high_multiplicity_connections_k_ge_4"])),
        ("nZeroDERaw", fint(res["positive_and_methodological_controls"]["zero_DE_connections_without_tbar_dedup"])),
        ("medDLPreAll", f"{ds['overall_median_D_L_pre_um']:.2f}"),
        ("medDLPostAll", f"{ds['overall_median_D_L_post_um']:.2f}"),
        ("medDEAll", f"{ds['overall_median_D_E_um']:.2f}"),
        # D_L versus D_E across classes
        ("hOneN", fint(h1["n_connections"])),
        ("hOneG", fint(h1["n_presynaptic_clusters"])),
        ("hOneClasses", str(h1["n_cell_classes"])),
        ("hOneBetaDE", f"{h1['beta_log2_DE']:.3f}"),
        ("hOneCIDE", f"{h1['ci95_log2_DE'][0]:.3f}--{h1['ci95_log2_DE'][1]:.3f}"),
        ("hOneBetaDEOnly", f"{r1['beta_lDE_only']:.3f}"),
        ("hOneRTwoMZero", f"{h1['r2_m0_class_only']:.4f}"),
        ("hOneRTwoMZeroPct", f"{100 * h1['r2_m0_class_only']:.0f}"),
        ("hOneRTwoDEOnlyPct", f"{100 * r1['r2_DE_only']:.0f}"),
        ("hOneRTwoMOne", f"{h1['r2_m1_class_k_L']:.4f}"),
        ("hOneRTwoNoCls", f"{h1['r2_de_k_L_without_class']:.4f}"),
        ("hOneRTwoDEOnly", f"{r1['r2_DE_only']:.4f}"),
        ("hOneRTwoMTwo", f"{h1['r2_m2_full']:.4f}"),
        ("hOneDeltaRTwo", f"{h1['delta_r2_class_given_DE_k_L']:.4f}"),
        ("hOneRangeUnadj", f"{h1['class_effect_range_m0_oct']:.2f}"),
        ("hOneRangeAdj", f"{h1['class_effect_range_m2_oct']:.2f}"),
        ("hOneRTwoTortPct", f"{100 * r1['r2_class_on_log2_tortuosity']:.1f}"),
        ("hOneMedTort", f"{2 ** r1['median_log2_tortuosity_all']:.2f}"),
        ("hOneFracDLgtDE", pct(r1["frac_DL_gt_DE"], 0)),
        ("hOneKTwoN", fint(r1["k2_subset"]["n"])),
        ("hOneKTwoBelowPct", pct(r1["k2_subset"]["frac_DL_le_DE"], 0)),
        ("tortMin", f"{min(torts):.2f}"),
        ("tortMax", f"{max(torts):.2f}"),
        ("minClsName", cls_rows[0]["cell_class"]),
        ("minClsDL", f"{cls_rows[0]['cell_median_D_L_pre_um']:.2f}"),
        ("maxClsName", cls_rows[-1]["cell_class"]),
        ("maxClsDL", f"{cls_rows[-1]['cell_median_D_L_pre_um']:.2f}"),
        ("clsRawFold", f"{cls_rows[-1]['cell_median_D_L_pre_um'] / cls_rows[0]['cell_median_D_L_pre_um']:.2f}"),
        ("sensBetaDE", f"{r1['sens_excluding_accessory']['beta']:.3f}"),
        ("sensDeltaRTwo", f"{r1['sens_excluding_accessory']['r2_full'] - r1['sens_excluding_accessory']['r2_DE_k_L']:.4f}"),
        # within-arbor comparison
        ("hTwoN", fint(h2["n_neurons"])),
        ("hTwoGeo", f"{h2['geomean_ratio']:.3f}"),
        ("hTwoGeoCI", f"{h2['geomean_ratio_ci95'][0]:.3f}--{h2['geomean_ratio_ci95'][1]:.3f}"),
        ("hTwoMed", f"{h2['median_ratio']:.3f}"),
        ("hTwoGeoNorm", f"{rev['H2_pre']['normalised_by_DE']['geomean_ratio']:.3f}"),
        ("hTwoDEGap", f"{rev['H2_pre']['median_DE_gap_sib_vs_nonsib_ratio']:.3f}"),
        ("hThreeDEGap", f"{rev['H3_post']['median_DE_gap_sib_vs_nonsib_ratio']:.3f}"),
        ("hThreeFarRatio", f"{h3['distance_profile'][-1]['median_cell_ratio']:.3f}"),
        ("hTwoDevPct", f"{100 * (1 - h2['geomean_ratio']):.0f}"),
        ("hThreeDevPct", f"{100 * (1 - h3['geomean_ratio']):.0f}"),
        ("hTwoOutsidePct", pct(rev["H2_pre"]["raw"]["frac_neurons_outside_10pct"], 0)),
        ("hThreeN", fint(h3["n_neurons"])),
        ("hThreeGeo", f"{h3['geomean_ratio']:.3f}"),
        ("hThreeGeoCI", f"{h3['geomean_ratio_ci95'][0]:.3f}--{h3['geomean_ratio_ci95'][1]:.3f}"),
        ("hThreeMed", f"{h3['median_ratio']:.3f}"),
        ("hThreeGeoNorm", f"{rev['H3_post']['normalised_by_DE']['geomean_ratio']:.3f}"),
        ("hThreeOutsidePct", pct(rev["H3_post"]["raw"]["frac_neurons_outside_10pct"], 0)),
        # pre/post path-length relation
        ("hFourN", fint(h4["n_connections"])),
        ("hFourG", fint(h4["n_presynaptic_clusters"])),
        ("hFourRhoMean", f"{h4['mean_normalized_cov_rho']:+.3f}"),
        ("hFourRhoCI", f"{h4['ci95_normalized_cov_rho'][0]:+.3f} to {h4['ci95_normalized_cov_rho'][1]:+.3f}"),
        ("hFourMedK", f"{r4['median_k']:.0f}"),
        ("hFourKFourPct", pct(r4["frac_k4"], 0)),
        ("fupBimodalPct", pct(fup["frac_abs_pearson_r_gt_080"])),
        ("fupParPct", pct(fup["frac_parallel_r_gt_080"])),
        ("fupAntiPct", pct(fup["frac_antiparallel_r_lt_neg080"])),
        ("nullBimodalPct", pct(r4["frac_absr_gt08_perm_null"])),
        ("linMed", f"{r4['median_linearity']:.2f}"),
        ("linLowObs", pct(terc["low"]["obs"], 0)), ("linLowNull", pct(terc["low"]["null"], 0)),
        ("linHighObs", pct(terc["high"]["obs"], 0)), ("linHighNull", pct(terc["high"]["null"], 0)),
        ("rEAbsPct", pct(r4["frac_absrE_gt08"])),
        ("fupIpsiN", fint(fup["ipsilateral_connections"]["n_connections"])),
        ("fupIpsiRho", f"{fup['ipsilateral_connections']['mean_rho_cov']:+.3f}"),
        ("fupIpsiParPct", pct(fup["ipsilateral_connections"]["frac_parallel_r_gt_080"])),
        ("fupIpsiAntiPct", pct(fup["ipsilateral_connections"]["frac_antiparallel_r_lt_neg080"])),
        ("fupContraN", fint(fup["contralateral_connections"]["n_connections"])),
        ("fupContraRho", f"{fup['contralateral_connections']['mean_rho_cov']:+.3f}"),
        ("fupContraParPct", pct(fup["contralateral_connections"]["frac_parallel_r_gt_080"])),
        ("fupContraAntiPct", pct(fup["contralateral_connections"]["frac_antiparallel_r_lt_neg080"])),
        ("fupDeltaRho", f"{fup['contralateral_minus_ipsilateral_rho_cov']['delta_rho_cov']:+.3f}"),
        ("fupTDiff", f"{fup['contralateral_minus_ipsilateral_rho_cov']['t_cr1']:.1f}"),
        ("rEIpsi", f"{r4['ipsi']['mean_rE']:+.2f}"),
        ("rEContra", f"{r4['contra']['mean_rE']:+.2f}"),
        ("contraRTwoPct", pct(r4["contra_effect_on_rho_cov"]["r2_contra_only"])),
        ("contraAdj", f"{r4['contra_effect_on_rho_cov']['adjusted_for_rE']:+.2f}"),
        ("sameSideIpsiPct", pct(r4["ipsi"]["frac_soma_same_side_of_axis"], 0)),
        ("sameSideContraPct", pct(r4["contra"]["frac_soma_same_side_of_axis"], 0)),
        # bilateral homologs
        ("hFivePairs", fint(h5["n_pairs"])),
        ("hFiveRho", f"{h5['spearman_rho_dL']:.3f}"),
        ("hFiveTortRho", f"{h5['spearman_rho_tortuosity']:.3f}"),
        ("hFiveClsNull", f"{h5r['ldl']['null_mean']:.2f}"),
        ("hFiveClsNullHi", f"{h5r['ldl']['null_95'][1]:.2f}"),
        ("hFiveRhoDE", f"{h5r['lde']['rho']:.3f}"),
        ("hFiveRhoResid", f"{h5r['resid']['rho']:.3f}"),
        ("hFiveTortNullHi", f"{max(h5r['ltort']['null_95'][1], h5r['resid']['null_95'][1]):.2f}"),
        ("revPairs", fint(rev["H5"]["n_pairs"])),
        ("revRho", f"{rev['H5']['ldl']['rho']:.3f}"),
        ("revExtPairs", fint(sup["extended_pairs"])),
        ("revExtRho", f"{sup['extended_rho']:.3f}"),
        ("hFiveExtPairs", fint(res["H5_bilateral_left_right_homolog_stereotypy"]["extended_mw_pairs_sensitivity"]["n_pairs"])),
        ("hFiveExtRho", f"{res['H5_bilateral_left_right_homolog_stereotypy']['extended_mw_pairs_sensitivity']['spearman_rho_dL']:.3f}"),
    ]
    import re
    # typographic minus for negative values (verify_paper5_v2.py maps it back to "-")
    macros = [(k, re.sub(r"(^|[\s(])-(?=\d)", lambda m: m.group(1) + BS + "textminus{}", v)) for k, v in macros]
    txt = NL.join(f"{BS}newcommand{{{BS}{k}}}{{{v}}}" for k, v in macros) + NL
    open(os.path.join(HERE, "numbers.tex"), "w", encoding="utf-8").write(txt)

    # Table 1
    t1 = [BS + "begin{tabular}{lrrrrr}", BS + "toprule",
          f"Presynaptic class & Neurons & Connections & {BS}(D_{{L,{BS}mathrm{{pre}}}}{BS}) ({BS}textmu m) & {BS}(D_E{BS}) ({BS}textmu m) & {BS}(D_{{L,{BS}mathrm{{pre}}}}/D_E{BS}) {BS}{BS}",
          BS + "midrule"]
    for r in cls_rows:
        t1.append(f"{r['cell_class']} & {r['n_presynaptic_neurons']} & {fint(r['n_connections'])} & {r['cell_median_D_L_pre_um']:.2f} & "
                  f"{r['cell_median_D_E_um']:.2f} & {r['cell_median_tortuosity_DL_over_DE']:.2f} {BS}{BS}")
    t1 += [BS + "bottomrule", BS + "end{tabular}"]
    open(os.path.join(HERE, "tab_classes.tex"), "w", encoding="utf-8").write(NL.join(t1) + NL)

    # Table 2
    pm = {r["bin_um"]: r for r in h2["distance_profile"]}
    qm = {r["bin_um"]: r for r in h3["distance_profile"]}
    t2 = [BS + "begin{tabular}{lrrrrrrrr}", BS + "toprule",
          f" & {BS}multicolumn{{4}}{{c}}{{Presynaptic arbor ({BS}(L_{BS}mathrm{{pre}}{BS}))}} & {BS}multicolumn{{4}}{{c}}{{Postsynaptic arbor ({BS}(L_{BS}mathrm{{post}}{BS}))}} {BS}{BS}",
          f"{BS}cmidrule(lr){{2-5}}{BS}cmidrule(lr){{6-9}}",
          f"3D separation ({BS}textmu m) & Neurons & Sibling & Non-sibling & Ratio & Neurons & Sibling & Non-sibling & Ratio {BS}{BS}",
          BS + "midrule"]
    for b in ["1-2", "2-5", "5-10", "10-20", "20-40", "40-100"]:
        p, q = pm[b], qm[b]
        t2.append(f"{b.replace('-', '--')} & {fint(p['n_neurons'])} & {p['median_sibling_dL_um']:.2f} & {p['median_nonsibling_dL_um']:.2f} & {p['median_cell_ratio']:.3f} & "
                  f"{fint(q['n_neurons'])} & {q['median_sibling_dL_um']:.2f} & {q['median_nonsibling_dL_um']:.2f} & {q['median_cell_ratio']:.3f} {BS}{BS}")
    t2 += [BS + "bottomrule", BS + "end{tabular}"]
    open(os.path.join(HERE, "tab_within_arbor.tex"), "w", encoding="utf-8").write(NL.join(t2) + NL)

    # ---------------- figures ----------------
    cn = pd.read_parquet(os.path.join(CACHE, "connections.parquet"))
    nr = pd.read_parquet(os.path.join(CACHE, "neurons.parquet"))
    soma = set(nr.skid[nr.has_soma])
    side = dict(zip(nr.skid, nr.side))
    cls = dict(zip(nr.skid, nr.cls))
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1
    keep = {r["cell_class"] for r in cls_rows}
    s1 = cn[cn.pre.isin(soma) & cn.pre.map(cls).isin(keep) & (cn.DLpre > 1e-6) & (cn.DE > 1e-6) & (cn.meanLpre > 1e-6)]
    x, y = np.log10(s1.DE.to_numpy()), np.log10(s1.DLpre.to_numpy())
    slope, icpt = np.polyfit(x, y, 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.8, 3.6), gridspec_kw={"width_ratios": [1.05, 1.15]})
    hb = a.hexbin(x, y, gridsize=48, cmap="Blues", bins="log", mincnt=1)
    xs = np.linspace(x.min(), x.max(), 50)
    a.plot(xs, xs, "--", color="#333333", lw=1.1, label="equality, $D_L = D_E$")
    a.plot(xs, icpt + slope * xs, color="#c0392b", lw=1.4, label=f"least-squares fit, slope {slope:.2f}")
    a.set_xlabel(r"$\log_{10}$ 3D spread $D_E$ ($\mu$m)")
    a.set_ylabel(r"$\log_{10}$ path-length dispersion $D_{L,\mathrm{pre}}$ ($\mu$m)")
    a.set_title(f"A. {fint(len(s1))} connections", fontweight="bold")
    a.legend(loc="upper left", frameon=False)
    fig.colorbar(hb, ax=a, label="connections")
    yp = np.arange(len(cls_rows))
    b.scatter([r["cell_median_D_L_pre_um"] for r in cls_rows], yp - 0.14, color="#1f4e78", s=26, label=r"$D_{L,\mathrm{pre}}$", zorder=3)
    b.scatter([r["cell_median_D_E_um"] for r in cls_rows], yp + 0.14, color="#e67e22", marker="s", s=22, label=r"$D_E$", zorder=3)
    for i, r in enumerate(cls_rows):
        b.plot([r["cell_median_D_E_um"], r["cell_median_D_L_pre_um"]], [i + 0.14, i - 0.14], color="#999999", lw=0.7)
    b.set_yticks(yp)
    b.set_yticklabels([r["cell_class"] for r in cls_rows])
    b.set_xlabel(r"median over neurons ($\mu$m)")
    b.set_title("B. Medians per cell class", fontweight="bold")
    b.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig1_scaling_collapse.pdf"))
    plt.close(fig)

    # Figure 2
    q = cn[(cn.k >= 4) & cn.pre.isin(soma) & cn.post.isin(soma) & ((cn.varLpre + cn.varLpost) > 1e-9) & (cn.varSum > 1e-9)].dropna(subset=["rL"]).copy()
    q["lat"] = [("ipsi" if side[p] == side[o] else "contra") if side[p] in "LR" and side[o] in "LR" else "unknown" for p, o in zip(q.pre, q.post)]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(10.2, 3.3), gridspec_kw={"width_ratios": [1.05, 1.1, 0.8]})
    bins_lab = ["1-2", "2-5", "5-10", "10-20", "20-40", "40-100"]
    xx = np.arange(len(bins_lab))
    a.axhspan(0.9, 10 / 9, color="#eaf4ea", zorder=0, label=r"$\pm10\%$ margin")
    a.axhline(1.0, color="#555555", lw=0.8, ls="--")
    a.plot(xx, [pm[k]["median_cell_ratio"] for k in bins_lab], "-o", color="#1f4e78", ms=4.5, label=f"presynaptic arbors (n={fint(h2['n_neurons'])})")
    a.plot(xx, [qm[k]["median_cell_ratio"] for k in bins_lab], "-s", color="#c0392b", ms=4.5, label=f"postsynaptic arbors (n={fint(h3['n_neurons'])})")
    a.set_xticks(xx)
    a.set_xticklabels(bins_lab)
    a.set_ylim(0.8, 1.15)
    a.set_xlabel(r"3D separation of the pair ($\mu$m)")
    a.set_ylabel(r"sibling / non-sibling $|\Delta L|$ (median over neurons)")
    a.set_title("A. Sibling vs non-sibling pairs", fontweight="bold")
    a.legend(loc="lower left", frameon=False)
    edges = np.linspace(-1, 1, 21)
    ctr = 0.5 * (edges[1:] + edges[:-1])
    kk = q.k.to_numpy()
    # n-matched null density of Pearson r for independent variables, mixed over the observed k
    rr = np.linspace(-0.999, 0.999, 400)
    dens = np.zeros_like(rr)
    for n, cnt in zip(*np.unique(kk, return_counts=True)):
        f = (1 - rr ** 2) ** ((n - 4) / 2.0)
        dens += cnt * f / np.trapezoid(f, rr)
    dens /= len(kk)
    for lab, col in [("ipsi", "#1f4e78"), ("contra", "#c0392b")]:
        v = q[q.lat == lab].rL
        b.hist(v, bins=edges, density=True, histtype="step", lw=1.6, color=col,
               label=f"{'ipsilateral' if lab == 'ipsi' else 'contralateral'} pairs (n={fint(len(v))})")
    b.plot(rr, dens, color="#777777", ls="--", lw=1.2, label="null (independent, same $k$)")
    b.set_xlabel(r"within-connection $r(L_{\mathrm{pre}}, L_{\mathrm{post}})$, $k\geq4$")
    b.set_ylabel("density")
    b.set_title(r"B. Pre/post path-length correlation", fontweight="bold")
    b.legend(loc="upper center", frameon=False)
    labs = ["low", "mid", "high"]
    obs = [terc[l_]["obs"] for l_ in labs]
    nul = [terc[l_]["null"] for l_ in labs]
    xb = np.arange(3)
    c.bar(xb - 0.18, obs, width=0.36, color="#1f4e78", label="observed")
    c.bar(xb + 0.18, nul, width=0.36, color="#bbbbbb", label="permutation null")
    c.set_xticks(xb)
    c.set_xticklabels(["low", "middle", "high"])
    c.set_xlabel("linearity of the contact cloud (tercile)")
    c.set_ylabel(r"fraction with $|r| > 0.8$")
    c.set_title(r"C. Strong $|r|$ vs linearity", fontweight="bold")
    c.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig2_within_arbor_and_fasciculation.pdf"))
    plt.close(fig)

    # Figure 3
    old = pd.read_parquet(PIPE_NEURONS)
    base = cn[(cn.DLpre > 1e-6) & (cn.DE > 1e-6)]
    per = base.groupby("pre").DLpre.median()
    xl, xr, seen = [], [], set()
    for sk, p, h in zip(old.skeleton_id, old.pair_partner_strict, old.hemisphere):
        if p <= 0 or sk in seen or p in seen or sk not in per.index or p not in per.index:
            continue
        l_, r_ = (sk, p) if h == "L" else (p, sk)
        xl.append(math.log2(per[l_])); xr.append(math.log2(per[r_])); seen.update([sk, p])
    assert len(xl) == h5["n_pairs"], (len(xl), h5["n_pairs"])
    assert abs(stats.spearmanr(xl, xr).statistic - h5["spearman_rho_dL"]) < 5e-4
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.8, 3.5))
    a.scatter(xl, xr, s=11, alpha=0.45, color="#1f4e78", edgecolors="none")
    lim = [min(xl + xr) - 0.3, max(xl + xr) + 0.3]
    a.plot(lim, lim, "--", color="#333333", lw=1.0)
    a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel(r"left neuron: median $\log_2 D_{L,\mathrm{pre}}$ ($\mu$m)")
    a.set_ylabel(r"right neuron: median $\log_2 D_{L,\mathrm{pre}}$ ($\mu$m)")
    a.set_title(f"A. {h5['n_pairs']} left--right homologous pairs".replace("--", "-"), fontweight="bold")
    keys = [("ldl", r"$D_{L,\mathrm{pre}}$"), ("lde", r"$D_E$"), ("ltort", r"$D_{L,\mathrm{pre}}/D_E$"), ("resid", r"$D_{L,\mathrm{pre}}$ | $D_E$")]
    xb = np.arange(len(keys))
    b.bar(xb - 0.12, [h5r[k]["rho"] for k, _ in keys], width=0.42, color="#1f4e78", label="homologous pairs")
    for i, (k, _) in enumerate(keys):
        lo, hi = h5r[k]["null_95"]
        b.plot([i + 0.24, i + 0.24], [lo, hi], color="#888888", lw=7, alpha=0.7, solid_capstyle="butt",
               label="same-class random pairing (95% range)" if i == 0 else None)
        b.plot([i + 0.24], [h5r[k]["null_mean"]], marker="_", color="#333333", ms=9)
    b.set_ylim(-0.08, 0.78)
    b.axhline(0, color="#444444", lw=0.8)
    b.set_xticks(xb)
    b.set_xticklabels([t for _, t in keys])
    b.set_ylabel(r"Spearman $\rho$ (left vs right)")
    b.set_title("B. Homolog similarity vs null", fontweight="bold")
    b.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig3_bilateral_homologs.pdf"))
    plt.close(fig)
    print("numbers.tex, tables and figures written")


if __name__ == "__main__":
    main()
