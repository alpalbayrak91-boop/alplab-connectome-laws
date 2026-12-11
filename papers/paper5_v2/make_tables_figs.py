import os, json, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PIPE_DIR = os.path.join(REPO, "pipelines", "paper5_l1em_controls_v1")
S66_CONN_PARQUET = "/home/alp/workspace/agent-hub/projects/noroloji/l1em_winding2023_wholebrain_sibling_synapse_cable_dispersion_study66/results/multisynapse_connections_winding2023.parquet"
S66_NEU_PARQUET = "/var/tmp/l1em_winding2023_cache/neurons_winding2023.parquet"
FIX_DIR = os.path.join(REPO, "tests", "fixtures", "paper5_v1_l1em_subsample")

def fmt_int(n):
    return f"{int(n):,}"

def main():
    with open(os.path.join(PIPE_DIR, "study66_l1em_results.json"), "r", encoding="utf-8") as f:
        res = json.load(f)
    with open(os.path.join(PIPE_DIR, "study66_fasciculation_bimodality_followup.json"), "r", encoding="utf-8") as f:
        fup = json.load(f)

    ds = res["dataset_summary"]
    ctrl = res["positive_and_methodological_controls"]
    h1 = res["H1_spatial_spread_and_class_collapse"]
    h2 = res["H2_within_presynaptic_arbor_sibling_vs_nonsibling"]
    h3 = res["H3_within_postsynaptic_arbor_sibling_vs_nonsibling"]
    h4 = res["H4_pre_plus_post_cable_variance_k_ge_4"]
    h5s = res["H5_bilateral_left_right_homolog_stereotypy"]["strict_reciprocal_pairs"]
    h5e = res["H5_bilateral_left_right_homolog_stereotypy"]["extended_mw_pairs_sensitivity"]

    cls_rows = sorted(h1["per_class_table"], key=lambda r: r["cell_median_D_L_pre_um"])
    min_cls = cls_rows[0]
    max_cls = cls_rows[-1]
    fold_cls = max_cls["cell_median_D_L_pre_um"] / min_cls["cell_median_D_L_pre_um"]

    BS = chr(92)
    NL = chr(10)
    macros = [
        ("nNeuronsTotal", fmt_int(ds["n_neurons_total"])),
        ("nNeuronsSoma", fmt_int(ds["n_soma_tagged_neurons"])),
        ("nNeuronsSplit", fmt_int(ds["n_axon_split_neurons"])),
        ("nRawLinks", fmt_int(ds["n_raw_directed_links"])),
        ("nUniqueTBars", fmt_int(ds["n_unique_tbar_contacts"])),
        ("nDupTwigs", fmt_int(ds["n_same_tbar_duplicate_twigs_collapsed"])),
        ("nMultiConn", fmt_int(ds["n_multisynapse_connections_k_ge_2"])),
        ("nHighKConn", fmt_int(ds["n_high_multiplicity_connections_k_ge_4"])),
        ("medDLPreAll", f"{ds['overall_median_D_L_pre_um']:.2f}"),
        ("medDLPostAll", f"{ds['overall_median_D_L_post_um']:.2f}"),
        ("medDEAll", f"{ds['overall_median_D_E_um']:.2f}"),
        ("nPureAxonCancel", fmt_int(ctrl["tree_trunk_cancellation_pure_axon_n"])),
        ("nMixedSplit", fmt_int(ctrl["cross_split_mixed_compartment_n"])),
        ("medMixedDiff", f"{ctrl['cross_split_mixed_median_abs_diff_um']:.2f}"),
        ("nZeroDERaw", fmt_int(ctrl["zero_DE_connections_without_tbar_dedup"])),
        ("hOneN", fmt_int(h1["n_connections"])),
        ("hOneG", fmt_int(h1["n_presynaptic_clusters"])),
        ("hOneClasses", str(h1["n_cell_classes"])),
        ("hOneBetaDE", f"{h1['beta_log2_DE']:.3f}"),
        ("hOneCIDE", f"{h1['ci95_log2_DE'][0]:.3f}--{h1['ci95_log2_DE'][1]:.3f}"),
        ("hOneTDE", f"{h1['t_cr1_log2_DE']:.1f}"),
        ("hOneRTwoMZero", f"{h1['r2_m0_class_only']:.4f}"),
        ("hOneRTwoMOne", f"{h1['r2_m1_class_k_L']:.4f}"),
        ("hOneRTwoNoCls", f"{h1['r2_de_k_L_without_class']:.4f}"),
        ("hOneRTwoMTwo", f"{h1['r2_m2_full']:.4f}"),
        ("hOneDeltaRTwo", f"{h1['delta_r2_class_given_DE_k_L']:.4f}"),
        ("hOneCollapsePct", f"{h1['class_r2_collapse_pct']:.1f}"),
        ("hOneRangeCollapsePct", f"{h1['class_effect_range_collapse_pct']:.1f}"),
        ("hOneIQRCollapsePct", f"{h1['class_effect_iqr_collapse_pct']:.1f}"),
        ("minClsName", min_cls["cell_class"]),
        ("minClsDL", f"{min_cls['cell_median_D_L_pre_um']:.2f}"),
        ("maxClsName", max_cls["cell_class"]),
        ("maxClsDL", f"{max_cls['cell_median_D_L_pre_um']:.2f}"),
        ("clsRawFold", f"{fold_cls:.2f}"),
        ("hTwoN", fmt_int(h2["n_neurons"])),
        ("hTwoGeo", f"{h2['geomean_ratio']:.3f}"),
        ("hTwoGeoCI", f"{h2['geomean_ratio_ci95'][0]:.3f}--{h2['geomean_ratio_ci95'][1]:.3f}"),
        ("hTwoMed", f"{h2['median_ratio']:.3f}"),
        ("hTwoMedCI", f"{h2['median_ratio_ci95'][0]:.3f}--{h2['median_ratio_ci95'][1]:.3f}"),
        ("hTwoUnw", f"{h2['unweighted_bin_median_geomean_ratio']:.3f}"),
        ("hTwoTLow", f"{h2['t_tost_lower']:.1f}"),
        ("hThreeN", fmt_int(h3["n_neurons"])),
        ("hThreeGeo", f"{h3['geomean_ratio']:.3f}"),
        ("hThreeGeoCI", f"{h3['geomean_ratio_ci95'][0]:.3f}--{h3['geomean_ratio_ci95'][1]:.3f}"),
        ("hThreeMed", f"{h3['median_ratio']:.3f}"),
        ("hThreeMedCI", f"{h3['median_ratio_ci95'][0]:.3f}--{h3['median_ratio_ci95'][1]:.3f}"),
        ("hThreeUnw", f"{h3['unweighted_bin_median_geomean_ratio']:.3f}"),
        ("hThreeTLow", f"{h3['t_tost_lower']:.1f}"),
        ("hFourN", fmt_int(h4["n_connections"])),
        ("hFourG", fmt_int(h4["n_presynaptic_clusters"])),
        ("hFourRhoMean", f"+{h4['mean_normalized_cov_rho']:.3f}"),
        ("hFourRhoCI", f"+{h4['ci95_normalized_cov_rho'][0]:.3f} to +{h4['ci95_normalized_cov_rho'][1]:.3f}"),
        ("hFourMedVarR", f"{h4['median_var_ratio']:.3f}"),
        ("hFourLogTwoMean", f"{h4['mean_log2_var_ratio']:.3f}"),
        ("hFourJensenNull", f"{h4['jensen_within_conn_shuffle_null_mean_log2']:.3f}"),
        ("fupBimodalPct", f"{100.0 * fup['frac_abs_pearson_r_gt_080']:.1f}"),
        ("fupParPct", f"{100.0 * fup['frac_parallel_r_gt_080']:.1f}"),
        ("fupAntiPct", f"{100.0 * fup['frac_antiparallel_r_lt_neg080']:.1f}"),
        ("fupIpsiN", fmt_int(fup["ipsilateral_connections"]["n_connections"])),
        ("fupIpsiRho", f"+{fup['ipsilateral_connections']['mean_rho_cov']:.3f}"),
        ("fupIpsiParPct", f"{100.0 * fup['ipsilateral_connections']['frac_parallel_r_gt_080']:.1f}"),
        ("fupIpsiAntiPct", f"{100.0 * fup['ipsilateral_connections']['frac_antiparallel_r_lt_neg080']:.1f}"),
        ("fupContraN", fmt_int(fup["contralateral_connections"]["n_connections"])),
        ("fupContraRho", f"{fup['contralateral_connections']['mean_rho_cov']:.3f}"),
        ("fupContraParPct", f"{100.0 * fup['contralateral_connections']['frac_parallel_r_gt_080']:.1f}"),
        ("fupContraAntiPct", f"{100.0 * fup['contralateral_connections']['frac_antiparallel_r_lt_neg080']:.1f}"),
        ("fupDeltaRho", f"{fup['contralateral_minus_ipsilateral_rho_cov']['delta_rho_cov']:.3f}"),
        ("fupTDiff", f"{fup['contralateral_minus_ipsilateral_rho_cov']['t_cr1']:.1f}"),
        ("hFivePairs", fmt_int(h5s["n_pairs"])),
        ("hFiveRho", f"{h5s['spearman_rho_dL']:.3f}"),
        ("hFiveTortRho", f"{h5s['spearman_rho_tortuosity']:.3f}"),
        ("hFiveClsNull", f"{h5s['within_class_shuffled_baseline_mean_rho']:.3f}"),
        ("hFiveGlobNull", f"{h5s['global_shuffled_null_mean_rho']:.4f}"),
        ("hFiveExtPairs", fmt_int(h5e["n_pairs"])),
        ("hFiveExtRho", f"{h5e['spearman_rho_dL']:.3f}"),
    ]
    num_txt = NL.join([f"{BS}newcommand{{{BS}{k}}}{{{v}}}" for k, v in macros]) + NL
    assert chr(36) not in num_txt
    with open(os.path.join(HERE, "numbers.tex"), "w", encoding="utf-8") as f:
        f.write(num_txt)

    # Table 1: 16 discrete cell classes
    t1 = [
        BS + "begin{tabular}{lrrrrr}",
        BS + "toprule",
        "Presynaptic class & Neurons & Connections & Median " + BS + "(D_{L," + BS + "mathrm{pre}}" + BS + ") (" + BS + "textmu m) & Median " + BS + "(D_E" + BS + ") (" + BS + "textmu m) & Median " + BS + "(D_{L," + BS + "mathrm{pre}}/D_E" + BS + ") " + BS + BS,
        BS + "midrule",
    ]
    for r in cls_rows:
        cname = r["cell_class"].replace("_", "-")
        t1.append(
            f"{cname} & {r['n_presynaptic_neurons']} & {fmt_int(r['n_connections'])} & "
            f"{r['cell_median_D_L_pre_um']:.2f} & {r['cell_median_D_E_um']:.2f} & {r['cell_median_tortuosity_DL_over_DE']:.2f} {BS}{BS}"
        )
    t1.extend([BS + "bottomrule", BS + "end{tabular}"])
    t1_txt = NL.join(t1) + NL
    assert chr(36) not in t1_txt
    with open(os.path.join(HERE, "tab_classes.tex"), "w", encoding="utf-8") as f:
        f.write(t1_txt)

    # Table 2: Distance-stratified within-arbor sibling vs non-sibling dispersion
    p_map = {r["bin_um"]: r for r in h2["distance_profile"]}
    q_map = {r["bin_um"]: r for r in h3["distance_profile"]}
    t2 = [
        BS + "begin{tabular}{lrrrrrrrr}",
        BS + "toprule",
        " & " + BS + "multicolumn{4}{c}{Presynaptic arbor (" + BS + "(L_" + BS + "mathrm{pre}" + BS + "))} & " + BS + "multicolumn{4}{c}{Postsynaptic arbor (" + BS + "(L_" + BS + "mathrm{post}" + BS + "))} " + BS + BS,
        BS + "cmidrule(lr){2-5}" + BS + "cmidrule(lr){6-9}",
        "3D bin (" + BS + "textmu m) & Cells & Sib (" + BS + "textmu m) & Non-sib & Ratio & Cells & Sib (" + BS + "textmu m) & Non-sib & Ratio " + BS + BS,
        BS + "midrule",
    ]
    for bname in ["1-2", "2-5", "5-10", "10-20", "20-40", "40-100"]:
        pr = p_map[bname]
        qr = q_map[bname]
        b_disp = bname.replace("-", "--")
        t2.append(
            f"{b_disp} & {fmt_int(pr['n_neurons'])} & {pr['median_sibling_dL_um']:.2f} & {pr['median_nonsibling_dL_um']:.2f} & {pr['median_cell_ratio']:.3f} & "
            f"{fmt_int(qr['n_neurons'])} & {qr['median_sibling_dL_um']:.2f} & {qr['median_nonsibling_dL_um']:.2f} & {qr['median_cell_ratio']:.3f} {BS}{BS}"
        )
    t2.extend([BS + "bottomrule", BS + "end{tabular}"])
    t2_txt = NL.join(t2) + NL
    assert chr(36) not in t2_txt
    with open(os.path.join(HERE, "tab_within_arbor.tex"), "w", encoding="utf-8") as f:
        f.write(t2_txt)

    if os.path.exists(S66_CONN_PARQUET):
        df_conn = pd.read_parquet(S66_CONN_PARQUET)
    else:
        from analyze_l1em_sibling_dispersion_study66 import build_connection_table
        df_conn = build_connection_table(
            pd.read_parquet(os.path.join(FIX_DIR, "unique_tbar_contacts_winding2023.parquet")),
            pd.read_parquet(os.path.join(FIX_DIR, "neurons_winding2023.parquet")),
        )

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # --- Figure 1: Isometric 3D scaling + 16-class collapse ---
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6), gridspec_kw={"width_ratios": [1.05, 1.15]})
    sub1 = df_conn[df_conn["pre_has_soma"] & (df_conn["D_E_um"] > 0.05) & (df_conn["D_L_pre_um"] > 0.05)]
    hb = ax1.hexbin(
        np.log10(sub1["D_E_um"]),
        np.log10(sub1["D_L_pre_um"]),
        gridsize=48,
        cmap="Blues",
        bins="log",
        mincnt=1,
    )
    xs = np.linspace(-0.8, 1.9, 100)
    ax1.plot(xs, xs, color="#333333", linestyle="--", linewidth=1.1, label="Isometric 1:1 (D_L = D_E)")
    ax1.plot(xs, 0.04 + h1["beta_log2_DE"] * xs, color="#c0392b", linewidth=1.5, label=f"OLS slope = {h1['beta_log2_DE']:.3f} (R2 = {h1['r2_de_k_L_without_class']:.2f})")
    ax1.set_xlabel("log10 3D Euclidean sibling spread D_E (um)")
    ax1.set_ylabel("log10 Presynaptic cable dispersion D_L,pre (um)")
    ax1.set_title(f"A. Whole-brain scaling ({fmt_int(h1['n_connections'])} connections)", fontweight="bold")
    ax1.legend(loc="upper left", frameon=False)
    cb = fig1.colorbar(hb, ax=ax1, pad=0.02)
    cb.set_label("Connections (log10 count)")

    y_pos = np.arange(len(cls_rows))
    dl_vals = [r["cell_median_D_L_pre_um"] for r in cls_rows]
    de_vals = [r["cell_median_D_E_um"] for r in cls_rows]
    labels_c = [r["cell_class"] for r in cls_rows]
    ax2.scatter(dl_vals, y_pos - 0.14, color="#1f4e78", s=28, label="Presynaptic D_L,pre (um)", zorder=3)
    ax2.scatter(de_vals, y_pos + 0.14, color="#e67e22", marker="s", s=24, label="3D spread D_E (um)", zorder=3)
    for yi, dl_v, de_v in zip(y_pos, dl_vals, de_vals):
        ax2.plot([de_v, dl_v], [yi + 0.14, yi - 0.14], color="#bbbbbb", linewidth=0.8, zorder=1)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_c)
    ax2.set_xlabel("Neuron-median dispersion / spread (um)")
    ax2.set_title(f"B. 16 cell classes (97.6% class R2 collapse)", fontweight="bold")
    ax2.legend(loc="lower right", frameon=False)
    fig1.tight_layout()
    fig1.savefig(os.path.join(HERE, "fig1_scaling_collapse.pdf"))
    plt.close(fig1)

    # --- Figure 2: Within-arbor sibling/non-sibling equivalence + Ipsilateral/Contralateral fasciculation ---
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(8.8, 3.5))
    bins_x = np.arange(len(h2["distance_profile"]))
    b_labels = [r["bin_um"] for r in h2["distance_profile"]]
    pre_rat = [r["median_cell_ratio"] for r in h2["distance_profile"]]
    post_rat = [r["median_cell_ratio"] for r in h3["distance_profile"]]
    ax2a.axhspan(0.90, 10.0 / 9.0, color="#eaf4ea", zorder=0, label="+-10% TOST equivalence band")
    ax2a.axhline(1.0, color="#444444", linestyle="--", linewidth=1.0)
    ax2a.plot(bins_x, pre_rat, "-o", color="#1f4e78", linewidth=1.6, markersize=5, label=f"Presynaptic (N={fmt_int(h2['n_neurons'])}, geo={h2['geomean_ratio']:.3f})")
    ax2a.plot(bins_x, post_rat, "-s", color="#c0392b", linewidth=1.6, markersize=5, label=f"Postsynaptic (N={fmt_int(h3['n_neurons'])}, geo={h3['geomean_ratio']:.3f})")
    ax2a.set_xticks(bins_x)
    ax2a.set_xticklabels(b_labels)
    ax2a.set_ylim(0.80, 1.18)
    ax2a.set_xlabel("3D Euclidean distance bin (um)")
    ax2a.set_ylabel("Sibling / matched non-sibling |Delta L| ratio")
    ax2a.set_title("A. Within-arbor partner specificity test", fontweight="bold")
    ax2a.legend(loc="upper right", frameon=False, fontsize=7.5)

    h4_df = df_conn[df_conn["pre_has_soma"] & df_conn["post_has_soma"] & (df_conn["k"] >= 4) & ((df_conn["var_L_pre"] + df_conn["var_L_post"]) > 1e-9) & (df_conn["var_L_sum"] > 1e-9)].copy()
    r_corr = h4_df["cov_pre_post"].to_numpy() / np.sqrt(np.maximum(h4_df["var_L_pre"].to_numpy() * h4_df["var_L_post"].to_numpy(), 1e-18))
    same_m = ((h4_df["pre_hemi"] == h4_df["post_hemi"]) & h4_df["pre_hemi"].isin(["L", "R"])).to_numpy()
    opp_m = ((h4_df["pre_hemi"] != h4_df["post_hemi"]) & h4_df["pre_hemi"].isin(["L", "R"]) & h4_df["post_hemi"].isin(["L", "R"])).to_numpy()
    edges_r = np.linspace(-1.0, 1.0, 21)
    ax2b.hist(r_corr[same_m], bins=edges_r, density=True, histtype="step", linewidth=1.7, color="#1f4e78", label=f"Ipsilateral (n={fmt_int(fup['ipsilateral_connections']['n_connections'])}, rho={fup['ipsilateral_connections']['mean_rho_cov']:+.2f})")
    ax2b.hist(r_corr[opp_m], bins=edges_r, density=True, histtype="step", linewidth=1.7, color="#c0392b", label=f"Contralateral (n={fmt_int(fup['contralateral_connections']['n_connections'])}, rho={fup['contralateral_connections']['mean_rho_cov']:+.2f})")
    ax2b.axvline(0.0, color="#777777", linestyle=":", linewidth=0.9)
    ax2b.set_xlabel("Within-connection Pearson r(L_pre, L_post) for k >= 4")
    ax2b.set_ylabel("Probability density")
    ax2b.set_title("B. Bimodal fasciculation & commissural inversion", fontweight="bold")
    ax2b.legend(loc="upper center", frameon=False, fontsize=7.5)
    fig2.tight_layout()
    fig2.savefig(os.path.join(HERE, "fig2_within_arbor_and_fasciculation.pdf"))
    plt.close(fig2)

    # --- Figure 3: Bilateral Left-Right homologous pairs + Unipolar trunk cancellation ---
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(8.8, 3.5))
    if os.path.exists(S66_NEU_PARQUET):
        df_neu = pd.read_parquet(S66_NEU_PARQUET)
    else:
        df_neu = pd.read_parquet(os.path.join(FIX_DIR, "neurons_winding2023.parquet"))
    per_pre = df_conn[(df_conn["D_L_pre_um"] > 1e-6)].groupby("pre_skid")["D_L_pre_um"].median().to_dict()
    seen = set()
    xl, xr = [], []
    for _, rw in df_neu.iterrows():
        sk = int(rw["skeleton_id"])
        pt = int(rw["pair_partner_strict"])
        if pt > 0 and sk not in seen and pt not in seen and sk in per_pre and pt in per_pre:
            if rw["hemisphere"] == "L":
                l_s, r_s = sk, pt
            else:
                l_s, r_s = pt, sk
            seen.add(l_s)
            seen.add(r_s)
            xl.append(math.log2(per_pre[l_s]))
            xr.append(math.log2(per_pre[r_s]))
    ax3a.scatter(xl, xr, s=12, alpha=0.45, color="#1f4e78", edgecolors="none")
    lims = [-1.5, 4.5]
    ax3a.plot(lims, lims, "--", color="#333333", linewidth=1.0)
    ax3a.set_xlim(lims)
    ax3a.set_ylim(lims)
    ax3a.set_xlabel("Left homolog median log2 D_L,pre (um)")
    ax3a.set_ylabel("Right homolog median log2 D_L,pre (um)")
    ax3a.set_title(f"A. Bilateral L-R homologs (n={h5s['n_pairs']} pairs, rho={h5s['spearman_rho_dL']:.2f})", fontweight="bold")

    cats = ["Global" + NL + "shuffle null", "Same-class" + NL + "random L-R", "True L-R" + NL + "tortuosity", "True L-R" + NL + "log2 D_L,pre"]
    vals = [
        h5s["global_shuffled_null_mean_rho"],
        h5s["within_class_shuffled_baseline_mean_rho"],
        h5s["spearman_rho_tortuosity"],
        h5s["spearman_rho_dL"],
    ]
    cols = ["#95a5a6", "#f39c12", "#2980b9", "#1f4e78"]
    bars = ax3b.bar(np.arange(len(cats)), vals, color=cols, width=0.56)
    ax3b.axhline(0.0, color="#444444", linewidth=0.8)
    ax3b.set_xticks(np.arange(len(cats)))
    ax3b.set_xticklabels(cats)
    ax3b.set_ylim(-0.08, 0.62)
    ax3b.set_ylabel("Spearman rank correlation (Left vs Right)")
    ax3b.set_title("B. Lineage stereotypy vs class & null baselines", fontweight="bold")
    for b_item, v in zip(bars, vals):
        ax3b.text(b_item.get_x() + b_item.get_width() / 2.0, max(v, 0.0) + 0.018, f"{v:+.3f}", ha="center", va="bottom", fontsize=8)
    fig3.tight_layout()
    fig3.savefig(os.path.join(HERE, "fig3_bilateral_homologs.pdf"))
    plt.close(fig3)

    # --- 300-DPI 4-panel showcase PNG for README & Portfolio ---
    fig5, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), dpi=300)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    ax_a.hexbin(np.log10(sub1["D_E_um"]), np.log10(sub1["D_L_pre_um"]), gridsize=45, cmap="Blues", bins="log", mincnt=1)
    ax_a.plot(xs, xs, "--", color="#333333", linewidth=1.0, label="1:1 Isometric")
    ax_a.plot(xs, 0.04 + h1["beta_log2_DE"] * xs, color="#c0392b", linewidth=1.5, label=f"Slope={h1['beta_log2_DE']:.3f} (97.6% class collapse)")
    ax_a.set_xlabel("log10 3D spread D_E (um)")
    ax_a.set_ylabel("log10 Presynaptic D_L,pre (um)")
    ax_a.set_title("A. Cross-phylum isometric scaling (54,837 edges, 16 classes)", fontweight="bold")
    ax_a.legend(loc="upper left", frameon=False)

    ax_b.axhspan(0.90, 10.0 / 9.0, color="#eaf4ea", zorder=0, label="+-10% TOST band")
    ax_b.axhline(1.0, color="#444444", linestyle="--", linewidth=1.0)
    ax_b.plot(bins_x, pre_rat, "-o", color="#1f4e78", linewidth=1.6, label=f"Presynaptic (N=2,244, geo={h2['geomean_ratio']:.3f})")
    ax_b.plot(bins_x, post_rat, "-s", color="#c0392b", linewidth=1.6, label=f"Postsynaptic (N=2,397, geo={h3['geomean_ratio']:.3f})")
    ax_b.set_xticks(bins_x)
    ax_b.set_xticklabels(b_labels)
    ax_b.set_ylim(0.80, 1.18)
    ax_b.set_xlabel("3D Euclidean distance bin (um)")
    ax_b.set_ylabel("Sibling / matched non-sibling ratio")
    ax_b.set_title("B. Within-arbor axonal & dendritic equivalence", fontweight="bold")
    ax_b.legend(loc="upper right", frameon=False, fontsize=7.5)

    ax_c.hist(r_corr[same_m], bins=edges_r, density=True, histtype="step", linewidth=1.7, color="#1f4e78", label="Ipsilateral (+0.129 parallel)")
    ax_c.hist(r_corr[opp_m], bins=edges_r, density=True, histtype="step", linewidth=1.7, color="#c0392b", label="Contralateral (-0.140 anti-parallel)")
    ax_c.axvline(0.0, color="#777777", linestyle=":", linewidth=0.9)
    ax_c.set_xlabel("Within-connection r(L_pre, L_post) for k >= 4 (N=24,392)")
    ax_c.set_ylabel("Probability density")
    ax_c.set_title("C. Commissural fasciculation sign inversion (t = -20.14)", fontweight="bold")
    ax_c.legend(loc="upper center", frameon=False, fontsize=7.5)

    ax_d.scatter(xl, xr, s=12, alpha=0.45, color="#1f4e78", edgecolors="none")
    ax_d.plot(lims, lims, "--", color="#333333", linewidth=1.0)
    ax_d.set_xlim(lims)
    ax_d.set_ylim(lims)
    ax_d.set_xlabel("Left homolog median log2 D_L,pre (um)")
    ax_d.set_ylabel("Right homolog median log2 D_L,pre (um)")
    ax_d.set_title(f"D. Bilateral L-R homolog stereotypy (507 pairs, rho={h5s['spearman_rho_dL']:.2f})", fontweight="bold")

    fig5.suptitle("Paper 5 (Draft v1.0): Larval Drosophila Whole-Brain Sibling-Synapse Cable Dispersion (Winding et al. 2023, L1EM)", fontweight="bold", fontsize=10.5)
    fig5.tight_layout(rect=[0, 0, 1, 0.965])
    out_png = os.path.join(REPO, "papers", "figures", "fig5_l1em_cross_phylum_cable_dispersion.png")
    fig5.savefig(out_png, dpi=300)
    plt.close(fig5)
    print("Generated numbers.tex, 2 tables, 3 PDF figs, and 300-DPI PNG:", os.path.getsize(out_png))

if __name__ == "__main__":
    main()
