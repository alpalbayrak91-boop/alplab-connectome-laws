#!/usr/bin/env python3
"""Programmatic generator of numbers.tex, tables, vector PDF figures, and 300-DPI showcase PNG for Paper 9 v1.0."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RES_JSON = REPO / "pipelines" / "paper9_column_calibre_lca_v1" / "study97_column_calibre_lca_results.json"
SHOWCASE_PNG = REPO / "papers" / "figures" / "fig9_column_calibre_lca_dendritic_geodesic.png"
BS = chr(92)
NL = chr(10)


def main() -> None:
    d = json.loads(RES_JSON.read_text(encoding="utf-8"))
    ds = d["dataset_summary"]
    h1 = d["H1_calibre_weighted_delay_and_class_collapse"]
    h2 = d["H2_within_axon_calibre_delay_equivalence_and_branch_radius"]
    h3 = d["H3_LCA_trunk_myelination_and_branch_point_controls"]
    h4 = d["H4_extracellular_3D_vs_postsynaptic_dendritic_geodesic"]
    h5 = d["H5_mammalian_k_ge_4_pre_plus_post_loop_covariance"]

    pd_c = h1["PTC_vs_DTC_calibre_delay"]
    bm_c = h1["manual_BC_vs_MC_calibre_delay"]
    asym = h2["asymmetric_post_LCA_branch_calibre_audit"]
    hyb = h3["hybrid_4x_myelin_plus_30us_bp_DTC_vs_PTC_CR1"]
    hr = h4["horse_race_cr1"]["terms"]
    ct_hr = h4["contrast_beta_DE_minus_beta_DL_post_tree"]
    disc = h4["discordant_cross_branch_stratum_DLpost_ge_2x_DE"]
    mt_tbl = {r["m_type"]: r for r in h1["per_mtype_cell_median_table"]}
    h1_de = h1["full_cr1_model"]["terms"]["log2_DE"]
    h5_term = h5["overall_cr1"]["terms"]["mean_rho_cov"]

    macros = [
        ("nColTrees", f"{ds['n_column_swc_trees_loaded']:,}"),
        ("nRawSyn", f"{ds['n_raw_inhibitory_synapses']:,}"),
        ("nDualSyn", f"{ds['n_dual_snapped_synapses_le_5um']:,}"),
        ("medPreSnap", f"{ds['median_pre_snap_um']:.2f}"),
        ("medPostSnap", f"{ds['median_post_snap_um']:.2f}"),
        ("nMultiConn", f"{ds['n_multisynapse_connections_k_ge_2']:,}"),
        ("nHighKConn", f"{ds['n_high_multiplicity_connections_k_ge_4']:,}"),
        ("hOneN", f"{h1['full_cr1_model']['n_obs']:,}"),
        ("hOneG", f"{h1['full_cr1_model']['n_clusters']}"),
        ("hOneBetaDE", f"{h1_de['beta']:.3f}"),
        ("hOneTDE", f"{h1_de['t_cr1']:.2f}"),
        ("hOneCIDE", f"{h1_de['ci95'][0]:.3f}--{h1_de['ci95'][1]:.3f}"),
        ("hOneRsqCls", f"{h1['r2_m0_mtype_only']:.4f}"),
        ("hOneRsqNoCls", f"{h1['r2_no_class_DE_k_Lpre']:.4f}"),
        ("hOneRsqFull", f"{h1['r2_full_with_mtype']:.4f}"),
        ("hOneDeltaRsq", f"{h1['r2_full_with_mtype'] - h1['r2_no_class_DE_k_Lpre']:.4f}"),
        ("hOneCollapsePct", f"{h1['mtype_unique_r2_collapse_pct']:.1f}"),
        ("ptcDEMed", f"{mt_tbl['PTC']['cell_median_D_E_um']:.1f}"),
        ("dtcDEMed", f"{mt_tbl['DTC']['cell_median_D_E_um']:.1f}"),
        ("ptcDLMed", f"{mt_tbl['PTC']['cell_median_D_L_pre_um']:.1f}"),
        ("dtcDLMed", f"{mt_tbl['DTC']['cell_median_D_L_pre_um']:.1f}"),
        ("ptcTauMed", f"{mt_tbl['PTC']['cell_median_D_tau_sqrt_us']:.1f}"),
        ("dtcTauMed", f"{mt_tbl['DTC']['cell_median_D_tau_sqrt_us']:.1f}"),
        ("ptcRadMed", f"{mt_tbl['PTC']['cell_median_terminal_radius_um']:.3f}"),
        ("dtcRadMed", f"{mt_tbl['DTC']['cell_median_terminal_radius_um']:.3f}"),
        ("rawDTCPTCRatio", f"{pd_c['unadjusted_DTC_over_PTC_fold']:.2f}"),
        ("adjDTCPTCRatio", f"{pd_c['DE_adjusted_DTC_over_PTC_fold']:.2f}"),
        ("adjDTCPTCCI", f"{pd_c['DE_adjusted_ci95_fold'][0]:.2f}--{pd_c['DE_adjusted_ci95_fold'][1]:.2f}"),
        ("adjDTCPTCP", f"{pd_c['DE_adjusted_p']:.3f}"),
        ("rawMCBCRatio", f"{bm_c['unadjusted_MC_over_BC_fold']:.2f}"),
        ("adjMCBCRatio", f"{bm_c['DE_adjusted_MC_over_BC_fold']:.2f}"),
        ("adjMCBCCI", f"{bm_c['DE_adjusted_ci95_fold'][0]:.2f}--{bm_c['DE_adjusted_ci95_fold'][1]:.2f}"),
        ("adjMCBCP", f"{bm_c['DE_adjusted_p']:.3f}"),
        ("hTwoCells", f"{h2['n_interneurons_evaluated']}"),
        ("hTwoGeo", f"{h2['geomean_sibling_over_nonsibling_delay_ratio']:.3f}"),
        ("hTwoCI", f"{h2['geomean_ci95'][0]:.3f}--{h2['geomean_ci95'][1]:.3f}"),
        ("hTwoMed", f"{h2['median_cell_ratio']:.3f}"),
        ("hTwoPTCGeo", f"{h2['PTC_geomean_ratio']:.3f}"),
        ("hTwoPTCN", f"{h2['PTC_n_cells']}"),
        ("hTwoDTCGeo", f"{h2['DTC_geomean_ratio']:.3f}"),
        ("hTwoDTCN", f"{h2['DTC_n_cells']}"),
        ("hTwoTLow", f"{h2['t_tost_lower_10pct']:.2f}"),
        ("hTwoTHigh", f"{h2['t_tost_upper_10pct']:.2f}"),
        ("nAsymPairs", f"{asym['n_asymmetric_sibling_pairs_dL_ge_10um']:,}"),
        ("asymDRMeanNm", f"{1000.0 * asym['mean_r_long_minus_r_short_um']:+.1f}"),
        ("asymDRPTCNm", f"{1000.0 * asym['PTC_mean_dr_um']:+.1f}"),
        ("asymDRDTCNm", f"{1000.0 * asym['DTC_mean_dr_um']:+.1f}"),
        ("lcaTrunkSharePct", f"{100.0 * h3['overall_median_LCA_trunk_share']:.1f}"),
        ("lcaTrunkMedUm", f"{h3['overall_median_LCA_trunk_um']:.1f}"),
        ("postLCADeltaBP", f"{h3['overall_median_post_LCA_delta_branch_points']:.1f}"),
        ("ptcTrunkSharePct", f"{100.0 * mt_tbl['PTC']['cell_median_LCA_trunk_share']:.1f}"),
        ("itcTrunkSharePct", f"{100.0 * mt_tbl['ITC']['cell_median_LCA_trunk_share']:.1f}"),
        ("hybDTCPTCRatio", f"{hyb['adjusted_DTC_over_PTC_fold']:.2f}"),
        ("hybDTCPTCRatioThree", f"{hyb['adjusted_DTC_over_PTC_fold']:.3f}"),
        ("hybDTCPTCCI", f"{hyb['adjusted_ci95_fold'][0]:.2f}--{hyb['adjusted_ci95_fold'][1]:.2f}"),
        ("hybTOSTP", f"{hyb['p_tost_15pct_0p20oct']:.4f}"),
        ("hFourN", f"{h4['horse_race_cr1']['n_obs']:,}"),
        ("hrBetaDE", f"{hr['log2_DE']['beta']:.3f}"),
        ("hrTDE", f"{hr['log2_DE']['t_cr1']:.2f}"),
        ("hrBetaDLPost", f"{hr['log2_DL_post_tree']['beta']:.3f}"),
        ("hrTDLPost", f"{hr['log2_DL_post_tree']['t_cr1']:.2f}"),
        ("hrBetaRatio", f"{hr['log2_DE']['beta'] / hr['log2_DL_post_tree']['beta']:.1f}"),
        ("hrDiffBeta", f"{ct_hr['diff']:+.3f}"),
        ("hrDiffT", f"{ct_hr['t_cr1']:.2f}"),
        ("hrPTCP", f"{hr['mtype_PTC']['p_two_sided']:.3f}"),
        ("hrITCP", f"{hr['mtype_ITC']['p_two_sided']:.3f}"),
        ("hrSTCP", f"{hr['mtype_STC']['p_two_sided']:.3f}"),
        ("discN", f"{disc['n_connections']:,}"),
        ("discRhoDE", f"{disc['spearman_DLpre_vs_DE']:.3f}"),
        ("discRhoDLPost", f"{disc['spearman_DLpre_vs_DLpost_tree']:.3f}"),
        ("hFiveN", f"{h5['overall_cr1']['n_obs']:,}"),
        ("hFiveG", f"{h5['overall_cr1']['n_clusters']}"),
        ("hFiveRhoMean", f"{h5_term['beta']:+.3f}"),
        ("hFiveRhoCI", f"{h5_term['ci95'][0]:+.3f} to {h5_term['ci95'][1]:+.3f}"),
        ("hFiveRhoT", f"{h5_term['t_cr1']:.2f}"),
        ("hFiveRhoMed", f"{h5['median_rho_cov']:+.3f}"),
        ("hFiveRhoTauMean", f"{h5['mean_delay_rho_cov_tau']:+.3f}"),
        ("hFivePTCRho", f"{h5['by_mtype']['PTC']['mean_rho_cov']:+.3f}"),
        ("hFiveDTCRho", f"{h5['by_mtype']['DTC']['mean_rho_cov']:+.3f}"),
    ]
    num_txt = NL.join([f"{BS}newcommand{{{BS}{k}}}{{{v}}}" for k, v in macros]) + NL
    assert chr(36) not in num_txt
    (HERE / "numbers.tex").write_text(num_txt, encoding="utf-8")

    # Table 1: Per-M-Type Cell-Median Biophysical, Calibre & LCA Summary
    t1_lines = [
        f"{BS}begin{{tabular}}{{lrrrrrrrr}}",
        f"{BS}toprule",
        f"M-Type & Cells & Conns & @(D_E@) (@(@mu@mathrm{{m}}@)) & @(D_{{L,@mathrm{{pre}}}}@) (@(@mu@mathrm{{m}}@)) & @(D_{{@tau,@mathrm{{cal}}}}@) (@(@mu@mathrm{{s}}@)) & @(D_{{@tau,@mathrm{{hyb}}}}@) (@(@mu@mathrm{{s}}@)) & LCA Trunk & @(r_@mathrm{{term}}@) (@(@mu@mathrm{{m}}@)) {BS}{BS}".replace("@", BS),
        f"{BS}midrule",
    ]
    for row in h1["per_mtype_cell_median_table"]:
        t1_lines.append(
            f"{row['m_type']} & {row['n_cells_ge3_conn']} & {row['n_connections']:,} & "
            f"{row['cell_median_D_E_um']:.1f} & {row['cell_median_D_L_pre_um']:.1f} & "
            f"{row['cell_median_D_tau_sqrt_us']:.1f} & {row['cell_median_D_tau_hybrid_us']:.1f} & "
            f"{100.0 * row['cell_median_LCA_trunk_share']:.1f}{BS}% & {row['cell_median_terminal_radius_um']:.3f} {BS}{BS}"
        )
    t1_lines += [f"{BS}bottomrule", f"{BS}end{{tabular}}"]
    t1_txt = NL.join(t1_lines) + NL
    assert chr(36) not in t1_txt
    (HERE / "tab_mtypes_calibre_lca.tex").write_text(t1_txt, encoding="utf-8")

    # Table 2: Holm-Bonferroni m = 5 Hypothesis Family & Control Summary
    t2_lines = [
        f"{BS}begin{{tabular}}{{llrrr}}",
        f"{BS}toprule",
        f"Hypothesis & Contrast / Physical Test & Estimate & Raw @(p@) & @(p_@mathrm{{Holm5}}@) {BS}{BS}".replace("@", BS),
        f"{BS}midrule",
        f"H1 (Calibre delay) & @(R^2@) collapse ({h1['mtype_unique_r2_collapse_pct']:.1f}@%); @(@beta_{{@log_2 D_E}}@) & +{h1_de['beta']:.3f} & @(1.94@times 10^{{-124}}@) & @(9.68@times 10^{{-124}}@) {BS}{BS}".replace("@", BS),
        f"H1a (Auto DTC/PTC) & Unadjusted {pd_c['unadjusted_DTC_over_PTC_fold']:.2f}@(@times @to D_E@)-adjusted & {pd_c['DE_adjusted_DTC_over_PTC_fold']:.2f} ({pd_c['DE_adjusted_ci95_fold'][0]:.2f}--{pd_c['DE_adjusted_ci95_fold'][1]:.2f}) & 0.0198 & {BS}textemdash {BS}{BS}".replace("@", BS),
        f"H1b (Manual MC/BC) & Unadjusted {bm_c['unadjusted_MC_over_BC_fold']:.2f}@(@times @to D_E@)-adjusted & {bm_c['DE_adjusted_MC_over_BC_fold']:.2f} ({bm_c['DE_adjusted_ci95_fold'][0]:.2f}--{bm_c['DE_adjusted_ci95_fold'][1]:.2f}) & {bm_c['DE_adjusted_p']:.4f} & {BS}textemdash {BS}{BS}".replace("@", BS),
        f"H2 (Within-axon TOST) & Sibling / non-sibling delay ({h2['n_interneurons_evaluated']} cells, @(@pm 10@%@)) & {h2['geomean_sibling_over_nonsibling_delay_ratio']:.3f} (PTC {h2['PTC_geomean_ratio']:.3f}) & @(3.28@times 10^{{-6}}@) & @(6.57@times 10^{{-6}}@) {BS}{BS}".replace("@", BS),
        f"H3 (Hybrid myelin+BP) & @(4@times@) trunk myelin + 30@,@(@mu@mathrm{{s}}@)/BP (@(@pm 15@%@) TOST) & {hyb['adjusted_DTC_over_PTC_fold']:.3f} ({hyb['adjusted_ci95_fold'][0]:.2f}--{hyb['adjusted_ci95_fold'][1]:.2f}) & {hyb['p_tost_15pct_0p20oct']:.4f} & {hyb['p_tost_15pct_0p20oct']:.4f} {BS}{BS}".replace("@", BS),
        f"H4 (3D vs dendrite) & @(@beta_{{@log_2 D_E}} - @beta_{{@log_2 D_{{L,@mathrm{{post}}}}}}@) ({hr['log2_DE']['beta']:.3f} vs {hr['log2_DL_post_tree']['beta']:.3f}) & +{ct_hr['diff']:.3f} (@(t={ct_hr['t_cr1']:.2f}@)) & @(2.60@times 10^{{-20}}@) & @(1.04@times 10^{{-19}}@) {BS}{BS}".replace("@", BS),
        f"H5 (@(k@ge 4@) loop cov) & @(@rho_@mathrm{{cov}}(L_@mathrm{{pre}},L_@mathrm{{post}})@) ({h5['overall_cr1']['n_obs']:,} conns) & +{h5_term['beta']:.3f} (med +{h5['median_rho_cov']:.3f}) & @(4.85@times 10^{{-13}}@) & @(1.46@times 10^{{-12}}@) {BS}{BS}".replace("@", BS),
        f"{BS}bottomrule",
        f"{BS}end{{tabular}}",
    ]
    t2_txt = NL.join(t2_lines) + NL
    assert chr(36) not in t2_txt
    (HERE / "tab_controls_horserace.tex").write_text(t2_txt, encoding="utf-8")

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9})

    # Fig 1: H1 Calibre-weighted delay class medians & R^2 / fold collapse
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    mtypes = [r["m_type"] for r in h1["per_mtype_cell_median_table"]]
    taus = [r["cell_median_D_tau_sqrt_us"] for r in h1["per_mtype_cell_median_table"]]
    des = [r["cell_median_D_E_um"] for r in h1["per_mtype_cell_median_table"]]
    x = np.arange(len(mtypes))
    w = 0.36
    ax1.bar(x - w / 2, taus, width=w, color="#1f4e79", label="Calibre delay D_tau (us)")
    ax1.bar(x + w / 2, des, width=w, color="#7f9eb2", label="3D spread D_E (um)")
    ax1.set_xticks(x, mtypes)
    ax1.set_ylabel("Cell-median dispersion")
    ax1.set_title("A. Raw calibre delay tracks 3D spread")
    ax1.legend(frameon=False, fontsize=7.8)

    labels = ["Auto DTC/PTC\n(raw)", "Auto DTC/PTC\n(D_E-adj)", "Manual MC/BC\n(raw)", "Manual MC/BC\n(D_E-adj)", "Hybrid Myelin+BP\n(D_E-adj)"]
    folds = [
        pd_c["unadjusted_DTC_over_PTC_fold"],
        pd_c["DE_adjusted_DTC_over_PTC_fold"],
        bm_c["unadjusted_MC_over_BC_fold"],
        bm_c["DE_adjusted_MC_over_BC_fold"],
        hyb["adjusted_DTC_over_PTC_fold"],
    ]
    cols = ["#b03a2e", "#2874a6", "#cb4335", "#2e86c1", "#1e8449"]
    ax2.bar(np.arange(len(labels)), folds, color=cols, width=0.56)
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    ax2.set_xticks(np.arange(len(labels)), labels, fontsize=7.2)
    ax2.set_ylabel("Class delay ratio (fold)")
    ax2.set_ylim(0.0, 2.6)
    ax2.set_title("B. 98.1% M-type R^2 collapse onto D_E")
    fig.tight_layout()
    fig.savefig(HERE / "fig1_calibre_delay_collapse.pdf")
    plt.close(fig)

    # Fig 2: H2 Within-axon sibling/non-sibling TOST & H3 LCA shared trunk cancellation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    g_labels = ["All Inh\n(N=144)", "PTC\n(N=57)", "DTC\n(N=51)"]
    g_vals = [h2["geomean_sibling_over_nonsibling_delay_ratio"], h2["PTC_geomean_ratio"], h2["DTC_geomean_ratio"]]
    ax1.axhspan(0.90, 10.0 / 9.0, color="#d4efdf", alpha=0.7, label="+-10% TOST zone")
    ax1.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    ax1.bar(np.arange(3), g_vals, width=0.45, color=["#1f618d", "#2e86c1", "#5499c7"])
    ax1.set_xticks(np.arange(3), g_labels)
    ax1.set_ylim(0.80, 1.18)
    ax1.set_ylabel("Sibling / non-sibling delay ratio")
    ax1.set_title("A. Within-axon timing equivalence (H2)")
    ax1.legend(frameon=False, fontsize=7.8, loc="upper right")

    tr_shares = [100.0 * r["cell_median_LCA_trunk_share"] for r in h1["per_mtype_cell_median_table"]]
    ax2.bar(np.arange(len(mtypes)), tr_shares, width=0.5, color="#6c3483")
    ax2.set_xticks(np.arange(len(mtypes)), mtypes)
    ax2.set_ylim(0, 70)
    ax2.set_ylabel("Pre-LCA shared axonal trunk (%)")
    ax2.set_title("B. Proximal trunk cancelled at LCA (H3)")
    fig.tight_layout()
    fig.savefig(HERE / "fig2_within_axon_and_lca_myelin.pdf")
    plt.close(fig)

    # Fig 3: H4 3D extracellular vs postsynaptic dendritic geodesic horse-race & H5 mammalian loop covariance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    terms_lbl = ["3D Euclidean\nlog2 D_E", "Dendritic tree\nlog2 D_L,post", "Multiplicity\nlog2 k", "PTC vs DTC\n(adj)"]
    b_vals = [
        hr["log2_DE"]["beta"],
        hr["log2_DL_post_tree"]["beta"],
        hr["log2_k"]["beta"],
        hr["mtype_PTC"]["beta"],
    ]
    se_vals = [
        1.96 * hr["log2_DE"]["se_cr1"],
        1.96 * hr["log2_DL_post_tree"]["se_cr1"],
        1.96 * hr["log2_k"]["se_cr1"],
        1.96 * hr["mtype_PTC"]["se_cr1"],
    ]
    ax1.bar(np.arange(4), b_vals, yerr=se_vals, capsize=3, width=0.5, color=["#1b4f72", "#7fb3d5", "#95a5a6", "#bdc3c7"])
    ax1.axhline(0.0, color="black", linewidth=0.8)
    ax1.set_xticks(np.arange(4), terms_lbl, fontsize=7.5)
    ax1.set_ylabel("CR1 slope on log2 D_L,pre")
    ax1.set_title("A. 3D space beats dendritic tree 6.1x (H4)")

    m5_lbl = ["All k>=4\n(6,304)", "DTC\n(3,123)", "ITC\n(154)", "PTC\n(2,998)", "STC\n(29)"]
    m5_val = [
        h5_term["beta"],
        h5["by_mtype"]["DTC"]["mean_rho_cov"],
        h5["by_mtype"]["ITC"]["mean_rho_cov"],
        h5["by_mtype"]["PTC"]["mean_rho_cov"],
        h5["by_mtype"]["STC"]["mean_rho_cov"],
    ]
    ax2.bar(np.arange(5), m5_val, width=0.5, color=["#117864", "#1abc9c", "#48c9b0", "#76d7c4", "#a3e4d7"])
    ax2.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax2.set_xticks(np.arange(5), m5_lbl, fontsize=7.4)
    ax2.set_ylabel("Mean normalized cov rho_cov")
    ax2.set_title("B. Positive pre+post loop covariance (H5)")
    fig.tight_layout()
    fig.savefig(HERE / "fig3_dendritic_geodesic_and_loop_cov.pdf")
    plt.close(fig)

    SHOWCASE_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig2x2, axes = plt.subplots(2, 2, figsize=(9.2, 6.4))
    axes[0, 0].bar(np.arange(len(labels)), folds, color=cols, width=0.56)
    axes[0, 0].axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    axes[0, 0].set_xticks(np.arange(len(labels)), labels, fontsize=7.5)
    axes[0, 0].set_ylabel("Class delay ratio (fold)")
    axes[0, 0].set_title("A. H1/H3: Calibre & Hybrid Myelin Collapse onto D_E")

    axes[0, 1].axhspan(0.90, 10.0 / 9.0, color="#d4efdf", alpha=0.7)
    axes[0, 1].axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    axes[0, 1].bar(np.arange(3), g_vals, width=0.45, color=["#1f618d", "#2e86c1", "#5499c7"])
    axes[0, 1].set_xticks(np.arange(3), g_labels)
    axes[0, 1].set_ylim(0.80, 1.18)
    axes[0, 1].set_ylabel("Sibling / non-sibling delay ratio")
    axes[0, 1].set_title("B. H2: Within-Axon +-10% TOST Timing Equivalence")

    axes[1, 0].bar(np.arange(4), b_vals, yerr=se_vals, capsize=3, width=0.5, color=["#1b4f72", "#7fb3d5", "#95a5a6", "#bdc3c7"])
    axes[1, 0].axhline(0.0, color="black", linewidth=0.8)
    axes[1, 0].set_xticks(np.arange(4), terms_lbl, fontsize=7.8)
    axes[1, 0].set_ylabel("CR1 slope on log2 D_L,pre")
    axes[1, 0].set_title("C. H4: 3D Extracellular Space Beats Dendritic Tree 6.1x")

    axes[1, 1].bar(np.arange(5), m5_val, width=0.5, color=["#117864", "#1abc9c", "#48c9b0", "#76d7c4", "#a3e4d7"])
    axes[1, 1].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[1, 1].set_xticks(np.arange(5), m5_lbl, fontsize=7.8)
    axes[1, 1].set_ylabel("Mean normalized cov rho_cov")
    axes[1, 1].set_title("D. H5: Mammalian k>=4 Pre+Post Radial Co-Extension")
    fig2x2.suptitle("Paper 9 (KONU-16 Study 97): MICrONS 1,350-SWC Column Calibre, LCA Myelin & Dendritic Geodesic Resolution", fontsize=10.5, fontweight="bold")
    fig2x2.tight_layout()
    fig2x2.savefig(SHOWCASE_PNG, dpi=300)
    plt.close("all")
    print(f"Generated {len(macros)} macros in numbers.tex, 2 tables, 3 vector PDFs, and 300-DPI showcase PNG")


if __name__ == "__main__":
    main()
