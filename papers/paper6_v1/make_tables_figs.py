import os, json, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PIPE_DIR = os.path.join(REPO, "pipelines", "paper6_eb_3d_overlap_v1")
EXTRACTS_DIR = os.path.join(REPO, "pipelines", "paper1_controls_v3", "extracts")
CACHE_DIR = "/var/tmp/paper1_3d_overlap_cache"
FIX_DIR = os.path.join(REPO, "tests", "fixtures", "paper6_v1_eb_3d_subsample")

def fmt_int(n):
    return f"{int(n):,}"

def main():
    with open(os.path.join(PIPE_DIR, "study71_eb_3d_overlap_results.json"), "r", encoding="utf-8") as f:
        res = json.load(f)

    h1 = res["H1_hemibrain_em_membrane_contact_area"]
    h2 = res["H2_hemibrain_3d_synapse_position_opportunity"]
    h3 = res["H3_flywire_3d_connector_position_opportunity"]
    h4 = res["H4_flywire_3d_axon_dendrite_cable_overlap"]
    h5 = res["H5_cross_brain_11_ring_classes_3d_residual_replication"]

    m_all = h1["all_membrane_apposition_share"]
    m_pre = h1["directed_presyn_partner_membrane_share"]
    vps = h1["contact_voxels_per_synapse"]
    vps_ratio = vps["median_ER5_to_EL_vox_per_syn"] / max(vps["median_ER5_to_EPG_vox_per_syn"], 1.0)

    hb4 = h2["scales"]["4.0"]
    fw4 = h3["scales"]["4.0"]
    c4 = h4["4um_primary"]
    c2 = h4["2um_sensitivity"]

    r_tbl = {r["ring_class"]: r for r in h5["per_ring_class_4um_table"]}
    no_er6_hb = [math.log2(r["hemibrain_R_residual_4um"]) for r in h5["per_ring_class_4um_table"] if r["ring_class"] != "ER6"]
    no_er6_fw = [math.log2(r["flywire_R_residual_4um"]) for r in h5["per_ring_class_4um_table"] if r["ring_class"] != "ER6"]
    r_ten = float(np.corrcoef(no_er6_hb, no_er6_fw)[0, 1])

    BS = chr(92)
    NL = chr(10)
    macros = [
        ("hbELN", str(h1["n_EL"])),
        ("hbEPGN", str(h1["n_EPG"])),
        ("memELPct", f"{100.0 * m_all['mean_EL']:.2f}"),
        ("memEPGPct", f"{100.0 * m_all['mean_EPG']:.2f}"),
        ("memRatio", f"{m_all['ratio_of_means']:.2f}"),
        ("memRatioCI", f"{m_all['ratio_ci95'][0]:.2f}--{m_all['ratio_ci95'][1]:.2f}"),
        ("memPreRatio", f"{m_pre['ratio_of_means']:.2f}"),
        ("vpsEL", fmt_int(round(vps["median_ER5_to_EL_vox_per_syn"]))),
        ("vpsEPG", fmt_int(round(vps["median_ER5_to_EPG_vox_per_syn"]))),
        ("vpsFold", f"{vps_ratio:.2f}"),
        ("hbEBPts", fmt_int(h2["n_eb_traced_synapse_points"])),
        ("fwEBLinks", fmt_int(h3["n_eb_S_directed_connector_links"])),
        ("hbObsR", f"{hb4['pooled_R_observed_EB']:.2f}"),
        ("hbSpaFour", f"{hb4['pooled_R_spatial_opportunity']:.2f}"),
        ("hbResFour", f"{hb4['pooled_R_residual_specificity']:.2f}"),
        ("hbCellFour", f"{hb4['cell_enrichment_test']['ratio_of_means']:.2f}"),
        ("hbCellFourCI", f"{hb4['cell_enrichment_test']['ratio_ci95'][0]:.2f}--{hb4['cell_enrichment_test']['ratio_ci95'][1]:.2f}"),
        ("fwObsR", f"{fw4['pooled_R_observed_EB']:.2f}"),
        ("fwSpaFour", f"{fw4['pooled_R_spatial_opportunity']:.2f}"),
        ("fwResFour", f"{fw4['pooled_R_residual_specificity']:.2f}"),
        ("fwCellFour", f"{fw4['cell_enrichment_test']['ratio_of_means']:.2f}"),
        ("fwCellFourCI", f"{fw4['cell_enrichment_test']['ratio_ci95'][0]:.2f}--{fw4['cell_enrichment_test']['ratio_ci95'][1]:.2f}"),
        ("cabERFiveTot", fmt_int(round(c4["total_ER5_EB_cable_um"]))),
        ("cabExpEL", f"{c4['mean_ER5_cable_exposure_EL_um']:.2f}"),
        ("cabExpEPG", f"{c4['mean_ER5_cable_exposure_EPG_um']:.2f}"),
        ("cabExpRatioFour", f"{c4['cable_exposure_ratio_EL_over_EPG']:.2f}"),
        ("cabExpRatioTwo", f"{c2['cable_exposure_ratio_EL_over_EPG']:.2f}"),
        ("cabSynPoolFour", f"{c4['pooled_syn_per_overlap_ratio_EL_over_EPG']:.2f}"),
        ("cabSynCellFour", f"{c4['synapses_per_overlap_test']['ratio_of_means']:.2f}"),
        ("cabSynCellFourCI", f"{c4['synapses_per_overlap_test']['ratio_ci95'][0]:.2f}--{c4['synapses_per_overlap_test']['ratio_ci95'][1]:.2f}"),
        (" cabSynPoolTwo".strip(), f"{c2['pooled_syn_per_overlap_ratio_EL_over_EPG']:.2f}"),
        ("ringRho", f"{h5['spearman_rho_log2_residual']:.3f}"),
        ("ringRTen", f"{r_ten:.3f}"),
        ("erThreeMSpaHB", f"{r_tbl['ER3m']['hemibrain_R_spatial_4um']:.2f}"),
        ("erThreeMResHB", f"{r_tbl['ER3m']['hemibrain_R_residual_4um']:.2f}"),
        ("erThreeMSpaFW", f"{r_tbl['ER3m']['flywire_R_spatial_4um']:.2f}"),
        ("erThreeMResFW", f"{r_tbl['ER3m']['flywire_R_residual_4um']:.2f}"),
        ("erThreeAResHB", f"{r_tbl['ER3a']['hemibrain_R_residual_4um']:.2f}"),
        ("erThreeAResFW", f"{r_tbl['ER3a']['flywire_R_residual_4um']:.2f}"),
    ]
    num_txt = NL.join([f"{BS}newcommand{{{BS}{k}}}{{{v}}}" for k, v in macros]) + NL
    assert chr(36) not in num_txt
    with open(os.path.join(HERE, "numbers.tex"), "w", encoding="utf-8") as f:
        f.write(num_txt)

    # Table 1: Multi-scale 3D decomposition across Hemibrain and FlyWire
    t1 = [
        BS + "begin{tabular}{lrrrrrr}",
        BS + "toprule",
        " & " + BS + "multicolumn{3}{c}{Hemibrain v1.2 (EB synapses)} & " + BS + "multicolumn{3}{c}{FlyWire m783 (EB connectors)} " + BS + BS,
        BS + "cmidrule(lr){2-4}" + BS + "cmidrule(lr){5-7}",
        "Spatial model / scale & " + BS + "(R_" + BS + "mathrm{obs}" + BS + ") & " + BS + "(R_" + BS + "mathrm{spatial}" + BS + ") & " + BS + "(R_" + BS + "mathrm{residual}" + BS + ") & " + BS + "(R_" + BS + "mathrm{obs}" + BS + ") & " + BS + "(R_" + BS + "mathrm{spatial}" + BS + ") & " + BS + "(R_" + BS + "mathrm{residual}" + BS + ") " + BS + BS,
        BS + "midrule",
    ]
    scale_labels = [
        ("inf", "Whole-EB single compartment (" + BS + "(" + BS + "sigma = " + BS + "infty" + BS + "))"),
        ("8.0", "3D Gaussian synapse field (" + BS + "(" + BS + "sigma = 8" + BS + ")" + BS + "um)"),
        ("4.0", "3D Gaussian synapse field (" + BS + "(" + BS + "sigma = 4" + BS + ")" + BS + "um, primary)"),
        ("2.0", "3D Gaussian synapse field (" + BS + "(" + BS + "sigma = 2" + BS + ")" + BS + "um, self-incl.)"),
    ]
    for sk, lbl in scale_labels:
        sh = h2["scales"][sk]
        sf = h3["scales"][sk]
        t1.append(
            f"{lbl} & {sh['pooled_R_observed_EB']:.2f} & {sh['pooled_R_spatial_opportunity']:.2f} & {sh['pooled_R_residual_specificity']:.2f} & "
            f"{sf['pooled_R_observed_EB']:.2f} & {sf['pooled_R_spatial_opportunity']:.2f} & {sf['pooled_R_residual_specificity']:.2f} {BS}{BS}"
        )
    t1.append(BS + "midrule")
    for k_v, lbl_v in [("8um_sensitivity", "3D axon--dendrite cable overlap (8" + BS + "um voxels)"), ("4um_primary", "3D axon--dendrite cable overlap (4" + BS + "um voxels, primary)"), ("2um_sensitivity", "3D axon--dendrite cable overlap (2" + BS + "um voxels)")]:
        cv = h4[k_v]
        t1.append(
            f"{lbl_v} & --- & --- & --- & {fw4['pooled_R_observed_EB']:.2f} & {cv['cable_exposure_ratio_EL_over_EPG']:.2f} & {cv['pooled_syn_per_overlap_ratio_EL_over_EPG']:.2f} {BS}{BS}"
        )
    t1.extend([BS + "bottomrule", BS + "end{tabular}"])
    t1_txt = NL.join(t1) + NL
    assert chr(36) not in t1_txt
    with open(os.path.join(HERE, "tab_multiscale.tex"), "w", encoding="utf-8") as f:
        f.write(t1_txt)

    # Table 2: 11 canonical ring classes
    t2 = [
        BS + "begin{tabular}{lrrrrrr}",
        BS + "toprule",
        " & " + BS + "multicolumn{3}{c}{Hemibrain v1.2 (" + BS + "(" + BS + "sigma = 4" + BS + ")" + BS + "um)} & " + BS + "multicolumn{3}{c}{FlyWire m783 (" + BS + "(" + BS + "sigma = 4" + BS + ")" + BS + "um)} " + BS + BS,
        BS + "cmidrule(lr){2-4}" + BS + "cmidrule(lr){5-7}",
        "Ring class & " + BS + "(R_" + BS + "mathrm{obs}" + BS + ") & " + BS + "(R_" + BS + "mathrm{spatial}" + BS + ") & " + BS + "(R_" + BS + "mathrm{residual}" + BS + ") & " + BS + "(R_" + BS + "mathrm{obs}" + BS + ") & " + BS + "(R_" + BS + "mathrm{spatial}" + BS + ") & " + BS + "(R_" + BS + "mathrm{residual}" + BS + ") " + BS + BS,
        BS + "midrule",
    ]
    for r in h5["per_ring_class_4um_table"]:
        t2.append(
            f"{r['ring_class']} & {r['hemibrain_R_obs_EB']:.2f} & {r['hemibrain_R_spatial_4um']:.2f} & {r['hemibrain_R_residual_4um']:.2f} & "
            f"{r['flywire_R_obs_EB']:.2f} & {r['flywire_R_spatial_4um']:.2f} & {r['flywire_R_residual_4um']:.2f} {BS}{BS}"
        )
    t2.extend([BS + "bottomrule", BS + "end{tabular}"])
    t2_txt = NL.join(t2) + NL
    assert chr(36) not in t2_txt
    with open(os.path.join(HERE, "tab_ring_classes.tex"), "w", encoding="utf-8") as f:
        f.write(t2_txt)

    src_dir = CACHE_DIR if os.path.exists(os.path.join(CACHE_DIR, "hemibrain_el_epg_contact_sizes.parquet")) else FIX_DIR
    nhb = pd.read_parquet(os.path.join(EXTRACTS_DIR, "nodes_hemibrain.parquet"))
    hb_cs = pd.read_parquet(os.path.join(src_dir, "hemibrain_el_epg_contact_sizes.parquet"))
    hb_pts = pd.read_parquet(os.path.join(src_dir, "hemibrain_eb_synapse_points.parquet"))

    hb_er5 = set(nhb[nhb["type"] == "ER5"]["id"].astype(np.int64))
    hb_el = sorted(nhb[nhb["type"] == "EL"]["id"].astype(np.int64).tolist())
    hb_epg = sorted(nhb[nhb["type"] == "EPG"]["id"].astype(np.int64).tolist())
    t_set = set(hb_el) | set(hb_epg)
    tot_m = {v: 0.0 for v in t_set}
    er5_m = {v: 0.0 for v in t_set}
    for r in hb_cs.itertuples(index=False):
        ba, bb, cv = int(r.body_a), int(r.body_b), float(r.contact_voxels)
        for u, v in ((ba, bb), (bb, ba)):
            if v in t_set and u != v:
                tot_m[v] += cv
                if u in hb_er5:
                    er5_m[v] += cv
    el_pcts = [100.0 * er5_m[v] / max(tot_m[v], 1.0) for v in hb_el]
    epg_pcts = [100.0 * er5_m[v] / max(tot_m[v], 1.0) for v in hb_epg]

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

    # --- Figure 1: EM physical membrane contact area + Multi-scale 3D decomposition ---
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.5))
    rng_j = np.random.default_rng(20261211)
    ax1.scatter(rng_j.normal(0.0, 0.05, len(el_pcts)), el_pcts, color="#1f4e78", s=30, alpha=0.85, label=f"EL (n={len(el_pcts)}, mean={np.mean(el_pcts):.2f}%)")
    ax1.scatter(rng_j.normal(1.0, 0.05, len(epg_pcts)), epg_pcts, color="#c0392b", s=24, alpha=0.8, label=f"EPG (n={len(epg_pcts)}, mean={np.mean(epg_pcts):.2f}%)")
    ax1.hlines([np.mean(el_pcts), np.mean(epg_pcts)], [-0.2, 0.8], [0.2, 1.2], colors=["#1f4e78", "#c0392b"], linewidths=2.2)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["EL neurons", "EPG compass neurons"])
    ax1.set_ylabel("ER5 share of physical EM membrane contact (%)")
    ax1.set_title(f"A. EM membrane contact area ({m_all['ratio_of_means']:.2f}x, AUC=1.00)", fontweight="bold")
    ax1.legend(loc="upper right", frameon=False, fontsize=7.5)

    x_sc = np.arange(4)
    sc_keys = ["inf", "8.0", "4.0", "2.0"]
    sc_lbls = ["Whole EB" + NL + "(inf)", "8 um" + NL + "kernel", "4 um" + NL + "(primary)", "2 um" + NL + "kernel"]
    ax2.plot(x_sc, [h2["scales"][k]["pooled_R_spatial_opportunity"] for k in sc_keys], "--o", color="#1f4e78", label="Hemibrain 3D spatial R_spa")
    ax2.plot(x_sc, [h2["scales"][k]["pooled_R_residual_specificity"] for k in sc_keys], "-o", color="#1f4e78", linewidth=1.8, label="Hemibrain residual R_res")
    ax2.plot(x_sc, [h3["scales"][k]["pooled_R_spatial_opportunity"] for k in sc_keys], "--s", color="#c0392b", label="FlyWire 3D spatial R_spa")
    ax2.plot(x_sc, [h3["scales"][k]["pooled_R_residual_specificity"] for k in sc_keys], "-s", color="#c0392b", linewidth=1.8, label="FlyWire residual R_res")
    ax2.axhline(1.0, color="#666666", linestyle=":", linewidth=0.9)
    ax2.set_xticks(x_sc)
    ax2.set_xticklabels(sc_lbls)
    ax2.set_ylabel("EL / EPG enrichment factor")
    ax2.set_title("B. Multi-scale 3D synapse-opportunity split", fontweight="bold")
    ax2.legend(loc="upper right", frameon=False, fontsize=7.2)
    fig1.tight_layout()
    fig1.savefig(os.path.join(HERE, "fig1_membrane_and_multiscale.pdf"))
    plt.close(fig1)

    # --- Figure 2: Direct 3D axon-dendrite cable overlap + Radial shell profile in EB ---
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(8.8, 3.5))
    v_keys = ["8um_sensitivity", "4um_primary", "2um_sensitivity"]
    v_lbls = ["8 um voxels", "4 um voxels" + NL + "(primary)", "2 um voxels"]
    vx = np.arange(3)
    w_bar = 0.34
    ax2a.bar(vx - w_bar/2, [h4[k]["cable_exposure_ratio_EL_over_EPG"] for k in v_keys], width=w_bar, color="#2980b9", label="3D ER5 cable exposure (EL/EPG)")
    ax2a.bar(vx + w_bar/2, [h4[k]["pooled_syn_per_overlap_ratio_EL_over_EPG"] for k in v_keys], width=w_bar, color="#e67e22", label="Synapses per um2 overlap (EL/EPG)")
    ax2a.axhline(1.0, color="#555555", linestyle="--", linewidth=0.9)
    ax2a.set_xticks(vx)
    ax2a.set_xticklabels(v_lbls)
    ax2a.set_ylabel("EL / EPG ratio (FlyWire m783)")
    ax2a.set_title("A. Direct 3D axon-dendrite cable overlap", fontweight="bold")
    ax2a.legend(loc="upper left", frameon=False, fontsize=7.5)

    # Radial distance from EB centroid in Hemibrain
    eb_cent = hb_pts[["x_um", "y_um", "z_um"]].median().to_numpy()
    for tp_n, kd, col_c, ls_c, lb_c in [
        ("ER5", "PreSyn", "#2c3e50", "-", "ER5 presynaptic T-bars"),
        ("EL", "PostSyn", "#1f4e78", "-", "EL postsynaptic PSDs"),
        ("EPG", "PostSyn", "#c0392b", "--", "EPG postsynaptic PSDs"),
        ("ER3m", "PreSyn", "#27ae60", ":", "ER3m presynaptic T-bars"),
    ]:
        sub_p = hb_pts[(hb_pts["type_coarse"] == tp_n) & (hb_pts["kind"] == kd)]
        if len(sub_p) > 10:
            d_rad = np.linalg.norm(sub_p[["x_um", "y_um", "z_um"]].to_numpy() - eb_cent[None, :], axis=1)
            ax2b.hist(d_rad, bins=np.linspace(0, 42, 36), density=True, histtype="step", linewidth=1.6, linestyle=ls_c, color=col_c, label=lb_c)
    ax2b.set_xlabel("3D radial distance from EB centroid (um)")
    ax2b.set_ylabel("Normalized site density")
    ax2b.set_title("B. Radial co-stratification inside EB (Hemibrain)", fontweight="bold")
    ax2b.legend(loc="upper right", frameon=False, fontsize=7.2)
    fig2.tight_layout()
    fig2.savefig(os.path.join(HERE, "fig2_cable_overlap_and_radial_shells.pdf"))
    plt.close(fig2)

    # --- Figure 3: Cross-brain 11 ring classes 3D-residual specificity ---
    fig3, ax3 = plt.subplots(1, 1, figsize=(5.8, 3.8))
    for r in h5["per_ring_class_4um_table"]:
        rc = r["ring_class"]
        xh = math.log2(r["hemibrain_R_residual_4um"])
        yf = math.log2(r["flywire_R_residual_4um"])
        col_pt = "#c0392b" if rc in ("ER5", "ER3a") else ("#27ae60" if rc == "ER3m" else ("#95a5a6" if rc == "ER6" else "#1f4e78"))
        ax3.scatter(xh, yf, color=col_pt, s=42, zorder=3)
        ax3.annotate(rc, (xh, yf), xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax3.axhline(0.0, color="#777777", linestyle=":", linewidth=0.8)
    ax3.axvline(0.0, color="#777777", linestyle=":", linewidth=0.8)
    lims3 = [-3.6, 4.2]
    ax3.plot(lims3, lims3, "--", color="#444444", linewidth=0.9, label="1:1 Cross-brain identity")
    ax3.set_xlim(lims3)
    ax3.set_ylim(lims3)
    ax3.set_xlabel("Hemibrain v1.2 log2 R_residual (4 um 3D control)")
    ax3.set_ylabel("FlyWire m783 log2 R_residual (4 um 3D control)")
    ax3.set_title(f"Cross-brain 3D-adjusted EL/EPG specificity across 11 ring classes (Spearman rho = {h5['spearman_rho_log2_residual']:.2f})", fontweight="bold", fontsize=9)
    ax3.legend(loc="lower right", frameon=False)
    fig3.tight_layout()
    fig3.savefig(os.path.join(HERE, "fig3_eleven_ring_classes_cross_brain.pdf"))
    plt.close(fig3)

    # --- 300-DPI 4-panel showcase PNG ---
    fig6, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), dpi=300)
    aa, ab, ac, ad = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    aa.scatter(rng_j.normal(0.0, 0.05, len(el_pcts)), el_pcts, color="#1f4e78", s=26, alpha=0.85, label=f"EL ({np.mean(el_pcts):.2f}%)")
    aa.scatter(rng_j.normal(1.0, 0.05, len(epg_pcts)), epg_pcts, color="#c0392b", s=22, alpha=0.8, label=f"EPG ({np.mean(epg_pcts):.2f}%)")
    aa.hlines([np.mean(el_pcts), np.mean(epg_pcts)], [-0.2, 0.8], [0.2, 1.2], colors=["#1f4e78", "#c0392b"], linewidths=2.0)
    aa.set_xticks([0, 1])
    aa.set_xticklabels(["EL neurons (18)", "EPG neurons (46)"])
    aa.set_ylabel("ER5 share of EM membrane contact (%)")
    aa.set_title(f"A. Physical EM membrane contact area ({m_all['ratio_of_means']:.2f}x, AUC=1.00)", fontweight="bold")
    aa.legend(loc="upper right", frameon=False)

    ab.plot(x_sc, [h2["scales"][k]["pooled_R_spatial_opportunity"] for k in sc_keys], "--o", color="#1f4e78", label="Hemibrain R_spatial")
    ab.plot(x_sc, [h2["scales"][k]["pooled_R_residual_specificity"] for k in sc_keys], "-o", color="#1f4e78", label="Hemibrain R_residual")
    ab.plot(x_sc, [h3["scales"][k]["pooled_R_spatial_opportunity"] for k in sc_keys], "--s", color="#c0392b", label="FlyWire R_spatial")
    ab.plot(x_sc, [h3["scales"][k]["pooled_R_residual_specificity"] for k in sc_keys], "-s", color="#c0392b", label="FlyWire R_residual")
    ab.axhline(1.0, color="#666666", linestyle=":")
    ab.set_xticks(x_sc)
    ab.set_xticklabels(["Whole EB", "8 um", "4 um", "2 um"])
    ab.set_ylabel("EL / EPG factor")
    ab.set_title("B. Multi-scale 3D synapse-opportunity decomposition", fontweight="bold")
    ab.legend(loc="upper right", frameon=False, fontsize=7.5)

    ac.bar(vx - w_bar/2, [h4[k]["cable_exposure_ratio_EL_over_EPG"] for k in v_keys], width=w_bar, color="#2980b9", label="3D ER5 cable exposure (6.58x at 4um)")
    ac.bar(vx + w_bar/2, [h4[k]["pooled_syn_per_overlap_ratio_EL_over_EPG"] for k in v_keys], width=w_bar, color="#e67e22", label="Synapses / um2 overlap (1.41x pooled, 1.63x cell)")
    ac.axhline(1.0, color="#555555", linestyle="--")
    ac.set_xticks(vx)
    ac.set_xticklabels(["8 um voxels", "4 um voxels", "2 um voxels"])
    ac.set_ylabel("EL / EPG ratio (FlyWire m783)")
    ac.set_title("C. Direct 3D axon-dendrite cable overlap (Peters rule)", fontweight="bold")
    ac.legend(loc="upper left", frameon=False, fontsize=7.5)

    for r in h5["per_ring_class_4um_table"]:
        rc = r["ring_class"]
        xh = math.log2(r["hemibrain_R_residual_4um"])
        yf = math.log2(r["flywire_R_residual_4um"])
        col_pt = "#c0392b" if rc in ("ER5", "ER3a") else ("#27ae60" if rc == "ER3m" else ("#95a5a6" if rc == "ER6" else "#1f4e78"))
        ad.scatter(xh, yf, color=col_pt, s=36)
        ad.annotate(rc, (xh, yf), xytext=(4, 2), textcoords="offset points", fontsize=7.5)
    ad.axhline(0.0, color="#777777", linestyle=":")
    ad.axvline(0.0, color="#777777", linestyle=":")
    ad.plot(lims3, lims3, "--", color="#444444", linewidth=0.9)
    ad.set_xlim(lims3)
    ad.set_ylim(lims3)
    ad.set_xlabel("Hemibrain log2 R_residual (4 um)")
    ad.set_ylabel("FlyWire log2 R_residual (4 um)")
    ad.set_title(f"D. 11 ring classes 3D-adjusted specificity (rho={h5['spearman_rho_log2_residual']:.2f})", fontweight="bold")

    fig6.suptitle("Paper 6 (Draft v1.0): Two-Stage 3D Resolution of ER5 -> EL vs EPG Specificity (Hemibrain v1.2 & FlyWire m783)", fontweight="bold", fontsize=10.2)
    fig6.tight_layout(rect=[0, 0, 1, 0.965])
    out_png = os.path.join(REPO, "papers", "figures", "fig6_eb_3d_overlap_and_membrane_controls.png")
    fig6.savefig(out_png, dpi=300)
    plt.close(fig6)
    print("Generated Paper 6 macros, 2 tables, 3 PDFs, and 300-DPI PNG:", os.path.getsize(out_png))

if __name__ == "__main__":
    main()
