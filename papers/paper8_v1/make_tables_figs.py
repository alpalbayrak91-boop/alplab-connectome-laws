#!/usr/bin/env python3
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RES_JSON = REPO / "pipelines" / "paper8_patchseq_morpho_v1" / "study81_patchseq_morpho_results.json"
SHOWCASE_PNG = REPO / "papers" / "figures" / "fig8_patchseq_3d_morphology_capacitance_temp.png"
BS = chr(92)
NL = chr(10)

def fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = p / (10.0 ** exp)
        return f"@({mant:.2f}@times 10^{{{exp}}}@)".replace("@", BS)
    return f"{p:.4f}"

def main():
    d = json.loads(RES_JSON.read_text(encoding="utf-8"))
    h1 = d["H1_vibratome_cut_depth_audit"]
    h2 = d["H2_same_cell_3D_cable_scaling"]
    h3 = d["H3_capacitance_visibility_and_Rm_eff"]
    h4 = d["H4_joint_morphology_and_sag_conductance"]
    h5 = d["H5_recording_temperature_34C_vs_25C_scala2021"]

    b23 = h3["berg2021_L23_IT_same_cell_3D_human_vs_mouse"]
    l5it = h3["dalley2026_L5_three_species_same_cell_3D"]["L5 IT"]["by_species"]
    l5mv = h1["three_species_L5_multivariable_Rin_with_A3D_and_Zcut_CR1"]["terms"]

    macros = [
        ("hOneN", str(h1["human_log2_A3D_on_Zcut_within_subclass_CR1"]["n_cells"])),
        ("hOneDonors", str(h1["human_log2_A3D_on_Zcut_within_subclass_CR1"]["n_donors"])),
        ("zCutAreaBeta", f"{h1['human_log2_A3D_on_Zcut_within_subclass_CR1']['Z_cut_per_100um']['beta']:+.3f}"),
        ("zCutRinBeta", f"{h1['human_log2_Rin_on_Zcut_within_subclass_CR1']['Z_cut_per_100um']['beta']:+.3f}"),
        ("cableBivBeta", f"{h2['bivariate_log2_Rin_on_log2_A3D_CR1']['terms']['log2_A_3D']['beta']:.3f}"),
        ("cableBivRsq", f"{h2['bivariate_log2_Rin_on_log2_A3D_CR1']['r2']:.3f}"),
        ("cableWithinBeta", f"{h2['within_subclass_log2_Rin_on_log2_A3D_CR1']['log2_A_3D']['beta']:.3f}"),
        ("perisomBeta", f"{h2['perisomatic_vs_apical_surface_area_decomposition_CR1']['terms']['log2_A_perisomatic']['beta']:.3f}"),
        ("apicalBeta", f"{h2['perisomatic_vs_apical_surface_area_decomposition_CR1']['terms']['log2_A_apical']['beta']:.3f}"),
        ("bergHumN", str(b23["Rm_eff_kOhm_cm2"]["human"]["n_cells"])),
        ("bergHumD", str(b23["Rm_eff_kOhm_cm2"]["human"]["n_donors"])),
        ("bergMseN", str(b23["Rm_eff_kOhm_cm2"]["mouse"]["n_cells"])),
        ("bergMseD", str(b23["Rm_eff_kOhm_cm2"]["mouse"]["n_donors"])),
        ("bergAreaRatio", f"{b23['A_3D_um2']['donor_ratio_human_over_mouse']:.2f}"),
        ("bergRinRatio", f"{b23['R_in_MOhm']['donor_ratio_human_over_mouse']:.2f}"),
        ("bergRmHum", f"{b23['Rm_eff_kOhm_cm2']['human']['donor_mean']:.2f}"),
        ("bergRmMse", f"{b23['Rm_eff_kOhm_cm2']['mouse']['donor_mean']:.2f}"),
        ("bergRmRatio", f"{b23['Rm_eff_kOhm_cm2']['donor_ratio_human_over_mouse']:.2f}"),
        ("bergEtaRatio", f"{b23['eta_vis']['donor_ratio_human_over_mouse']:.2f}"),
        ("lFiveHumRm", f"{l5it['human']['Rm_eff_donor_mean_kOhm_cm2']:.2f}"),
        ("lFiveMacRm", f"{l5it['macaque']['Rm_eff_donor_mean_kOhm_cm2']:.2f}"),
        ("lFiveMseRm", f"{l5it['mouse']['Rm_eff_donor_mean_kOhm_cm2']:.2f}"),
        ("lFiveHumArea", f"{l5it['human']['A_3D_donor_mean_um2']:,.0f}"),
        ("lFiveMacArea", f"{l5it['macaque']['A_3D_donor_mean_um2']:,.0f}"),
        ("lFiveHumMacAdjOct", f"{l5mv['human_vs_macaque_oct']['beta']:+.3f}"),
        ("lFiveHumMacAdjP", f"{l5mv['human_vs_macaque_oct']['p_two_sided']:.3f}"),
        ("sagBetaNoSC", f"{h4['multivariable_A3D_plus_sag_plus_Zcut_CR1']['terms']['combined_sag']['beta']:.2f}"),
        ("sagBetaWithSC", f"{h4['within_subclass_A3D_plus_sag_plus_Zcut_CR1']['combined_sag']['beta']:.2f}"),
        ("jointRsq", f"{h4['within_subclass_A3D_plus_sag_plus_Zcut_CR1']['r2']:.3f}"),
        ("tempUDROct", f"{h5['UDR']['cr1_log2_shift_34C_minus_25C']['beta']:.3f}"),
        ("tempUDRFold", f"{h5['UDR']['fold_34C_over_25C_adjusted']:.2f}"),
        ("tempRinOct", f"{h5['R_in_MOhm']['cr1_log2_shift_34C_minus_25C']['beta']:.3f}"),
        ("tempRinFold", f"{h5['R_in_MOhm']['fold_34C_over_25C_adjusted']:.2f}"),
        ("tempTauOct", f"{h5['tau_ms']['cr1_log2_shift_34C_minus_25C']['beta']:.3f}"),
        ("tempCappOct", f"{h5['C_app_pF']['cr1_log2_shift_34C_minus_25C']['beta']:+.3f}"),
        ("tempCappP", f"{h5['C_app_pF']['cr1_log2_shift_34C_minus_25C']['p_two_sided']:.3f}"),
    ]
    num_txt = NL.join([f"{BS}newcommand{{{BS}{k}}}{{{v}}}" for k, v in macros]) + NL
    assert chr(36) not in num_txt
    (HERE / "numbers.tex").write_text(num_txt, encoding="utf-8")

    # Table 1: 9 Human Cortical Excitatory Subclasses Same-Cell 3D Morpho-Electric Summary
    t1_lines = [
        f"{BS}begin{{tabular}}{{lrrrrrrrr}}",
        f"{BS}toprule",
        f"Human Subclass & Cells & Donors & @(R_@mathrm{{in}}@) (@(@mathrm{{M@Omega}}@)) & @(A_@mathrm{{3D}}@) (@(@text{{@textmu m}}^2@)) & @(C_@mathrm{{anat}}@) (pF) & @(C_@mathrm{{app}}@) (pF) & @(R_{{m,@mathrm{{eff}}}}@) (@(@mathrm{{k@Omega@,cm^2}}@)) & Sag {BS}{BS}".replace("@", BS),
        f"{BS}midrule",
    ]
    for row in h2["human_9_subclasses_morphoelectric_summary"]:
        t1_lines.append(
            f"{row['subclass']} & {row['n_cells']} & {row['n_donors']} & "
            f"{row['R_in_median_MOhm']:.1f} & {row['A_3D_median_um2']:,.0f} & "
            f"{row['C_anat_median_pF']:.1f} & {row['C_app_median_pF']:.1f} & "
            f"{row['Rm_eff_median_kOhm_cm2']:.2f} & {row['sag_median']:.3f} {BS}{BS}"
        )
    t1_lines += [f"{BS}bottomrule", f"{BS}end{{tabular}}"]
    t1_txt = NL.join(t1_lines) + NL
    assert chr(36) not in t1_txt
    (HERE / "tab_human_subclasses_morpho.tex").write_text(t1_txt, encoding="utf-8")

    # Table 2: Cross-Species Same-Cell 3D Comparisons & Recording Temperature Calibration
    t2_lines = [
        f"{BS}begin{{tabular}}{{lrrrrrrr}}",
        f"{BS}toprule",
        f"Cohort / Stratum & Cells & Donors & @(R_@mathrm{{in}}@) (@(@mathrm{{M@Omega}}@)) & @(A_@mathrm{{3D}}@) (@(@text{{@textmu m}}^2@)) & @(C_@mathrm{{app}}@) (pF) & @(@eta_@mathrm{{vis}}@) & @(R_{{m,@mathrm{{eff}}}}@) (@(@mathrm{{k@Omega@,cm^2}}@)) {BS}{BS}".replace("@", BS),
        f"{BS}midrule",
        (
            f"Berg L2/3 IT Human & {b23['R_in_MOhm']['human']['n_cells']} & {b23['R_in_MOhm']['human']['n_donors']} & "
            f"{b23['R_in_MOhm']['human']['donor_mean']:.1f} & {b23['A_3D_um2']['human']['donor_mean']:,.0f} & "
            f"{b23['C_app_pF']['human']['donor_mean']:.1f} & {b23['eta_vis']['human']['donor_mean']:.2f} & "
            f"{b23['Rm_eff_kOhm_cm2']['human']['donor_mean']:.2f} {BS}{BS}"
        ),
        (
            f"Berg L2/3 IT Mouse & {b23['R_in_MOhm']['mouse']['n_cells']} & {b23['R_in_MOhm']['mouse']['n_donors']} & "
            f"{b23['R_in_MOhm']['mouse']['donor_mean']:.1f} & {b23['A_3D_um2']['mouse']['donor_mean']:,.0f} & "
            f"{b23['C_app_pF']['mouse']['donor_mean']:.1f} & {b23['eta_vis']['mouse']['donor_mean']:.2f} & "
            f"{b23['Rm_eff_kOhm_cm2']['mouse']['donor_mean']:.2f} {BS}{BS}"
        ),
        f"{BS}midrule",
    ]
    for sc_k in ["L5 IT", "L5 ET"]:
        bsp = h3["dalley2026_L5_three_species_same_cell_3D"][sc_k]["by_species"]
        for sp_k, sp_t in [("human", "Human"), ("macaque", "Macaque"), ("mouse", "Mouse")]:
            if sp_k in bsp:
                r = bsp[sp_k]
                t2_lines.append(
                    f"Dalley {sc_k} {sp_t} & {r['n_cells']} & {r['n_donors']} & "
                    f"{r['R_in_donor_mean_MOhm']:.1f} & {r['A_3D_donor_mean_um2']:,.0f} & "
                    f"{r['C_app_donor_mean_pF']:.1f} & {r['eta_vis_donor_mean']:.2f} & "
                    f"{r['Rm_eff_donor_mean_kOhm_cm2']:.2f} {BS}{BS}"
                )
    t2_lines += [f"{BS}bottomrule", f"{BS}end{{tabular}}"]
    t2_txt = NL.join(t2_lines) + NL
    assert chr(36) not in t2_txt
    (HERE / "tab_cross_species_and_temp.tex").write_text(t2_txt, encoding="utf-8")

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: Vibratome Cut-Depth & Sub-Isopotential 3D Cable Scaling Across 9 Human Subclasses
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    z_area = h1["human_log2_A3D_on_Zcut_within_subclass_CR1"]["Z_cut_per_100um"]
    z_rin = h1["human_log2_Rin_on_Zcut_within_subclass_CR1"]["Z_cut_per_100um"]
    y_z = np.array([1, 0])
    betas_z = [z_area["beta"], z_rin["beta"]]
    errs_z = [z_area["beta"] - z_area["ci95"][0], z_rin["beta"] - z_rin["ci95"][0]]
    ax1.axvline(0, color="#666666", linestyle="--", linewidth=1.0)
    ax1.errorbar(betas_z, y_z, xerr=errs_z, fmt="o", color="#1b6ca8", markersize=7, capsize=4, linewidth=2.0)
    ax1.set_yticks(y_z)
    ax1.set_yticklabels(["Reconstructed 3D area\nlog2(A_3D) per +100 um", "Somatic input resistance\nlog2(R_in) per +100 um"])
    ax1.set_xlabel("Within-subclass CR1 shift (octaves per +100 um Z_cut)")
    ax1.set_title("A. Vibratome slice-cut depth truncation (H1)", fontweight="bold", loc="left")
    ax1.set_xlim(-1.5, 1.35)

    sc_rows = h2["human_9_subclasses_morphoelectric_summary"]
    xs_a = np.array([r["A_3D_median_um2"] / 1000.0 for r in sc_rows])
    ys_r = np.array([r["R_in_median_MOhm"] for r in sc_rows])
    ns_c = np.array([r["n_cells"] for r in sc_rows])
    ax2.scatter(xs_a, ys_r, s=30 + 2.2 * ns_c, color="#2b8cbe", alpha=0.82, edgecolors="#084081")
    for r in sc_rows:
        ax2.annotate(r["subclass"], (r["A_3D_median_um2"] / 1000.0, r["R_in_median_MOhm"]), xytext=(4, 3), textcoords="offset points", fontsize=8.0)
    grid_a = np.linspace(10.0, 62.0, 100)
    b0 = h2["bivariate_log2_Rin_on_log2_A3D_CR1"]["terms"]["intercept"]["beta"]
    b1 = h2["bivariate_log2_Rin_on_log2_A3D_CR1"]["terms"]["log2_A_3D"]["beta"]
    ax2.plot(grid_a, 2.0 ** (b0 + b1 * np.log2(grid_a * 1000.0)), "-", color="#d95f02", linewidth=2.0, label=f"Observed cable slope beta = {b1:.3f}")
    ref_r = ys_r[0] * ((xs_a[0] / grid_a) ** 1.0)
    ax2.plot(grid_a, ref_r, "--", color="#777777", linewidth=1.3, label="Isopotential sphere beta = -1.000")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Reconstructed 3D surface area A_3D (10^3 um^2)")
    ax2.set_ylabel("Somatic input resistance R_in (MOhm)")
    ax2.set_title("B. Sub-isopotential 3D scaling across 9 subclasses (H2)", fontweight="bold", loc="left")
    ax2.legend(frameon=False, fontsize=8.0, loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE / "fig1_cut_depth_and_cable_scaling.pdf")
    plt.close(fig)

    # Figure 2: Cross-Species Effective Membrane Resistance Rm_eff & Primate L5 Attenuation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    labels_rm = ["Berg L2/3 IT\nMouse (39d)", "Berg L2/3 IT\nHuman (30d)", "Dalley L5 IT\nMouse (10d)", "Dalley L5 IT\nMacaque (7d)", "Dalley L5 IT\nHuman (26d)"]
    vals_rm = [
        b23["Rm_eff_kOhm_cm2"]["mouse"]["donor_mean"],
        b23["Rm_eff_kOhm_cm2"]["human"]["donor_mean"],
        l5it["mouse"]["Rm_eff_donor_mean_kOhm_cm2"],
        l5it["macaque"]["Rm_eff_donor_mean_kOhm_cm2"],
        l5it["human"]["Rm_eff_donor_mean_kOhm_cm2"],
    ]
    cols_rm = ["#9ecae1", "#08519c", "#fdd0a2", "#fd8d3c", "#d94801"]
    xb = np.arange(len(labels_rm))
    ax1.bar(xb, vals_rm, width=0.58, color=cols_rm)
    for i, v in enumerate(vals_rm):
        ax1.text(i, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(xb)
    ax1.set_xticklabels(labels_rm, fontsize=8.0)
    ax1.set_ylim(0, 35.5)
    ax1.set_ylabel("Donor-mean R_m,eff = R_in * A_3D (kOhm*cm^2)")
    ax1.set_title("A. Primate vs rodent jump & primate conservation (H3)", fontweight="bold", loc="left")

    mv_keys = ["L5_IT_vs_ET_oct", "log2_A_3D", "Z_cut_per_100um", "mouse_vs_macaque_oct", "human_vs_macaque_oct"]
    mv_lbls = ["L5 IT vs L5 ET", "log2(A_3D) slope", "Z_cut (per +100 um)", "Mouse vs Macaque", "Human vs Macaque"]
    ym = np.arange(len(mv_keys))[::-1]
    m_b = [l5mv[k]["beta"] for k in mv_keys]
    m_e = [l5mv[k]["beta"] - l5mv[k]["ci95"][0] for k in mv_keys]
    ax2.axvline(0, color="#666666", linestyle="--", linewidth=1.0)
    ax2.errorbar(m_b, ym, xerr=m_e, fmt="s", color="#d95f02", markersize=6.5, capsize=3.5, linewidth=1.9)
    ax2.set_yticks(ym)
    ax2.set_yticklabels(mv_lbls)
    ax2.set_xlabel("Multivariable L5 log2(R_in) effect (octaves, 95% CR1 CI)")
    ax2.set_title("B. 3-species L5 CR1 model (N=70, R^2=0.757)", fontweight="bold", loc="left")
    fig.tight_layout()
    fig.savefig(HERE / "fig2_cross_species_rm_eff_and_visibility.pdf")
    plt.close(fig)

    # Figure 3: Joint Sag/Morphology Model (H4) & Physiological 34C vs 25C Calibration (H5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    h4_a = h4["multivariable_A3D_plus_sag_plus_Zcut_CR1"]["terms"]
    h4_b = h4["within_subclass_A3D_plus_sag_plus_Zcut_CR1"]
    f_lbls = ["log2(A_3D)", "Subthreshold sag", "Z_cut (+100 um)"]
    yf = np.arange(3)[::-1]
    ax1.axvline(0, color="#666666", linestyle="--", linewidth=1.0)
    b_pool = [h4_a["log2_A_3D"]["beta"], h4_a["combined_sag"]["beta"], h4_a["Z_cut_per_100um"]["beta"]]
    e_pool = [h4_a["log2_A_3D"]["beta"] - h4_a["log2_A_3D"]["ci95"][0], h4_a["combined_sag"]["beta"] - h4_a["combined_sag"]["ci95"][0], h4_a["Z_cut_per_100um"]["beta"] - h4_a["Z_cut_per_100um"]["ci95"][0]]
    b_wsc = [h4_b["log2_A_3D"]["beta"], h4_b["combined_sag"]["beta"], h4_b["Z_cut_per_100um"]["beta"]]
    e_wsc = [h4_b["log2_A_3D"]["beta"] - h4_b["log2_A_3D"]["ci95"][0], h4_b["combined_sag"]["beta"] - h4_b["combined_sag"]["ci95"][0], h4_b["Z_cut_per_100um"]["beta"] - h4_b["Z_cut_per_100um"]["ci95"][0]]
    ax1.errorbar(b_pool, yf + 0.14, xerr=e_pool, fmt="o", color="#1b6ca8", capsize=3.5, label="Across cells (R^2=0.569)")
    ax1.errorbar(b_wsc, yf - 0.14, xerr=e_wsc, fmt="s", color="#d95f02", capsize=3.5, label="Within subclass (R^2=0.754)")
    ax1.set_yticks(yf)
    ax1.set_yticklabels(f_lbls)
    ax1.set_xlabel("Effect on human log2(R_in) (octaves, N=280)")
    ax1.set_title("A. Joint 3D area, HCN sag & cut-depth model (H4)", fontweight="bold", loc="left")
    ax1.legend(frameon=False, loc="lower left", fontsize=8.2)

    t_keys = ["AP_width_ms", "UDR", "R_in_MOhm", "tau_ms", "C_app_pF"]
    t_lbls = ["AP half-width", "Spike UDR", "Input resistance R_in", "Time constant tau_m", "Apparent C_app = tau_m/R_in"]
    yt = np.arange(len(t_keys))[::-1]
    tb = [h5[k]["cr1_log2_shift_34C_minus_25C"]["beta"] for k in t_keys]
    te = [h5[k]["cr1_log2_shift_34C_minus_25C"]["beta"] - h5[k]["cr1_log2_shift_34C_minus_25C"]["ci95"][0] for k in t_keys]
    ax2.axvline(0, color="#666666", linestyle="--", linewidth=1.0)
    ax2.errorbar(tb, yt, xerr=te, fmt="o", color="#6a3d9a", markersize=6.5, capsize=3.5, linewidth=2.0)
    ax2.set_yticks(yt)
    ax2.set_yticklabels(t_lbls)
    ax2.set_xlabel("34 C minus 25 C shift (octaves, 1,512 M1 cells)")
    ax2.set_title("B. Physiological vs room temperature (H5)", fontweight="bold", loc="left")
    fig.tight_layout()
    fig.savefig(HERE / "fig3_sag_and_temperature_calibration.pdf")
    plt.close(fig)

    # 300-DPI 4-Panel Showcase PNG
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    s1, s2, s3, s4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    s1.scatter(xs_a, ys_r, s=30 + 2.0 * ns_c, color="#2b8cbe", alpha=0.82)
    for r in sc_rows:
        s1.annotate(r["subclass"], (r["A_3D_median_um2"] / 1000.0, r["R_in_median_MOhm"]), xytext=(3, 2), textcoords="offset points", fontsize=7.8)
    s1.plot(grid_a, 2.0 ** (b0 + b1 * np.log2(grid_a * 1000.0)), "-", color="#d95f02", linewidth=2.0, label=f"Slope = {b1:.3f}")
    s1.plot(grid_a, ref_r, "--", color="#777777", label="Sphere = -1.000")
    s1.set_xscale("log"); s1.set_yscale("log")
    s1.set_xlabel("3D surface area A_3D (10^3 um^2)"); s1.set_ylabel("R_in (MOhm)")
    s1.set_title("A. Sub-isopotential 3D cable scaling (H2)", fontweight="bold", loc="left")
    s1.legend(frameon=False, fontsize=8.2)

    s2.bar(xb, vals_rm, width=0.58, color=cols_rm)
    for i, v in enumerate(vals_rm):
        s2.text(i, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    s2.set_xticks(xb); s2.set_xticklabels(labels_rm, fontsize=7.8)
    s2.set_ylim(0, 35.5); s2.set_ylabel("R_m,eff = R_in * A_3D (kOhm*cm^2)")
    s2.set_title("B. 3.00x primate jump & L5 primate conservation (H3)", fontweight="bold", loc="left")

    s3.axvline(0, color="#666666", linestyle="--")
    s3.errorbar(m_b, ym, xerr=m_e, fmt="s", color="#d95f02", capsize=3.5)
    s3.set_yticks(ym); s3.set_yticklabels(mv_lbls)
    s3.set_xlabel("3-species L5 log2(R_in) shift (octaves)")
    s3.set_title("C. Primate L5 attenuation with A_3D & Z_cut (H1)", fontweight="bold", loc="left")

    s4.axvline(0, color="#666666", linestyle="--")
    s4.errorbar(tb, yt, xerr=te, fmt="o", color="#6a3d9a", capsize=3.5)
    s4.set_yticks(yt); s4.set_yticklabels(t_lbls)
    s4.set_xlabel("34 C minus 25 C shift (octaves)")
    s4.set_title("D. Temperature shift vs C_app invariance (H5)", fontweight="bold", loc="left")

    fig.suptitle("Paper 8 (v1.0 Draft): Same-Cell 3D Morphology, Capacitance Visibility, Cut-Depth & Temperature Controls", fontweight="bold", fontsize=11.3)
    fig.tight_layout()
    SHOWCASE_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SHOWCASE_PNG, dpi=300)
    plt.close(fig)
    print("Generated Paper 8 numbers.tex, 2 tables, 3 vector PDFs, and 300-DPI showcase PNG.")

if __name__ == "__main__":
    main()
