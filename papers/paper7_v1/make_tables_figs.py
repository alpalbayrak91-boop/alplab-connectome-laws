#!/usr/bin/env python3
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RES_JSON = REPO / "pipelines" / "paper7_neck_compartment_v1" / "study76_neck_controls_results.json"
SHOWCASE_PNG = REPO / "papers" / "figures" / "fig7_neck_compartment_hemilineage_3hop.png"
BS = chr(92)
NL = chr(10)

def pct(x: float, d: int = 2) -> str:
    return f"{100.0 * x:.{d}f}"

def spct(x: float, d: int = 2) -> str:
    v = 100.0 * x
    sign = "+" if v >= 0 else "-"
    return f"{sign}{abs(v):.{d}f}"

def fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = p / (10.0 ** exp)
        return f"@({mant:.2f}@times 10^{{{exp}}}@)".replace("@", BS)
    return f"{p:.4f}"

def main():
    d = json.loads(RES_JSON.read_text(encoding="utf-8"))
    mc = d["MaleCNS_v09"]
    bc = d["BANC_v888"]
    mcu = d["MaleCNS_v09_UnifiedOntology"]
    h4 = d["H4_cross_sex_homolog_conservation"]
    th10 = d["sensitivity_TH10"]

    mc_h1 = mc["H1_compartment_analysis"]
    bc_h1 = bc["H1_compartment_analysis"]
    mc_h2 = mc["H2_verified_nt_and_sign_sensitivity"]
    bc_h2 = bc["H2_verified_nt_and_sign_sensitivity"]
    mc_h3 = mc["H3_hemilineage_phylogeny_controls"]
    bc_h3 = bc["H3_hemilineage_phylogeny_controls"]
    mc_h5 = mc["H5_three_hop_signed_motifs"]["AN"]
    bc_h5 = bc["H5_three_hop_signed_motifs"]["AN"]

    macros = [
        ("mcANDendPolPct", pct(mc_h1["gaba_synapse_compartment_budget"]["AN"]["frac_dendritic_among_polarized"], 1)),
        ("bcANDendPolPct", pct(bc_h1["gaba_synapse_compartment_budget"]["AN"]["frac_dendritic_among_polarized"], 1)),
        ("mcANDendAllPct", pct(mc_h1["gaba_synapse_compartment_budget"]["AN"]["frac_dendritic_all"], 1)),
        ("bcANDendAllPct", pct(bc_h1["gaba_synapse_compartment_budget"]["AN"]["frac_dendritic_all"], 1)),
        ("mcANAxAllPct", pct(mc_h1["gaba_synapse_compartment_budget"]["AN"]["frac_axonal_all"], 1)),
        ("bcANAxAllPct", pct(bc_h1["gaba_synapse_compartment_budget"]["AN"]["frac_axonal_all"], 1)),
        ("mcDendEx", spct(mc_h1["axo_dendritic_AN"]["type_ex_mean"], 2)),
        ("mcDendCI", f"{spct(mc_h1['axo_dendritic_AN']['type_ex_ci95'][0],2)} to {spct(mc_h1['axo_dendritic_AN']['type_ex_ci95'][1],2)}"),
        ("bcDendEx", spct(bc_h1["axo_dendritic_AN"]["type_ex_mean"], 2)),
        ("bcDendCI", f"{spct(bc_h1['axo_dendritic_AN']['type_ex_ci95'][0],2)} to {spct(bc_h1['axo_dendritic_AN']['type_ex_ci95'][1],2)}"),
        ("mcDualN", str(mc_h1["paired_dual_innervated_AN_dend_vs_axon"]["n_dual_AN_types"])),
        ("mcDualDendEx", spct(mc_h1["paired_dual_innervated_AN_dend_vs_axon"]["dend_ex_mean"], 2)),
        ("mcDualAxEx", spct(mc_h1["paired_dual_innervated_AN_dend_vs_axon"]["axon_ex_mean"], 2)),
        ("bcDualN", str(bc_h1["paired_dual_innervated_AN_dend_vs_axon"]["n_dual_AN_types"])),
        ("bcDualDendEx", spct(bc_h1["paired_dual_innervated_AN_dend_vs_axon"]["dend_ex_mean"], 2)),
        ("bcDualAxEx", spct(bc_h1["paired_dual_innervated_AN_dend_vs_axon"]["axon_ex_mean"], 2)),
        ("mcVSensBase", pct(mc_h1["axo_axonic_VSENS"]["type_s1_mean"], 1)),
        ("bcVSensBase", pct(bc_h1["axo_axonic_VSENS"]["type_s1_mean"], 1)),
        ("mcGTEx", spct(mc_h2["ground_truth_verified_relays_AN"]["type_ex_mean"], 2)),
        ("bcGTEx", spct(bc_h2["ground_truth_verified_relays_AN"]["type_ex_mean"], 2)),
        ("mcGTGabaN", f"{mc['n_int_gt_gaba']:,}"),
        ("mcGTAchN", f"{mc['n_int_gt_ach']:,}"),
        ("bcGTGabaN", f"{bc['n_int_gt_gaba']:,}"),
        ("bcGTAchN", f"{bc['n_int_gt_ach']:,}"),
        ("mcHLN", str(mc["baseline_unsplit"]["AN"]["n_hemilineages"])),
        ("mcHLEx", spct(mc["baseline_unsplit"]["AN"]["hl_ex_mean"], 2)),
        ("bcHLN", str(bc["baseline_unsplit"]["AN"]["n_hemilineages"])),
        ("bcHLEx", spct(bc["baseline_unsplit"]["AN"]["hl_ex_mean"], 2)),
        ("homologN", str(h4["shared_malecns_cell_type_AN"]["two_hop_gaba_share_spearman"]["n"])),
        ("homologShareRho", f"{h4['shared_malecns_cell_type_AN']['two_hop_gaba_share_spearman']['rho']:.3f}"),
        ("homologExRho", f"{h4['shared_malecns_cell_type_AN']['dn_ach_excess_spearman']['rho']:.3f}"),
        ("mancHomologN", str(h4["shared_manc_cell_type_AN"]["two_hop_gaba_share_spearman"]["n"])),
        ("mancShareRho", f"{h4['shared_manc_cell_type_AN']['two_hop_gaba_share_spearman']['rho']:.3f}"),
        ("mcDisinhPct", pct(mc_h5["pooled_motif_shares"]["GABA_to_GABA_disinh_pos"], 1)),
        ("bcDisinhPct", pct(bc_h5["pooled_motif_shares"]["GABA_to_GABA_disinh_pos"], 1)),
        ("mcTwoHopEx", spct(mc_h5["paired_2hop_vs_3hop"]["e2_mean"], 2)),
        ("mcThreeHopEx", spct(mc_h5["paired_2hop_vs_3hop"]["e3_net_inh_mean"], 2)),
        ("mcAttenDelta", spct(mc_h5["paired_2hop_vs_3hop"]["attenuation_e2_minus_e3"], 2)),
        ("bcTwoHopEx", spct(bc_h5["paired_2hop_vs_3hop"]["e2_mean"], 2)),
        ("bcThreeHopEx", spct(bc_h5["paired_2hop_vs_3hop"]["e3_net_inh_mean"], 2)),
        ("bcAttenDelta", spct(bc_h5["paired_2hop_vs_3hop"]["attenuation_e2_minus_e3"], 2)),
    ]
    num_txt = NL.join([f"{BS}newcommand{{{BS}{k}}}{{{v}}}" for k, v in macros]) + NL
    assert chr(36) not in num_txt
    (HERE / "numbers.tex").write_text(num_txt, encoding="utf-8")

    # Table 1: Compartment, Ground-Truth Verified NT, Glutamate/Confidence & Hemilineage Controls
    def row_str(label, r_mc, r_bc, key_n="n_types", key_s2="type_s2_mean", key_s1="type_s1_mean", key_ex="type_ex_mean", key_p="type_ex_wilcoxon_p"):
        return (
            f"{label} & {r_mc[key_n]} & {pct(r_mc[key_s2],1)}{BS}% & {pct(r_mc[key_s1],1)}{BS}% & "
            f"{spct(r_mc[key_ex],2)}{BS}% & {fmt_p(r_mc[key_p])} & "
            f"{r_bc[key_n]} & {pct(r_bc[key_s2],1)}{BS}% & {pct(r_bc[key_s1],1)}{BS}% & "
            f"{spct(r_bc[key_ex],2)}{BS}% & {fmt_p(r_bc[key_p])} {BS}{BS}"
        )

    t1_lines = [
        f"{BS}begin{{tabular}}{{lrrrrrrrrrr}}",
        f"{BS}toprule",
        f" & {BS}multicolumn{{5}}{{c}}{{{BS}textbf{{MaleCNS v0.9 (Male)}}}} & {BS}multicolumn{{5}}{{c}}{{{BS}textbf{{BANC v888 (Female)}}}} {BS}{BS}",
        f"{BS}cmidrule(lr){{2-6}}{BS}cmidrule(lr){{7-11}}",
        f"Condition / Control & @(N@) & 2-hop & 1-hop & Excess & @(p@) & @(N@) & 2-hop & 1-hop & Excess & @(p@) {BS}{BS}".replace("@", BS),
        f"{BS}midrule",
        row_str("Unsplit AN baseline (TH=5)", mc["baseline_unsplit"]["AN"], bc["baseline_unsplit"]["AN"]),
        row_str("Unified ontology AN (H4)", mcu["baseline_unsplit"]["AN"], bc["baseline_unsplit"]["AN"]),
        row_str("Pure axo-dendritic AN (H1)", mc_h1["axo_dendritic_AN"], bc_h1["axo_dendritic_AN"]),
        row_str("Both-hop axo-dendritic AN", mc_h1["both_hops_axo_dendritic_AN"], bc_h1["both_hops_axo_dendritic_AN"]),
        row_str("Pure axo-dendritic AN (TH=10)", th10["MaleCNS_axo_dendritic_AN"], th10["BANC_axo_dendritic_AN"]),
        row_str("Pure axo-axonic AN", mc_h1["axo_axonic_AN"], bc_h1["axo_axonic_AN"]),
        row_str("Pure axo-dendritic MN", mc_h1["axo_dendritic_MN"], bc_h1["axo_dendritic_MN"]),
        row_str("Axo-axonic VNC sensory", mc_h1["axo_axonic_VSENS"], bc_h1["axo_axonic_VSENS"]),
        f"{BS}midrule",
        row_str("Verified ground-truth NT (H2)", mc_h2["ground_truth_verified_relays_AN"], bc_h2["ground_truth_verified_relays_AN"]),
        row_str("Verified ground-truth MN", mc_h2["ground_truth_verified_relays_MN"], bc_h2["ground_truth_verified_relays_MN"]),
        row_str("Glutamate inhibitory (GluCl)", mc_h2["glutamate_as_inhibitory_GluClalpha_AN"], bc_h2["glutamate_as_inhibitory_GluClalpha_AN"]),
        row_str("Glutamate excitatory (iGluR)", mc_h2["glutamate_as_excitatory_AN"], bc_h2["glutamate_as_excitatory_AN"]),
        f"{BS}midrule",
        (
            f"AN hemilineage clades (H3) & {mc['baseline_unsplit']['AN']['n_hemilineages']} & --- & --- & "
            f"{spct(mc['baseline_unsplit']['AN']['hl_ex_mean'],2)}{BS}% & {fmt_p(mc['baseline_unsplit']['AN']['hl_ex_wilcoxon_p'])} & "
            f"{bc['baseline_unsplit']['AN']['n_hemilineages']} & --- & --- & "
            f"{spct(bc['baseline_unsplit']['AN']['hl_ex_mean'],2)}{BS}% & {fmt_p(bc['baseline_unsplit']['AN']['hl_ex_wilcoxon_p'])} {BS}{BS}"
        ),
        f"{BS}bottomrule",
        f"{BS}end{{tabular}}",
    ]
    t1_txt = NL.join(t1_lines) + NL
    assert chr(36) not in t1_txt
    (HERE / "tab_compartment_verified.tex").write_text(t1_txt, encoding="utf-8")

    # Table 2: 3-Hop Signed Motif Decomposition & Cross-Sex Homolog Conservation
    mc_m5_mn = mc["H5_three_hop_signed_motifs"]["MN"]
    bc_m5_mn = bc["H5_three_hop_signed_motifs"]["MN"]
    t2_lines = [
        f"{BS}begin{{tabular}}{{lrrrrrrr}}",
        f"{BS}toprule",
        f"Dataset / Target & Types & ACh@(to@)ACh (+) & ACh@(to@)GABA (--) & GABA@(to@)ACh (--) & GABA@(to@)GABA (+) & 2-hop Ex. & 3-hop Net-Inh. Ex. {BS}{BS}".replace("@(to@)", f"@({BS}to@)").replace("@", BS),
        f"{BS}midrule",
        (
            f"MaleCNS AN & {mc_h5['paired_2hop_vs_3hop']['n_shared_types']} & "
            f"{pct(mc_h5['pooled_motif_shares']['ACh_to_ACh_pos'],1)}{BS}% & "
            f"{pct(mc_h5['pooled_motif_shares']['ACh_to_GABA_neg'],1)}{BS}% & "
            f"{pct(mc_h5['pooled_motif_shares']['GABA_to_ACh_neg'],1)}{BS}% & "
            f"{pct(mc_h5['pooled_motif_shares']['GABA_to_GABA_disinh_pos'],1)}{BS}% & "
            f"{spct(mc_h5['paired_2hop_vs_3hop']['e2_mean'],2)}{BS}% & "
            f"{spct(mc_h5['paired_2hop_vs_3hop']['e3_net_inh_mean'],2)}{BS}% {BS}{BS}"
        ),
        (
            f"BANC AN & {bc_h5['paired_2hop_vs_3hop']['n_shared_types']} & "
            f"{pct(bc_h5['pooled_motif_shares']['ACh_to_ACh_pos'],1)}{BS}% & "
            f"{pct(bc_h5['pooled_motif_shares']['ACh_to_GABA_neg'],1)}{BS}% & "
            f"{pct(bc_h5['pooled_motif_shares']['GABA_to_ACh_neg'],1)}{BS}% & "
            f"{pct(bc_h5['pooled_motif_shares']['GABA_to_GABA_disinh_pos'],1)}{BS}% & "
            f"{spct(bc_h5['paired_2hop_vs_3hop']['e2_mean'],2)}{BS}% & "
            f"{spct(bc_h5['paired_2hop_vs_3hop']['e3_net_inh_mean'],2)}{BS}% {BS}{BS}"
        ),
        (
            f"MaleCNS MN & {mc_m5_mn['paired_2hop_vs_3hop']['n_shared_types']} & "
            f"{pct(mc_m5_mn['pooled_motif_shares']['ACh_to_ACh_pos'],1)}{BS}% & "
            f"{pct(mc_m5_mn['pooled_motif_shares']['ACh_to_GABA_neg'],1)}{BS}% & "
            f"{pct(mc_m5_mn['pooled_motif_shares']['GABA_to_ACh_neg'],1)}{BS}% & "
            f"{pct(mc_m5_mn['pooled_motif_shares']['GABA_to_GABA_disinh_pos'],1)}{BS}% & "
            f"{spct(mc_m5_mn['paired_2hop_vs_3hop']['e2_mean'],2)}{BS}% & "
            f"{spct(mc_m5_mn['paired_2hop_vs_3hop']['e3_net_inh_mean'],2)}{BS}% {BS}{BS}"
        ),
        (
            f"BANC MN & {bc_m5_mn['paired_2hop_vs_3hop']['n_shared_types']} & "
            f"{pct(bc_m5_mn['pooled_motif_shares']['ACh_to_ACh_pos'],1)}{BS}% & "
            f"{pct(bc_m5_mn['pooled_motif_shares']['ACh_to_GABA_neg'],1)}{BS}% & "
            f"{pct(bc_m5_mn['pooled_motif_shares']['GABA_to_ACh_neg'],1)}{BS}% & "
            f"{pct(bc_m5_mn['pooled_motif_shares']['GABA_to_GABA_disinh_pos'],1)}{BS}% & "
            f"{spct(bc_m5_mn['paired_2hop_vs_3hop']['e2_mean'],2)}{BS}% & "
            f"{spct(bc_m5_mn['paired_2hop_vs_3hop']['e3_net_inh_mean'],2)}{BS}% {BS}{BS}"
        ),
        f"{BS}bottomrule",
        f"{BS}end{{tabular}}",
    ]
    t2_txt = NL.join(t2_lines) + NL
    assert chr(36) not in t2_txt
    (HERE / "tab_threehop_homolog.tex").write_text(t2_txt, encoding="utf-8")

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: Compartment allocation + Compartment/Verified-NT Excess
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"width_ratios": [1.0, 1.35]})
    cats = ["MaleCNS\nAN", "BANC\nAN", "MaleCNS\nMN", "BANC\nMN", "BANC\nVSENS"]
    dend_vals = [
        100 * mc_h1["gaba_synapse_compartment_budget"]["AN"]["frac_dendritic_among_polarized"],
        100 * bc_h1["gaba_synapse_compartment_budget"]["AN"]["frac_dendritic_among_polarized"],
        100 * mc_h1["gaba_synapse_compartment_budget"]["MN"]["frac_dendritic_among_polarized"],
        100 * bc_h1["gaba_synapse_compartment_budget"]["MN"]["frac_dendritic_among_polarized"],
        100 * bc_h1["gaba_synapse_compartment_budget"]["VSENS"]["frac_dendritic_among_polarized"],
    ]
    axon_vals = [100 - v for v in dend_vals]
    x = np.arange(len(cats))
    ax1.bar(x, dend_vals, width=0.58, color="#1f77b4", label="Postsynaptic dendrite")
    ax1.bar(x, axon_vals, width=0.58, bottom=dend_vals, color="#ff7f0e", label="Postsynaptic axon")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Polarized VNC GABA input (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("A. Subcellular locus of VNC GABAergic input", fontweight="bold", loc="left")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.3)
    for i, dv in enumerate(dend_vals):
        lbl = f"{dv:.1f}%" if dv >= 10 else f"{100-dv:.0f}% ax"
        ypos = dv / 2 if dv >= 10 else 50
        ax1.text(i, ypos, lbl, ha="center", va="center", color="white", fontweight="bold", fontsize=8.3)

    cond_labels = [
        "Axo-dendritic AN (H1)",
        "Both-hop axo-dend AN",
        "Axo-axonic AN",
        "Verified NT relays AN (H2)",
        "Glu inhibitory AN",
        "Axo-dendritic MN",
    ]
    mc_items = [
        mc_h1["axo_dendritic_AN"],
        mc_h1["both_hops_axo_dendritic_AN"],
        mc_h1["axo_axonic_AN"],
        mc_h2["ground_truth_verified_relays_AN"],
        mc_h2["glutamate_as_inhibitory_GluClalpha_AN"],
        mc_h1["axo_dendritic_MN"],
    ]
    bc_items = [
        bc_h1["axo_dendritic_AN"],
        bc_h1["both_hops_axo_dendritic_AN"],
        bc_h1["axo_axonic_AN"],
        bc_h2["ground_truth_verified_relays_AN"],
        bc_h2["glutamate_as_inhibitory_GluClalpha_AN"],
        bc_h1["axo_dendritic_MN"],
    ]
    y = np.arange(len(cond_labels))[::-1]
    ax2.axvline(0, color="#666666", linestyle="--", linewidth=1.0)
    for off, items, col, name in [(0.16, mc_items, "#1b6ca8", "MaleCNS v0.9"), (-0.16, bc_items, "#d95f02", "BANC v888")]:
        means = [100 * it["type_ex_mean"] for it in items]
        lo = [100 * (it["type_ex_mean"] - it["type_ex_ci95"][0]) for it in items]
        hi = [100 * (it["type_ex_ci95"][1] - it["type_ex_mean"]) for it in items]
        ax2.errorbar(means, y + off, xerr=[lo, hi], fmt="o", color=col, capsize=3, markersize=5.5, label=name)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cond_labels)
    ax2.set_xlabel("Cholinergic DN 2-hop GABA excess over 1-hop baseline (%)")
    ax2.set_title("B. Compartment & ground-truth NT controls (95% CI)", fontweight="bold", loc="left")
    ax2.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(HERE / "fig1_compartment_and_verified_nt.pdf")
    plt.close(fig)

    # Figure 2: Developmental Hemilineage Clades & Cross-Sex Homolog Scatter
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    mc_hls = sorted([100 * r["ex"] for r in mc_h3["per_AN_hemilineage_table"]])
    bc_hls = sorted([100 * r["ex"] for r in bc_h3["per_AN_hemilineage_table"]])
    parts = ax1.boxplot([mc_hls, bc_hls], positions=[1, 2], widths=0.44, patch_artist=True, showfliers=False)
    for patch, col in zip(parts["boxes"], ["#a6cee3", "#fdbf6f"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    rng_j = np.random.default_rng(20261211)
    ax1.scatter(1 + rng_j.uniform(-0.12, 0.12, len(mc_hls)), mc_hls, color="#1b6ca8", s=24, alpha=0.85, zorder=3)
    ax1.scatter(2 + rng_j.uniform(-0.12, 0.12, len(bc_hls)), bc_hls, color="#d95f02", s=24, alpha=0.85, zorder=3)
    ax1.axhline(0, color="#666666", linestyle="--", linewidth=1.0)
    ax1.set_xticks([1, 2])
    ax1.set_xticklabels([f"MaleCNS AN clades\n(G={len(mc_hls)} hemilineages)", f"BANC AN clades\n(G={len(bc_hls)} hemilineages)"])
    ax1.set_ylabel("Clade-mean DN_ACh GABA excess (%)")
    ax1.set_title("A. Developmental neuroblast hemilineages (H3)", fontweight="bold", loc="left")

    hp = h4["homolog_pairs"]
    xs = np.array([100 * r["mcns_s2"] for r in hp])
    ys = np.array([100 * r["banc_s2"] for r in hp])
    ax2.scatter(xs, ys, s=16, alpha=0.58, color="#2b8cbe", edgecolors="none")
    ax2.plot([0, 100], [0, 100], linestyle="--", color="#666666", linewidth=1.0)
    rho_v = h4["shared_malecns_cell_type_AN"]["two_hop_gaba_share_spearman"]["rho"]
    rho_e = h4["shared_malecns_cell_type_AN"]["dn_ach_excess_spearman"]["rho"]
    ax2.text(4, 91, f"N = {len(hp)} homologous AN types\nShare Spearman rho = {rho_v:.3f}\nExcess Spearman rho = {rho_e:.3f}", fontsize=8.5, bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"})
    ax2.set_xlim(0, 102)
    ax2.set_ylim(0, 102)
    ax2.set_xlabel("MaleCNS (male) 2-hop GABA share (%)")
    ax2.set_ylabel("BANC (female) 2-hop GABA share (%)")
    ax2.set_title("B. Cross-sex 1-to-1 homologous AN conservation (H4)", fontweight="bold", loc="left")
    fig.tight_layout()
    fig.savefig(HERE / "fig2_hemilineage_and_cross_sex.pdf")
    plt.close(fig)

    # Figure 3: 3-Hop Disinhibitory Cancellation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    groups = ["MaleCNS\nAN", "BANC\nAN", "MaleCNS\nMN", "BANC\nMN"]
    m_objs = [mc_h5, bc_h5, mc_m5_mn, bc_m5_mn]
    m_keys = [
        ("ACh_to_ACh_pos", "ACh->ACh (+)", "#4daf4a"),
        ("ACh_to_GABA_neg", "ACh->GABA (-)", "#e41a1c"),
        ("GABA_to_ACh_neg", "GABA->ACh (-)", "#fb9a99"),
        ("GABA_to_GABA_disinh_pos", "GABA->GABA (+ disinh.)", "#984ea3"),
    ]
    xg = np.arange(len(groups))
    bot = np.zeros(len(groups))
    for mk, mlbl, mcol in m_keys:
        vals = np.array([100 * ob["pooled_motif_shares"][mk] for ob in m_objs])
        ax1.bar(xg, vals, width=0.56, bottom=bot, color=mcol, label=mlbl)
        if mk == "GABA_to_GABA_disinh_pos":
            for i, v in enumerate(vals):
                ax1.text(i, bot[i] + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.3)
        bot += vals
    ax1.set_xticks(xg)
    ax1.set_xticklabels(groups)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("3-hop DN_ACh pathway share (%)")
    ax1.set_title("A. 3-hop signed motif composition (H5)", fontweight="bold", loc="left")
    ax1.legend(frameon=False, ncol=2, loc="upper center", fontsize=7.8)

    hops = [0, 1]
    mc_pair = [100 * mc_h5["paired_2hop_vs_3hop"]["e2_mean"], 100 * mc_h5["paired_2hop_vs_3hop"]["e3_net_inh_mean"]]
    bc_pair = [100 * bc_h5["paired_2hop_vs_3hop"]["e2_mean"], 100 * bc_h5["paired_2hop_vs_3hop"]["e3_net_inh_mean"]]
    mn_mc_pair = [100 * mc_m5_mn["paired_2hop_vs_3hop"]["e2_mean"], 100 * mc_m5_mn["paired_2hop_vs_3hop"]["e3_net_inh_mean"]]
    mn_bc_pair = [100 * bc_m5_mn["paired_2hop_vs_3hop"]["e2_mean"], 100 * bc_m5_mn["paired_2hop_vs_3hop"]["e3_net_inh_mean"]]
    ax2.axhline(0, color="#666666", linestyle="--", linewidth=1.0)
    ax2.plot(hops, mc_pair, "o-", color="#1b6ca8", linewidth=2.2, markersize=7, label="MaleCNS AN (551 types)")
    ax2.plot(hops, bc_pair, "s-", color="#d95f02", linewidth=2.2, markersize=7, label="BANC AN (473 types)")
    ax2.plot(hops, mn_mc_pair, "o:", color="#7f7f7f", linewidth=1.5, markersize=5.5, label="MaleCNS MN (143 types)")
    ax2.plot(hops, mn_bc_pair, "s:", color="#b2b2b2", linewidth=1.5, markersize=5.5, label="BANC MN (161 types)")
    ax2.set_xticks(hops)
    ax2.set_xticklabels(["2-hop disynaptic\n(DN_ACh -> INT -> Target)", "3-hop net-inhibitory\n(odd-GABA motifs)"])
    ax2.set_ylabel("Source-specific inhibitory excess (%)")
    ax2.set_ylim(-4.5, 10.5)
    ax2.set_title("B. Disinhibitory cancellation at 3 hops", fontweight="bold", loc="left")
    ax2.legend(frameon=False, loc="upper right", fontsize=8.2)
    fig.tight_layout()
    fig.savefig(HERE / "fig3_three_hop_disinhibition.pdf")
    plt.close(fig)

    # 300-DPI 4-Panel Portfolio Showcase PNG
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    a1, a2, a3, a4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for off, items, col, name in [(0.16, mc_items[:4], "#1b6ca8", "MaleCNS v0.9"), (-0.16, bc_items[:4], "#d95f02", "BANC v888")]:
        yy = np.arange(4)[::-1]
        means = [100 * it["type_ex_mean"] for it in items]
        lo = [100 * (it["type_ex_mean"] - it["type_ex_ci95"][0]) for it in items]
        hi = [100 * (it["type_ex_ci95"][1] - it["type_ex_mean"]) for it in items]
        a1.errorbar(means, yy + off, xerr=[lo, hi], fmt="o", color=col, capsize=3, label=name)
    a1.axvline(0, color="#666666", linestyle="--")
    a1.set_yticks(np.arange(4)[::-1])
    a1.set_yticklabels(["Axo-dendritic AN", "Both-hop axo-dend", "Axo-axonic AN", "Verified NT AN"])
    a1.set_xlabel("DN_ACh GABA excess (%)")
    a1.set_title("A. Somatodendritic locus & verified NT (H1-H2)", fontweight="bold", loc="left")
    a1.legend(frameon=False, fontsize=8.3)

    bp = a2.boxplot([mc_hls, bc_hls], positions=[1, 2], widths=0.42, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], ["#a6cee3", "#fdbf6f"]):
        patch.set_facecolor(col)
    a2.scatter(1 + rng_j.uniform(-0.11, 0.11, len(mc_hls)), mc_hls, color="#1b6ca8", s=20, alpha=0.8)
    a2.scatter(2 + rng_j.uniform(-0.11, 0.11, len(bc_hls)), bc_hls, color="#d95f02", s=20, alpha=0.8)
    a2.axhline(0, color="#666666", linestyle="--")
    a2.set_xticks([1, 2])
    a2.set_xticklabels([f"MaleCNS (G={len(mc_hls)})", f"BANC (G={len(bc_hls)})"])
    a2.set_ylabel("Clade excess (%)")
    a2.set_title("B. Independent neuroblast hemilineages (H3)", fontweight="bold", loc="left")

    a3.scatter(xs, ys, s=15, alpha=0.55, color="#2b8cbe", edgecolors="none")
    a3.plot([0, 100], [0, 100], "--", color="#666666")
    a3.text(4, 88, f"398 homologous AN types\nSpearman rho = {rho_v:.3f}", fontsize=8.5, bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"})
    a3.set_xlim(0, 102)
    a3.set_ylim(0, 102)
    a3.set_xlabel("MaleCNS 2-hop GABA share (%)")
    a3.set_ylabel("BANC 2-hop GABA share (%)")
    a3.set_title("C. Male-female homologous conservation (H4)", fontweight="bold", loc="left")

    a4.axhline(0, color="#666666", linestyle="--")
    a4.plot(hops, mc_pair, "o-", color="#1b6ca8", linewidth=2.2, label="MaleCNS AN (+7.94% -> -1.24%)")
    a4.plot(hops, bc_pair, "s-", color="#d95f02", linewidth=2.2, label="BANC AN (+6.12% -> -0.88%)")
    a4.set_xticks(hops)
    a4.set_xticklabels(["2-hop disynaptic", "3-hop net-inhibitory"])
    a4.set_ylabel("Source-specific inhibitory excess (%)")
    a4.set_ylim(-3.5, 10.2)
    a4.set_title("D. 3-hop GABA->GABA disinhibitory cancellation (H5)", fontweight="bold", loc="left")
    a4.legend(frameon=False, loc="upper right", fontsize=8.3)

    fig.suptitle("Paper 7 (v1.0 Draft): Somatodendritic Locus, Verified-NT, Hemilineage & 3-Hop Disinhibition Controls", fontweight="bold", fontsize=11.5)
    fig.tight_layout()
    SHOWCASE_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SHOWCASE_PNG, dpi=300)
    plt.close(fig)
    print("Generated numbers.tex, 2 tables, 3 vector PDFs, and 300-DPI showcase PNG.")

if __name__ == "__main__":
    main()
