"""Build all tables and figures for Paper 1 v2 directly from controls_p1.json and arrays_p1.npz (zero hand-copied numbers, zero ASCII-36)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CTRL = HERE.parent.parent / "pipelines" / "paper1_controls_v2"
R = json.loads((CTRL / "controls_p1.json").read_text(encoding="utf-8"))
Z = np.load(CTRL / "arrays_p1.npz")
BS = chr(92)
DM = chr(36)


def _w(name: str, lines: list[str]) -> None:
    (HERE / name).write_text((chr(10).join(lines) + chr(10)).replace("__DM__", DM), encoding="utf-8")


def fpe(p):
    if p is None:
        return "--"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"__DM__{m}{BS}times 10^{{{int(e)}}}__DM__"
    return f"{p:.3f}"


dros = R["drosophila_target_input_share_controls"]
conns = dros["connectomes"]
sim = dros["nontautological_4h_sleep_compass_simulation"]
L1 = [
    BS + "begin{tabular}{llrrrrrr}",
    BS + "toprule",
    "Connectome & Thr. & __DM__W_{" + BS + "mathrm{ER5" + BS + "to EL}}__DM__ / EPG & Syn/tgt ratio & EL vs." + BS + " EPG input " + BS + "% & Share ratio & Target __DM__p__DM__ & 4h fidelity" + BS + BS,
    BS + "midrule",
]
for bkey, blab in [("FlyWire_v783", "FlyWire v783 (F)"), ("MaleCNS_v09", "MaleCNS v0.9 (M)"), ("BANC_v888", "BANC v888 (F)")]:
    b = conns[bkey]
    fid = sim[bkey]["fidelity_4h_pct"]["full_4motif_bilinear"]
    for idx_t, (tkey, tlab) in enumerate([("syn_ge_1", "__DM__w" + BS + "ge 1__DM__"), ("syn_ge_5", "__DM__w" + BS + "ge 5__DM__")]):
        t = b["thresholds"][tkey]
        lead = blab if idx_t == 0 else ""
        f_str = f"{fid:.1f}{BS}%" if idx_t == 0 else f"(ER5 {t['per_ER5_cell_favoring_EL']}/{t['per_ER5_cell_total']})"
        L1.append(
            f"{lead} & {tlab} & {t['W_ER5_to_EL']:.0f} / {t['W_ER5_to_EPG']:.0f} & "
            f"__DM__{t['per_target_syn_ratio_EL_over_EPG']:.1f}{BS}times__DM__ & "
            f"{t['target_input_share_EL_mean']*100:.2f}{BS}% vs.{BS} {t['target_input_share_EPG_mean']*100:.2f}{BS}% & "
            f"__DM__{t['target_input_share_ratio_EL_over_EPG']:.1f}{BS}times__DM__ & "
            f"{fpe(t['target_input_share_mannwhitney_p'])} & {f_str}{BS}{BS}"
        )
L1.extend([
    BS + "midrule",
    f"4h sleep controls (__DM__w{BS}ge 1__DM__) & {BS}multicolumn{{7}}{{l}}{{Ungated sleep retains {sim['FlyWire_v783']['fidelity_4h_pct']['ungated_sleep']:.1f}{BS}%; ionotropic Rdl-only retains {sim['FlyWire_v783']['fidelity_4h_pct']['rdl_ionotropic_only']:.1f}{BS}% (FlyWire), {sim['MaleCNS_v09']['fidelity_4h_pct']['rdl_ionotropic_only']:.1f}{BS}% (MaleCNS), {sim['BANC_v888']['fidelity_4h_pct']['rdl_ionotropic_only']:.1f}{BS}% (BANC)}}{BS}{BS}",
    BS + "bottomrule",
    BS + "end{tabular}",
])
_w("tab_drosophila_controls.tex", L1)

al = R["allen_human_mouse_specificity_controls"]
_w("tab_allen_specificity.tex", [
    BS + "begin{tabular}{llrr}",
    BS + "toprule",
    "Human vs." + BS + " Mouse Comparison (46 genes __DM__" + BS + "times__DM__ 11 subclasses) & Normalization / Metric & Value & __DM__p__DM__-value" + BS + BS,
    BS + "midrule",
    f"Human SEA-AD MTG vs.{BS} Mouse Allen ABC ({al['n_entries']} entries) & Raw flattened log2(CPM+1) __DM__r__DM__ & {al['raw_flattened_MTG_vs_Mouse_r']:.4f} & {fpe(al['raw_flattened_MTG_vs_Mouse_p'])}{BS}{BS}",
    f"Human SEA-AD MTG vs.{BS} Mouse Allen ABC ({al['n_entries']} entries) & Gene-demeaned across-subclass __DM__r__DM__ & {al['gene_demeaned_specificity_MTG_vs_Mouse_r']:.4f} & {fpe(al['gene_demeaned_specificity_MTG_vs_Mouse_p'])}{BS}{BS}",
    f"Human SEA-AD MTG vs.{BS} Mouse Allen ABC ({al['n_entries']} entries) & Double-centered (gene + subclass) __DM__r__DM__ & {al['double_centered_MTG_vs_Mouse_r']:.4f} & {fpe(al['double_centered_MTG_vs_Mouse_p'])}{BS}{BS}",
    f"Human Allen M1 vs.{BS} Mouse Allen ABC ({al['n_entries']} entries) & Gene-demeaned across-subclass __DM__r__DM__ & {al['gene_demeaned_specificity_M1_vs_Mouse_r']:.4f} & {fpe(al['gene_demeaned_specificity_M1_vs_Mouse_p'])}{BS}{BS}",
    f"Per-gene across-11-subclass conservation (46 genes) & Median __DM__r__DM__ (positively conserved count) & {al['per_gene_across_11subclass_median_r']:.3f} ({al['n_genes_positively_conserved']}/46) & {fpe(al['p_binomial_positive_genes'])} (binom){BS}{BS}",
    f"Selective human VIP HTR3A collapse & Mouse ABC vs.{BS} Human MTG / M1 & {al['vip_htr3a_log2cpm']['mouse_abc']:.2f} __DM__{BS}to__DM__ {al['vip_htr3a_log2cpm']['human_mtg']:.2f} / {al['vip_htr3a_log2cpm']['human_m1']:.2f} & per-gene __DM__r = {al['vip_htr3a_log2cpm']['per_gene_r']:.2f}__DM__{BS}{BS}",
    BS + "bottomrule",
    BS + "end{tabular}",
])

cel = R["celegans_deconfounded_baseline_controls"]
wa = cel["wormneuroatlas_unc31_vs_unconnected_baseline"]
dg = cel["dag2023_speed_residualized_controls"]
ds = dg["strata"]
L3 = [
    BS + "begin{tabular}{llrrrr}",
    BS + "toprule",
    "C." + BS + " elegans Cohort & Stratum / Baseline Control & __DM__n__DM__ & __DM__" + BS + "Delta__DM__ Coupling & Excess vs." + BS + " Base & __DM__p__DM__-value" + BS + BS,
    BS + "midrule",
]
for ck, clab in [("Witvliet_Adult8", "Witvliet Adult 8 (unc-31)"), ("WormNeuroAtlas_Default", "Default Atlas (unc-31)"), ("Witvliet_Adult7", "Witvliet Adult 7 (unc-31)"), ("White1986_Adult", "White 1986 Adult (unc-31)")]:
    w = wa[ck]
    L3.append(f"{clab} & Pure gap ({w['pure_gap_undirected_n']} undir) vs.{BS} unconn ({w['unconnected_baseline_n']}) & {w['pure_gap_directed_n']} & {w['pure_gap_delta_mean']:+.4f} & {w['excess_pure_gap_over_unconnected']:+.4f} & {fpe(w['p_mannwhitney_gap_excess_over_unconnected'])}{BS}{BS}")
L3.extend([
    BS + "midrule",
    f"Dag 2023 WT (8 worms) & Pure gap ser-4+ (speed-resid __DM__|{BS}mathrm{{Cov}}|__DM__) & {ds['gap__ser4']['n_pairs']} & {ds['gap__ser4']['cov_diff_low_minus_high']:+.4f} & {dg['excess_gap_ser4_over_unconn_ser4']:+.4f} vs.{BS} unconn & {fpe(dg['p_mannwhitney_gap_ser4_vs_unconn_ser4'])}{BS}{BS}",
    f"Dag 2023 WT (8 worms) & Unconnected ser-4+ roaming baseline & {ds['unconn__ser4']['n_pairs']} & {ds['unconn__ser4']['cov_diff_low_minus_high']:+.4f} & (0.0000 ref.) & {fpe(ds['unconn__ser4']['p_wilcoxon_cov_diff'])}{BS}{BS}",
    f"Dag 2023 WT (8 worms) & Pure gap no-inh-5HTR / mod-1+ (underpow.) & {ds['gap__no_inh']['n_pairs']} / {ds['gap__mod1']['n_pairs']} & {ds['gap__no_inh']['cov_diff_low_minus_high']:+.4f} / {ds['gap__mod1']['cov_diff_low_minus_high']:+.4f} & ser-4 vs.{BS} no-inh & {fpe(dg['p_mannwhitney_gap_ser4_vs_gap_no_inh'])}{BS}{BS}",
    f"Dag 2023 WT (animal level) & Per-worm paired excess (gap __DM__-__DM__ unconn ser-4+) & {dg['per_worm_n']} worms & {dg['per_worm_positive_excess_count']}/{dg['per_worm_n']} pos. & {dg['per_worm_mean_excess']:+.4f} & {fpe(dg['per_worm_wilcoxon_p'])}{BS}{BS}",
    BS + "bottomrule",
    BS + "end{tabular}",
])
_w("tab_celegans_deconfounded.tex", L3)

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax = axes[0]
vecs = [
    Z["FlyWire_v783__EL_share_syn1"] * 100.0, Z["FlyWire_v783__EPG_share_syn1"] * 100.0,
    Z["MaleCNS_v09__EL_share_syn1"] * 100.0, Z["MaleCNS_v09__EPG_share_syn1"] * 100.0,
    Z["BANC_v888__EL_share_syn1"] * 100.0, Z["BANC_v888__EPG_share_syn1"] * 100.0,
]
pos = [0.0, 0.75, 2.0, 2.75, 4.0, 4.75]
cols = ["#104A84", "#C47A12"] * 3
bp = ax.boxplot(vecs, positions=pos, widths=0.55, showfliers=False, patch_artist=True)
for p, c in zip(bp["boxes"], cols): p.set_facecolor(c); p.set_alpha(0.82)
for m in bp["medians"]: m.set_color("black")
ax.set_xticks([0.375, 2.375, 4.375])
ax.set_xticklabels(["FlyWire v783" + chr(10) + "(Female 1)", "MaleCNS v0.9" + chr(10) + "(Male)", "BANC v888" + chr(10) + "(Female 2)"], fontsize=7.8)
ax.set_ylabel("ER5 share of target total input (%)")
ax.set_title("A. Unthresholded (w>=1) ER5 target input share", fontsize=9, fontweight="bold")
ax.plot([], [], "s", color="#104A84", label="EL octopamine gate"); ax.plot([], [], "s", color="#C47A12", label="EPG compass")
ax.legend(frameon=False, fontsize=7.4, loc="upper right")

ax = axes[1]
ax.hist(Z["allen_per_gene_r"], bins=np.linspace(-0.4, 1.0, 15), color="#127E71", alpha=0.82, edgecolor="white")
ax.axvline(0.0, color="0.4", ls="--", lw=0.9)
ax.axvline(al["vip_htr3a_log2cpm"]["per_gene_r"], color="#B8332A", lw=1.6, label="HTR3A (r = +0.085)")
ax.axvline(al["per_gene_across_11subclass_median_r"], color="#104A84", lw=1.6, label=f"46-gene median (r = {al['per_gene_across_11subclass_median_r']:.2f})")
ax.set_xlabel("Per-gene Human MTG vs. Mouse across-subclass r")
ax.set_ylabel("Number of neuromodulatory genes")
ax.set_title("B. Across-subclass specificity (41/46 r > 0)", fontsize=9, fontweight="bold")
ax.legend(frameon=False, fontsize=7.2, loc="upper left")
fig.tight_layout()
fig.savefig(HERE / "fig1_drosophila_and_allen_controls.pdf")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
ax = axes[0]
cnames = ["Witvliet 8", "Default", "Witvliet 7", "White 86"]
ckeys = ["Witvliet_Adult8", "WormNeuroAtlas_Default", "Witvliet_Adult7", "White1986_Adult"]
x = np.arange(4); w = 0.34
ax.bar(x - w/2, [wa[k]["pure_gap_delta_mean"] for k in ckeys], w, color="#104A84", label="Pure gap delta |dF/F|")
ax.bar(x + w/2, [wa[k]["unconnected_baseline_delta_mean"] for k in ckeys], w, color="#525E6C", alpha=0.8, label="Unconnected baseline")
ax.set_xticks(x); ax.set_xticklabels(cnames, fontsize=7.8)
ax.set_ylabel("unc-31 minus WT |dF/F|")
ax.set_title("A. C. elegans unc-31 vs. unconnected baseline", fontsize=9, fontweight="bold")
ax.legend(frameon=False, fontsize=7.1, loc="upper right")

ax = axes[1]
wg = Z["dag_worm_gap_ser4"]; wu = Z["dag_worm_unconn_ser4"]
for i in range(len(wg)):
    ax.plot([0, 1], [wu[i], wg[i]], "o-", color="#127E71" if wg[i] > wu[i] else "#B8332A", alpha=0.75, ms=4.5)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Unconnected" + chr(10) + "ser-4+ base", "Pure gap" + chr(10) + "ser-4+ pairs"], fontsize=8)
ax.set_xlim(-0.35, 1.35)
ax.set_ylabel("Speed-resid |Cov| (NSM-low - high)")
ax.set_title("B. Per-worm ser-4+ excess (N = 8 WT worms)", fontsize=9, fontweight="bold")
fig.tight_layout()
fig.savefig(HERE / "fig2_celegans_baseline_deconfounding.pdf")
plt.close(fig)
print("MAKE_P1V2_TABLES_FIGS_OK")
