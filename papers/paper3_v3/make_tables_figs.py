"""Build the manuscript tables and vector figures from the statistical outputs."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CTRL = HERE
R = json.loads((CTRL / "controls_p3.json").read_text(encoding="utf-8"))
Z = np.load(CTRL / "arrays_p3.npz")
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
    return f"{p:.3g}"


c_a = R["allen2026_temporal_L5_counts"]
c_k = R["kalmbach2021_human_L5_34C"]
b_t = R["berg2021_human_mouse_L23"]["tau_ms"]
_w("tab_cohorts.tex", [
    BS + "begin{tabular}{llrrrr}",
    BS + "toprule",
    "Dataset & Species " + BS + "& Region & Cells & Donors & L5 IT (__DM__n__DM__, " + BS + "%) & L5 ET (__DM__n__DM__)" + BS + BS,
    BS + "midrule",
    f"Dalley et al. (2026) L5 & Human temporal cortex & {c_a['human']['n_total']} & {c_a['human']['n_donors']} & {c_a['human']['n_L5_IT']} ({100*c_a['human']['n_L5_IT']/c_a['human']['n_total']:.1f}{BS}%) & {c_a['human']['n_L5_ET']}{BS}{BS}",
    f"Dalley et al. (2026) L5 & Macaque temporal cortex & {c_a['macaque']['n_total']} & {c_a['macaque']['n_donors']} & {c_a['macaque']['n_L5_IT']} ({100*c_a['macaque']['n_L5_IT']/c_a['macaque']['n_total']:.1f}{BS}%) & {c_a['macaque']['n_L5_ET']}{BS}{BS}",
    f"Dalley et al. (2026) L5 & Mouse TEa & {c_a['mouse']['n_total']} & {c_a['mouse']['n_donors']} & {c_a['mouse']['n_L5_IT']} ({100*c_a['mouse']['n_L5_IT']/c_a['mouse']['n_total']:.1f}{BS}%) & {c_a['mouse']['n_L5_ET']}{BS}{BS}",
    f"Kalmbach et al.{BS} (2021) L5 & Human MTG & {c_k['n_total']} & {c_k['n_donors']} & {c_k['n_L5_IT']} ({c_k['pct_L5_IT']:.1f}{BS}%) & {c_k['n_L5_ET']}{BS}{BS}",
    BS + "midrule",
    f"Berg et al.{BS} (2021) L2/3 IT & Human MTG & {b_t['human_cells']} & {b_t['human_donors']} & {BS}multicolumn{{2}}{{c}}{{Supragranular L2/3 IT}}{BS}{BS}",
    f"Berg et al.{BS} (2021) L2/3 IT & Mouse VISp & {b_t['mouse_cells']} & {b_t['mouse_donors']} & {BS}multicolumn{{2}}{{c}}{{Supragranular L2/3 IT}}{BS}{BS}",
    BS + "bottomrule",
    BS + "end{tabular}",
])

ST = R["allen2026_strata"]
L = [
    BS + "begin{tabular}{llcccrr}",
    BS + "toprule",
    "Observable & Stratum & Human (donors) & Macaque (donors) & Mouse (donors) & Hum--Mac __DM__p__DM__ & Hum--Mou __DM__p__DM__" + BS + BS,
    BS + "midrule",
]
rows_t2 = [
    ("R_in_MOhm", f"__DM__R_{{{BS}mathrm{{in}}}}__DM__ (__DM__{BS}mathrm{{M{BS}Omega}}__DM__)", ".1f"),
    ("sag", "Sag ratio", ".3f"),
    ("f_res_Hz", f"Chirp __DM__f_{{{BS}mathrm{{res}}}}__DM__ (Hz)", ".2f"),
    ("UDR", "Spike UDR", ".2f"),
]
for fkey, flab, fmt in rows_t2:
    for idx_s, (skey, slab) in enumerate([("pooled_L5", "Pooled L5"), ("L5_IT", "L5 IT only"), ("L5_ET", "L5 ET only")]):
        d = ST[fkey][skey]
        sp = d["species"]
        dt = d["donor_tests"]
        lead = flab if idx_s == 0 else ""
        vals = []
        for sname in ("human", "macaque", "mouse"):
            if fkey == "f_res_Hz" and sname == "mouse":
                vals.append(f"med {sp['mouse']['cell_median']:{fmt}} ({sp['mouse']['n_cells']}c/{sp['mouse']['n_donors']}d)")
            else:
                vals.append(f"{sp[sname]['donor_mean']:{fmt}} ({sp[sname]['n_donors']}d)")
        p_hm = fpe(dt.get("human_vs_macaque", {}).get("donor_mannwhitney_p_two_sided"))
        p_hmo = "--" if (fkey == "f_res_Hz") else fpe(dt.get("human_vs_mouse", {}).get("donor_mannwhitney_p_two_sided"))
        L.append(f"{lead} & {slab} & {vals[0]} & {vals[1]} & {vals[2]} & {p_hm} & {p_hmo}{BS}{BS}")
    L.append((BS + "midrule") if fkey != "UDR" else (BS + "bottomrule"))
L.append(BS + "end{tabular}")
_w("tab_l5_donor.tex", L)

mv = R["primate_multivariable_cr1"]
bg = R["berg2021_human_mouse_L23"]
rin_u = mv["R_in_MOhm"]["unadjusted_y_on_human"]
rin_a = mv["R_in_MOhm"]["adjusted_y_on_human_plus_IT"]
lrin_i = mv["log2_R_in"]["interaction_y_on_human_x_IT"]
fr_u = mv["f_res_Hz"]["unadjusted_y_on_human"]
fr_a = mv["f_res_Hz"]["adjusted_y_on_human_plus_IT"]
udr_it_tost = ST["UDR"]["L5_IT"]["donor_tests"]["human_vs_macaque"]["tost_25oct"]

_w("tab_multivariable_and_l23.tex", [
    BS + "begin{tabular}{llrrr}",
    BS + "toprule",
    "Analysis " + BS + "& Cohort & Parameter / Contrast & Estimate & Donor SE & Donor __DM__p__DM__" + BS + BS,
    BS + "midrule",
    f"Primate L5 __DM__R_{{{BS}mathrm{{in}}}}__DM__ ({rin_u['n_cells']}c, {rin_u['n_donors']}d) & Unadjusted Human vs.{BS} Macaque (__DM__{BS}mathrm{{M{BS}Omega}}__DM__) & {rin_u['beta'][1]:+.2f} & {rin_u['cr1_se'][1]:.2f} & {fpe(rin_u['p_t_df_G_minus_1'][1])}{BS}{BS}",
    f"Primate L5 __DM__R_{{{BS}mathrm{{in}}}}__DM__ ({rin_a['n_cells']}c, {rin_a['n_donors']}d) & Subclass-adjusted Human vs.{BS} Macaque (__DM__{BS}mathrm{{M{BS}Omega}}__DM__) & {rin_a['beta'][1]:+.2f} & {rin_a['cr1_se'][1]:.2f} & {fpe(rin_a['p_t_df_G_minus_1'][1])}{BS}{BS}",
    f"Primate L5 __DM__R_{{{BS}mathrm{{in}}}}__DM__ ({rin_a['n_cells']}c, {rin_a['n_donors']}d) & Subclass L5 IT vs.{BS} L5 ET (__DM__{BS}mathrm{{M{BS}Omega}}__DM__) & {rin_a['beta'][2]:+.2f} & {rin_a['cr1_se'][2]:.2f} & {fpe(rin_a['p_t_df_G_minus_1'][2])}{BS}{BS}",
    f"Primate __DM__{BS}log_2 R_{{{BS}mathrm{{in}}}}__DM__ ({lrin_i['n_cells']}c, {lrin_i['n_donors']}d) & Human __DM__{BS}times__DM__ L5 IT interaction (octaves) & {lrin_i['beta'][3]:+.3f} & {lrin_i['cr1_se'][3]:.3f} & {fpe(lrin_i['p_t_df_G_minus_1'][3])}{BS}{BS}",
    BS + "midrule",
    f"Primate L5 __DM__f_{{{BS}mathrm{{res}}}}__DM__ ({fr_u['n_cells']}c, {fr_u['n_donors']}d) & Unadjusted Human vs.{BS} Macaque (Hz) & {fr_u['beta'][1]:+.2f} & {fr_u['cr1_se'][1]:.2f} & {fpe(fr_u['p_t_df_G_minus_1'][1])}{BS}{BS}",
    f"Primate L5 __DM__f_{{{BS}mathrm{{res}}}}__DM__ ({fr_a['n_cells']}c, {fr_a['n_donors']}d) & Subclass-adjusted Human vs.{BS} Macaque (Hz) & {fr_a['beta'][1]:+.2f} & {fr_a['cr1_se'][1]:.2f} & {fpe(fr_a['p_t_df_G_minus_1'][1])}{BS}{BS}",
    BS + "midrule",
    f"Primate L5 IT UDR (68d vs.{BS} 22d) & __DM__{BS}pm 0.25__DM__-octave donor Welch TOST & {udr_it_tost['diff_octaves']:+.3f} oct & {udr_it_tost['welch_se_oct']:.3f} & {fpe(udr_it_tost['p_tost'])}{BS}{BS}",
    f"Berg 2021 L2/3 __DM__{BS}tau_m__DM__ (54d vs.{BS} 72d) & Human {bg['tau_ms']['human_donor_mean']:.2f} vs.{BS} Mouse {bg['tau_ms']['mouse_donor_mean']:.2f} ms & {bg['tau_ms']['tost_25oct']['diff_octaves']:+.3f} oct & {bg['tau_ms']['tost_25oct']['welch_se_oct']:.3f} & {fpe(bg['tau_ms']['donor_mannwhitney_p'])} (MW){BS}{BS}",
    f"Berg 2021 L2/3 AP width (54d vs.{BS} 72d) & __DM__{BS}pm 0.25__DM__-octave donor Welch TOST & {bg['width_ms']['tost_25oct']['diff_octaves']:+.3f} oct & {bg['width_ms']['tost_25oct']['welch_se_oct']:.3f} & {fpe(bg['width_ms']['tost_25oct']['p_tost'])}{BS}{BS}",
    BS + "bottomrule",
    BS + "end{tabular}",
])

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
ax = axes[0]
data_rin, cols_rin, pos_rin = [], [], []
cmap = {"human": "#1f5a96", "macaque": "#168070", "mouse": "#c88228"}
base_x = [0.0, 3.6, 7.2]
for g_idx, st_key in enumerate(["pooled", "IT", "ET"]):
    for s_idx, sp in enumerate(["human", "macaque", "mouse"]):
        data_rin.append(Z[f"R_in_MOhm__{st_key}__{sp}_donors"])
        cols_rin.append(cmap[sp])
        pos_rin.append(base_x[g_idx] + s_idx * 0.85)
bp = ax.boxplot(data_rin, positions=pos_rin, widths=0.62, showfliers=False, patch_artist=True)
for patch, c in zip(bp["boxes"], cols_rin):
    patch.set_facecolor(c)
    patch.set_alpha(0.78)
for med in bp["medians"]:
    med.set_color("black")
    med.set_linewidth(1.2)
ax.set_xticks([0.85, 4.45, 8.05])
ax.set_xticklabels(["Pooled L5\n(unstratified)", "L5 IT\n(stratified)", "L5 ET\n(stratified)"], fontsize=8)
ax.set_ylabel("Donor-mean input resistance ($\mathrm{M\Omega}$)")
ax.set_title("A. Layer-5 R_in across donors", fontsize=9, fontweight="bold")
for sp, lab in [("human", "Human temporal cortex"), ("macaque", "Macaque temporal cortex"), ("mouse", "Mouse TEa")]:
    ax.plot([], [], "s", color=cmap[sp], alpha=0.8, label=lab)
ax.legend(frameon=False, fontsize=7.3, loc="upper right")

ax = axes[1]
data_fr, cols_fr, pos_fr = [], [], []
for g_idx, st_key in enumerate(["pooled", "IT", "ET"]):
    for s_idx, sp in enumerate(["human", "macaque"]):
        data_fr.append(Z[f"f_res_Hz__{st_key}__{sp}_donors"])
        cols_fr.append(cmap[sp])
        pos_fr.append(g_idx * 2.5 + s_idx * 0.85)
bp2 = ax.boxplot(data_fr, positions=pos_fr, widths=0.62, showfliers=False, patch_artist=True)
for patch, c in zip(bp2["boxes"], cols_fr):
    patch.set_facecolor(c)
    patch.set_alpha(0.78)
for med in bp2["medians"]:
    med.set_color("black")
    med.set_linewidth(1.2)
ax.set_xticks([0.425, 2.925, 5.425])
ax.set_xticklabels(["Pooled L5", "L5 IT", "L5 ET"], fontsize=8)
ax.set_ylabel("Donor-mean chirp frequency (Hz)")
ax.set_title("B. Primate chirp resonance across donors", fontsize=9, fontweight="bold")
fig.tight_layout()
fig.savefig(HERE / "fig1_l5_donor_simpson.pdf")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
ax = axes[0]
udr_vecs = [
    Z["UDR__IT__human_donors"],
    Z["UDR__IT__macaque_donors"],
    Z["UDR__IT__mouse_donors"],
    Z["berg_UDR__human_donors"],
    Z["berg_UDR__mouse_donors"],
]
udr_cols = [cmap["human"], cmap["macaque"], cmap["mouse"], cmap["human"], cmap["mouse"]]
udr_pos = [0.0, 0.85, 1.70, 3.2, 4.05]
bp3 = ax.boxplot(udr_vecs, positions=udr_pos, widths=0.62, showfliers=False, patch_artist=True)
for patch, c in zip(bp3["boxes"], udr_cols):
    patch.set_facecolor(c)
    patch.set_alpha(0.78)
for med in bp3["medians"]:
    med.set_color("black")
ax.axvline(2.45, color="0.8", lw=0.8, ls="--")
ax.set_xticks(udr_pos)
ax.set_xticklabels(["Hum\nL5 IT", "Mac\nL5 IT", "Mou\nL5 IT", "Hum\nL2/3", "Mou\nL2/3"], fontsize=7.5)
ax.set_ylabel("Donor-mean spike UDR")
ax.set_title("A. Spike upstroke/downstroke ratio", fontsize=9, fontweight="bold")

ax = axes[1]
labels_b = ["Passive tau_m", "Input R_in", "AP half-width", "Spike UDR"]
keys_b = ["tau_ms", "R_in_MOhm", "width_ms", "UDR"]
diffs = [bg[k]["tost_25oct"]["diff_octaves"] for k in keys_b]
ses = [(hi - lo) / 2 for lo, hi in (bg[k]["tost_25oct"]["ci90_octaves"] for k in keys_b)]
y_idx = np.arange(len(labels_b))
ax.axvspan(-0.25, 0.25, color="#e6eff8", alpha=0.9, label="±0.25-octave margin")
ax.axvline(0.0, color="0.4", lw=0.7)
ax.errorbar(diffs, y_idx, xerr=ses, fmt="o", color=cmap["human"], capsize=3, ms=5)
ax.set_yticks(y_idx)
ax.set_yticklabels(labels_b, fontsize=8)
ax.set_xlabel("Human minus mouse (octaves, 90% Welch CI)")
ax.set_title("B. L2/3 effect sizes", fontsize=9, fontweight="bold")

fig.tight_layout()
fig.savefig(HERE / "fig2_udr_and_l23_tost.pdf")
plt.close(fig)
print("MAKE_TABLES_FIGS_CLEAN_OK")
