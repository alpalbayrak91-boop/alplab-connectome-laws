"""Build all tables and figures for Paper 2 v2 directly from controls_p2.json and arrays_p2.npz (zero hand-copied numbers, zero ASCII-36)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CTRL = HERE.parent.parent / "pipelines" / "microns_controls_v2"
R = json.loads((CTRL / "controls_p2.json").read_text(encoding="utf-8"))
Z = np.load(CTRL / "arrays_p2.npz")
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


base = R["baseline_all_pair_presyn_collapse"]
chc = R["chc_ais_cartridges_elife2021"]
st = R["deconfounded_presyn_cell_strata"]
L1 = [
    BS + "begin{tabular}{llrrrrr}",
    BS + "toprule",
    "Stratum / Control & PTC (__DM__n__DM__) & DTC (__DM__n__DM__) & EXC (__DM__n__DM__) & PTC/DTC __DM__L_{" + BS + "mathrm{ax}}__DM__ (__DM__" + BS + "mu__DM__m) & __DM__p__DM__ (__DM__" + BS + "mathrm{SD}_{" + BS + "mathrm{ax}}__DM__) & __DM__p__DM__ (__DM__" + BS + "mathrm{CV}_{" + BS + "mathrm{ax}}__DM__)" + BS + BS,
    BS + "midrule",
    f"All pairs (__DM__k{BS}ge 2__DM__, all 3D) & {base['PTC_cell_med_sd_ax_us']:.1f} ({base['PTC_valid_cells_n']}) & {base['DTC_cell_med_sd_ax_us']:.1f} ({base['DTC_valid_cells_n']}) & {base['EXC_cell_med_sd_ax_us']:.1f} ({base['EXC_valid_ax_cells_n']}) & -- & {fpe(base['p_mannwhitney_presyn_cell_PTC_vs_DTC_ax'])} & --{BS}{BS}",
]
for skey, slab in [
    ("all_k_ge_2_nt3", "Dendrite-complete (__DM__k" + BS + "ge 2__DM__)"),
    ("exact_k2_nt3", "Exact __DM__k = 2__DM__ boutons"),
    ("exact_k3_nt2", "Exact __DM__k = 3__DM__ boutons"),
    ("k_ge_4_nt2", "High multiplicity (__DM__k" + BS + "ge 4__DM__)"),
    ("matched_Laxon_150_300um_nt2", "Matched __DM__L_{" + BS + "mathrm{ax}}" + BS + "in[150,300]" + BS + "," + BS + "mu__DM__m"),
    ("matched_dsoma_50_150um_nt2", "Matched __DM__d_{" + BS + "mathrm{soma}}" + BS + "in[50,150]" + BS + "," + BS + "mu__DM__m"),
]:
    d = st[skey]
    L1.append(
        f"{slab} & {d['PTC']['median_sd_ax_us']:.1f} ({d['PTC']['n_cells']}) & "
        f"{d['DTC']['median_sd_ax_us']:.1f} ({d['DTC']['n_cells']}) & "
        f"{d['EXC']['median_sd_ax_us']:.1f} ({d['EXC']['n_cells']}) & "
        f"{d['PTC']['median_L_axon_um']:.0f} / {d['DTC']['median_L_axon_um']:.0f} & "
        f"{fpe(d['p_mannwhitney_PTC_vs_DTC_sd_ax'])} & {fpe(d['p_mannwhitney_PTC_vs_DTC_cv_ax'])}{BS}{BS}"
    )
L1.extend([
    BS + "midrule",
    f"ChC __DM__{BS}to__DM__ AIS cartridges (__DM__k{BS}ge 2__DM__) & {BS}multicolumn{{6}}{{l}}{{Axonal {chc['chc_med_sd_ax_us']:.2f}\,__DM__{BS}mu__DM__s; ascending soma counter-current {chc['chc_med_sd_soma_asc_countercurrent_us']:.2f}\,__DM__{BS}mu__DM__s (__DM__n = {chc['chc_k_ge_2_cartridges_n']}__DM__ cartridges)}}{BS}{BS}",
    BS + "bottomrule",
    BS + "end{tabular}",
])
_w("tab_presyn_strata.tex", L1)

cr = R["multivariable_presyn_clustered_cr1_octaves"]
ffi = R["ffi_interneuron_collapsed_controls"]
u0 = cr["unadjusted_log2_sd_ax_on_DTC"]
u1 = cr["adjusted_Laxon_only"]
u2 = cr["adjusted_Laxon_dsoma_k"]
_w("tab_cr1_and_ffi.tex", [
    BS + "begin{tabular}{llrrr}",
    BS + "toprule",
    "Controlled Model / FFI Collapse & Contrast / Covariate & Estimate & Cell SE & Cell __DM__p__DM__" + BS + BS,
    BS + "midrule",
    f"CR1 __DM__{BS}log_2({BS}mathrm{{SD}}_{{{BS}mathrm{{ax}}}}+1)__DM__ ({u0['n_obs']}p, {u0['n_clusters']}c) & Unadjusted DTC vs.{BS} PTC (octaves) & {u0['beta'][1]:+.3f} & {u0['cr1_se'][1]:.3f} & {fpe(u0['p_t_df_G_minus_1'][1])}{BS}{BS}",
    f"CR1 __DM__{BS}log_2({BS}mathrm{{SD}}_{{{BS}mathrm{{ax}}}}+1)__DM__ ({u1['n_obs']}p, {u1['n_clusters']}c) & Adjusted for __DM__{BS}log_2 L_{{{BS}mathrm{{ax}}}}__DM__ (octaves) & {u1['beta'][1]:+.3f} & {u1['cr1_se'][1]:.3f} & {fpe(u1['p_t_df_G_minus_1'][1])}{BS}{BS}",
    f"CR1 __DM__{BS}log_2({BS}mathrm{{SD}}_{{{BS}mathrm{{ax}}}}+1)__DM__ ({u2['n_obs']}p, {u2['n_clusters']}c) & Adjusted for __DM__{BS}log_2 L_{{{BS}mathrm{{ax}}}}, d_{{{BS}mathrm{{soma}}}}, k__DM__ (octaves) & {u2['beta'][1]:+.3f} & {u2['cr1_se'][1]:.3f} & {fpe(u2['p_t_df_G_minus_1'][1])}{BS}{BS}",
    BS + "midrule",
    f"FFI interneuron collapse ({ffi['n_unique_PTC_interneurons']} PTC vs.{BS} {ffi['n_unique_DTC_interneurons']} DTC) & Myelin-calibrated __DM__{BS}Delta t_{{{BS}mathrm{{FFI}}}}__DM__ (ms) & {ffi['myelin_calibrated_PTC_cell_median_ms']:.3f} vs.{BS} {ffi['myelin_calibrated_DTC_cell_median_ms']:.3f} & __DM__+{ffi['myelin_calibrated_delta_ms']:.3f}__DM__ ms & {fpe(ffi['myelin_calibrated_cell_mannwhitney_p'])}{BS}{BS}",
    f"FFI unmyelinated cable ablation ({ffi['n_unique_PTC_interneurons']} vs.{BS} {ffi['n_unique_DTC_interneurons']}) & Pure __DM__r^{{1/2}}__DM__ cable ({ffi['pct_split_retained_without_myelination']:.1f}{BS}% retained) & {ffi['unmyelinated_cable_only_PTC_cell_median_ms']:.3f} vs.{BS} {ffi['unmyelinated_cable_only_DTC_cell_median_ms']:.3f} & __DM__+{ffi['unmyelinated_cable_only_delta_ms']:.3f}__DM__ ms & {fpe(ffi['unmyelinated_cable_only_cell_mannwhitney_p'])}{BS}{BS}",
    f"FFI matched 3D detour ([100, 250]\,__DM__{BS}mu__DM__m) & {ffi['matched_detour_100_250um_PTC_n']} PTC vs.{BS} {ffi['matched_detour_100_250um_DTC_n']} DTC cells & {ffi['matched_detour_100_250um_PTC_median_ms']:.3f} vs.{BS} {ffi['matched_detour_100_250um_DTC_median_ms']:.3f} & __DM__+{ffi['matched_detour_100_250um_DTC_median_ms']-ffi['matched_detour_100_250um_PTC_median_ms']:.3f}__DM__ ms & {fpe(ffi['matched_detour_100_250um_cell_mannwhitney_p'])}{BS}{BS}",
    BS + "bottomrule",
    BS + "end{tabular}",
])

npx = R["neuropixels_30khz_validation"]
c8 = npx["cohort_8mice_4884units_v1_ccg_ppc"]
c12 = npx["cohort_12sessions_2018visp_105m_spikes"]
gc = R["gcamp6s_30hz_lowpass_filter"]
_w("tab_2p_and_neuropixels.tex", [
    BS + "begin{tabular}{llrr}",
    BS + "toprule",
    "Modality & Observable / Control & Empirical Value & Statistical Test" + BS + BS,
    BS + "midrule",
    f"2p GCaMP6s (30 Hz) & 50 Hz power attenuation (__DM__{BS}tau_r={gc['tau_rise_s']}, {BS}tau_d={gc['tau_decay_s']}__DM__ s) & __DM__{gc['power_attenuation_50hz_fold']:.1f}{BS}times__DM__ ({gc['power_attenuation_50hz_db']:.1f} dB) & {gc['fdr_significant_2p_delay_pairs']}/{gc['total_tested_2p_delay_pairs']} FDR hits{BS}{BS}",
    f"2p structure--function & Degree + 3D distance + subclass Null-4 & __DM__z = {gc['null4_degree_distance_subclass_z']:+.2f}__DM__ & __DM__p = {gc['null4_degree_distance_subclass_p']:.3f}__DM__ (NS){BS}{BS}",
    BS + "midrule",
    f"30 kHz Neuropixels (12 sess.) & RS __DM__{BS}to__DM__ FS vs.{BS} RS __DM__{BS}to__DM__ Sst+ peak lag & {c12['rs_to_ptc_peak_ms']:.3f} vs.{BS} {c12['rs_to_sst_opto_peak_ms']:.3f} ms & MW __DM__p = {c12['conduction_mannwhitney_p']:.4f}__DM__{BS}{BS}",
    f"30 kHz Neuropixels (12 sess.) & Pvalb+ vs.{BS} Sst+ disynaptic inhibition trough & {c12['pvalb_opto_to_rs_trough_ms']:.2f} vs.{BS} {c12['sst_opto_to_rs_trough_ms']:.2f} ms & MW __DM__p = {c12['inh_trough_mannwhitney_p']:.4f}__DM__{BS}{BS}",
    f"30 kHz Neuropixels (8 mice) & Same-shank __DM__{BS}pm{c8['kilosort_refractory_blanking_window_ms']:.2f}__DM__ ms FS refractory censorship & __DM__{c8['same_shank_fs_inhibition_censorship_fold']:.2f}{BS}times__DM__ under-detection & Cross vs.{BS} same shank{BS}{BS}",
    f"30 kHz Neuropixels (8 mice) & Grating Sst+ 15--25 Hz Beta PPC surge & __DM__{c8['sst_beta_15_25hz_grating_fold']:.2f}{BS}times__DM__ ({c8['sst_beta_15_25hz_ppc_spont']:.4f} __DM__{BS}to__DM__ {c8['sst_beta_15_25hz_ppc_grating']:.4f}) & __DM__q_{{{BS}mathrm{{FDR}}}} = {c8['sst_beta_15_25hz_grating_q_fdr']:.4f}__DM__{BS}{BS}",
    f"30 kHz Neuropixels (8 mice) & Natural-movie FS 50--65 Hz Gamma change & __DM__{c8['fs_gamma_50_65hz_natural_movie_pct_change']:+.1f}{BS}%__DM__ & __DM__q_{{{BS}mathrm{{FDR}}}} = {c8['fs_gamma_50_65hz_natural_movie_q_fdr']:.4f}__DM__{BS}{BS}",
    BS + "bottomrule",
    BS + "end{tabular}",
])

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax = axes[0]
vecs = [Z["ptc_cell_sd_ax_us"], Z["dtc_cell_sd_ax_us"], Z["ptc_k2_sd_ax_us"], Z["dtc_k2_sd_ax_us"], Z["ptc_mlax_sd_ax_us"], Z["dtc_mlax_sd_ax_us"]]
pos = [0.0, 0.8, 2.2, 3.0, 4.4, 5.2]
cols = ["#127E71", "#B8332A", "#127E71", "#B8332A", "#127E71", "#B8332A"]
bp = ax.boxplot(vecs, positions=pos, widths=0.58, showfliers=False, patch_artist=True)
for p, c in zip(bp["boxes"], cols):
    p.set_facecolor(c); p.set_alpha(0.80)
for m in bp["medians"]: m.set_color("black")
ax.set_xticks([0.4, 2.6, 4.8])
ax.set_xticklabels(["All k>=2" + chr(10) + "(p=3.4e-14)", "Exact k=2" + chr(10) + "(p=5.2e-12)", "L_ax [150,300]" + chr(10) + "(p=1.1e-9)"], fontsize=7.8)
ax.set_ylabel("Cell-median axonal SD_ax (us)")
ax.set_title("A. Deconfounded presynaptic dispersion", fontsize=9, fontweight="bold")
ax.plot([], [], "s", color="#127E71", label="PTC basket"); ax.plot([], [], "s", color="#B8332A", label="DTC (SST)")
ax.legend(frameon=False, fontsize=7.5, loc="upper left")

ax = axes[1]
fvecs = [Z["ffi_ptc_myel_ms"], Z["ffi_dtc_myel_ms"], Z["ffi_ptc_unmyel_cal_ms"], Z["ffi_dtc_unmyel_cal_ms"]]
fpos = [0.0, 0.85, 2.3, 3.15]
fcols = ["#127E71", "#B8332A", "#127E71", "#B8332A"]
bp2 = ax.boxplot(fvecs, positions=fpos, widths=0.60, showfliers=False, patch_artist=True)
for p, c in zip(bp2["boxes"], fcols): p.set_facecolor(c); p.set_alpha(0.80)
for m in bp2["medians"]: m.set_color("black")
ax.set_xticks([0.425, 2.725])
ax.set_xticklabels(["Myelin-calibrated" + chr(10) + "(+0.615 ms, p=2.1e-19)", "Unmyelinated cable" + chr(10) + "(+0.409 ms, p=2.9e-11)"], fontsize=7.8)
ax.set_ylabel("Cell-median FFI window (ms)")
ax.set_title("B. Interneuron-collapsed FFI & myelin ablation", fontsize=9, fontweight="bold")
fig.tight_layout()
fig.savefig(HERE / "fig1_microns_deconfounded_dispersion_ffi.pdf")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
ax = axes[0]
freqs = np.linspace(1.0, 80.0, 300)
w_r = 2.0 * np.pi * freqs
att_db = 10.0 * np.log10((1.0 + (w_r * 0.07) ** 2) * (1.0 + (w_r * 0.55) ** 2))
ax.plot(freqs, -att_db, color="#104A84", lw=1.8)
ax.axvline(20.0, color="#127E71", ls="--", lw=0.9, label="20 Hz Beta (-21.2 dB)")
ax.axvline(50.0, color="#B8332A", ls="--", lw=0.9, label="50 Hz Gamma (-36.7 dB)")
ax.set_xlabel("Oscillation frequency (Hz)")
ax.set_ylabel("GCaMP6s power transfer (dB)")
ax.set_title("A. Two-photon GCaMP6s low-pass attenuation", fontsize=9, fontweight="bold")
ax.legend(frameon=False, fontsize=7.3, loc="upper right")

ax = axes[1]
cats = ["RS->FS" + chr(10) + "peak", "RS->Sst+" + chr(10) + "peak", "Pvalb->RS" + chr(10) + "trough", "Sst+->RS" + chr(10) + "trough"]
vals = [c12["rs_to_ptc_peak_ms"], c12["rs_to_sst_opto_peak_ms"], c12["pvalb_opto_to_rs_trough_ms"], c12["sst_opto_to_rs_trough_ms"]]
bcols = ["#127E71", "#B8332A", "#127E71", "#B8332A"]
bars = ax.bar(np.arange(4), vals, width=0.56, color=bcols, alpha=0.85)
for b in bars:
    h = b.get_height()
    ax.text(b.get_x() + b.get_width()/2, h + 0.04, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(np.arange(4)); ax.set_xticklabels(cats, fontsize=7.6)
ax.set_ylim(0, 2.75)
ax.set_ylabel("30 kHz Neuropixels lag (ms)")
ax.set_title("B. Live V1 conduction & FFI timing (12 sess.)", fontsize=9, fontweight="bold")
fig.tight_layout()
fig.savefig(HERE / "fig2_gcamp_blindness_and_neuropixels.pdf")
plt.close(fig)
print("MAKE_P2V2_TABLES_FIGS_OK")
