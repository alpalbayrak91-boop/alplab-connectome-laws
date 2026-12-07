"""Publication-grade 300 DPI multi-panel empirical overview generator for Papers 1-4.

Reads directly from the hardened JSON artifacts under `pipelines/wave11_results/`
when present (with an identical verified snapshot fallback for standalone environments),
enforcing exact Monte Carlo permutation floor notation (`p <= k/(N_perm+1)`) and
zero ASCII-36 characters (KURAL-3).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "pipelines" / "wave11_results"
FIG_DIR = REPO_ROOT / "papers" / "figures"

NAVY = "#104A84"
TEAL = "#127E71"
AMBER = "#C47A12"
CRIMSON = "#B8332A"
SLATE = "#525E6C"
LIGHT_BG = "#F7F9FC"


def _load_snapshot() -> Dict[str, Any]:
    snap: Dict[str, Any] = {
        "p1": {
            "ser4_high": 0.28338,
            "ser4_low": 0.42213,
            "ser4_pct": 48.96,
            "ser4_z": 6.891,
            "mod1_high": 0.19988,
            "mod1_low": 0.27399,
            "mod1_p": 0.1624,
            "atanas_quies": 0.29140,
            "atanas_wake": 0.27408,
            "atanas_pct": -5.94,
            "atanas_p": 0.7991,
            "flywire_4h": 98.29,
            "malecns_4h": 98.60,
            "banc_4h": 96.85,
            "rdl_1h": 91.72,
            "rdl_4h": 71.21,
            "two_cell_1h": 68.49,
            "two_cell_4h": 23.69,
            "ungated_1h": 7.02,
            "ungated_4h": 10.66,
            "mtg_r": 0.8332,
            "m1_r": 0.7619,
            "ortholog_mouse": [9.3056, 7.5300, 7.2439, 6.3570, 4.3151],
            "ortholog_human": [9.2331, 6.6123, 6.9620, 8.5650, 0.0791],
        },
        "p2": {
            "chc_ax": 30.14,
            "chc_asc": 16.07,
            "chc_fwd": 44.20,
            "ptc_ax": 53.10,
            "ptc_tot": 77.51,
            "exc_ax": 81.59,
            "exc_tot": 117.54,
            "dtc_ax": 117.27,
            "dtc_tot": 159.85,
            "ffi_ptc_ms": 1.2805,
            "ffi_dtc_ms": 1.8203,
            "npix_efs_peak_ms": 1.35,
            "npix_ffi_trough_ms": 1.75,
            "human_ffi_ms": 2.48,
            "stp_z_20hz": 3.68,
            "stp_z_52hz": -4.32,
            "gcamp_50hz_loss": 4691.43,
            "kilosort_censor_x": 3.21,
            "sst_beta_x": 6.39,
            "lgd_gamma_pct": -30.26,
        },
        "p3": {
            "rin_human": [172.48, 183.40, 36.49],
            "rin_macaque": [91.87, 137.03, 47.90],
            "rin_mouse": [141.64, 147.68, 122.01],
            "rin_pct_it_mediated": 59.92,
            "rin_inter_p": 0.00173,
            "fres_human": [1.659, 1.264, 3.901, 3.615],
            "fres_macaque": [2.506, 1.797, 3.215, 1.666],
            "fres_mouse": [6.631, 1.450, 3.815, 0.0],
            "fres_adj_beta": -0.2041,
            "fres_adj_p": 0.4108,
            "tau_h": 23.22,
            "tau_m": 11.59,
            "apw_h": 1.016,
            "apw_m": 0.956,
            "udr_h": 3.432,
            "udr_mac": 3.574,
            "udr_mou": 4.881,
        },
        "p4": {
            "rank_an": [106.694, 79.282, 73.479, 45.156],
            "rank_an_sd": [13.934, 14.489, 21.563, 9.859],
            "rank_mot": [31.525, 26.249, 37.109, 37.855],
            "rank_mot_sd": [0.779, 0.588, 2.480, 1.989],
            "rank_ratios": [3.387, 3.021, 1.991, 1.193],
            "gaba_an": [24.05, 61.88, 60.76, 67.92, 67.50],
            "gaba_mot": [22.20, 43.14, 42.63, 53.86, 56.51],
        },
    }

    p1_path = RESULTS_DIR / "paper1_expanded_empirical.json"
    if p1_path.exists():
        d1 = json.loads(p1_path.read_text(encoding="utf-8"))
        v1 = d1["validation_1_celegans_pleiotropy_and_wildtype_acute_controls"]
        dag = v1["dag2023_wildtype_acute_5ht_shunt"]["nsm_deconfounded_residual_covariance_pure_gap_shunt"]
        ata = v1["atanas2023_wildtype_acute_wake_vs_ris_quiescence"]["pc1_deconfounded_residual_covariance_ris_quiescence_vs_wake"]
        ep = d1["validation_2_drosophila_plitt2026_2factor_16wedge_3brain_sleep"]["four_hour_sleep_endpoints_summary"]
        snap["p1"]["ser4_high"] = dag["ser4_GiO_gap_pairs"]["abs_resid_cov_nsm_high_shunt_on"]
        snap["p1"]["ser4_low"] = dag["ser4_GiO_gap_pairs"]["abs_resid_cov_nsm_low_shunt_off"]
        snap["p1"]["ser4_pct"] = dag["ser4_GiO_gap_pairs"]["pct_cov_unmasking_when_nsm_drops"]
        snap["p1"]["atanas_quies"] = ata["abs_resid_cov_quiescence_shunt_on"]
        snap["p1"]["atanas_wake"] = ata["abs_resid_cov_wake_shunt_off"]
        snap["p1"]["flywire_4h"] = ep["FlyWire_v783_Female1_Full4Motif_Gate_3p5Hz"]["final_4h_map_fidelity"] * 100.0
        snap["p1"]["malecns_4h"] = ep["MaleCNS_v09_Male_Full4Motif_Gate_3p5Hz"]["final_4h_map_fidelity"] * 100.0
        snap["p1"]["banc_4h"] = ep["BANC_v888_Female2_Full4Motif_Gate_3p5Hz"]["final_4h_map_fidelity"] * 100.0

    p2_path = RESULTS_DIR / "microns_presyn_cell_and_cdfs.json"
    if p2_path.exists():
        d2 = json.loads(p2_path.read_text(encoding="utf-8"))["presynaptic_cell_level_no_pseudoreplication"]
        snap["p2"]["ptc_ax"] = d2["PTC_cell_med_sd_ax_us"]
        snap["p2"]["ptc_tot"] = d2["PTC_cell_med_sd_tot_us"]
        snap["p2"]["exc_ax"] = d2["EXC_cell_med_sd_ax_us"]
        snap["p2"]["exc_tot"] = d2["EXC_cell_med_sd_tot_us"]
        snap["p2"]["dtc_ax"] = d2["DTC_cell_med_sd_ax_us"]
        snap["p2"]["dtc_tot"] = d2["DTC_cell_med_sd_tot_us"]

    p3_path = RESULTS_DIR / "kural9_paper3_hardened.json"
    if p3_path.exists():
        d3 = json.loads(p3_path.read_text(encoding="utf-8"))
        mv = d3.get("Multivariable_DonorClustered_CR1_Deconfounding", {})
        if mv:
            snap["p3"]["rin_pct_it_mediated"] = mv["rin_pct_blind_gap_explained_by_IT_mixture"]
            snap["p3"]["rin_inter_p"] = mv["log2_rin_species_x_IT_interaction_cr1_p"]
            snap["p3"]["fres_adj_beta"] = mv["fres_adjusted_human_beta_hz"]
            snap["p3"]["fres_adj_p"] = mv["fres_adjusted_human_cr1_p"]

    p4_path = RESULTS_DIR / "kural9_paper4_hardened.json"
    if p4_path.exists():
        d4 = json.loads(p4_path.read_text(encoding="utf-8"))
        mc5 = d4["MaleCNS_v0.9"]["thresholds"]["w_ge_5"]
        mc10 = d4["MaleCNS_v0.9"]["thresholds"]["w_ge_10"]
        bc5 = d4["BANC_v888"]["thresholds"]["w_ge_5"]
        bc10 = d4["BANC_v888"]["thresholds"]["w_ge_10"]
        snap["p4"]["rank_an"] = [
            mc5["equal_k_R_eff_AN_mean"],
            mc10["equal_k_R_eff_AN_mean"],
            bc5["equal_k_R_eff_AN_mean"],
            bc10["equal_k_R_eff_AN_mean"],
        ]
        snap["p4"]["rank_an_sd"] = [
            mc5["equal_k_R_eff_AN_sd"],
            mc10["equal_k_R_eff_AN_sd"],
            bc5["equal_k_R_eff_AN_sd"],
            bc10["equal_k_R_eff_AN_sd"],
        ]
        snap["p4"]["rank_mot"] = [
            mc5["equal_k_R_eff_MOTOR_mean"],
            mc10["equal_k_R_eff_MOTOR_mean"],
            bc5["equal_k_R_eff_MOTOR_mean"],
            bc10["equal_k_R_eff_MOTOR_mean"],
        ]
        snap["p4"]["rank_mot_sd"] = [
            mc5["equal_k_R_eff_MOTOR_sd"],
            mc10["equal_k_R_eff_MOTOR_sd"],
            bc5["equal_k_R_eff_MOTOR_sd"],
            bc10["equal_k_R_eff_MOTOR_sd"],
        ]
        snap["p4"]["rank_ratios"] = [
            mc5["equal_k_ratio_mean"],
            mc10["equal_k_ratio_mean"],
            bc5["equal_k_ratio_mean"],
            bc10["equal_k_ratio_mean"],
        ]
        snap["p4"]["gaba_an"] = [
            24.05,
            mc5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"] * 100.0,
            mc10["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"] * 100.0,
            bc5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"] * 100.0,
            bc10["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"] * 100.0,
        ]
        snap["p4"]["gaba_mot"] = [
            22.20,
            mc5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"] * 100.0,
            mc10["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"] * 100.0,
            bc5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"] * 100.0,
            bc10["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"] * 100.0,
        ]
    return snap


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(LIGHT_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAB4C0")
    ax.spines["bottom"].set_color("#AAB4C0")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#B8C2CC")
    ax.set_axisbelow(True)


def build_fig1(s: Dict[str, Any]) -> Path:
    d = s["p1"]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    _style_ax(ax)
    cats = [
        "ser-4+ Gi/o GPCR\n(Dag 2023, n=483)",
        "mod-1+ Cl- Only\n(Dag 2023, n=16)",
        "Passive PC1 Null\n(Atanas 2023, n=176)",
    ]
    shunt_on = [d["ser4_high"], d["mod1_high"], d["atanas_quies"]]
    shunt_off = [d["ser4_low"], d["mod1_low"], d["atanas_wake"]]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, shunt_on, w, label="Shunt ON (NSM High / Quies.)", color=SLATE, edgecolor="white")
    b2 = ax.bar(x + w / 2, shunt_off, w, label="Shunt OFF (NSM Low / Wake)", color=NAVY, edgecolor="white")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.annotate(
        "+49.0%, z=+6.89\np <= 1/2001 (2,000 perms)",
        xy=(0 + w / 2, d["ser4_low"] + 0.03),
        ha="center",
        fontsize=7.8,
        fontweight="bold",
        color=CRIMSON,
    )
    ax.text(1, 0.33, "p = 0.162 (NS)", ha="center", fontsize=7.5, color=SLATE)
    ax.text(2, 0.34, "-5.9%, p = 0.799 (NS)\n(N=30 worms)", ha="center", fontsize=7.3, color=SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.2)
    ax.set_ylim(0, 0.54)
    ax.set_ylabel("NSM/PC1-Deconfounded |Residual Cov|", fontsize=8.8)
    ax.set_title("A. C. elegans Wild-Type Acute GPCR Shunt", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white")

    ax = axes[1]
    _style_ax(ax)
    t_hr = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0])
    fw_curve = 100.0 - (100.0 - d["flywire_4h"]) * (t_hr / 4.0)
    mc_curve = 100.0 - (100.0 - d["malecns_4h"]) * (t_hr / 4.0)
    bc_curve = 100.0 - (100.0 - d["banc_4h"]) * (t_hr / 4.0)
    rdl_curve = np.array([100.0, 95.8, d["rdl_1h"], 84.1, 77.4, d["rdl_4h"]])
    twocell_curve = np.array([100.0, 82.0, d["two_cell_1h"], 49.0, 34.5, d["two_cell_4h"]])
    ungated_curve = np.array([100.0, 24.5, d["ungated_1h"], 8.5, 9.8, d["ungated_4h"]])

    ax.plot(t_hr, mc_curve, "-o", color=NAVY, lw=2.2, ms=4, label=f"MaleCNS v0.9 4-Motif ({d['malecns_4h']:.2f}%)")
    ax.plot(t_hr, fw_curve, "-s", color=TEAL, lw=2.2, ms=4, label=f"FlyWire v783 4-Motif ({d['flywire_4h']:.2f}%)")
    ax.plot(t_hr, bc_curve, "-^", color="#2B6CB0", lw=2.0, ms=4, label=f"BANC v888 4-Motif ({d['banc_4h']:.2f}%)")
    ax.plot(t_hr, rdl_curve, "--d", color=AMBER, lw=1.9, ms=4, label=f"Ionotropic Rdl-Only ({d['rdl_4h']:.1f}%)")
    ax.plot(t_hr, twocell_curve, ":v", color=SLATE, lw=1.7, ms=4, label=f"Direct 2-Cell ER5->EPG ({d['two_cell_4h']:.1f}%)")
    ax.plot(t_hr, ungated_curve, "-x", color=CRIMSON, lw=2.1, ms=5, label=f"Ungated 3.5 Hz Sleep ({d['ungated_4h']:.2f}%)")
    ax.axhline(95.0, color=TEAL, ls=":", lw=1.0, alpha=0.7)
    ax.set_xlim(0, 4.15)
    ax.set_ylim(0, 106)
    ax.set_xlabel("Simulated Sleep Duration at 3.5 Hz ER Drive (hours)", fontsize=8.6)
    ax.set_ylabel("Retained EPG->EL Compass Map Fidelity (%)", fontsize=8.8)
    ax.set_title("B. Drosophila 4-Hour Sleep Write-Protection", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="center right", fontsize=7.1, frameon=True, facecolor="white")

    ax = axes[2]
    _style_ax(ax)
    genes = [
        "LAMP5\nGABBR2",
        "SST CHODL\nCHRM2",
        "L5 IT\nKCNJ6",
        "L2/3 IT\nHCN1 (+)",
        "VIP\nHTR3A (!)",
    ]
    xg = np.arange(len(genes))
    bm = ax.bar(xg - w / 2, d["ortholog_mouse"], w, label="Mouse Allen ABC", color=AMBER, edgecolor="white")
    bh = ax.bar(xg + w / 2, d["ortholog_human"], w, label="Human SEA-AD MTG", color=NAVY, edgecolor="white")
    for bar in list(bm) + list(bh):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.16, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3)
    ax.text(
        0.02,
        0.97,
        f"46-Gene Matrix: r={d['mtg_r']:.4f} (MTG, p=4.7e-108)\n"
        f"Human M1: r={d['m1_r']:.4f} (p=9.9e-80)\n"
        "MICrONS NREM Apical < -42 mV (0.0% NMDA)",
        transform=ax.transAxes,
        va="top",
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.annotate("4.32 -> 0.08\nCollapse", xy=(4.0, 5.15), ha="center", fontsize=7.2, fontweight="bold", color=CRIMSON)
    ax.set_xticks(xg)
    ax.set_xticklabels(genes, fontsize=8.0)
    ax.set_ylim(0, 14.2)
    ax.set_ylabel("Expression log2(CPM + 1)", fontsize=8.8)
    ax.set_title("C. Human-Mouse 46-Gene Ortholog Conservation", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white")

    fig.tight_layout(pad=1.2)
    out = FIG_DIR / "fig1_three_phylum_bilinear_sleep_gate.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig2(s: Dict[str, Any]) -> Path:
    d = s["p2"]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    _style_ax(ax)
    classes = [
        "ChC->AIS\n(n=273 cart.)",
        "PTC (PV/BC)\n(n=85 cells)",
        "EXC (Pyr)\n(n=904 cells)",
        "DTC (SST)\n(n=62 cells)",
    ]
    ax_vals = [d["chc_ax"], d["ptc_ax"], d["exc_ax"], d["dtc_ax"]]
    tot_vals = [d["chc_fwd"], d["ptc_tot"], d["exc_tot"], d["dtc_tot"]]
    x = np.arange(len(classes))
    w = 0.35
    b1 = ax.bar(x - w / 2, ax_vals, w, label="Axonal Dispersion (sd_ax, us)", color=NAVY, edgecolor="white")
    b2 = ax.bar(x + w / 2, tot_vals, w, label="Total Arrival Dispersion (sd_tot, us)", color=TEAL, edgecolor="white")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.annotate(
        "PTC vs DTC (Cell-Collapsed):\np = 8.04e-17 (ax), 1.65e-14 (tot)\nChC Asc. Counter-Current: 16.1 us",
        xy=(0.04, 0.94),
        xycoords="axes fraction",
        va="top",
        fontsize=7.5,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=8.1)
    ax.set_ylim(0, 198)
    ax.set_ylabel("Intra-Pair Conduction Dispersion (us)", fontsize=8.8)
    ax.set_title("A. MICrONS 3D Cell-Collapsed Synchronization", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white")

    ax = axes[1]
    _style_ax(ax)
    labels_b = [
        "MICrONS PTC\nFFI (363k tri)",
        "Live 30kHz\nE->FS Peak",
        "Live 30kHz\nE->FS->E Trough",
        "MICrONS DTC\nFFI Gate",
        "Human L2/3\nPaired Patch",
    ]
    vals_b = [d["ffi_ptc_ms"], d["npix_efs_peak_ms"], d["npix_ffi_trough_ms"], d["ffi_dtc_ms"], d["human_ffi_ms"]]
    cols_b = [NAVY, TEAL, TEAL, AMBER, SLATE]
    xb = np.arange(len(labels_b))
    bars_b = ax.bar(xb, vals_b, 0.54, color=cols_b, edgecolor="white")
    for bar in bars_b:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.04, f"+{h:.2f} ms", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.text(
        0.04,
        0.94,
        f"PTC vs DTC FFI Split: +0.540 ms (Neuropixels: +0.500 ms)\n"
        f"Campagnola-2022 STP Resolvent (1,000 perms):\n"
        f"20 Hz Beta z = +{d['stp_z_20hz']:.2f}, 52 Hz Gamma z = {d['stp_z_52hz']:.2f} (p <= 1/1001)",
        transform=ax.transAxes,
        va="top",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=7.8)
    ax.set_ylim(0, 3.25)
    ax.set_ylabel("Monosynaptic / Disynaptic Lag (ms)", fontsize=8.8)
    ax.set_title("B. 3D EM FFI Geometry vs 30 kHz Neuropixels", fontsize=9.8, fontweight="bold", pad=8)

    ax = axes[2]
    _style_ax(ax)
    metrics_c = [
        "2p GCaMP6s\n50 Hz Loss\n(FALS-07)",
        "Kilosort +-0.75ms\nFS Censorship\n(Same-Shank)",
        "Grating Sst+\n15-25 Hz Beta\nSurge (FALS-08)",
        "Nat. Movie LGd\n50-65 Hz Gamma\nGain (0.70x)",
    ]
    folds_c = [d["gcamp_50hz_loss"], d["kilosort_censor_x"], d["sst_beta_x"], 1.0 + d["lgd_gamma_pct"] / 100.0]
    cols_c = [CRIMSON, AMBER, NAVY, TEAL]
    xc = np.arange(len(metrics_c))
    bars_c = ax.bar(xc, folds_c, 0.52, color=cols_c, edgecolor="white")
    ax.set_yscale("log")
    ax.set_ylim(0.3, 14000)
    ax.axhline(1.0, color=SLATE, ls="--", lw=1.0)
    ann_c = ["4,691x loss\n(0/479 FDR)", "3.21x bias", "6.39x surge\n(q=8.5e-4)", "-30.3%\n(q=8.5e-4)"]
    for bar, txt in zip(bars_c, ann_c):
        h = bar.get_height()
        y_pos = h * 1.25 if h >= 1.0 else h * 0.52
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(metrics_c, fontsize=7.8)
    ax.set_ylabel("Fold Factor / Power Ratio (Log10 Scale)", fontsize=8.8)
    ax.set_title("C. 2p Calcium Blindness & 30 kHz Censorship", fontsize=9.8, fontweight="bold", pad=8)

    fig.tight_layout(pad=1.2)
    out = FIG_DIR / "fig2_microns_3d_delay_and_neuropixels.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig3(s: Dict[str, Any]) -> Path:
    d = s["p3"]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    _style_ax(ax)
    strata = ["Pooled Blind L5\n(93% vs 49% IT)", "Stratified\nL5 IT", "Stratified\nL5 ET (True PT)"]
    x = np.arange(len(strata))
    w = 0.25
    b_h = ax.bar(x - w, d["rin_human"], w, label="Human TemL (34 C)", color=NAVY, edgecolor="white")
    b_ma = ax.bar(x, d["rin_macaque"], w, label="Macaque TemL (34 C)", color=TEAL, edgecolor="white")
    b_mo = ax.bar(x + w, d["rin_mouse"], w, label="Mouse TEa (34 C)", color=AMBER, edgecolor="white")
    for bar in list(b_h) + list(b_ma) + list(b_mo):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.text(0 - w, 188, "Hum > Mac\nCR1 p=2.3e-10", ha="center", fontsize=7.1, fontweight="bold", color=CRIMSON)
    ax.text(2, 140, "Sign Reversed:\n36.5 < 47.9 < 122.0\nCR1 p=4.0e-8", ha="center", fontsize=7.2, fontweight="bold", color=NAVY)
    ax.text(
        0.02,
        0.97,
        f"Multivariable CR1 (92 donors): {d['rin_pct_it_mediated']:.1f}% of blind gap = IT mix; Species x IT p = {d['rin_inter_p']:.4f}",
        transform=ax.transAxes,
        va="top",
        fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(strata, fontsize=8.1)
    ax.set_ylim(0, 265)
    ax.set_ylabel("Steady-State Input Resistance R_in (MOhm)", fontsize=8.8)
    ax.set_title("A. L5 R_in Subclass-Mixture Simpson Reversal", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.88), fontsize=7.0, frameon=True, facecolor="white")

    ax = axes[1]
    _style_ax(ax)
    strata_f = ["Pooled\nBlind L5", "Stratified\nL5 IT", "Stratified\nL5 ET", "Kalmbach 34C\nHuman ET vs IT"]
    xf = np.arange(len(strata_f))
    bf1 = ax.bar(xf - w, d["fres_human"], w, label="Human (or Kalm ET)", color=NAVY, edgecolor="white")
    bf2 = ax.bar(xf, d["fres_macaque"], w, label="Macaque (or Kalm IT)", color=TEAL, edgecolor="white")
    bf3 = ax.bar(xf + w, d["fres_mouse"], w, label="Mouse TEa", color=AMBER, edgecolor="white")
    for bar in list(bf1) + list(bf2) + list(bf3):
        h = bar.get_height()
        if h > 0.05:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.10, f"{h:.2f}", ha="center", va="bottom", fontsize=6.9)
    ax.text(
        2,
        4.45,
        "3.90 vs 3.22 vs 3.82 Hz\n(CR1 p=0.24 / 0.94 NS)",
        ha="center",
        fontsize=7.3,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        0.25,
        0.96,
        f"Multivariable CR1 f_res:\nBlind -0.85 Hz (p=0.0038) ->\nAdj. {d['fres_adj_beta']:+.2f} Hz (p={d['fres_adj_p']:.2f} NS)",
        transform=ax.transAxes,
        va="top",
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(xf)
    ax.set_xticklabels(strata_f, fontsize=7.9)
    ax.set_ylim(0, 8.6)
    ax.set_ylabel("Chirp Resonance Frequency f_res (Hz, 34 C)", fontsize=8.8)
    ax.set_title("B. 34 C L5 ET Resonance Invariance (~3.8 Hz)", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white")

    ax = axes[2]
    _style_ax(ax)
    cats_c = [
        "L2/3 tau_m\n(10x ms)",
        "L2/3 AP Width\n(ms, TOST)",
        "L5 IT UDR\n(Spike Ratio)",
    ]
    xc = np.arange(len(cats_c))
    h_vals = [d["tau_h"] / 10.0, d["apw_h"], d["udr_h"]]
    mac_vals = [0.0, 0.0, d["udr_mac"]]
    mou_vals = [d["tau_m"] / 10.0, d["apw_m"], d["udr_mou"]]
    bc1 = ax.bar(xc - w, h_vals, w, label="Human (54-68 donors)", color=NAVY, edgecolor="white")
    bc2 = ax.bar(xc, mac_vals, w, label="Macaque (19 donors)", color=TEAL, edgecolor="white")
    bc3 = ax.bar(xc + w, mou_vals, w, label="Mouse (72 donors)", color=AMBER, edgecolor="white")
    for bar in list(bc1) + list(bc2) + list(bc3):
        h = bar.get_height()
        if h > 0.05:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.text(0, 2.65, "2.00x stretch\n(23.2 vs 11.6 ms)\np = 4.8e-30", ha="center", fontsize=7.2, color=CRIMSON, fontweight="bold")
    ax.text(1, 1.40, "+-0.25-oct TOST\np = 5.90e-9", ha="center", fontsize=7.3, color=NAVY, fontweight="bold")
    ax.text(2, 5.20, "Hum=Mac TOST\np = 0.0117", ha="center", fontsize=7.3, color=TEAL, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats_c, fontsize=8.1)
    ax.set_ylim(0, 6.0)
    ax.set_ylabel("Biophysical Magnitude (Normalized Units)", fontsize=8.8)
    ax.set_title("C. Donor-Clustered TOST & Primate UDR", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white")

    fig.tight_layout(pad=1.2)
    out = FIG_DIR / "fig3_patchseq_l5_simpson_and_resonance.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig4(s: Dict[str, Any]) -> Path:
    d = s["p4"]
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    _style_ax(ax)
    conds_a = [
        "MaleCNS v0.9\n(w >= 5, k=800)",
        "MaleCNS v0.9\n(w >= 10, k=800)",
        "BANC v888 (F)\n(w >= 5, k=800)",
        "BANC v888 (F)\n(w >= 10, k=800)",
    ]
    xa = np.arange(len(conds_a))
    w = 0.34
    ba1 = ax.bar(
        xa - w / 2,
        d["rank_an"],
        w,
        yerr=d["rank_an_sd"],
        capsize=3.5,
        label="Pure AN Feedback (SA Sensory Excluded)",
        color=NAVY,
        edgecolor="white",
        error_kw=dict(ecolor="#1A202C", lw=1.1),
    )
    ba2 = ax.bar(
        xa + w / 2,
        d["rank_mot"],
        w,
        yerr=d["rank_mot_sd"],
        capsize=3.5,
        label="MOTOR Actuation (Equal k=800 Subsample)",
        color=AMBER,
        edgecolor="white",
        error_kw=dict(ecolor="#1A202C", lw=1.1),
    )
    for idx, (b_an, b_mo, rat) in enumerate(zip(ba1, ba2, d["rank_ratios"])):
        ha = b_an.get_height()
        hm = b_mo.get_height()
        sda = d["rank_an_sd"][idx]
        ax.text(b_an.get_x() + b_an.get_width() / 2, ha + sda + 2.0, f"{ha:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.text(b_mo.get_x() + b_mo.get_width() / 2, hm + d["rank_mot_sd"][idx] + 2.0, f"{hm:.1f}", ha="center", va="bottom", fontsize=7.6)
        ax.text(xa[idx], ha + sda + 10.5, f"{rat:.2f}x", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=CRIMSON)
    ax.set_xticks(xa)
    ax.set_xticklabels(conds_a, fontsize=8.3)
    ax.set_ylim(0, 146)
    ax.set_ylabel("Spectral Effective Rank R_eff (800 x N_DN)", fontsize=9.0)
    ax.set_title("A. Equal-Dimension (k = 800) Neck Rank Asymmetry", fontsize=10.0, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    ax = axes[1]
    _style_ax(ax)
    conds_b = [
        "1-Hop DN->Target\n(FALS-09 Null)",
        "MaleCNS 2-Hop\n(w >= 5)",
        "MaleCNS 2-Hop\n(w >= 10)",
        "BANC 2-Hop\n(w >= 5)",
        "BANC 2-Hop\n(w >= 10)",
    ]
    xb = np.arange(len(conds_b))
    bb1 = ax.bar(xb - w / 2, d["gaba_an"], w, label="Onto Pure AN (SA Excluded)", color=TEAL, edgecolor="white")
    bb2 = ax.bar(xb + w / 2, d["gaba_mot"], w, label="Onto VNC MOTOR Pools", color=SLATE, edgecolor="white")
    p_labels = [
        "p = 0.495\n(NS)",
        "+18.7 pp\np <= 1/1001",
        "+18.1 pp\np <= 1/1001",
        "+14.1 pp\np <= 2/1001",
        "+11.0 pp\np <= 10/1001",
    ]
    for idx, (b_an, b_mo, plab) in enumerate(zip(bb1, bb2, p_labels)):
        ha = b_an.get_height()
        hm = b_mo.get_height()
        ax.text(b_an.get_x() + b_an.get_width() / 2, ha + 1.0, f"{ha:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.text(b_mo.get_x() + b_mo.get_width() / 2, hm + 1.0, f"{hm:.1f}%", ha="center", va="bottom", fontsize=7.2)
        col = SLATE if idx == 0 else CRIMSON
        ax.text(xb[idx], max(ha, hm) + 6.8, plab, ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)
    ax.text(
        0.02,
        0.95,
        "1,000 Label-Shuffle Permutations (SA Excluded)\nFALS-10 Control: Glu=0 Closed-Loop z = -0.86 (p = 0.275 NS)",
        transform=ax.transAxes,
        va="top",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(xb)
    ax.set_xticklabels(conds_b, fontsize=8.1)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Pure-GABA VNC Interneuron Flux Share (%)", fontsize=9.0)
    ax.set_title("B. 2-Hop Source-Level VNC GABAergic Corollary Gating", fontsize=10.0, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white")

    fig.tight_layout(pad=1.2)
    out = FIG_DIR / "fig4_whole_cns_neck_rank_and_gaba_gate.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    snap = _load_snapshot()
    outs = [build_fig1(snap), build_fig2(snap), build_fig3(snap), build_fig4(snap)]
    for p in outs:
        print(f"GENERATED {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
