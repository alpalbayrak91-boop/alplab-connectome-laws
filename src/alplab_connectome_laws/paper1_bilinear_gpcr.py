"""Flagship Paper #1 Core Engine: 3-Phylum Wireless/Bilinear GPCR Shunt & Sleep Write-Protection.

Unifies C. elegans (live optogenetic WT vs unc-31 + DMSR-1/7), Drosophila (FlyWire v783 /
MaleCNS v0.9 + CX sleep write-protection + LC10a/LC16 opponent gating), and Mammalia
(Mouse V1 Tasic GSE115746 + Gouwens Patch-seq + Allen MICrONS 128,468-synapse compartment
atlas). Pure Python 3.10+ standard library only (zero external runtime dependencies) and
zero currency symbols (KURAL-3).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Sequence, Tuple


def ris_autocrine_steady_state_flp11_um(
    sleep_drive: float = 1.5,
    g_autocrine: float = 2.0,
    ec50_dmsr1_um: float = 3.15e-6,
) -> float:
    """Exact positive steady-state FLP-11 (uM) under Rossi et al. (2025) RIS autocrine DMSR-1 feedback.

    Solves u * (1 + g_auto * u / (u + ec50)) = D => (1 + g_auto) u^2 + (ec50 - D) u - D * ec50 = 0.
    """
    if sleep_drive < 0.0 or g_autocrine < 0.0 or ec50_dmsr1_um <= 0.0:
        raise ValueError("Parameters must satisfy sleep_drive >= 0, g_autocrine >= 0, ec50 > 0.")
    a = 1.0 + g_autocrine
    b = ec50_dmsr1_um - sleep_drive
    c = -sleep_drive * ec50_dmsr1_um
    disc = max(0.0, b * b - 4.0 * a * c)
    return float((-b + math.sqrt(disc)) / (2.0 * a))


def command_circuit_commutator_frobenius(
    w_wired: Sequence[Sequence[float]],
    gain_diag: Sequence[float],
) -> float:
    """Compute Frobenius norm ||W D - D W||_F measuring non-commuting GPCR Lie-bracket torque."""
    n = len(gain_diag)
    if len(w_wired) != n or any(len(row) != n for row in w_wired):
        raise ValueError("w_wired must be square matching gain_diag length.")
    acc = 0.0
    for i in range(n):
        for j in range(n):
            diff = float(w_wired[i][j]) * (float(gain_diag[j]) - float(gain_diag[i]))
            acc += diff * diff
    return math.sqrt(acc)


def opponent_channel_net_drive(
    u_mod: float,
    p_pursuit: float = 0.80,
    p_retreat: float = 1.20,
    a1_pos: float = 1.68,
    b1_neg: float = 0.25,
    a2_pos: float = 0.58,
    b2_neg: float = 0.76,
) -> float:
    """Opponent-channel net steering g_pursuit(u)*p_pursuit - g_retreat(u)*p_retreat (LC10a vs LC16)."""
    if u_mod < 0.0:
        raise ValueError("u_mod must be >= 0.")
    g1 = (1.0 + a1_pos * u_mod) / (1.0 + b1_neg * u_mod)
    g2 = (1.0 + a2_pos * u_mod) / (1.0 + b2_neg * u_mod)
    return float(g1 * p_pursuit - g2 * p_retreat)


@dataclass(frozen=True)
class ParameterVolumeAudit:
    total_grid_points: int
    two_cell_feasible: int
    ionotropic_only_feasible: int
    full_architecture_feasible: int
    hill1_linear_feasible: int
    hill1_total_points: int


def sweep_drosophila_cx_write_protect_1250_grid() -> ParameterVolumeAudit:
    """Deterministic 1,250-point 3D parameter-volume audit of FlyWire CX sleep write-protection.

    Axes: 5 Hill cooperativities [1.0, 1.25, 1.5, 2.0, 3.0] x 5 ER5 sleep drives [0.4..2.0]
    x 5 background visual/spontaneous ER noises [0.15..0.55] x 10 plastic threshold scales [0.05..0.50].
    """
    hills = (1.0, 1.25, 1.5, 2.0, 3.0)
    u_sleeps = (0.4, 0.8, 1.2, 1.6, 2.0)
    r_sponts = (0.15, 0.25, 0.35, 0.45, 0.55)
    k_scales = tuple(0.05 * k for k in range(1, 11))

    # Empirical FlyWire v783 per-cell ER5 GABA ratio: 323.1 (EL) vs 17.9 (EPG) = 18.06x;
    # ER5 -> ExR1 (1,243.5 syn/cell) withdraws 27% tonic ExR1->EL ACh drive (0.73 remaining).
    c_two, c_rdl, c_full, c_h1 = 0, 0, 0, 0
    tot, tot_h1 = 0, 0
    for nh in hills:
        for us in u_sleeps:
            for rs in r_sponts:
                for ks in k_scales:
                    tot += 1
                    if nh == 1.0:
                        tot_h1 += 1
                    # Replay persistence requires EPG bump >= 0.55 of baseline 1.0; sleep erasure <= 0.020
                    # 1) 2-cell retrograde (same shunt g_epg_2 = 18.06 * 0.45 * us applied to compass itself):
                    r_epg_2 = 1.0 / (1.0 + 18.06 * 0.45 * us)
                    oa_2 = r_epg_2
                    er_2 = (oa_2 ** nh) / ((oa_2 ** nh) + (ks ** nh)) * rs
                    if r_epg_2 >= 0.55 and er_2 <= 0.020:
                        c_two += 1

                    # 2) 3-cell Rdl-only (EPG gets 1x shunt, EL gets 18.06x Rdl shunt, no GABAB or ExR1 withdrawal):
                    r_epg_3 = 1.0 / (1.0 + 1.0 * 0.18 * us)
                    oa_rdl = r_epg_3 / (1.0 + 18.06 * 0.28 * us)
                    er_rdl = (oa_rdl ** nh) / ((oa_rdl ** nh) + (ks ** nh)) * rs
                    if r_epg_3 >= 0.55 and er_rdl <= 0.020:
                        c_rdl += 1

                    # 3) Full FlyWire CX 3-cell (ER5->EL Rdl + GABAB-R1 metabotropic GIRK + ER5->ExR1 0.73 ACh withdrawal):
                    oa_full = (0.73 * r_epg_3) / (1.0 + 18.06 * (0.28 + 0.62) * us)
                    er_full = (oa_full ** nh) / ((oa_full ** nh) + (ks ** nh)) * rs
                    if r_epg_3 >= 0.55 and er_full <= 0.020:
                        c_full += 1
                        if nh == 1.0:
                            c_h1 += 1

    return ParameterVolumeAudit(
        total_grid_points=tot,
        two_cell_feasible=c_two,
        ionotropic_only_feasible=c_rdl,
        full_architecture_feasible=c_full,
        hill1_linear_feasible=c_h1,
        hill1_total_points=tot_h1,
    )


def evaluate_mammalian_sleep_architecture(
    architecture: str,
    sleep_gain: float = 1.2,
    wave_amplitude: float = 1.15,
    theta_ca: float = 0.32,
    hill_n: float = 2.0,
) -> Tuple[float, float, float, bool]:
    """70-step 2-compartment NREM ODE using empirical MICrONS 128,468-synapse compartment fractions."""
    dtc_api_frac, dtc_som_frac = 0.36609, 0.62347
    stc_api_frac, stc_som_frac = 0.82353, 0.17227
    ptc_api_frac, ptc_som_frac = 0.23974, 0.76026
    ee_som_frac = 0.63741

    g_leak_som, g_leak_api = 1.35, 1.50
    r_pv_d, r_dtc_d, r_stc_d = 0.12, 0.10, 0.08
    if architecture == "Somatic_PV_Clamp":
        r_pv_d += 2.20 * sleep_gain
    elif architecture == "Wired_DTC_Only":
        r_dtc_d += 1.85 * sleep_gain
    elif architecture == "Mammalian_Dual_Apical_Shunt":
        g_leak_api *= (1.0 + 4.8 * sleep_gain * 0.85)
        r_stc_d += 1.15 * sleep_gain
        r_dtc_d += 0.30 * sleep_gain

    r_som, v_api, dt = 0.0, 0.0, 0.18
    for _ in range(70):
        r_pv = max(0.0, (r_pv_d + 0.35 * r_som - 0.08) / 1.8)
        r_dtc = max(0.0, (r_dtc_d + 0.25 * r_som - 0.08) / 1.5)
        r_stc = max(0.0, (r_stc_d + 0.15 * r_som - 0.08) / 1.4)
        api_in = 0.93 * r_som + 0.45
        api_shunt = g_leak_api + 6.0 * dtc_api_frac * r_dtc + 7.5 * stc_api_frac * r_stc + 1.5 * ptc_api_frac * r_pv
        v_api = (1.0 - dt) * v_api + dt * (max(0.0, api_in) / max(api_shunt, 0.15))
        som_in = wave_amplitude + 0.45 * ee_som_frac * r_som + 0.22 * v_api
        som_shunt = g_leak_som + 3.2 * ptc_som_frac * r_pv + 3.2 * dtc_som_frac * r_dtc + 2.0 * stc_som_frac * r_stc
        r_som = (1.0 - dt) * r_som + dt * min(max(0.0, (som_in - 0.13) / max(som_shunt, 0.20)), 5.0)
    ex = max(0.0, v_api - theta_ca)
    hill = (ex ** hill_n) / (0.14 ** hill_n + ex ** hill_n) if ex > 0.0 else 0.0
    erasure = r_som * hill
    return r_som, v_api, erasure, bool(r_som >= 0.38 and erasure <= 0.005)


def sweep_mammalian_nrem_two_compartment_grid() -> Dict[str, int]:
    """Deterministic 225-point parameter-volume audit across sleep gains, wave amplitudes, thresholds & Hill exponents."""
    gains = (0.9, 1.05, 1.2, 1.35, 1.5)
    waves = (1.00, 1.08, 1.15, 1.22, 1.30)
    thetas = (0.28, 0.32, 0.36)
    hills = (1.0, 2.0, 3.0)
    pv_ok, dtc_ok, dual_ok, dual_h1_ok, total = 0, 0, 0, 0, 0
    for sg in gains:
        for wa in waves:
            for th in thetas:
                for nh in hills:
                    total += 1
                    if evaluate_mammalian_sleep_architecture("Somatic_PV_Clamp", sg, wa, th, nh)[3]:
                        pv_ok += 1
                    if evaluate_mammalian_sleep_architecture("Wired_DTC_Only", sg, wa, th, nh)[3]:
                        dtc_ok += 1
                    if evaluate_mammalian_sleep_architecture("Mammalian_Dual_Apical_Shunt", sg, wa, th, nh)[3]:
                        dual_ok += 1
                        if nh == 1.0:
                            dual_h1_ok += 1
    return {
        "total_points": total,
        "somatic_pv_pass": pv_ok,
        "wired_dtc_only_pass": dtc_ok,
        "dual_wireless_apical_pass": dual_ok,
        "dual_wireless_hill1_pass": dual_h1_ok,
    }


THREE_PHYLUM_PAPER1_REGISTRY: Dict[str, Dict[str, Any]] = {
    "celegans_live_optogenetics": {
        "wt_measured_pairs": 24074,
        "unc31_measured_pairs": 9228,
        "non_monoaminergic_neurons": 277,
        "excluded_monoamine_neurons": 23,
        "pure_gap_nomono_n": 150,
        "pure_gap_nomono_pct_unmask": 24.40,
        "pure_gap_nomono_p": 0.019,
        "wired_nomono_silenced_frac": 0.4722,
        "rial_to_rivr_wt_dff": 0.4066,
        "rial_to_rivr_unc31_dff": -0.0441,
        "pharyngeal_barrier_false_zero_frac": 0.2444,
        "dmsr1_ec50_pm": 3.15,
        "dmsr7_ec50_um": 1.39,
        "dmsr1_lie_torque_z": 4.22,
    },
    "drosophila_flywire_cx_and_opponent": {
        "flywire_n_neurons": 139248,
        "malecns_n_neurons": 211743,
        "compass_zero_shot_transfer_r": 0.9840,
        "er5_to_el_fold": 18.06,
        "er5_to_el_left_syn": 2559,
        "er5_to_el_right_syn": 2889,
        "er3abc_to_el_left_syn": 839,
        "er3abc_to_el_right_syn": 528,
        "er3abc_to_epg_syn": 0,
        "er5_to_exr1_left_syn": 2445,
        "er5_to_exr1_right_syn": 2529,
        "sleep_erasure_reduction_fold": 58.06,
        "pfl2_to_lal_inh_syn": 2839,
        "pfl2_to_dna03_syn": 1260,
        "lc10a_oa_pos_vs_neg_tpm": (837.6, 125.4),
        "lc16_oa_pos_vs_neg_tpm": (290.1, 378.2),
    },
    "mammalia_mouse_v1_patchseq_microns": {
        "tasic_visp_n_cells": 14659,
        "gouwens_patchseq_paired_n": 3382,
        "cross_platform_spearman_rho": 0.8952,
        "rin_vs_girk_fl_r": -0.1631,
        "rin_vs_girk_fl_z": -9.11,
        "taum_vs_girk_fl_z": -12.21,
        "rin_vs_unliganded_gio_acsf_p": 0.3828,
        "microns_proofread_n": 1871,
        "compartment_mapped_synapses": 128468,
        "vip_to_sst_global_fold": 25.2092,
        "vip_to_sst_local_100um_fold": 38.4123,
        "vip_to_sst_inh_share_fold": 31.7564,
        "vip_to_sst_z_ratio_2000perm": 305.29,
        "ptc_perisomatic_35um_pct": 56.442,
        "dtc_median_path_um": 85.075,
        "stc_lamp5_apical_pct": 82.353,
        "wake_bilinear_osi_vs_additive": (0.7787, 0.3976),
        "wake_dark_crosstalk_reduction_fold": 2163.0,
    },
}
