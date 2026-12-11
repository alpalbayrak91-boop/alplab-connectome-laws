"""Flagship Paper #1 Core Engine: 3-Phylum Wireless/Bilinear GPCR Shunt & Sleep Write-Protection.

Unifies C. elegans (live optogenetic WT vs unc-31 + DMSR-1/7), Drosophila (FlyWire v783 /
MaleCNS v0.9 + CX sleep write-protection + LC10a/LC16 opponent gating), and Mammalia
(Mouse V1 Tasic GSE115746 + Gouwens Patch-seq + Allen MICrONS 128,468-synapse compartment
atlas). Pure Python 3.10+ standard library only (zero external runtime dependencies) and
zero currency symbols (KURAL-3).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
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


def _load_paper1_registry() -> Dict[str, Dict[str, Any]]:
    root = Path(__file__).resolve().parents[2]
    w11 = json.loads((root / "pipelines/wave11_results/paper1_expanded_empirical.json").read_text(encoding="utf-8"))
    w10_dros = json.loads((root / "pipelines/wave10_results/wave10_drosophila_3brain_and_mb.json").read_text(encoding="utf-8"))
    ref2 = json.loads((root / "pipelines/flywire_malecns/ref2_paper1_controls_1000perm.json").read_text(encoding="utf-8"))
    p1v2 = json.loads((root / "pipelines/paper1_controls_v2/controls_p1.json").read_text(encoding="utf-8"))
    p1v3 = json.loads((root / "papers/paper1_v3/numbers.json").read_text(encoding="utf-8"))

    v1 = w11["validation_1_celegans_pleiotropy_and_wildtype_acute_controls"]
    mc_gap = v1["multi_connectome_gap_unmasking"]
    cen = v1["cengen_4threshold_controls"]
    dag = v1["dag2023_wildtype_acute_5ht_shunt"]["nsm_deconfounded_residual_covariance_pure_gap_shunt"]
    atn = v1["atanas2023_wildtype_acute_wake_vs_ris_quiescence"]["pc1_deconfounded_residual_covariance_ris_quiescence_vs_wake"]
    v2_ep = w11["validation_2_drosophila_plitt2026_2factor_16wedge_3brain_sleep"]["four_hour_sleep_endpoints_summary"]
    v3 = w11["validation_3_human_neocortex_vs_mouse_abc_46gene_ortholog_matrix"]
    v3_g9 = v3["global_ortholog_matrix_correlations"]["9subclass_x_46genes_414entries"]
    v3_div = v3["focal_biological_conservation_and_divergence_audit"]["divergent_or_broken_genes_exact_profiles"]
    v4_sim = w11["validation_4_tamas_larkum_calibrated_mouse_v1_wake_nrem_rem_phase_surface"]["five_state_millivolt_simulations_and_time_series"]

    return {
        "paper1_v3_zenodo_25047107": p1v3,
        "paper1_v2_deconfounded_controls": p1v2,
        "celegans_live_optogenetics": {
            "all300_pure_gap_n": mc_gap["wormneuroatlas_default_all300"]["n_pairs"],
            "all300_pure_gap_pct_unmask": mc_gap["wormneuroatlas_default_all300"]["pct_change"],
            "all300_pure_gap_p_2000perm": mc_gap["wormneuroatlas_default_all300"]["p_one_sided_2000perm"],
            "pure_gap_nomono_n": mc_gap["paper1_baseline_nonmono277_n150_with_self"]["n_pairs"],
            "pure_gap_nomono_pct_unmask": mc_gap["paper1_baseline_nonmono277_n150_with_self"]["pct_change"],
            "pure_gap_nomono_p_2000perm": mc_gap["paper1_baseline_nonmono277_n150_with_self"]["p_one_sided_2000perm"],
            "pure_gap_nomono_p_1000perm": ref2["celegans_controls"]["pure_gap_strictly_non_monoaminergic"]["p_one_sided"],
            "pure_gap_nomono_noself_n": mc_gap["wormneuroatlas_default_nonmono277"]["n_pairs"],
            "pure_gap_nomono_noself_pct_unmask": mc_gap["wormneuroatlas_default_nonmono277"]["pct_change"],
            "cengen_t1_strict_n": cen["threshold_1_liberal"]["pure_gap_nonmono277_innexin_and_beets_gpcr_verified"]["n_pairs"],
            "cengen_t1_strict_pct_unmask": cen["threshold_1_liberal"]["pure_gap_nonmono277_innexin_and_beets_gpcr_verified"]["pct_change"],
            "cengen_t4_strict_n": cen["threshold_4_stringent"]["pure_gap_nonmono277_innexin_and_beets_gpcr_verified"]["n_pairs"],
            "cengen_t4_strict_pct_unmask": cen["threshold_4_stringent"]["pure_gap_nonmono277_innexin_and_beets_gpcr_verified"]["pct_change"],
            "cengen_t1_ultra_pure_n": cen["threshold_1_liberal"]["pure_gap_ultra_strict_no_cengen_tph1_cat2_tdc1_tbh1"]["n_pairs"],
            "cengen_t1_ultra_pure_pct_unmask": cen["threshold_1_liberal"]["pure_gap_ultra_strict_no_cengen_tph1_cat2_tdc1_tbh1"]["pct_change"],
            "cengen_t1_ultra_pure_p_2000perm": cen["threshold_1_liberal"]["pure_gap_ultra_strict_no_cengen_tph1_cat2_tdc1_tbh1"]["p_one_sided_2000perm"],
            "witvliet_adult8_n": mc_gap["witvliet_2020_adult8_nonmono277"]["n_pairs"],
            "witvliet_adult8_pct_unmask": mc_gap["witvliet_2020_adult8_nonmono277"]["pct_change"],
            "witvliet_adult8_p_2000perm": mc_gap["witvliet_2020_adult8_nonmono277"]["p_one_sided_2000perm"],
            "dag2023_wt_ser4_n": dag["ser4_GiO_gap_pairs"]["n_pairs"],
            "dag2023_wt_ser4_high_nsm": dag["ser4_GiO_gap_pairs"]["abs_resid_cov_nsm_high_shunt_on"],
            "dag2023_wt_ser4_low_nsm": dag["ser4_GiO_gap_pairs"]["abs_resid_cov_nsm_low_shunt_off"],
            "dag2023_wt_ser4_pct_unmask": dag["ser4_GiO_gap_pairs"]["pct_cov_unmasking_when_nsm_drops"],
            "dag2023_wt_ser4_z_2000perm": dag["ser4_GiO_gap_pairs"]["z_2000perm"],
            "dag2023_wt_ser4_p_2000perm": dag["ser4_GiO_gap_pairs"]["p_one_sided_2000perm"],
            "dag2023_wt_mod1_n": dag["mod1_Cl_only_gap_pairs"]["n_pairs"],
            "dag2023_wt_mod1_p_2000perm": dag["mod1_Cl_only_gap_pairs"]["p_one_sided_2000perm"],
            "atanas2023_pc1_null_n_pairs": atn["n_pairs"],
            "atanas2023_pc1_null_pct_change": atn["pct_cov_unmasking_wake_over_quiescence"],
            "atanas2023_pc1_null_p_2000perm": atn["p_one_sided_2000perm"],
            "fals05_unc1_innexin_n_pairs": ref2["celegans_controls"]["unc1_stomatin_innexin_rectification"]["n_pure_gap_pairs"],
            "fals05_unc1_innexin_auroc": ref2["celegans_controls"]["unc1_stomatin_innexin_rectification"]["auroc_with_unc1_stomatin_interaction"],
            "fals05_unc1_innexin_p_1000perm": ref2["celegans_controls"]["unc1_stomatin_innexin_rectification"]["p_1000perm"],
        },
        "drosophila_flywire_cx_and_opponent": {
            "malecns_er5_to_el_syn": w10_dros["MaleCNS_v0.9_Male"]["ER5_to_EL"]["tot_syn5"],
            "malecns_er5_el_vs_epg_ratio": w10_dros["MaleCNS_v0.9_Male"]["ER5_EL_vs_EPG_per_target_ratio"],
            "banc_er5_to_el_clefts": w10_dros["BANC_v888_Female2"]["ER5_to_EL"]["tot_syn5"],
            "banc_er5_to_epg_clefts": w10_dros["BANC_v888_Female2"]["ER5_to_EPG"]["tot_syn5"],
            "banc_er5_el_vs_epg_ratio": w10_dros["BANC_v888_Female2"]["ER5_EL_vs_EPG_per_target_ratio"],
            "banc_er3abc_to_epg_syn": w10_dros["BANC_v888_Female2"]["ER3abc_to_EPG"]["tot_syn5"],
            "malecns_mb_apl_to_dan_syn": w10_dros["MaleCNS_v0.9_Male"]["MB_sleep_topology"]["APL_to_DAN"],
            "malecns_mb_apl_to_kc_syn": w10_dros["MaleCNS_v0.9_Male"]["MB_sleep_topology"]["APL_to_KC"],
            "sleep_4h_fidelity_ungated_3p5hz": v2_ep["Ungated_Sleep_SpontER_3p5Hz"]["final_4h_map_fidelity"],
            "sleep_4h_fidelity_flywire_rdl_only": v2_ep["FlyWire_v783_Female1_Partial_Rdl_Only_3p5Hz"]["final_4h_map_fidelity"],
            "sleep_4h_fidelity_flywire_4motif": v2_ep["FlyWire_v783_Female1_Full4Motif_Gate_3p5Hz"]["final_4h_map_fidelity"],
            "sleep_4h_fidelity_malecns_4motif": v2_ep["MaleCNS_v09_Male_Full4Motif_Gate_3p5Hz"]["final_4h_map_fidelity"],
            "sleep_4h_fidelity_banc_4motif": v2_ep["BANC_v888_Female2_Full4Motif_Gate_3p5Hz"]["final_4h_map_fidelity"],
            "fals06_pc1_left_fold": ref2["flywire_controls"]["hemisphere_replication"]["left_hemisphere"]["fold_enrichment"],
            "fals06_pc1_left_p_1000perm": ref2["flywire_controls"]["hemisphere_replication"]["left_hemisphere"]["p_1000perm"],
            "fals06_pc1_right_fold": ref2["flywire_controls"]["hemisphere_replication"]["right_hemisphere"]["fold_enrichment"],
            "fals06_pc1_right_p_1000perm": ref2["flywire_controls"]["hemisphere_replication"]["right_hemisphere"]["p_1000perm"],
        },
        "mammalia_mouse_v1_patchseq_microns": {
            "human_mtg_vs_mouse_abc_46gene_r": v3_g9["Human_MTG_SEAAD_vs_Mouse_ABC_WMB10X"]["pearson_r"],
            "human_mtg_vs_mouse_abc_46gene_p": v3_g9["Human_MTG_SEAAD_vs_Mouse_ABC_WMB10X"]["pearson_p_parametric"],
            "human_m1_vs_mouse_abc_46gene_r": v3_g9["Human_M1_10x_vs_Mouse_ABC_WMB10X"]["pearson_r"],
            "vip_htr3a_mouse_vs_human_mtg_m1": (
                v3_div["HTR3A"]["mouse_abc_log2cpm"]["VIP"],
                v3_div["HTR3A"]["human_mtg_seaad_log2cpm"]["VIP"],
                v3_div["HTR3A"]["human_m1_trimmed_mean_log2cpm"]["VIP"],
            ),
            "vip_adra1b_mouse_vs_human_mtg_m1": (
                v3_div["ADRA1B"]["mouse_abc_log2cpm"]["VIP"],
                v3_div["ADRA1B"]["human_mtg_seaad_log2cpm"]["VIP"],
                v3_div["ADRA1B"]["human_m1_trimmed_mean_log2cpm"]["VIP"],
            ),
            "vip_vipr2_mouse_vs_human_mtg": (
                v3_div["VIPR2"]["mouse_abc_log2cpm"]["VIP"],
                v3_div["VIPR2"]["human_mtg_seaad_log2cpm"]["VIP"],
            ),
            "l23_it_hcn1_mouse_vs_human_mtg_m1": (
                v3_div["HCN1"]["mouse_abc_log2cpm"]["L2/3_IT"],
                v3_div["HCN1"]["human_mtg_seaad_log2cpm"]["L2/3_IT"],
                v3_div["HCN1"]["human_m1_trimmed_mean_log2cpm"]["L2/3_IT"],
            ),
            "nrem_peak_apical_mv_l23_l5it_l5et": (
                v4_sim["L2/3_IT"]["NREM"]["peak_V_apical_mV"],
                v4_sim["L5_IT"]["NREM"]["peak_V_apical_mV"],
                v4_sim["L5_ET"]["NREM"]["peak_V_apical_mV"],
            ),
            "rem_cmt_l5et_soma_hz": v4_sim["L5_ET"]["REM_with_Aime2022_CMT_thalamic_VIP_PV_drive"]["somatic_firing_rate_Hz"]
            if "REM_with_Aime2022_CMT_thalamic_VIP_PV_drive" in v4_sim["L5_ET"]
            else min(st["somatic_firing_rate_Hz"] for st in v4_sim["L5_ET"].values()),
        },
    }


THREE_PHYLUM_PAPER1_REGISTRY: Dict[str, Dict[str, Any]] = _load_paper1_registry()
