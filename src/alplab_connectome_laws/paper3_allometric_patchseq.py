"""Flagship Paper #3 Core Engine: Human-Macaque-Mouse Inductive-Capacitive Allometric
Ion-Channel Compensation Law, Simpson's Reversal, and Single-Cell mRNA Regime Switch.

Pure Python 3.10+ standard library only (zero external runtime dependencies) and
zero currency symbols (KURAL-3).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple


@dataclass(frozen=True)
class SimpsonTwoGroupReport:
    """Exact within-group slopes vs cross-group mean difference for two-level Simpson audits."""
    slope_group_a: float
    slope_group_b: float
    mean_x_diff_b_minus_a: float
    mean_y_diff_b_minus_a: float
    is_simpson_reversal: bool


def linearized_hcn_impedance_mohm(
    freq_hz: float,
    c_m_pf: float,
    g_leak_ns: float,
    g_h_ns: float,
    tau_h_ms: float,
) -> float:
    """Exact linearized subthreshold RLC membrane impedance |Z(f)| in MOhm.

    Admittance Y(w) = g_L + i w C_m + g_h / (1 + i w tau_h), where:
    - c_m_pf: total effective membrane capacitance in pF (1e-12 F)
    - g_leak_ns: total passive leak conductance in nS (1e-9 S)
    - g_h_ns: linearized restorative HCN1 inductive conductance in nS (1e-9 S)
    - tau_h_ms: HCN1 gating time constant in ms (1e-3 s)
    """
    if freq_hz < 0.0 or c_m_pf <= 0.0 or g_leak_ns <= 0.0 or g_h_ns < 0.0 or tau_h_ms <= 0.0:
        raise ValueError("Require freq_hz >= 0, g_h_ns >= 0, and strictly positive C_m, g_L, tau_h.")
    omega = 2.0 * math.pi * float(freq_hz)
    c_f = float(c_m_pf) * 1e-12
    gl_s = float(g_leak_ns) * 1e-9
    gh_s = float(g_h_ns) * 1e-9
    tau_s = float(tau_h_ms) * 1e-3
    w = 1.0 + (omega * tau_s) ** 2
    re_num = gl_s + gh_s - (omega ** 2) * c_f * tau_s
    im_num = omega * (c_f + gl_s * tau_s)
    denom = re_num * re_num + im_num * im_num
    z_ohm = math.sqrt(w / denom)
    return float(z_ohm * 1e-6)


def exact_rlc_resonance_freq_hz(
    c_m_pf: float,
    g_leak_ns: float,
    g_h_ns: float,
    tau_h_ms: float,
) -> float:
    """Closed-form interior impedance peak frequency f_res (Hz); returns 0.0 under low-pass collapse.

    Using w = 1 + (omega * tau_h)^2 >= 1 and a = C_m / tau_h, |Z|^2 = w / D(w) with
    D(w)/w = a^2 * w + B / w + K, where B = g_h * (2*a + 2*g_L + g_h).
    Interior resonance exists iff B > a^2, at w_res = sqrt(B) / a.
    """
    if c_m_pf <= 0.0 or g_leak_ns <= 0.0 or g_h_ns < 0.0 or tau_h_ms <= 0.0:
        raise ValueError("Require g_h_ns >= 0 and strictly positive C_m, g_L, tau_h.")
    c_f = float(c_m_pf) * 1e-12
    gl_s = float(g_leak_ns) * 1e-9
    gh_s = float(g_h_ns) * 1e-9
    tau_s = float(tau_h_ms) * 1e-3
    a = c_f / tau_s
    b_ind = gh_s * (2.0 * a + 2.0 * gl_s + gh_s)
    if b_ind <= a * a:
        return 0.0
    w_res = math.sqrt(b_ind) / a
    omega_sq = (w_res - 1.0) / (tau_s * tau_s)
    if omega_sq <= 0.0:
        return 0.0
    return float(math.sqrt(omega_sq) / (2.0 * math.pi))


def exact_rlc_q_factor(
    c_m_pf: float,
    g_leak_ns: float,
    g_h_ns: float,
    tau_h_ms: float,
) -> float:
    """Subthreshold resonance quality factor Q = |Z(f_res)| / |Z(0)| (>= 1.0; == 1.0 when f_res == 0)."""
    f_res = exact_rlc_resonance_freq_hz(c_m_pf, g_leak_ns, g_h_ns, tau_h_ms)
    z0 = linearized_hcn_impedance_mohm(0.0, c_m_pf, g_leak_ns, g_h_ns, tau_h_ms)
    if f_res <= 0.0:
        return 1.0
    z_peak = linearized_hcn_impedance_mohm(f_res, c_m_pf, g_leak_ns, g_h_ns, tau_h_ms)
    return float(z_peak / z0)


def audit_two_group_simpson_paradox(
    group_a_xy: Sequence[Tuple[float, float]],
    group_b_xy: Sequence[Tuple[float, float]],
) -> SimpsonTwoGroupReport:
    """Verify within-group OLS slopes vs cross-group mean shift (e.g., Mouse vs Human L2/3)."""
    if len(group_a_xy) < 2 or len(group_b_xy) < 2:
        raise ValueError("Each group must contain at least 2 (x, y) observations.")

    def _ols_slope_and_means(pts: Sequence[Tuple[float, float]]) -> Tuple[float, float, float]:
        n = float(len(pts))
        mx = math.fsum(p[0] for p in pts) / n
        my = math.fsum(p[1] for p in pts) / n
        sxx = math.fsum((p[0] - mx) ** 2 for p in pts)
        if sxx <= 0.0:
            raise ValueError("Group x values must have positive variance.")
        sxy = math.fsum((p[0] - mx) * (p[1] - my) for p in pts)
        return sxy / sxx, mx, my

    sa, mxa, mya = _ols_slope_and_means(group_a_xy)
    sb, mxb, myb = _ols_slope_and_means(group_b_xy)
    dx = mxb - mxa
    dy = myb - mya
    # Reversal: both within-group slopes share one strict sign while cross-centroid slope dx*dy has opposite sign
    same_within_pos = sa > 0.0 and sb > 0.0 and (dx * dy < 0.0)
    same_within_neg = sa < 0.0 and sb < 0.0 and (dx * dy > 0.0)
    return SimpsonTwoGroupReport(
        slope_group_a=float(sa),
        slope_group_b=float(sb),
        mean_x_diff_b_minus_a=float(dx),
        mean_y_diff_b_minus_a=float(dy),
        is_simpson_reversal=bool(same_within_pos or same_within_neg),
    )


def _load_paper3_registry() -> Dict[str, Dict[str, Any]]:
    root = Path(__file__).resolve().parents[2]
    k9 = json.loads((root / "pipelines/wave11_results/kural9_paper3_hardened.json").read_text(encoding="utf-8"))
    cb = json.loads((root / "pipelines/allometric_patchseq/results_candidate_b.json").read_text(encoding="utf-8"))
    c3v2 = json.loads((root / "pipelines/patchseq_controls_v2/controls_p3.json").read_text(encoding="utf-8"))
    c3v3 = json.loads((root / "papers/paper3_v3/controls_p3.json").read_text(encoding="utf-8"))
    c3v3_src = json.loads((root / "papers/paper3_v3/data_sources.json").read_text(encoding="utf-8"))

    cs = k9["CrossSpecies_L5_DonorClustered_and_Simpson"]
    rin = cs["combined_input_resistance_SS"]
    fres = cs["combined_peak_freq_chirp"]
    sag = cs["combined_sag"]
    udr = cs["combined_updown_ratio"]
    tf = cs["tau_f_prod"]
    berg = k9["Berg2021_DonorClustered"]
    kalm = k9["Kalmbach2021_34C_ET_vs_IT"]
    mv = k9["Multivariable_DonorClustered_CR1_Deconfounding"]
    mrna = cb["SingleCell_mRNA_to_Biophysics"]["pairs"]

    return {
        "berg2021_human_mouse_l23": {
            "source_url": "https://github.com/AllenInstitute/patchseq_human_L23",
            "n_human_cells": berg["tau"]["n_cells_a"],
            "n_human_donors": berg["tau"]["n_clusters_a"],
            "n_mouse_cells": berg["tau"]["n_cells_b"],
            "n_mouse_donors": berg["tau"]["n_clusters_b"],
            "tau_human_ms": berg["tau"]["mean_a"] * 1000.0,
            "tau_mouse_ms": berg["tau"]["mean_b"] * 1000.0,
            "tau_cr1_p": berg["tau"]["cr1_p"],
            "ap_width_human_ms": berg["width_long_square"]["mean_a"] * 1000.0,
            "ap_width_mouse_ms": berg["width_long_square"]["mean_b"] * 1000.0,
            "ap_width_tost_25oct_p": berg["width_long_square"]["p_log2_tost_25oct"],
            "sag_human": berg["sag"]["mean_a"],
            "sag_mouse": berg["sag"]["mean_b"],
            "updown_ratio_human_mean": berg["upstroke_downstroke_ratio_long_square"]["mean_a"],
            "updown_ratio_mouse_mean": berg["upstroke_downstroke_ratio_long_square"]["mean_b"],
            "updown_ratio_cr1_p": berg["upstroke_downstroke_ratio_long_square"]["cr1_p"],
            "within_human_depth_udr_slope_per_100um": berg["within_human_depth_CR1"]["udr_slope_per_100um"],
            "within_human_depth_udr_cr1_p": berg["within_human_depth_CR1"]["udr_p"],
        },
        "allen2026_three_species_excitatory": {
            "source_url": "https://github.com/AllenInstitute/human_patchseq_excitatory",
            "pooled_l5_rin_human_mohm": rin["POOLED_Blind_L5_Human_vs_Macaque"]["mean_a"],
            "pooled_l5_rin_macaque_mohm": rin["POOLED_Blind_L5_Human_vs_Macaque"]["mean_b"],
            "pooled_l5_rin_hm_cr1_p": rin["POOLED_Blind_L5_Human_vs_Macaque"]["cr1_p"],
            "l5_et_rin_human_mohm": rin["STRATIFIED_L5_ET_Human_vs_Macaque"]["mean_a"],
            "l5_et_rin_macaque_mohm": rin["STRATIFIED_L5_ET_Human_vs_Macaque"]["mean_b"],
            "l5_et_rin_mouse_mohm": rin["STRATIFIED_L5_ET_Human_vs_Mouse"]["mean_b"],
            "l5_et_rin_h_vs_mouse_cr1_p": rin["STRATIFIED_L5_ET_Human_vs_Mouse"]["cr1_p"],
            "l5_et_sag_human": sag["STRATIFIED_L5_ET_Human_vs_Macaque"]["mean_a"],
            "l5_et_sag_macaque": sag["STRATIFIED_L5_ET_Human_vs_Macaque"]["mean_b"],
            "l5_et_sag_mouse": sag["STRATIFIED_L5_ET_Human_vs_Mouse"]["mean_b"],
            "l5_et_sag_h_vs_mac_cr1_p": sag["STRATIFIED_L5_ET_Human_vs_Macaque"]["cr1_p"],
            "l5_et_fres_human_hz": fres["STRATIFIED_L5_ET_Human_vs_Macaque"]["mean_a"],
            "l5_et_fres_macaque_hz": fres["STRATIFIED_L5_ET_Human_vs_Macaque"]["mean_b"],
            "l5_et_fres_mouse_hz": fres["STRATIFIED_L5_ET_Human_vs_Mouse"]["mean_b"],
            "l5_et_fres_h_vs_mac_cr1_p": fres["STRATIFIED_L5_ET_Human_vs_Macaque"]["cr1_p"],
            "l5_et_fres_h_vs_mouse_cr1_p": fres["STRATIFIED_L5_ET_Human_vs_Mouse"]["cr1_p"],
            "l5_et_tau_f_tost_50oct_h_vs_mac_p": tf["STRATIFIED_L5_ET_Human_vs_Macaque"]["p_log2_tost_50oct"],
            "l5_it_updown_human": udr["STRATIFIED_L5_IT_Human_vs_Macaque"]["mean_a"],
            "l5_it_updown_macaque": udr["STRATIFIED_L5_IT_Human_vs_Macaque"]["mean_b"],
            "l5_it_updown_mouse": udr["STRATIFIED_L5_IT_Human_vs_Mouse"]["mean_b"],
            "l5_it_updown_h_vs_mac_tost_25oct_p": udr["STRATIFIED_L5_IT_Human_vs_Macaque"]["p_log2_tost_25oct"],
            "l5_it_updown_h_vs_mouse_cr1_p": udr["STRATIFIED_L5_IT_Human_vs_Mouse"]["cr1_p"],
            "kalmbach2021_et_fres_hz": kalm["Fr_ET_vs_IT"]["mean_a"],
            "kalmbach2021_it_fres_hz": kalm["Fr_ET_vs_IT"]["mean_b"],
            "kalmbach2021_fres_cr1_p": kalm["Fr_ET_vs_IT"]["cr1_p"],
        },
        "paper3_v3_zenodo_24984722": {"controls": c3v3, "data_sources": c3v3_src},
        "paper3_v2_donor_controls": c3v2,
        "multivariable_cr1_deconfounding": dict(mv),
        "single_cell_mrna_regime_switch": {
            "kcnc1_ap_width_all_34c_rho": mrna["KCNC1_to_AP_Width"]["mouse_MOp_All_34C_phys"]["spearman_rho"],
            "kcnc1_ap_width_all_25c_rho": mrna["KCNC1_to_AP_Width"]["mouse_MOp_All_25C"]["spearman_rho"],
            "kcnc1_ap_width_human_l5_pyr_rho": mrna["KCNC1_to_AP_Width"]["human_L5_pyr"]["spearman_rho"],
            "kcnc1_ap_width_mouse_exc_34c_rho": mrna["KCNC1_to_AP_Width"]["mouse_MOp_Exc_34C_phys"]["spearman_rho"],
            "kcna1_ap_width_mouse_exc_34c_rho": mrna["KCNA1_to_AP_Width"]["mouse_MOp_Exc_34C_phys"]["spearman_rho"],
            "kcna1_ap_width_mouse_exc_34c_p": mrna["KCNA1_to_AP_Width"]["mouse_MOp_Exc_34C_phys"]["p_perm_5k"],
            "scn8a_upstroke_human_l5_pyr_rho": mrna["SCN8A_to_Upstroke_Human"]["human_L5_pyr"]["spearman_rho"],
            "scn8a_upstroke_human_l5_pyr_p": mrna["SCN8A_to_Upstroke_Human"]["human_L5_pyr"]["p_perm_5k"],
            "hcn1_sag_mouse_l5_25c_rho": mrna["HCN1_to_Sag"]["mouse_MOp_L5_IT_ET_25C"]["spearman_rho"],
            "hcn1_sag_mouse_all_34c_rho": mrna["HCN1_to_Sag"]["mouse_MOp_All_34C_phys"]["spearman_rho"],
            "hcn1_fres_human_l5_pearson_r": mrna["HCN1_to_ResonantFreq_Human"]["human_L5_pyr"]["pearson_r"],
        },
    }


PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY: Dict[str, Dict[str, Any]] = _load_paper3_registry()
