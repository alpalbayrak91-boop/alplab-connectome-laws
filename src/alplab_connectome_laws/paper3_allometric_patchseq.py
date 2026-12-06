"""Flagship Paper #3 Core Engine: Human-Macaque-Mouse Inductive-Capacitive Allometric
Ion-Channel Compensation Law, Simpson's Reversal, and Single-Cell mRNA Regime Switch.

Pure Python 3.10+ standard library only (zero external runtime dependencies) and
zero currency symbols (KURAL-3).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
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


PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY: Dict[str, Dict[str, Any]] = {
    "berg2021_human_mouse_l23": {
        "source_url": "https://github.com/AllenInstitute/patchseq_human_L23",
        "pubmed_url": "https://pubmed.ncbi.nlm.nih.gov/34616067/",
        "n_human_ephys": 316,
        "n_mouse_ephys": 131,
        "n_human_paired_morpho_ephys": 96,
        "n_mouse_paired_morpho_ephys": 53,
        "apical_max_path_human_um": 642.13,
        "apical_max_path_mouse_um": 290.43,
        "apical_max_path_fold": 2.211,
        "specific_rm_proxy_fold": 2.953,
        "rheobase_ohm_drive_human_mv": 13.341,
        "rheobase_ohm_drive_mouse_mv": 12.612,
        "rheobase_ohm_drive_cohens_d": 0.163,
        "rheobase_ohm_drive_p_perm": 0.1298,
        "downstroke_human_vs": -89.452,
        "downstroke_mouse_vs": -86.163,
        "downstroke_p_perm": 0.0604,
        "sag_human": 0.070,
        "sag_mouse": 0.024,
        "sag_fold": 2.982,
        "updown_ratio_human_mean": 3.526,
        "updown_ratio_mouse_mean": 4.372,
        "updown_ratio_cross_species_d": -1.105,
        "updown_ratio_within_human_apical_rho": 0.670,
        "sag_within_human_apical_rho": 0.643,
    },
    "allen2026_three_species_excitatory": {
        "source_url": "https://github.com/AllenInstitute/human_patchseq_excitatory",
        "biorxiv_url": "https://www.biorxiv.org/content/10.64898/2026.01.08.698257.full",
        "apical_path_mouse_um": 503.06,
        "apical_path_human_um": 926.82,
        "apical_path_macaque_um": 1254.13,
        "l5_et_rin_mouse_mohm": 122.014,
        "l5_et_rin_macaque_mohm": 47.896,
        "l5_et_rin_human_mohm": 36.493,
        "l5_et_rin_hm_cohens_d": -2.959,
        "l5_et_sag_mouse": 0.096,
        "l5_et_sag_human": 0.246,
        "l5_et_sag_macaque": 0.289,
        "l5_et_fres_mouse_hz": 3.815,
        "l5_et_fres_macaque_hz": 3.215,
        "l5_et_fres_human_hz": 3.901,
        "l5_et_fres_hm_cohens_d": 0.026,
        "l5_et_fres_hm_p_perm": 0.9668,
        "l5_et_ap_height_human_mv": 82.675,
        "l5_et_ap_height_macaque_mv": 82.725,
        "l5_et_ap_height_mouse_mv": 83.381,
        "l5_et_ap_width_ms": 1.0,
        "l5_it_tau_human_ms": 29.0,
        "l5_it_tau_macaque_ms": 31.0,
        "l5_it_tau_mouse_ms": 27.0,
        "l5_it_updown_mouse": 4.881,
        "l5_it_updown_macaque": 3.574,
        "l5_it_updown_human": 3.432,
        "l5_it_updown_hm_cohens_d": -2.299,
        "human_whole_cortex_depth_sag_n": 866,
        "human_whole_cortex_depth_sag_rho": 0.516,
    },
    "allen_celltypes_2333_equivalence": {
        "source_url": "http://celltypes.brain-map.org/cell_types_specimen_details.csv",
        "spiny_n_human": 321,
        "spiny_n_mouse": 892,
        "spiny_updown_human": 3.553,
        "spiny_updown_mouse": 3.526,
        "spiny_updown_cohens_d": 0.037,
        "spiny_updown_p_perm": 0.5735,
        "aspiny_rin_human_mohm": 193.1,
        "aspiny_rin_mouse_mohm": 180.0,
    },
    "single_cell_mrna_regime_switch": {
        "kalmbach2021_pmc_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC8570452/",
        "scala2020_github_url": "https://github.com/berenslab/mini-atlas",
        "dandi_mouse_url": "https://dandiarchive.org/dandiset/000008",
        "dandi_human_url": "https://dandiarchive.org/dandiset/000035",
        "kcnc1_ap_width_all_34c_rho": -0.5743,
        "kcnc1_ap_width_all_25c_rho": -0.5440,
        "kcnc1_ap_width_human_l5_pyr_rho": 0.1917,
        "kcnc1_ap_width_mouse_exc_34c_rho": 0.1593,
        "kcnc1_ap_width_mouse_l5_25c_rho": 0.1272,
        "scn8a_upstroke_human_l5_pyr_rho": 0.4408,
        "scn8a_upstroke_human_l5_pyr_p": 0.0308,
        "kcna1_ap_width_mouse_exc_34c_rho": -0.3167,
        "kcna1_ap_width_mouse_exc_34c_p": 0.0176,
        "scn1b_ap_width_mouse_l5_25c_rho": -0.2746,
        "hcn1_sag_mouse_l5_25c_rho": 0.5184,
        "hcn1_sag_mouse_exc_25c_rho": 0.3537,
    },
}
