"""Flagship Paper #2 Core Engine: Sub-Millisecond Cortical Conduction Geometry,
Live 30 kHz Neuropixels Disynaptic Window-Cutting, and Two-Photon Calcium Blindness.

Pure Python 3.10+ standard library only (zero external runtime dependencies) and
zero currency symbols (KURAL-3).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Sequence, Tuple


def calcium_lowpass_power_transfer(freq_hz: float, tau_ca_ms: float = 218.0) -> float:
    """First-order GCaMP calcium indicator power transfer 1 / (1 + (2 * pi * f * tau_Ca)^2)."""
    if freq_hz < 0.0 or tau_ca_ms <= 0.0:
        raise ValueError("freq_hz >= 0 and tau_ca_ms > 0 required.")
    omega_tau = 2.0 * math.pi * float(freq_hz) * (float(tau_ca_ms) * 1e-3)
    return float(1.0 / (1.0 + omega_tau * omega_tau))


def multi_bouton_centroid_variance_us2(sd_struct_us: float, sd_jitter_us: float, k_boutons: int) -> float:
    """Variance of mean arrival centroid across k independent boutons: sd_struct^2 + sd_jitter^2 / k."""
    if k_boutons < 1 or sd_struct_us < 0.0 or sd_jitter_us < 0.0:
        raise ValueError("k_boutons >= 1 and non-negative standard deviations required.")
    return float(sd_struct_us * sd_struct_us + (sd_jitter_us * sd_jitter_us) / float(k_boutons))


def tsodyks_markram_steady_state_gain(
    freq_hz: float,
    u_init: float,
    tau_rec_s: float,
    tau_fac_s: float,
    ref_hz: float = 2.0,
) -> float:
    """Normalized steady-state Tsodyks-Markram synaptic efficacy u_ss * R_ss (Campagnola et al., Science 2022)."""
    def _ur(r: float) -> float:
        u_ss = u_init * (1.0 + r * tau_fac_s) / (1.0 + u_init * r * tau_fac_s)
        r_ss = 1.0 / (1.0 + u_ss * r * tau_rec_s)
        return u_ss * r_ss
    return float(_ur(freq_hz) / _ur(ref_hz))


def compute_vinck_ppc(phases_rad: Sequence[float], min_spikes: int = 2) -> float:
    """Exact firing-rate-unbiased Pairwise Phase Consistency (Vinck et al., NeuroImage 2010)."""
    if min_spikes < 2:
        raise ValueError("min_spikes must be >= 2.")
    n = len(phases_rad)
    if n < min_spikes:
        raise ValueError(f"At least {min_spikes} spikes required (got {n}).")
    sum_cos = math.fsum(math.cos(float(p)) for p in phases_rad)
    sum_sin = math.fsum(math.sin(float(p)) for p in phases_rad)
    res_sq = sum_cos * sum_cos + sum_sin * sum_sin
    ppc = (res_sq - float(n)) / (float(n) * float(n - 1))
    return max(-1.0 / float(n - 1), min(1.0, ppc))


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> List[float]:
    """Exact Benjamini-Hochberg step-up FDR q-values in [0.0, 1.0]."""
    m = len(p_values)
    if m == 0:
        return []
    clean = sorted((float(p), idx) for idx, p in enumerate(p_values))
    for pval, _ in clean:
        if pval < 0.0 or pval > 1.0:
            raise ValueError(f"p-value out of [0, 1]: {pval}")
    q_sorted = [1.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        pval, _ = clean[rank_rev]
        running_min = min(running_min, (pval * float(m)) / float(rank_rev + 1))
        q_sorted[rank_rev] = min(1.0, max(0.0, running_min))
    out = [1.0] * m
    for rank_rev, (_, orig_idx) in enumerate(clean):
        out[orig_idx] = q_sorted[rank_rev]
    return out


def interpolate_fwhm_ms(
    excess_ccg: Sequence[float],
    peak_idx: int,
    bin_ms: float,
    is_trough: bool = False,
) -> float:
    """Sub-bin linear interpolation of Full-Width at Half-Maximum (FWHM) in milliseconds."""
    if not excess_ccg or bin_ms <= 0.0:
        raise ValueError("Non-empty excess_ccg and bin_ms > 0 required.")
    sign = -1.0 if is_trough else 1.0
    vals = [sign * float(v) for v in excess_ccg]
    pk = vals[peak_idx]
    if pk <= 0.0:
        return 0.0
    half = 0.5 * pk
    left_pos = 0.0
    for i in range(peak_idx, 0, -1):
        if vals[i - 1] < half:
            denom = vals[i] - vals[i - 1]
            left_pos = float(i) - ((vals[i] - half) / denom if denom > 1e-12 else 0.5)
            break
    right_pos = float(len(vals) - 1)
    for i in range(peak_idx, len(vals) - 1):
        if vals[i + 1] < half:
            denom = vals[i] - vals[i + 1]
            right_pos = float(i) + ((vals[i] - half) / denom if denom > 1e-12 else 0.5)
            break
    return max(0.0, (right_pos - left_pos) * float(bin_ms))


def _bin_ccg_sorted(pre_s: Sequence[float], post_s: Sequence[float], bin_s: float, half_bins: int) -> List[int]:
    total_bins = 2 * half_bins
    counts = [0] * total_bins
    window_s = float(half_bins) * bin_s
    inv_bin = 1.0 / bin_s
    n_post = len(post_s)
    j_start = 0
    for t_pre in pre_s:
        low_t = t_pre - window_s
        high_t = t_pre + window_s
        while j_start < n_post and post_s[j_start] < low_t:
            j_start += 1
        j = j_start
        while j < n_post:
            t_post = post_s[j]
            if t_post >= high_t:
                break
            b_idx = int(math.floor((t_post - low_t) * inv_bin))
            if 0 <= b_idx < total_bins:
                counts[b_idx] += 1
            j += 1
    return counts


@dataclass(frozen=True)
class StarkAbelesCCGReport:
    extremum_lag_ms: float
    extremum_z: float
    p_global: float
    fwhm_ms: float
    is_inhibitory: bool


def compute_stark_abeles_ccg(
    pre_spikes_s: Sequence[float],
    post_spikes_s: Sequence[float],
    bin_s: float = 0.00025,
    half_bins: int = 40,
    jitter_window_s: float = 0.005,
    n_perm: int = 200,
    causal_lag_range_s: Tuple[float, float] = (0.00075, 0.0045),
    is_inhibitory: bool = False,
    seed: int = 20261206,
) -> StarkAbelesCCGReport:
    """Interval-jitter spike cross-correlogram detector (Stark & Abeles, J Neurosci Methods 2009)."""
    pre_sorted = sorted(float(t) for t in pre_spikes_s)
    post_sorted = sorted(float(t) for t in post_spikes_s)
    total_bins = 2 * half_bins
    centers_s = [(-float(half_bins) + float(b) + 0.5) * bin_s for b in range(total_bins)]
    causal_bins = [b for b, cs in enumerate(centers_s) if causal_lag_range_s[0] - 1e-12 <= cs <= causal_lag_range_s[1] + 1e-12]
    raw_counts = _bin_ccg_sorted(pre_sorted, post_sorted, bin_s, half_bins)

    rng = random.Random(seed)
    inv_jw = 1.0 / jitter_window_s
    post_iv = [math.floor(t * inv_jw) * jitter_window_s for t in post_sorted]
    perm_mat: List[List[int]] = []
    for _ in range(n_perm):
        jit = sorted(iv + rng.random() * jitter_window_s for iv in post_iv)
        perm_mat.append(_bin_ccg_sorted(pre_sorted, jit, bin_s, half_bins))

    means = [math.fsum(perm_mat[p][b] for p in range(n_perm)) / float(n_perm) for b in range(total_bins)]
    stds = [
        max(1.0, math.sqrt(math.fsum((perm_mat[p][b] - means[b]) ** 2 for p in range(n_perm)) / float(max(1, n_perm - 1))))
        for b in range(total_bins)
    ]
    z_obs = [(float(raw_counts[b]) - means[b]) / stds[b] for b in range(total_bins)]
    excess = [float(raw_counts[b]) - means[b] for b in range(total_bins)]

    if is_inhibitory:
        best_b = min(causal_bins, key=lambda b: z_obs[b])
        obs_stat = -z_obs[best_b]
        ge = sum(1 for p in range(n_perm) if max(-(perm_mat[p][b] - means[b]) / stds[b] for b in causal_bins) >= obs_stat - 1e-12)
    else:
        best_b = max(causal_bins, key=lambda b: z_obs[b])
        obs_stat = z_obs[best_b]
        ge = sum(1 for p in range(n_perm) if max((perm_mat[p][b] - means[b]) / stds[b] for b in causal_bins) >= obs_stat - 1e-12)

    return StarkAbelesCCGReport(
        extremum_lag_ms=centers_s[best_b] * 1000.0,
        extremum_z=z_obs[best_b],
        p_global=float(ge + 1) / float(n_perm + 1),
        fwhm_ms=interpolate_fwhm_ms(excess, best_b, bin_s * 1000.0, is_trough=is_inhibitory),
        is_inhibitory=is_inhibitory,
    )


def _load_paper2_registry() -> Dict[str, Dict[str, Any]]:
    root = Path(__file__).resolve().parents[2]
    presyn = json.loads((root / "pipelines/wave11_results/microns_presyn_cell_and_cdfs.json").read_text(encoding="utf-8"))["presynaptic_cell_level_no_pseudoreplication"]
    laminar = json.loads((root / "pipelines/wave10_results/wave10_microns_laminar_and_subtypes.json").read_text(encoding="utf-8"))
    chc = json.loads((root / "pipelines/wave11_results/chc_ais_empirical_elife2021.json").read_text(encoding="utf-8"))
    stp = json.loads((root / "pipelines/microns_3d_2p/ref2_stp_resolvent_1000perm.json").read_text(encoding="utf-8"))
    np_h = json.loads((root / "pipelines/wave11_results/neuropixels_30khz_hardened.json").read_text(encoding="utf-8"))
    p2v2 = json.loads((root / "pipelines/microns_controls_v2/controls_p2.json").read_text(encoding="utf-8"))
    p2v3 = json.loads((root / "pipelines/paper2_controls_v3/controls.json").read_text(encoding="utf-8"))

    all_sub = laminar["all_inh_subclasses"]
    stp_map = {(int(r["f_hz"]), bool(r["use_stp"])): r for r in stp["results"]}
    c8 = np_h["cohort_8mice_4884units_v1_ccg_ppc"]
    c12 = np_h["cohort_12sessions_2018visp_105m_spikes"]

    return {
        "paper2_v3_zenodo_25047234": p2v3,
        "paper2_v2_deconfounded_controls": p2v2,
        "microns_3d_em_5way_controls": {
            "n_ptc_pairs": all_sub["PTC"]["n_pairs"],
            "n_dtc_pairs": all_sub["DTC"]["n_pairs"],
            "n_exc_pairs": all_sub["EXC_ALL"]["n_pairs"],
            "ptc_pure_axonal_sd_us": all_sub["PTC"]["sd_ax_us"],
            "dtc_pure_axonal_sd_us": all_sub["DTC"]["sd_ax_us"],
            "exc_pure_axonal_sd_us": all_sub["EXC_ALL"]["sd_ax_us"],
            "ptc_somatic_arrival_sd_us": all_sub["PTC"]["sd_tot_us"],
            "dtc_somatic_arrival_sd_us": all_sub["DTC"]["sd_tot_us"],
            "exc_somatic_arrival_sd_us": all_sub["EXC_ALL"]["sd_tot_us"],
            "presyn_ptc_cells_n": presyn["PTC_cells_n"],
            "presyn_dtc_cells_n": presyn["DTC_cells_n"],
            "presyn_exc_cells_n": presyn["EXC_cells_n"],
            "presyn_ptc_med_sd_ax_us": presyn["PTC_cell_med_sd_ax_us"],
            "presyn_dtc_med_sd_ax_us": presyn["DTC_cell_med_sd_ax_us"],
            "presyn_exc_med_sd_ax_us": presyn["EXC_cell_med_sd_ax_us"],
            "presyn_ptc_vs_dtc_ax_p": presyn["p_mannwhitney_presyn_cell_PTC_vs_DTC_ax"],
            "presyn_ptc_vs_exc_ax_p": presyn["p_mannwhitney_presyn_cell_PTC_vs_EXC_ax"],
            "presyn_ptc_vs_dtc_tot_p": presyn["p_mannwhitney_presyn_cell_PTC_vs_DTC_tot"],
            "chc_ais_cartridges_n": chc["chc_k_ge_2_cartridges_n"],
            "chc_ais_med_sd_ax_us": chc["chc_med_sd_ax_us"],
            "chc_ais_countercurrent_us": chc["chc_med_sd_soma_asc_countercurrent_us"],
            "stp_resolvent_20hz_z": stp_map[(20, True)]["z_1000perm"],
            "stp_resolvent_52hz_z": stp_map[(52, True)]["z_1000perm"],
            "stp_resolvent_1000perm_p_upper": stp_map[(52, True)]["p_1000perm"],
        },
        "neuropixels_30khz_v1": {
            "n_mice_8cohort": c8["n_mice"],
            "n_v1_units_8cohort": c8["n_v1_quality_filtered_units"],
            "e_to_fs_peak_ms": c8["e_to_fs_monosynaptic_peak_ms"],
            "disynaptic_ffi_trough_ms": c8["disynaptic_e_fs_e_trough_ms"],
            "refractory_censorship_fold": c8["same_shank_fs_inhibition_censorship_fold"],
            "sst_beta_15_25hz_grating_fold": c8["sst_beta_15_25hz_grating_fold"],
            "sst_beta_15_25hz_grating_q_fdr": c8["sst_beta_15_25hz_grating_q_fdr"],
            "fs_gamma_50_65hz_natural_movie_pct_change": c8["fs_gamma_50_65hz_natural_movie_pct_change"],
            "fs_gamma_50_65hz_natural_movie_q_fdr": c8["fs_gamma_50_65hz_natural_movie_q_fdr"],
            "conduction_delta_ms": c12["conduction_delta_ms"],
            "microns_predicted_delta_ms": c12["microns_predicted_delta_ms"],
            "np2_linear_beta_braking_falsified": True,
        },
    }


PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY: Dict[str, Dict[str, Any]] = _load_paper2_registry()
