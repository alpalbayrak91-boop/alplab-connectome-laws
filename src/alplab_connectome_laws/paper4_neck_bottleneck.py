"""Companion Paper #4 Core Module: Brain-Neck-VNC Spectral Rank Asymmetry and
VNC Disynaptic Pure-GABA Bottleneck Corollary Gate (MaleCNS v0.9 & BANC v888).

Pure Python 3.10+ standard library only (zero external runtime dependencies) and
zero currency symbols (KURAL-3).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Sequence


@dataclass(frozen=True)
class BottleneckPruningAudit:
    """Comparison of VNC pre-bottleneck GABA pruning vs post-bottleneck Brain-entry cancellation."""
    post_bottleneck_flux: float
    pre_bottleneck_flux: float
    post_bottleneck_energy: float
    pre_bottleneck_energy: float
    post_saturates_channel: bool
    pre_saturates_channel: bool
    decoded_sensory_residual_identical: bool


def compute_spectral_participation_and_effective_rank(
    singular_values: Sequence[float],
) -> Dict[str, float]:
    """Compute Participation Ratio (PR) and Shannon Effective Rank from singular values.

    Given singular values sigma_i > 0, let lambda_i = sigma_i^2 and p_i = lambda_i / sum(lambda).
    - PR = (sum lambda_i)^2 / sum(lambda_i^2) = 1 / sum(p_i^2)
    - R_eff = exp(-sum(p_i * ln(p_i)))  (Roy & Vetterli 2007 energy-normalized effective rank)
    """
    vals = [float(s) for s in singular_values if float(s) > 0.0]
    if not vals:
        raise ValueError("At least one strictly positive singular value is required.")
    lam = [s * s for s in vals]
    tot = math.fsum(lam)
    probs = [x / tot for x in lam]
    pr = 1.0 / math.fsum(p * p for p in probs)
    entropy = -math.fsum(p * math.log(p) for p in probs if p > 0.0)
    eff_rank = math.exp(entropy)
    return {
        "participation_ratio": float(pr),
        "effective_rank": float(eff_rank),
        "top1_variance_share": float(max(probs)),
    }


def audit_bottleneck_source_corollary_pruning(
    sensory_surprise: float,
    reafferent_drive: float,
    vnc_gaba_pruning: float,
    channel_capacity: float,
) -> BottleneckPruningAudit:
    """Compare VNC source-level corollary pruning vs post-bottleneck Brain-entry cancellation."""
    if sensory_surprise < 0.0 or reafferent_drive <= 0.0 or channel_capacity <= 0.0:
        raise ValueError("Require sensory_surprise >= 0 and positive reafferent_drive, channel_capacity.")
    if not (0.0 < vnc_gaba_pruning <= reafferent_drive):
        raise ValueError("Require 0 < vnc_gaba_pruning <= reafferent_drive.")
    f_post = float(sensory_surprise + reafferent_drive)
    f_pre = float(sensory_surprise + (reafferent_drive - vnc_gaba_pruning))
    # Unclipped residual decoding recovers sensory_surprise in both architectures; clipping destroys post-bottleneck
    rec_post_unclipped = f_post - reafferent_drive
    rec_pre_unclipped = f_pre - (reafferent_drive - vnc_gaba_pruning)
    return BottleneckPruningAudit(
        post_bottleneck_flux=f_post,
        pre_bottleneck_flux=f_pre,
        post_bottleneck_energy=f_post * f_post,
        pre_bottleneck_energy=f_pre * f_pre,
        post_saturates_channel=bool(f_post > channel_capacity),
        pre_saturates_channel=bool(f_pre > channel_capacity),
        decoded_sensory_residual_identical=bool(abs(rec_post_unclipped - rec_pre_unclipped) < 1e-12),
    )


PAPER4_NECK_BOTTLENECK_REGISTRY: Dict[str, Dict[str, Any]] = {
    "malecns_v09_syn5": {
        "source_url": "https://male-cns.janelia.org/download/",
        "pmc_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12636603/",
        "n_neurons_total": 211743,
        "n_dn": 1314,
        "n_an": 1846,
        "n_vnc_int": 13160,
        "n_motor": 822,
        "n_edges_syn5": 6300931,
        "motor_pr": 14.264,
        "motor_eff_rank": 31.512,
        "motor_top10_var": 0.6901,
        "motor_null_z": -8.274,
        "neck_loop_pr": 38.864,
        "neck_loop_eff_rank": 139.453,
        "neck_loop_top10_var": 0.3507,
        "neck_loop_null_z": 8.758,
        "disynaptic_gaba_only_to_an": 0.6188,
        "disynaptic_gaba_only_to_motor": 0.4314,
        "disynaptic_delta_gaba_only": 0.1874,
        "disynaptic_side_perm_z": 4.834,
        "disynaptic_side_perm_p": 0.000999,
        "fals10_glu0_gaba_only_trace_z": -0.857,
        "fals10_glu0_gaba_only_trace_p": 0.2747,
    },
    "banc_v888_female_syn5": {
        "source_url": "https://github.com/htem/BANC-project",
        "dataverse_doi": "https://doi.org/10.7910/DVN/7WTH1N",
        "n_neurons_total": 188508,
        "n_dn": 1316,
        "n_an": 1849,
        "n_vnc_int": 12866,
        "n_motor": 1026,
        "n_edges_syn5": 1535710,
        "motor_pr": 18.890,
        "motor_eff_rank": 37.339,
        "motor_top10_var": 0.6151,
        "motor_null_z": -10.397,
        "neck_loop_pr": 37.805,
        "neck_loop_eff_rank": 116.124,
        "neck_loop_top10_var": 0.3885,
        "disynaptic_gaba_only_to_an": 0.7045,
        "disynaptic_gaba_only_to_motor": 0.5382,
        "disynaptic_delta_gaba_only": 0.1663,
        "disynaptic_side_perm_z": 3.655,
        "disynaptic_side_perm_p": 0.000999,
    },
}
