"""Companion Paper #4 Core Module: Brain-Neck-VNC Spectral Rank Asymmetry and
VNC Disynaptic Pure-GABA Bottleneck Corollary Gate (MaleCNS v0.9 & BANC v888).

Pure Python 3.10+ standard library only (zero external runtime dependencies) and
zero currency symbols (KURAL-3).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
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


def _load_paper4_registry() -> Dict[str, Dict[str, Any]]:
    root = Path(__file__).resolve().parents[2]
    k9 = json.loads((root / "pipelines/wave11_results/kural9_paper4_hardened.json").read_text(encoding="utf-8"))
    rm = json.loads((root / "pipelines/neck_bottleneck/res_a_malecns.json").read_text(encoding="utf-8"))
    rb = json.loads((root / "pipelines/neck_bottleneck/res_a_banc.json").read_text(encoding="utf-8"))

    ctrl_dir = root / "pipelines/neck_controls_claude"
    p4v2 = {
        tag: json.loads((ctrl_dir / f"controls_{tag}.json").read_text(encoding="utf-8"))
        for tag in ("mcns_syn5", "mcns_syn10", "mcns_syn5_glu", "banc_syn5", "banc_syn10", "banc_syn5_glu")
    }
    mc = k9["MaleCNS_v0.9"]
    mc5 = mc["thresholds"]["w_ge_5"]
    mc10 = mc["thresholds"]["w_ge_10"]
    bc = k9["BANC_v888"]
    bc5 = bc["thresholds"]["w_ge_5"]
    bc10 = bc["thresholds"]["w_ge_10"]

    return {
        "paper4_v2_zenodo_24954412": p4v2,
        "paper4_v2_target_baseline_controls": p4v2,
        "malecns_v09_syn5": {
            "source_url": "https://male-cns.janelia.org/download/",
            "n_dn": mc["n_DN"],
            "n_an_pure_no_sa": mc["n_AN_pure_no_SA"],
            "n_vnc_int": mc["n_VNC_INT"],
            "n_motor": mc["n_MOTOR"],
            "equal_k": mc5["equal_k"],
            "equal_k_an_eff_rank": mc5["equal_k_R_eff_AN_mean"],
            "equal_k_motor_eff_rank": mc5["equal_k_R_eff_MOTOR_mean"],
            "equal_k_eff_rank_ratio": mc5["equal_k_ratio_mean"],
            "equal_k_w10_an_eff_rank": mc10["equal_k_R_eff_AN_mean"],
            "equal_k_w10_motor_eff_rank": mc10["equal_k_R_eff_MOTOR_mean"],
            "equal_k_w10_eff_rank_ratio": mc10["equal_k_ratio_mean"],
            "full_unequal_dim_an_eff_rank": mc5["full_R_eff_AN"],
            "full_unequal_dim_motor_eff_rank": mc5["full_R_eff_MOTOR"],
            "full_unequal_dim_ratio": mc5["full_ratio_AN_over_MOTOR"],
            "disynaptic_gaba_only_to_an": mc5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"],
            "disynaptic_gaba_only_to_motor": mc5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"],
            "disynaptic_delta_gaba_only": mc5["twohop_GABA_diff"],
            "disynaptic_perm1000_p_upper": mc5["twohop_GABA_perm1000_p"],
            "disynaptic_w10_gaba_only_to_an": mc10["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"],
            "disynaptic_w10_gaba_only_to_motor": mc10["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"],
            "disynaptic_w10_perm1000_p_upper": mc10["twohop_GABA_perm1000_p"],
            "fals09_1hop_dn_to_an_gaba_frac": rm["direct_gate_A2_1"]["DN_to_AN"]["gaba_only_edge_frac"],
            "fals09_1hop_dn_to_motor_gaba_frac": rm["direct_gate_A2_1"]["DN_to_MOTOR"]["gaba_only_edge_frac"],
            "fals09_1hop_side_perm_p": rm["direct_gate_A2_1"]["side_stratified_DN_perm1000_gaba_only_p"],
            "fals10_glu0_gaba_only_trace_z": mc["fals10_glu0_gaba_only_closed_loop_control"]["trace_glu0_gaba_only_z_perm1000"],
            "fals10_glu0_gaba_only_trace_p": mc["fals10_glu0_gaba_only_closed_loop_control"]["trace_glu0_gaba_only_p_perm1000"],
        },
        "banc_v888_female_syn5": {
            "source_url": "https://github.com/htem/BANC-project",
            "n_dn": bc["n_DN"],
            "n_an_pure_no_sa": bc["n_AN_pure_no_SA"],
            "n_vnc_int": bc["n_VNC_INT"],
            "n_motor": bc["n_MOTOR"],
            "equal_k": bc5["equal_k"],
            "equal_k_an_eff_rank": bc5["equal_k_R_eff_AN_mean"],
            "equal_k_motor_eff_rank": bc5["equal_k_R_eff_MOTOR_mean"],
            "equal_k_eff_rank_ratio": bc5["equal_k_ratio_mean"],
            "equal_k_w10_eff_rank_ratio": bc10["equal_k_ratio_mean"],
            "full_unequal_dim_an_eff_rank": bc5["full_R_eff_AN"],
            "full_unequal_dim_motor_eff_rank": bc5["full_R_eff_MOTOR"],
            "full_unequal_dim_ratio": bc5["full_ratio_AN_over_MOTOR"],
            "disynaptic_gaba_only_to_an": bc5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"],
            "disynaptic_gaba_only_to_motor": bc5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"],
            "disynaptic_delta_gaba_only": bc5["twohop_GABA_diff"],
            "disynaptic_perm1000_p_upper": bc5["twohop_GABA_perm1000_p"],
            "disynaptic_w10_gaba_only_to_an": bc10["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"],
            "disynaptic_w10_gaba_only_to_motor": bc10["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"],
            "disynaptic_w10_perm1000_p_upper": bc10["twohop_GABA_perm1000_p"],
            "fals09_1hop_dn_to_an_gaba_frac": rb["direct_gate_A2_1"]["DN_to_AN"]["gaba_only_edge_frac"],
            "fals09_1hop_dn_to_motor_gaba_frac": rb["direct_gate_A2_1"]["DN_to_MOTOR"]["gaba_only_edge_frac"],
            "fals09_1hop_fisher_or": rb["direct_gate_A2_1"]["fisher_DN_AN_vs_MOTOR_gaba_OR"],
        },
    }


PAPER4_NECK_BOTTLENECK_REGISTRY: Dict[str, Dict[str, Any]] = _load_paper4_registry()
