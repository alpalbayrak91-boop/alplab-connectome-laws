"""AlpLab Connectome Laws: Reproducible Multi-Phylum GPCR, Cortical Delay, Allometric Patch-seq & Neck Bottleneck Suite."""
from .falsifications_ledger import (
    FALSIFIED_HYPOTHESES_LEDGER,
    FalsifiedHypothesisRecord,
    scan_text_for_resurrected_claims,
)
from .paper1_bilinear_gpcr import (
    ParameterVolumeAudit,
    THREE_PHYLUM_PAPER1_REGISTRY,
    command_circuit_commutator_frobenius,
    opponent_channel_net_drive,
    ris_autocrine_steady_state_flp11_um,
    sweep_drosophila_cx_write_protect_1250_grid,
    sweep_mammalian_nrem_two_compartment_grid,
)
from .paper2_cortical_delay import (
    PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY,
    StarkAbelesCCGReport,
    benjamini_hochberg_fdr,
    calcium_lowpass_power_transfer,
    compute_stark_abeles_ccg,
    compute_vinck_ppc,
    interpolate_fwhm_ms,
    multi_bouton_centroid_variance_us2,
    tsodyks_markram_steady_state_gain,
)
from .paper3_allometric_patchseq import (
    PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY,
    SimpsonTwoGroupReport,
    audit_two_group_simpson_paradox,
    exact_rlc_q_factor,
    exact_rlc_resonance_freq_hz,
    linearized_hcn_impedance_mohm,
)
from .paper5_l1em_cable_dispersion import PAPER5_L1EM_WHOLEBRAIN_REGISTRY
from .paper6_eb_3d_overlap import PAPER6_EB_3D_OVERLAP_REGISTRY
from .paper7_neck_compartment import PAPER7_NECK_COMPARTMENT_REGISTRY
from .paper8_patchseq_morpho import PAPER8_PATCHSEQ_MORPHO_REGISTRY
from .paper9_column_calibre_lca import PAPER9_COLUMN_CALIBRE_LCA_REGISTRY
from .paper4_neck_bottleneck import (
    BottleneckPruningAudit,
    PAPER4_NECK_BOTTLENECK_REGISTRY,
    audit_bottleneck_source_corollary_pruning,
    compute_spectral_participation_and_effective_rank,
)

__version__ = "3.0.0"
__all__ = [
    "__version__",
    "FALSIFIED_HYPOTHESES_LEDGER",
    "FalsifiedHypothesisRecord",
    "scan_text_for_resurrected_claims",
    "ParameterVolumeAudit",
    "THREE_PHYLUM_PAPER1_REGISTRY",
    "command_circuit_commutator_frobenius",
    "opponent_channel_net_drive",
    "ris_autocrine_steady_state_flp11_um",
    "sweep_drosophila_cx_write_protect_1250_grid",
    "sweep_mammalian_nrem_two_compartment_grid",
    "PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY",
    "StarkAbelesCCGReport",
    "benjamini_hochberg_fdr",
    "calcium_lowpass_power_transfer",
    "compute_stark_abeles_ccg",
    "compute_vinck_ppc",
    "interpolate_fwhm_ms",
    "multi_bouton_centroid_variance_us2",
    "tsodyks_markram_steady_state_gain",
    "PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY",
    "SimpsonTwoGroupReport",
    "audit_two_group_simpson_paradox",
    "exact_rlc_q_factor",
    "exact_rlc_resonance_freq_hz",
    "linearized_hcn_impedance_mohm",
    "BottleneckPruningAudit",
    "PAPER4_NECK_BOTTLENECK_REGISTRY",
    "PAPER5_L1EM_WHOLEBRAIN_REGISTRY",
    "PAPER6_EB_3D_OVERLAP_REGISTRY",
    "PAPER7_NECK_COMPARTMENT_REGISTRY",
    "PAPER8_PATCHSEQ_MORPHO_REGISTRY",
    "PAPER9_COLUMN_CALIBRE_LCA_REGISTRY",
    "audit_bottleneck_source_corollary_pruning",
    "compute_spectral_participation_and_effective_rank",
]
