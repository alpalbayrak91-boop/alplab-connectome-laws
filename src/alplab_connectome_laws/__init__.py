"""AlpLab Connectome Laws: Reproducible 3-Phylum Bilinear GPCR & Sub-Millisecond Conduction Delay Suite."""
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

__version__ = "1.0.0"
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
]
