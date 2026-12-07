"""Machine-Verifiable Negative-Knowledge & Falsification Ledger (Waves 1-9).

Prevents resurrection of empirically refuted hypotheses in manuscripts, agent prompts,
or downstream models. Zero external dependencies (Python 3.10+ stdlib only) and zero
currency symbols (KURAL-3).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class FalsifiedHypothesisRecord:
    code: str
    short_name: str
    dataset_and_scale: str
    empirical_refutation: str
    biophysical_root_cause: str
    forbidden_claim_phrases: Tuple[str, ...]
    primary_source_url: str


FALSIFIED_HYPOTHESES_LEDGER: Tuple[FalsifiedHypothesisRecord, ...] = (
    FalsifiedHypothesisRecord(
        code="FALS-01-NULL4-LOOPS",
        short_name="Static >=3-Node Signed Connectome Spectral Frustration Law",
        dataset_and_scale="Allen MICrONS v1412 (N = 1,871, S = 175,541 synapses)",
        empirical_refutation="Exact dyad-and-spatial-preserving Null-4 collapses signed triangle frustration from z = -20.65 to z = -1.79 (non-significant).",
        biophysical_root_cause="Apparent higher-order static loop frustration is an artifact of pairwise E/I distance-decay and reciprocal dyad motifs.",
        forbidden_claim_phrases=("higher-order signed loop frustration", "multiscale signed connectome spectral frustration"),
        primary_source_url="https://zenodo.org/records/16744240",
    ),
    FalsifiedHypothesisRecord(
        code="FALS-02-WB-SSM",
        short_name="Fixed Low-Frustration Wired + <2% Wireless Broadcast SSM Superiority",
        dataset_and_scale="Sequential state-space sequence benchmark vs Standard GRU",
        empirical_refutation="WB-SSM val_R2 = 0.3736 loses decisively to parameter-matched Standard_GRU val_R2 = 0.5166.",
        biophysical_root_cause="Freezing wired recurrent weights destroys high-rank temporal credit assignment needed by general sequence tasks.",
        forbidden_claim_phrases=("wb-ssm outperforms gru", "wireless broadcast ssm superiority"),
        primary_source_url="https://github.com/alpalbayrak91-boop",
    ),
    FalsifiedHypothesisRecord(
        code="FALS-03-CHBMIT-NHEP",
        short_name="Non-Hermitian Exceptional-Point EEG Seizure Precursor Superiority",
        dataset_and_scale="CHB-MIT Scalp EEG Seizure Dataset",
        empirical_refutation="NH-EP AUROC = 0.7078 underperforms simple spectral Bandpower baseline AUROC = 0.7928.",
        biophysical_root_cause="Macroscopic scalp volume conduction smears non-Hermitian phase coalescences below simple bandpower SNR.",
        forbidden_claim_phrases=("exceptional point outperforms bandpower", "nh-ep seizure superiority"),
        primary_source_url="https://physionet.org/content/chbmit/1.0.0/",
    ),
    FalsifiedHypothesisRecord(
        code="FALS-04-CNEUROMOD-O3-SHEAF",
        short_name="Whole-Cortex O(3) Connection Sheaf fMRI Encoding Gain",
        dataset_and_scale="CNeuroMod naturalistic video/gameplay fMRI (Algonauts benchmark)",
        empirical_refutation="O(3) connection sheaf r = 0.19400 provides negligible gain (+0.00092) over standard ridge baseline r = 0.19308.",
        biophysical_root_cause="Slow BOLD hemodynamic smoothing eliminates rotational gauge transport across cortical parcels.",
        forbidden_claim_phrases=("o(3) connection sheaf fmri breakthrough", "algonauts o(3) sheaf superiority"),
        primary_source_url="https://www.cneuromod.ca/",
    ),
    FalsifiedHypothesisRecord(
        code="FALS-05-CENGEN-GENE-DIODE",
        short_name="Whole-Brain 3-Prime scRNA-seq Innexin (+ UNC-1 Stomatin) Electrical Diode Law",
        dataset_and_scale="C. elegans CeNGEN + Cook 2019 EM + Randi et al. Nature 2023 live optogenetics (83 pure gap pairs)",
        empirical_refutation="Gene-level 25-innexin LOO AUROC = 0.474..0.531 (p = 0.575); adding UNC-1 stomatin interaction yields AUROC = 0.5490 (p = 0.2158); uniform UNC-9->UNC-7 paralyzes 85.2% (23/27) of forward circuits.",
        biophysical_root_cause="3-prime 10x scRNA-seq cannot separate 5-prime alternative-promoter isoforms UNC-7b (rectifying) vs UNC-7S (ohmic).",
        forbidden_claim_phrases=("whole-brain cengen innexin diode law", "gene-level innexin predicts optogenetic direction"),
        primary_source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC10632145/",
    ),
    FalsifiedHypothesisRecord(
        code="FALS-06-FLYWIRE-PC1-TYRAMINE",
        short_name="Selective Wired Tyramine Gi/o Brake on pC1/aIPg/vpoDN Social Hub",
        dataset_and_scale="FlyWire v783 (N = 139,248, syn >= 5 proofread connectome, 1,000 30-um spatial permutations)",
        empirical_refutation="Fails Left-hemisphere internal replication at syn >= 5 (Left = 0.410x, z = -0.25, p = 0.3606 vs Right = 4.063x) and dissolves under 3-5 um 3D volume diffusion (0.754x / 0.636x, p > 0.11).",
        biophysical_root_cause="Driven by weak 1-4 synapse right-hemisphere edges; dimorphic hubs instead exhibit wired monoamine depletion and wireless opponent GPCR gating.",
        forbidden_claim_phrases=("5.55x selective wired tyramine brake on pc1", "wired tyraminergic brake on pc1/aipg"),
        primary_source_url="https://zenodo.org/records/10676866",
    ),
    FalsifiedHypothesisRecord(
        code="FALS-07-MICRONS-30HZ-2P-DELAY",
        short_name="Direct Visibility of Sub-Millisecond Axonal Conduction Clamps in 30 Hz GCaMP6s Two-Photon Imaging",
        dataset_and_scale="Allen MICrONS Functional Connectomics (N = 14,271, 479 Freedman-Lane & QAP tests, 2,000 perms)",
        empirical_refutation="0 / 416 single-neuron tests (min q_FDR = 0.4623) and 0 / 63 exact-3D pairwise tests (min q_QAP = 0.1338) survive q_FDR < 0.10.",
        biophysical_root_cause="GCaMP6s decay tau_Ca ~ 218 ms (acf_tau50 = 151 ms) attenuates 50 Hz Gamma and sub-ms phase power by > 4,680x.",
        forbidden_claim_phrases=("30 hz gcamp detects sub-millisecond axonal delay", "two-photon correlations validate 100 us clamp"),
        primary_source_url="https://doi.org/10.1038/s41586-025-08840-3",
    ),
    FalsifiedHypothesisRecord(
        code="FALS-08-NEUROPIXELS-NP2-LINEAR-BETA-GAMMA",
        short_name="Stationary Linear Delay-Resolvent Beta-Suppression / Gamma-Rescue During Awake V1 Visual Gratings",
        dataset_and_scale="Allen Visual Coding Neuropixels (12 awake mice, 2,018 VISp units, 105,511,228 spikes, 11 LFP sessions, 5,000 perms)",
        empirical_refutation="During drifting gratings, RS 15-25 Hz Beta PPC surges 4.73x (6.39x steady-state, q_FDR = 0.000846) while 50-65 Hz Gamma PPC is unchanged (q_FDR = 0.9960); Delta_Gamma - Delta_Beta = -0.002630.",
        biophysical_root_cause="Large gratings actively recruit facilitating Sst+ dendritic loops (+1.875 ms) to generate a 15-34 Hz rhythm (Veit et al. 2017), whereas Vip+ disinhibition (Vip -| Sst) elevates 35-65 Hz Gamma (+0.45..+1.19 dB in 3/3 sessions).",
        forbidden_claim_phrases=("visual gratings suppress beta ppc in v1", "stationary linear resolvent predicts awake v1 grating beta suppression"),
        primary_source_url="https://portal.brain-map.org/explore/circuits/visual-coding-neuropixels",
    ),
    FalsifiedHypothesisRecord(
        code="FALS-09-NECK-1HOP-BRAIN-ENTRY-CANCEL",
        short_name="Direct 1-Hop DN->AN GABA Specialization and Brain-Entry Opposite-Sign Forward-Model Cancellation",
        dataset_and_scale="MaleCNS v0.9 (N = 211,743; 1,314 DN, 1,846 AN) & BANC v888 Female (N = 188,508; 1,316 DN, 1,849 AN), syn >= 5, 1,000 side-stratified perms",
        empirical_refutation="1-hop DN->AN vs DN->MOTOR pure-GABA fraction fails side-stratified permutation in MaleCNS (24.05% vs 22.20%, p = 0.4945) and reverses in BANC (24.03% vs 31.24% pure GABA/(ACh+GABA), OR = 0.6964); Brain-entry 1-hop DN+AN->Brain opposite-sign fraction is 37.53% coupled vs 37.63% uncoupled, and unsigned 2-hop DN->B_exc->AN enrichment (5.80x) exceeds DN->B_inh->AN (3.56x).",
        biophysical_root_cause="Ascending corollary gating occurs disynaptically inside VNC premotor interneurons (DN_ACh -> VNC_GABA -> AN: 61.88% vs 43.14% MaleCNS, 67.92% vs 53.86% BANC (SA-excluded, w >= 5)) to prune self-motion load before the 1.8k-axon neck bottleneck; Brain-entry convergence is unsigned topographic co-innervation.",
        forbidden_claim_phrases=("1-hop dn->an selective gaba corollary cancellation", "brain-entry opposite-sign forward-model cancellation"),
        primary_source_url="https://male-cns.janelia.org/download/",
    ),
    FalsifiedHypothesisRecord(
        code="FALS-10-NECK-GLU-MINUS1-CLOSED-LOOP-TRACE",
        short_name="Unconditional Closed-Loop Neck Negative Return Trace Under Uniform Inhibitory Glutamate (Glu = -1)",
        dataset_and_scale="MaleCNS v0.9 & BANC v888 DN-VNC-AN closed-loop operator trace(J_ret @ J_neck) + FlyWire/MaleCNS single-cell receptor expression audit",
        empirical_refutation="Although assigning Glu = -1 yields trace z = -16.16 (MaleCNS) and z = -17.33 (BANC), strict Glu = 0 (GABA-only) control attenuates MaleCNS trace 20.0x to -0.00709 (z = -0.857, p = 0.2747).",
        biophysical_root_cause="Drosophila DN and AN cell types co-express Cl- inhibitory GluClalpha alongside excitatory ionotropic GluRIB/GluRIA (flip_contested / mixed postsynaptic sign), invalidating uniform Glu = -1 matrix trace claims without synapse-resolved receptor mapping.",
        forbidden_claim_phrases=("unconditional closed-loop negative trace z = -16.16 proves global neck damping", "uniform inhibitory glutamate glu=-1 validates closed-loop neck return"),
        primary_source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC12636603/",
    ),
)


def scan_text_for_resurrected_claims(text: str) -> List[Dict[str, str]]:
    """Scan draft text or prompts and return any violations matching falsified claims."""
    lowered = text.lower()
    hits: List[Dict[str, str]] = []
    for rec in FALSIFIED_HYPOTHESES_LEDGER:
        for phrase in rec.forbidden_claim_phrases:
            if phrase.lower() in lowered:
                hits.append({
                    "code": rec.code,
                    "matched_phrase": phrase,
                    "refutation": rec.empirical_refutation,
                })
    return hits
