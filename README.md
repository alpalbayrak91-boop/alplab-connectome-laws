# alplab-connectome-laws (v1.0.0)

Reproducible verification engine, raw open-data C++17/Python pipelines, negative-knowledge falsification guard, and Pure-Init Lean 4 (`--trust=0`) proofs for two companion computational neuroscience studies:

1. **Paper #1 — Three-Phylum Wireless/Bilinear GPCR Shunt & Compartment-Isolated Sleep Write-Protection Algebra**
   - *C. elegans*: Cook et al. (2019) EM + CeNGEN + Randi et al. (*Nature* 2023) live optogenetics (`WT` 24,074 & `unc-31` 9,228 pairs; non-monoaminergic 277-neuron control: +24.4% pure gap-junction unmasking, p = 0.019; 47.2% wired chemical silencing) + Rossi et al. (2025) `RIS` autocrine `DMSR-1` Lie torque vs `DMSR-7` pan-command clamp.
   - *Drosophila melanogaster*: FlyWire v783 (N = 139,248) + MaleCNS v0.9 (N = 211,743) bilateral Central Complex 3-cell sleep write-protection (`ER5 / ER3a_b,c / ExR3 -> EL` + `ER5 -> ExR1`, 58x erasure reduction, 709/1,250 feasible parameter volume vs 0/1,250 for 2-cell, rescuing linear n_Hill = 1.0) + `PFL2 -> LAL` inhibitory disinhibition + GSE116969 `LC10a / LC16` opponent valence flip.
   - *Mus musculus* (V1 Cerebral Cortex): Tasic et al. (*Nature* 2018, GSE115746, N = 14,659) + Gouwens et al. (*Cell* 2020 Patch-seq, DANDI:000020, N = 3,382) + Allen MICrONS v1412 (N = 1,871, 128,468 compartment-mapped 3D synapses): 25.21x global / 38.41x local `VIP -> SST` enrichment (z_ratio = +305.29), multi-transmitter `NE/5-HT/ACh` wake apical learning gate (OSI = 0.7787 vs 0.3976 additive, 2,163x lower dark crosstalk), and NREM dual wireless apical `STC Lamp5 (82.35% apical GABAB) + pyramidal Adora1 -> GIRK2` write-protection (207/225 grid pass vs 0/225 for somatic PV or wired DTC alone).

2. **Paper #2 — Sub-Millisecond Cortical Perisomatic Conduction Geometry, Live 30 kHz Disynaptic Window-Cutting & Two-Photon Calcium Blindness**
   - *Allen MICrONS 3D Skeletons* (N = 14,271, 52,950 multi-synaptic pairs, 363,779 FFI triangles): 55.8 us pure axonal dispersion in `PTC` (vs 117.9 us `DTC`, 93.5 us `EXC`), surviving `<= 75 um` right-censoring, exact `k = 2`, and `axon_fully_extended` controls; internal separation of thick perisomatic `PV`-like `PTC` (67.8 us) vs thin proximal `CCK`-like `PTC` (128.7 us); `+1.28 ms` `PTC` vs `+1.82 ms` `DTC` FFI triangle split.
   - *Two-Photon 30 Hz GCaMP6s Blindness*: 0 / 479 Freedman-Lane & QAP tests survive `q_FDR < 0.10` because `tau_Ca ~ 218 ms` (`acf_tau50 = 151 ms`) attenuates 50 Hz Gamma power by `4,691x`.
   - *Allen Visual Coding Neuropixels* (12 awake mice, 2,018 `VISp` units, 105,511,228 spikes at 30,000 Hz, 11 LFP sessions at 1,250 Hz): confirms `RS -> PTC` (`1.375 ms`) vs `RS -> Sst_opto` (`1.875 ms`, `Delta = +0.500 ms` vs `+0.540 ms` EM prediction, `p = 3.30e-4`) and disynaptic `+1.750 ms` `PV` window-cutting vs `4.063 ms` `Sst` suppression while calibrating the in-vivo single-pair jitter floor (`374-391 us` FWHM) and **refuting** stationary linear Beta-braking/Gamma-rescue during large visual gratings (`4.73x` / `6.39x` `Sst+`-driven 15-34 Hz surge, `q_FDR = 0.000846`; `3/3` `Vip+` optogenetic Gamma elevation).

3. **Transparent Negative-Knowledge Ledger (`falsifications_ledger.py`)**
   - Machine-verifiable registry and CLI scanner (`alplab-connectome-laws --scan-file <draft>`) blocking resurrection of all 8 empirically falsified hypotheses from Waves 1-9.

## Preprint Manuscripts (`papers/`)

- **Paper #1 (`7` pages, two-column LaTeX/PDF):** [`papers/paper1_bilinear_gpcr_sleep_write_protection.pdf`](papers/paper1_bilinear_gpcr_sleep_write_protection.pdf) ([LaTeX source](papers/paper1_bilinear_gpcr_sleep_write_protection.tex)) — *Three-Phylum Bilinear GPCR Shunt and Compartment-Isolated Sleep Write-Protection Algebra Across Connectomes*.
- **Paper #2 (`5` pages, two-column LaTeX/PDF):** [`papers/paper2_cortical_conduction_delay_and_calcium_blindness.pdf`](papers/paper2_cortical_conduction_delay_and_calcium_blindness.pdf) ([LaTeX source](papers/paper2_cortical_conduction_delay_and_calcium_blindness.tex)) — *Sub-Millisecond Perisomatic Conduction Geometry, Disynaptic Window-Cutting, and Two-Photon Calcium Blindness in Mouse Visual Cortex*.

## Status, data and use of AI systems

- **Status:** research code and self-contained preprint manuscripts (`papers/paper1_bilinear_gpcr_sleep_write_protection.{tex,pdf}` and `papers/paper2_cortical_conduction_delay_and_calcium_blindness.{tex,pdf}`). The results summarised above have **not been peer-reviewed**; numbers are reproducible with the commands below, but their interpretation is the authors' and may change.
- **Data:** all analyses use public datasets (FlyWire, MaleCNS, Allen MICrONS, Allen Visual Coding Neuropixels, Allen/GEO transcriptomics, DANDI). They are downloaded by the scripts in `pipelines/` and remain under their original licences; please cite the original data papers. Only small derived tables are stored here.
- **Archive:** `archive_wave1_to_9_modules/` keeps code from earlier exploratory rounds, including hypotheses that were later **falsified** (listed in `falsifications_ledger.py`). It is kept for transparency and is not part of the two studies.
- **Use of AI systems:** the author initiated and directed this project, set its goals and priorities, built and supervised the workflow of AI systems used here (Claude models of Anthropic and Gemini models of Google), decided which results to release, and is responsible for the content. Within that workflow the AI systems contributed substantially to the analyses, to writing and running the code, and to drafting the text.

## Quick Verification (core checks need no external packages)

```bash
PYTHONPATH=src python3 -W error::DeprecationWarning -m unittest discover -s tests -v
PYTHONPATH=src python3 -m alplab_connectome_laws.cli --verify-all
lean --trust=0 -DwarningAsError=true formal/BilinearConnectomeGateSoundness.lean
lean --trust=0 -DwarningAsError=true formal/MicronsDelayClampAndCalciumFilterSoundness.lean
```

Full raw-data C++17 (`1,000`-permutation) and Python reproduction pipelines for FlyWire/MaleCNS, MICrONS 3D/2p, and Allen Neuropixels NWB streaming live under `pipelines/`.
