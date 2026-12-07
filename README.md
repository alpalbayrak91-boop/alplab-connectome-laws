# alplab-connectome-laws (v1.3.0)

Reproducible verification engine, raw open-data C++17/Python pipelines, negative-knowledge falsification guard (`FALS-01`..`FALS-10`), with supporting integer algebraic lemmas checked in Lean 4 (`--trust=0`), for four revised computational neuroscience monographs by **Alp Albayrak** ([ORCID: 0009-0008-9737-4477](https://orcid.org/0009-0008-9737-4477)):

## Revised Monograph Suite (`papers/`)

- **Paper #1 (`9` two-column pages, 4 multi-panel `pgfplots` empirical figures + 4 full-width data tables):** [`papers/paper1_bilinear_gpcr_sleep_write_protection.pdf`](papers/paper1_bilinear_gpcr_sleep_write_protection.pdf) ([LaTeX source](papers/paper1_bilinear_gpcr_sleep_write_protection.tex)) — *Compartment-Isolated Sleep Write-Protection via Bilinear Neuromodulatory Shunting: Empirical Verification Across C. elegans, Four Drosophila Whole-Brain/CNS Connectomes, and Human-Mouse Neocortex*.
- **Paper #2 (`6` two-column pages, 3 multi-panel `pgfplots` empirical figures + 3 full-width data tables):** [`papers/paper2_cortical_conduction_delay_and_calcium_blindness.pdf`](papers/paper2_cortical_conduction_delay_and_calcium_blindness.pdf) ([LaTeX source](papers/paper2_cortical_conduction_delay_and_calcium_blindness.tex)) — *Sub-Millisecond Cortical Conduction Geometry, 30 kHz Spike-Sorting Refractory Censorship, and Two-Photon Calcium Low-Pass Annihilation Across MICrONS 3D EM and Live Neuropixels V1*.
- **Paper #3 (`5` two-column pages, 2 multi-panel `pgfplots` empirical figures + 2 full-width data tables):** [`papers/paper3_allometric_inductive_resonance_patchseq.pdf`](papers/paper3_allometric_inductive_resonance_patchseq.pdf) ([LaTeX source](papers/paper3_allometric_inductive_resonance_patchseq.tex)) — *Allometric Inductive-Capacitive Ion-Channel Compensation, Layer-5 Subclass-Mixture Simpson Resolution, and Donor-Clustered 34 C Resonance Invariance Across Mouse, Macaque, and Human Patch-seq*.
- **Paper #4 (`4` two-column pages, 1 multi-panel `pgfplots` empirical figure + 2 full-width data tables):** [`papers/paper4_neck_bottleneck_corollary_gate.pdf`](papers/paper4_neck_bottleneck_corollary_gate.pdf) ([LaTeX source](papers/paper4_neck_bottleneck_corollary_gate.tex)) — *Sensorimotor Neck-Bottleneck Rank Asymmetry and Source-Level VNC GABAergic Corollary Gating Across Male and Female Whole-CNS Drosophila Connectomes*.

## Core Empirical Findings & Visual Overviews

### 1. Three-Phylum Bilinear GPCR Shunt & Compartment-Isolated Sleep Write-Protection (`Paper #1`)

![Paper 1 Empirical Overview](papers/figures/fig1_three_phylum_bilinear_sleep_gate.png)

- **C. elegans Zero-Mutation Acute & Multi-Threshold Proof:** Chronic `unc-31` dense-core-vesicle loss unmasks pure electrical gap-junction coupling across all four `CeNGEN` thresholds (`+29.49%` to `+53.65%` ultra-pure zero-monoamine, `p = 0.0145`) and full-head adult EM (`Witvliet Adult 8` `+60.90%`, `p = 0.0045`). Crucially, in zero-mutation wild-type freely foraging NeuroPAL animals (Dag et al., *Cell* 2023, `N = 8`), acute endogenous drops in `NSM` serotonin unmask metabotropic `ser-4+` (Gi/o GPCR) pure gap-junction pairs by **`+48.96%` (`n = 483`, `z = +6.891`, `p <= 1/2001` (2,000 permutations))** while leaving ionotropic `mod-1+ / ser-4-` (Cl-) pairs unchanged (`p = 0.1624`).
- **Drosophila Four-Connectome Replication & Plitt et al. (Nov 2026) 4-Hour Sleep Simulation:** Replicated across `FlyWire v783` (F), `MaleCNS v0.9` (M), `Hemibrain v1.2.1` (F), and `BANC v888` (F): `ER5 -> EL` (`18.67x`, `12.79x`, `7.09x`, `87.50x`), subtype-specific `ER3a_b -> EL` (`23.63x` in `MaleCNS`), `ExR3 -> EL` (`12.08x`, `5.88x`, `4.63x`), and `PFL2 -> 6-LAL` inhibitory motor clamp (`2.34x`, `2.74x`, `3.28x`). Over `4 h` (`14,400 s`) of `3.5 Hz` spontaneous sleep under the Plitt et al. (Nov 2026) two-factor presynaptic `ER x EL` rule, ungated sleep erases `89.34%` of the compass map (`10.66%` retained) and ionotropic `Rdl`-only drifts to `71.20%`, whereas the 4-motif bilinear gate preserves **`98.29%` (`FlyWire`), `98.60%` (`MaleCNS`), and `96.85%` (`BANC`)** fidelity, contrasting with the Mushroom Body's compartment-diagonal consolidation architecture (`APL -> DAN` `0.06x`).
- **Human Neocortex (`758,965` Nuclei: `SEA-AD MTG` + `Allen M1`) vs Mouse `Allen ABC` & Wake/NREM/REM Calibration:** `46`-gene x `11`-subclass neuromodulatory ortholog matrix correlates at **`r = 0.8332` (`p = 4.72e-108`)** in MTG (`r = 0.7619` in M1), conserving `LAMP5` `GABBR2/KCNJ3`, `SST CHODL` `CHRM2`, and pyramidal `ADORA1/KCNJ6` while exposing human `VIP HTR3A` collapse (`4.32 -> 0.08` in MTG / `0.00` in M1, while `ADRA1B = 5.60` and `HTR2C = 3.13` remain conserved and `VIPR2` expands `0.10 -> 1.73`) and human `L2/3 IT HCN1` expansion (`6.36 -> 8.57`). Calibrated `MICrONS v1412` 3D two-compartment simulations prove NREM apical clamping below `-42 mV` (`0.0%` time above NMDA gate) and deduce why REM requires the `CMT -> VIP + PV` thalamic bridge (Aime et al., *Science* 2022) to unlock dendritic plasticity while silencing `L5 ET` motor output (`0.00 Hz`).

### 2. Sub-Millisecond 3D Cortical Conduction Geometry, 30 kHz Censorship & 2p Calcium Blindness (`Paper #2`)

![Paper 2 Empirical Overview](papers/figures/fig2_microns_3d_delay_and_neuropixels.png)

- **Presynaptic-Cell-Collapsed & Laminar 3D Synchronization (`451,923` Synapses, `52,950` Pairs, `1,051` Presynaptic Cells):** Collapsing to one median per unique presynaptic neuron eliminates pseudoreplication: `PTC` (`n = 85` cells: `53.10 us` axonal / `77.51 us` total) vs `DTC` (`n = 62` cells: `117.27 / 159.85 us`, **`p = 8.04e-17`** axonal, `p = 1.65e-14` total) vs `EXC` (`n = 904` cells: `81.59 / 117.54 us`, `p = 3.20e-6`), holding across `L2/3 IT`, `L4`, `L5 IT`, `L5 ET`, and `L6` (`p <= 2.73e-25`) and tightening to `30.14 us` axonal (`16.07 us` ascending counter-current) across `273` empirical chandelier (`ChC -> AIS`) cartridges (Schneider-Mizell et al., *eLife* 2021).
- **`363,779` Physical FFI Triangles & Campagnola-2022 STP Delay Resolvent:** Myelin-calibrated `PTC` FFI triangles enforce a `+1.281 ms` coincidence gate vs `+1.820 ms` for `DTC` (`Delta = +0.540 ms`), and exact delay-resolvent phase selectivity survives short-term depression/facilitation (`1,000`-perm `z = +3.68` at `20 Hz` Beta, `z = -4.32` at `52 Hz` Gamma, `p <= 1/1001` (1,000 permutations)).
- **Two-Photon `GCaMP6s` Blindness & Live `30 kHz` Neuropixels V1 Verification:** `30 Hz` `GCaMP6s` attenuates `50 Hz` power by `4,691.43x` (`0/479` FDR hits, `FALS-07`), and naive 2p structural correlations collapse under degree+distance+subclass `Null-4` (`z = -20.65 -> -1.79`, `p = 0.073` NS, `FALS-01`). Live `30 kHz` Neuropixels (`8` mice, `4,884` units) confirms the `+1.75 ms` disynaptic FFI trough (`+2.48 ms` human L2/3), reveals a `3.21x` `+-0.75 ms` spike-sorting refractory censorship bias against `FS` inhibition, and separates grating-evoked active `Sst+` Beta resonance (`6.39x` PPC surge, `q_FDR = 8.46e-4`, `FALS-08`) from natural-movie subcortical `LGd` `50-65 Hz` narrowband Gamma suppression (`-30.3%`, `q_FDR = 8.46e-4`).

### 3. Allometric Ion-Channel Compensation & Layer-5 Subclass-Mixture Simpson Resolution (`Paper #3`)

![Paper 3 Empirical Overview](papers/figures/fig3_patchseq_l5_simpson_and_resonance.png)

- **Layer-5 Subclass-Mixture Simpson's Paradox (`Allen Jan 2026` Area-Matched `34 C` `TemL/TEa` + `Kalmbach 2021`):** Human temporal L5 is **`92.95% L5 IT`** (`224/241`; `95.58%` in `Kalmbach 2021`, `108/113`) vs `48.75% L5 IT` in macaque `TemL` (`39/80`). Unstratified L5 pooling creates an apparent human `R_in` excess (`172.48 MOhm` human > `91.87 MOhm` macaque, donor-clustered CR1 `p = 2.32e-10`), whereas stratifying to true `L5 ET` **reverses the sign** (`36.49 MOhm` human < `47.90 MOhm` macaque < `122.01 MOhm` mouse, CR1 `p = 4.04e-8`), equalizes primate sag (`0.246 vs 0.289`, `p = 0.340`), and locks `34 C` `L5 ET` chirp resonance at **`3.901 Hz` (human) vs `3.215 Hz` (macaque, `p = 0.236`) vs `3.815 Hz` (mouse, `p = 0.939`)**. Joint multivariable CR1 regression across all `250` primate L5 neurons (`92` donors) confirms that `L5 IT` mixture weight mediates **`59.92%`** of the unadjusted `+80.61 MOhm` gap (`Species x Subclass` interaction `+0.887 octaves`, `CR1 p = 0.00173`) and completely abolishes the apparent blind human `f_res` deficit (`-0.85 Hz` [`p = 0.0038`] -> `-0.20 Hz` [`p = 0.411` NS]).
- **Donor-Clustered Octave TOST Invariance & Two-Tier Spike Kinetics:** Across `54` human and `72` mouse donors in `Berg 2021` `L2/3 IT`, passive `tau_m` doubles (`23.22 vs 11.59 ms`, CR1 `p = 4.75e-30`) while AP half-width stays `+-0.25`-octave invariant (`1.016 vs 0.956 ms`, donor-clustered TOST `p = 5.90e-9`), and primate `L5 IT` `UDR` is conserved across human and macaque (`3.432 vs 3.574`, `+-0.25`-octave TOST `p = 0.0117`) below mouse (`4.881`, CR1 `p = 1.17e-41`), reversing sign relative to within-human depth (`+0.134 / 100 um`, CR1 `p = 8.20e-23`).

### 4. Whole-CNS Sensorimotor Neck-Bottleneck Rank Asymmetry & Source-Level VNC GABA Gate (`Paper #4`)

![Paper 4 Empirical Overview](papers/figures/fig4_whole_cns_neck_rank_and_gaba_gate.png)

- **Equal-Dimension (`k = 800`) Spectral Rank Asymmetry (`MaleCNS v0.9` & `BANC v888`, `SA` Excluded):** Restricting both pure `AN` and `MOTOR` targets to identical `800 x N_DN` dimensions confirms **`3.387x` (`106.69 vs 31.53` at `w >= 5`) and `3.021x` (`79.28 vs 26.25` at `w >= 10`)** higher effective rank in ascending feedback than motor actuation in `MaleCNS` (`1.991x` [`73.48 vs 37.11`] in `BANC` at `w >= 5`; full operator `4.425x` and `2.07-3.11x`).
- **2-Hop VNC GABAergic Source-Level Pruning & Transparent Falsifications (`FALS-09`, `FALS-10`):** Direct 1-hop `DN -> AN` GABA enrichment (`24.05% vs 22.20%`, `p = 0.495`, `FALS-09`) and `Glu = 0` closed-loop trace negativity (`z = -0.86`, `p = 0.275`, `FALS-10`) fail; instead, cholinergic commands (`DN_ACh -> VNC_INT -> target`) route preferentially via GABAergic VNC interneurons onto pure `AN`s over `MOTOR` pools across both sexes and thresholds (`61.88% vs 43.14%`, `p <= 1/1001` (1,000 permutations) in `MaleCNS`; `67.92% vs 53.86%`, `p <= 2/1001` (1,000 permutations) in `BANC`).

## Status, Data, and Use of AI Systems

- **Status:** Research code, supporting integer algebraic lemmas checked in Lean 4 (`--trust=0`; integer algebraic identities/inequalities only — empirical findings are evaluated by the Python/C++ statistical pipelines), and four self-contained revised preprint monographs (`papers/paper1_*.{tex,pdf}` through `papers/paper4_*.{tex,pdf}`). These preprints have **not yet undergone external journal peer review**; every reported statistic is reproducible via the pipelines in `pipelines/` and unit tests in `tests/`.
- **Data:** All analyses use public open-science datasets (`WormNeuroAtlas`, `CeNGEN`, `Dag 2023` & `Atanas 2023` Zenodo NeuroPAL, `FlyWire v783`, `MaleCNS v0.9`, `Hemibrain v1.2.1`, `BANC v888`, `Allen SEA-AD MTG`, `Allen Human M1`, `Allen ABC`, `MICrONS v1412`, `Schneider-Mizell eLife 2021`, `Allen Visual Coding Neuropixels`, `Allen 2026 Excitatory Patch-seq`, `Berg 2021`, `Kalmbach 2021`, `Scala 2020`), remaining under their original licenses.
- **Use of AI Systems:** Alp Albayrak initiated and directed this research program, required major multi-dataset biological and statistical expansions, and holds responsibility for the released work. Multi-agent AI workflows (Google Gemini and Anthropic Claude models, audited under independent producer-vs-prosecutor separation) contributed to pipeline engineering, statistical hardening, checking of integer algebraic lemmas in Lean 4, and manuscript drafting.

## Priority / Novelty Audit & Claim-to-Script Provenance

- Full prior-art demarcation (`Dallmann et al. 2025`, `MANC/BANC` [`Cheong 2024/2026`, `Sturner 2025`, `Berg 2026`, `Bates 2026`], `Beaulieu-Laroche 2021`, `Kalmbach 2021`, `Dalley 2026`, `Randi/Dag 2023`, `Plitt 2026`, `MICrONS 2025`, `Campagnola 2022`) and the 37-row `Claim -> Data -> Script -> Output JSON Key -> Figure/Table` provenance matrix: [`docs/PROVENANCE_AND_NOVELTY_AUDIT.md`](docs/PROVENANCE_AND_NOVELTY_AUDIT.md).
- Ready-to-submit bioRxiv metadata, subject classifications, disclosures, and cover letters for Papers #1-#4: [`docs/BIORXIV_SUBMISSION_AND_COVER_LETTERS.md`](docs/BIORXIV_SUBMISSION_AND_COVER_LETTERS.md).

## Quick Verification

```bash
make test
make verify-lean
# Full raw-data verification / download & recomputation:
make check-full-data
# make reproduce-full
PYTHONPATH=src python3 -W error::DeprecationWarning -m unittest discover -s tests -v
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 -m alplab_connectome_laws.cli --verify-all
lean --trust=0 -DwarningAsError=true formal/BilinearConnectomeGateSoundness.lean
lean --trust=0 -DwarningAsError=true formal/MicronsDelayClampAndCalciumFilterSoundness.lean
lean --trust=0 -DwarningAsError=true formal/InductiveAllometricResonanceAndBottleneckSoundness.lean
```
