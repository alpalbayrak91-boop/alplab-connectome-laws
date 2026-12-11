# Consolidated 5-Paper Portfolio: Zenodo Version-Upgrade DOIs & bioRxiv Submission Metadata (v3.0.0)

Author: **Alp Albayrak** (Independent Researcher, Istanbul, Turkiye; ORCID: `https://orcid.org/0009-0008-9737-4477`)
Repository: `https://github.com/alpalbayrak91-boop/alplab-connectome-laws` (`v3.0.0`)

## Live Published Zenodo Records

1. **Paper #1 (`2026-12-10`):** `https://zenodo.org/records/25047107` — **`DOI: 10.5281/zenodo.25047107`**
   - **Title:** *ER5 ring neurons contact EL neurons far more strongly than EPG compass neurons: a controlled comparison across four Drosophila connectomes*
   - **Canonical PDF & Source:** `papers/paper1_v3/paper1_v3.pdf`, `papers/paper1_v3/paper1_v3.tex`, `pipelines/paper1_controls_v3/analyze.py`
2. **Paper #2 (`2026-12-10`):** `https://zenodo.org/records/25047234` — **`DOI: 10.5281/zenodo.25047234`**
   - **Title:** *Axonal path-length dispersion among sibling synapses of cortical interneurons follows their spatial spread, not the presynaptic cell class: a controlled analysis of the MICrONS volume*
   - **Canonical PDF & Source:** `papers/paper2_v3/paper2_v3.pdf`, `papers/paper2_v3/paper2_v3.tex`, `pipelines/paper2_controls_v3/controls.py`
3. **Paper #3 (`2026-12-08`):** `https://zenodo.org/records/24984722` — **`DOI: 10.5281/zenodo.24984722`**
   - **Title:** *Subclass composition and within-subclass differences in layer-5 input resistance across human, macaque and mouse cortex*
   - **Canonical PDF & Source:** `papers/paper3_v3/layer5_patchseq.pdf`, `papers/paper3_v3/layer5_patchseq.tex`, `papers/paper3_v3/verify_patchseq.py`
4. **Paper #4 (`2026-12-08`):** `https://zenodo.org/records/24954412` — **`DOI: 10.5281/zenodo.24954412`**
   - **Title:** *Descending cholinergic pathways reach ascending neurons through disproportionately GABAergic interneurons: a controlled analysis of two whole-CNS Drosophila connectomes*
   - **Canonical PDF & Source:** `papers/paper4_v2/paper4_v2.pdf`, `papers/paper4_v2/paper4_v2.tex`, `pipelines/neck_controls_claude/controls.py`

## Universal Disclosures Included Across All Four Published Preprints

- **Subject Area:** Neuroscience
- **Competing Interests:** None declared.
- **Peer-Review Status:** Preprints checked by independent reproducibility scripts and automated unit tests, not yet reviewed by human journal referees.
- **AI Disclosure:** Alp Albayrak initiated and directed the work, mandated independent control re-analyses, decided which results to release, and takes full responsibility for the content; AI systems (Claude, Gemini, Codex) contributed substantially to analysis, implementation, verification, and text.

## Companion Follow-Up Preprint Quintet (`Papers #5-#9`, `v1.0` Release Packages & Editor Cover Letters)

5. **Paper #5 (`v1.0`, Companion to `DOI: 10.5281/zenodo.25047234`):**
   - **Title:** *Sibling-synapse cable-length dispersion follows 3D spatial spread across a whole insect brain, with commissural polarity inversion of pre-plus-post neurite paths*
   - **Package & Independent Verifier:** `papers/paper5_v1/paper5_v1.pdf`, `papers/paper5_v1/verify_paper5.py` (`39/39` checks, `0` discrepancies), `papers/paper5_v1/zenodo_metadata.json`
   - **Cover Letter Summary:** Extends our published *MICrONS* cortical interneuron audit (`10.5281/zenodo.25047234`) to a complete invertebrate brain (`3,066` neurons, `334,472` unique polyadic T-bars in larval *Drosophila*, Winding et al. 2023) where synapses sit directly on traced treenodes without skeleton-snapping error. Pre-registered Holm-Bonferroni (`m = 5`) tests confirm isometric 3D spatial-spread scaling (`beta = 1.020`, `97.6%` collapse of `16`-class variance), `+-10%` TOST equivalence within both axonal and dendritic arbors, a physical commissural sign inversion of pre-plus-post neurite covariance (`+0.129` ipsilateral vs `-0.140` contralateral, `t = -20.14`), and bilateral homolog stereotypy (`Spearman rho = 0.523` across `507` pairs).

6. **Paper #6 (`v1.0`, Companion to `DOI: 10.5281/zenodo.25047107`):**
   - **Title:** *Two-stage 3D resolution of ER5 to EL versus EPG connectivity in the Drosophila ellipsoid body: radial-shell overlap, local synaptic conversion and EM membrane contact area*
   - **Package & Independent Verifier:** `papers/paper6_v1/paper6_v1.pdf`, `papers/paper6_v1/verify_paper6.py` (`35/35` checks, `0` discrepancies), `papers/paper6_v1/zenodo_metadata.json`
   - **Cover Letter Summary:** Directly resolves Limitations #3 (synapse count vs physical contact area) and #5 (single-compartment EB null vs micrometre-scale 3D axon-dendrite overlap) of our four-connectome ellipsoid-body preprint (`10.5281/zenodo.25047107`). Across `Hemibrain v1.2` (`768,671` 3D EB points plus uncropped physical EM membrane apposition) and `FlyWire m783` (`302,543` 3D EB links and `3.61M` skeleton segments), `ER5 -> EL` shows an `8.77x` physical membrane-contact preference (`AUC = 1.00`, `2.33x` contact voxels/synapse) and factorizes cleanly into `6.58x` radial-shell 3D cable exposure times `1.63x` local synaptic conversion per `um^2` of 3D overlap (`Spearman rho = 0.855` across `11` ring classes).

7. **Paper #7 (`v1.0`, Companion to `DOI: 10.5281/zenodo.24954412`):**
   - **Title:** *Somatodendritic locus, ground-truth neurotransmitter verification, developmental hemilineage independence and three-hop disinhibitory cancellation of descending-to-ascending gating across the Drosophila neck connective*
   - **Package & Independent Verifier:** `papers/paper7_v1/paper7_v1.pdf`, `papers/paper7_v1/verify_paper7.py` (`39/39` checks + `2/2` CIs, `0` discrepancies), `papers/paper7_v1/zenodo_metadata.json`
   - **Cover Letter Summary:** Resolves all five explicit limitations of our neck-connective preprint (`10.5281/zenodo.24954412`) using compartment-split `MaleCNS v0.9` (`211,743` nodes) and female `BANC v888` (`188,508` nodes) releases. Demonstrates that `VNC_INT_GABA -> AN` inhibition is `91.6%/91.4%` somatodendritic (`+8.76%/+7.09%` pure axo-dendritic descending excess, surviving `TH = 10` in both sexes) rather than constitutive `98.4%-99.5%` sensory axo-axonic presynaptic inhibition, holds across experimentally verified ground-truth NT relays (`+8.40%/+6.90%`), `29/28` neuroblast hemilineage clades (`+6.60%/+5.67%`), and `398` male-female homologous `AN` types (`Spearman rho = 0.729`), and cancels at three hops via `28.1%/32.4%` `GABA -> GABA` disinhibition (`+7.94% -> -1.24%` and `+6.12% -> -0.88%`).

8. **Paper #8 (`v1.0`, Companion to `DOI: 10.5281/zenodo.24984722`):**
   - **Title:** *Same-cell 3D morphology, electrotonic capacitance visibility, vibratome cut-depth truncation and recording-temperature calibration across mammalian cortical Patch-seq cohorts*
   - **Package & Independent Verifier:** `papers/paper8_v1/paper8_v1.pdf`, `papers/paper8_v1/verify_paper8.py` (`36/36` checks, `0` discrepancies), `papers/paper8_v1/zenodo_metadata.json`
   - **Cover Letter Summary:** Resolves the biophysical and acute-slice protocol questions of our Layer-5 Patch-seq preprint (`10.5281/zenodo.24984722`) across Dalley et al. (2026), Berg et al. (2021), and Scala et al. (2021) without redistributing donor-level tables. Quantifies vibratome cut-depth dendritic truncation (`+0.701` octaves `A_3D` and `-0.777` octaves `R_in` per `+100 um`), sub-isopotential 3D cable scaling (`beta = -0.846`, perisomatic `-0.474` vs apical `-0.365`), a `3.00x` human-over-mouse jump in effective specific membrane resistance `R_m,eff` in `L2/3 IT` (`16.25 vs 5.41 kOhm*cm^2`) paired with conserved primate `L5 IT` `R_m,eff` (`30.47 vs 28.19 kOhm*cm^2`, `p = 0.914`; `A_3D + Z_cut`-adjusted `+0.006` octaves, `p = 0.974`), independent HCN sag conductance (`R^2 = 0.754`), and `34 C vs 25 C` thermal shifts (`UDR` `0.66x`, `R_in` `0.69x`, thermally invariant `C_app` `p = 0.117`).

9. **Paper #9 (`v1.0`, Mammalian Cortical Companion to `DOI: 10.5281/zenodo.25047234`):**
   - **Title:** *Calibre-weighted axonal delay, lowest-common-ancestor trunk cancellation, and postsynaptic dendritic geodesics among sibling synapses of a cortical column*
   - **Package & Independent Verifier:** `papers/paper9_v1/paper9_v1.pdf`, `papers/paper9_v1/verify_paper9.py` (`79/79` HLD+QR checks, `0` discrepancies), `formal/Paper9LcaTrunkAndGeodesicSoundness.lean`, `papers/paper9_v1/zenodo_metadata.json`
   - **Cover Letter Summary:** Resolves mammalian cortical Limitations #2, #6, #7, #9 and the concluding within-axon timing test of our published *MICrONS* preprint (`10.5281/zenodo.25047234`) across all `1,350` proofread `1 um` SWC skeletons with electron-microscopic cylinder radii and `75,909` dual-snapped inhibitory synapses (`15,207` multi-synapse connections) in the V1 cortical column (Schneider-Mizell et al. 2025, Zenodo `16905603`). Pre-registered Holm-Bonferroni (`m = 5`) tests show a `98.1%` collapse of four-class variance in calibre-weighted arrival-time dispersion onto 3D Euclidean spread (`beta = 0.767`; automated `DTC/PTC` `2.23x -> 1.07x`; manual `MC/BC` `2.27x -> 1.06x`, `p = 0.050`), `+-10%` within-axon sibling/non-sibling timing equivalence across `144` interneurons (`0.972`, cell median `0.998`; `+5.2 nm` radius difference across `111,772` asymmetric post-LCA pairs), exact lowest-common-ancestor cancellation of `41.5%` shared proximal trunk preserving `+-15%` equivalence under `4x` trunk myelination plus `30 us` branch-point delays (`1.087x`), `6.1x` dominance of 3D extracellular spread over exact postsynaptic dendritic tree geodesic distance (`0.679 vs 0.112`, `t = 10.62`), and positive `k >= 4` mammalian pre-plus-post loop covariance (`+0.140` across `6,304` connections).

## Consolidated `v3.0.0` Final Release Packages (4 Major Zenodo Version Upgrades + 1 Standalone New Preprint)

Following our skeptical anti-salami-slicing editorial audit, `paper6_v1`, `paper7_v1`, `paper8_v1`, and `paper9_v1` have been merged directly into unified major version upgrades of the four live Zenodo records above, while `paper5_v2` stands as the single new cross-phylum preprint (`97/97` verified files, `270/270` zero-shared-code checks, `0` discrepancies; staged in `/var/tmp/alplab_zenodo_v3_consolidated_stage/` for Opus independent publication review):

1. **Paper #1 `v4.0` (`isNewVersionOf` `10.5281/zenodo.25047107`, merging `paper1_v3` + `paper6_v1`):**
   - **Title:** *ER5 ring neurons contact EL neurons far more strongly than EPG compass neurons across four Drosophila connectomes: radial-shell overlap, local synaptic conversion and membrane contact area*
   - **Bundle & Verifier:** [`papers/paper1_v4/paper1_v4.pdf`](../papers/paper1_v4/paper1_v4.pdf) (`13` pp, SHA-256 `b92198b803d5a58f1bc3f669d2c1eaa9e26430c19ab486a613b2383dc75f1fb5`), [`papers/paper1_v4/verify_paper1_v4.py`](../papers/paper1_v4/verify_paper1_v4.py) (`51/51` checks, `0` discrepancies), [`papers/paper1_v4/zenodo_metadata.json`](../papers/paper1_v4/zenodo_metadata.json)
2. **Paper #2 `v4.0` (`isNewVersionOf` `10.5281/zenodo.25047234`, merging `paper2_v3` + `paper9_v1`):**
   - **Title:** *Spatial spread governs sibling-synapse path-length and calibre-weighted conduction-delay dispersion in cortical interneurons: MICrONS volume and V1 column analysis*
   - **Bundle & Verifier:** [`papers/paper2_v4/paper2_v4.pdf`](../papers/paper2_v4/paper2_v4.pdf) (`10` pp, SHA-256 `9ae95be37ffd7dddff2956141b832131aa23b5974f84cb320ed4dccfd7488334`), [`papers/paper2_v4/verify_paper2_v4.py`](../papers/paper2_v4/verify_paper2_v4.py) (`87/87` checks, `0` discrepancies), [`papers/paper2_v4/zenodo_metadata.json`](../papers/paper2_v4/zenodo_metadata.json)
3. **Paper #3 `v4.0` (`isNewVersionOf` `10.5281/zenodo.24984722`, merging `paper3_v3` + `paper8_v1`):**
   - **Title:** *Subclass composition, 3D dendritic surface area, vibratome cut-depth truncation and temperature calibration of cortical input resistance across human, macaque and mouse Patch-seq cohorts*
   - **Bundle & Verifier:** [`papers/paper3_v4/paper3_v4.pdf`](../papers/paper3_v4/paper3_v4.pdf) (`9` pp, SHA-256 `41b087d649760438283301b8738b40751a60831d399ae603c3b8293862f83295`), [`papers/paper3_v4/verify_paper3_v4.py`](../papers/paper3_v4/verify_paper3_v4.py) (`50/50` checks, `0` discrepancies), [`papers/paper3_v4/zenodo_metadata.json`](../papers/paper3_v4/zenodo_metadata.json)
4. **Paper #4 `v3.0` (`isNewVersionOf` `10.5281/zenodo.24954412`, merging `paper4_v2` + `paper7_v1`):**
   - **Title:** *Descending cholinergic pathways reach ascending neurons through somatodendritic GABAergic relays that cancel at three hops across two whole-CNS Drosophila connectomes*
   - **Bundle & Verifier:** [`papers/paper4_v3/paper4_v3.pdf`](../papers/paper4_v3/paper4_v3.pdf) (`9` pp, SHA-256 `0aeda867001f857a922b5d53be9835dfdcda18754dd8acd15f7dbabb3427e250`), [`papers/paper4_v3/verify_paper4_v3.py`](../papers/paper4_v3/verify_paper4_v3.py) (`43/43` checks + `2/2` CIs, `0` discrepancies), [`papers/paper4_v3/zenodo_metadata.json`](../papers/paper4_v3/zenodo_metadata.json)
5. **Paper #5 `v2.0` (`continues` `10.5281/zenodo.25047234`, standalone cross-phylum whole-brain preprint under `CC BY-SA 4.0`):**
   - **Title:** *Sibling-synapse cable-length dispersion follows 3D spatial spread across a whole larval Drosophila brain, with commissural inversion of pre-plus-post neurite paths*
   - **Bundle & Verifier:** [`papers/paper5_v2/paper5_v2.pdf`](../papers/paper5_v2/paper5_v2.pdf) (`8` pp, SHA-256 `900839cde9a07a606000df1fe78d18b7b3a687951b62c792cd6920095a7c35f9`), [`papers/paper5_v2/verify_paper5_v2.py`](../papers/paper5_v2/verify_paper5_v2.py) (`39/39` checks, `0` discrepancies), [`papers/paper5_v2/zenodo_metadata.json`](../papers/paper5_v2/zenodo_metadata.json)
