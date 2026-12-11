# Referee report and editorial changes: Paper 4, version 3

Reviewer/editor: Claude (AI referee acting for the coordinating session), 11 December 2026.
Manuscript: `papers/paper4_v3/paper4_v3.tex` (merge of version 2 with the compartment / transmitter-label / hemilineage /
matched-type / three-hop follow-up draft).

## Verdict

**Publish after the edits made here.** The numbers of the follow-up analyses are computed correctly: an independent
re-implementation reproduces every one of them exactly. The draft as received was not publishable. Its title, abstract,
discussion and figures turned robustness checks into new claims ("somatodendritic relays", "sex-conserved",
"lineage-independent", "disinhibition cancels the excess", "experimentally verified ground truth", "100% axo-axonic
proprioceptor inhibition"), and it dropped the main caveat of version 2 (the BANC result is weak at a stricter synapse
threshold) from the abstract. Several of those claims were artefacts of labelling conventions or of comparing different
quantities. After the edits, the paper is version 2 plus a set of honest checks. The checks mostly support the version-2
result and locate it in dendritic input to ANs. They do not remove the BANC threshold sensitivity, and the text says so.

One item must be settled before publishing (see "Decisions for the coordinating session").

## Issues found

| # | Severity | Issue | Resolution |
|---|---|---|---|
| 1 | major | Title changed to "...somatodendritic relays". The relays are not somatodendritic; the analysis labels the *target* compartment. Insect "dendrite" compartments are not somatodendritic in the vertebrate sense. | Version-2 title restored. |
| 2 | major | Abstract and discussion omitted the version-2 caveat that the BANC AN>MN excess test is not significant at threshold 10 (p = 0.145). In its place they gave a one-sample result (+4.07, p = 9.1e-4). | Caveat restored in the abstract, Section 4.5 and the Discussion. I added the two-sample AN>MN tests on dendritic input at threshold 10: MaleCNS p = 1.8e-6; BANC p = 0.0044 (v3 synapses) and p = 0.018 (v2 synapses). The text reports these as only nominally significant. |
| 3 | major | The table row "Unsplit AN baseline" was not the unsplit analysis. The BANC compartment tables come from the newer **v3 synapse set** (size >= 10 voxels). Version 2 and the BANC paper use the v2 set (pooled AN share 0.654 vs 0.679). This was not disclosed. | Row relabelled "AN, all compartments" and the difference disclosed. I downloaded the BANC split v2 table (848 MB, Dataverse file 13992835) and repeated the BANC analyses on it. Summed over compartments, it equals the v2 unsplit edge list exactly (2,316,345 pairs, 8,674,773 synapses, identical input totals). It reproduces every version-2 BANC number, including threshold-10 p = 0.14506. On v2 synapses the dendritic excess is +7.97 (370 types). At threshold 10 it is +3.51 (p = 0.014; AN>MN p = 0.018). |
| 4 | major | "Experimentally verified ground-truth neurotransmitter" relays. For VNC interneurons these labels are hemilineage-level assignments: 100% (MaleCNS) and 99.99% (BANC) of labelled interneurons carry their hemilineage's majority label. They are the classifiers' training labels. They equal the prediction for 100.0% (MaleCNS) and 99.0% (BANC) of labelled interneurons. | Renamed "lineage-assigned labels". The text now says the check only shows that the 1,767 / 1,801 predicted GABA/ACh interneurons without a label do not create the excess. It is not an experimental validation. |
| 5 | major | "VNC proprioceptor axons receive 98.4-99.5% constitutive axo-axonic GABAergic input with zero descending excess", and "100.0% (129,752/129,752) axo-axonic". In BANC this holds **by construction**: the Dataverse documentation states that afferent synapses are forced to "axon" and efferent synapses to "dendrite". In MaleCNS, 76% of the same synapses onto sensory neurons are labelled *dendritic*, which the draft did not report. The "zero excess" is a ceiling effect (baseline 98-99.5%). | Claims removed. The Data section explains the conventions, and compartment results are interpreted for ANs only. |
| 6 | major | Three-hop "disinhibition cancels the excess ... confining descending gating to disynaptic relays". The paired test (p = 1e-23) compared two different quantities: the two-hop GABA-share excess and the three-hop odd-GABA-share excess. That excess rests on a sign-multiplication model applied to predicted transmitters. The MaleCNS MN sign-model excess (+1.31, p = 0.001) was not discussed. | Condensed to one paragraph and one table. It now reports the like-for-like quantity, the last-relay GABA excess (+1.82 / +1.12 for AN; -0.02 / +1.00 for MN), and the sign model, labelled as a model. Attenuation test and Fig. 6 removed. |
| 7 | major | "398 one-to-one male-female homologous AN cell types ... sex-conserved (rho = 0.729)". The matching is not one-to-one: 130 BANC AN types are annotated with more than one MaleCNS type. The share correlation mostly reflects the baseline (rho baseline = 0.82 > share 0.73 > excess 0.66). The datasets differ in reconstruction as well as in sex. | Reframed: the type-level *excess* correlates (rho = 0.66, CI 0.58-0.72). This shows reproducibility across datasets, not conservation between the sexes. |
| 8 | major | Holm-Bonferroni "m = 5 family" and Stouffer-combined p-values such as 5.6e-34, computed over cell types that are not independent. | Removed. The text reports per-dataset uncorrected p-values (2 significant figures) and states that the checks concern one effect. |
| 9 | moderate | "Dendritic excess exceeds axonal excess by 2.7-3.1-fold". The two compartments have very different baselines (56-61% vs 73-80% GABA), so a ratio is not meaningful. | Reported in points, with the baseline caveat. |
| 10 | moderate | Introduction: "direct monosynaptic DN->AN contacts are sparse" (attributed to Stuerner et al.). In both datasets DNs supply about 11% of all AN input synapses directly, against 42-43% from VNC interneurons (my count). | Replaced by these measured fractions. |
| 11 | moderate | Dallmann et al. paraphrase ("descending commands recruit 9A interneurons") was stronger than the abstract of that paper supports. | Rephrased to match the paper's abstract (checked via Europe PMC). |
| 12 | moderate | "MaleCNS v0.9 (211,743 neurons)", "BANC (188,508 neurons)". These are table rows, including glia and non-neuronal segments. | Removed. |
| 13 | moderate | Hemilineage CR1 statistics reported t30 / t41 next to "29 / 28 clades". The CR1 used all hemilineages (31 / 42 clusters), not the >= 3-neuron clades. "Eliminates pseudoreplication" overstated what aggregation does. | CR1 dropped. The text reports clade means, CIs, sign counts (22/29, 19/28), AN>MN on clade means (p = 0.0040 / 0.011) and the leave-one-relay-hemilineage-out minimum. It states that hemilineages are not fully independent either. |
| 14 | moderate | AI-use statement claimed "every calculation was verified by ... zero-shared-code second implementations". That is not literally true (e.g., LOHO ablations and the Holm values were never re-implemented). | Replaced by the prescribed paragraph plus a factual "Scope of verification" paragraph. |
| 15 | moderate | Bibliography. Cheong et al. eLife 96084 now has the VoR title "Organization of circuits linking descending input to motor output in the Drosophila Male Adult Nerve Cord connectome" (2026). BANC is published (Nature 656, 957-970, 2026, doi:10.1038/s41586-026-10735-w). | Updated. All DOIs checked against Crossref (below). Marin et al. was cited only for the "experimentally validated" lineage claim and was dropped. Berg et al. remains a bioRxiv preprint (no journal record in Crossref). |
| 16 | minor | Figures carried internal labels "(H1)", "(H2)", "(H3)", truncated titles and "rho". Fig. 4A showed BANC MN/sensory bars that are 100% by construction. | Figs. 4-5 regenerated from the analysis output; Fig. 6 dropped. |
| 17 | minor | Internal jargon in the text ("Study 76", "pre-registered" in the pipeline notes, "paper7" path, "zero-shared-code"). | None remain in the PDF text (grep checked). The pipeline's FINDINGS.md says "Pre-Registration Lock". The plan file was written about one minute before the data download and was never publicly registered; the manuscript makes no pre-registration claim. |
| 18 | minor | `\rho` / `\textmu`. In the received PDF, rho rendered correctly in the text, but Fig. 5B contained the ASCII string "rho". No micro sign occurred. | The new PDF has no "rho", "textmu" or "µ" strings (pdftotext + grep). Figures use the Unicode rho. |
| 19 | minor | Zenodo metadata: version "3.0.0", promotional description, affiliation "Independent Researcher, ... Turkiye", notes mentioning "Codex" and "zero-shared-code". | Rewritten (below). |

## What I recomputed (independent code: `review/recompute_v3_claims.py`, pandas group-by/merge, no pipeline imports)

Inputs. MaleCNS and the BANC v3 synapse set come from the intermediate extracted tables
(`/var/tmp/paper7_neck_compartment_cache/extracted/`). The raw split tables of the pipeline are no longer on disk, so I could
not re-run the raw-to-intermediate extraction for them. BANC v2 comes from the raw Dataverse split table, downloaded for this
review, with my own extraction. The version-2 BANC unsplit edge list was used for the closure check.

| Quantity | Draft / pipeline | Re-implementation |
|---|---|---|
| GABA INT synapses onto AN that are dendritic (labelled), MaleCNS / BANC | 91.6 / 91.4% | 91.62 / 91.38% (BANC v2 synapses: 90.5%) |
| Dendritic-compartment AN excess, cell types | +8.76 (541) / +7.09 (446) | +8.756 (541) / +7.087 (446) |
| Same, MN | -0.02 / -4.47 | -0.018 / -4.469 |
| Same at threshold 10, AN | +6.30 (477) / +4.07 (317) | +6.300 (477) / +4.069 (317) |
| AN>MN, dendritic, threshold 10 (new) | not computed | p = 1.8e-6 / 0.0044 (BANC v2 synapses: 0.018) |
| Axonal-compartment AN excess | +3.30 (231) / +2.13 (135) | identical |
| Dual-innervated types, dendritic vs axonal | 228: +9.17 vs +3.34; 131: +6.88 vs +2.20 | identical (p = 1.1e-5, 0.0047) |
| Lineage-assigned relays: N GABA/ACh, AN excess | 4,252/4,838, +8.40; 4,344/4,534, +6.90 | identical; label = prediction for 100.0% / 99.0% |
| AN hemilineages (>= 3 ANs): N, mean excess, p | 29, +6.60, 1.9e-4; 28, +5.67, 0.0022 | identical |
| Matched types: N, rho share / excess | 398, 0.729 / 0.657 | 398, 0.7288 / 0.6567; baseline rho = 0.816 |
| Three-hop GABA->GABA share AN (MN) | 28.1 (16.2) / 32.4 (22.0)% | identical |
| Three-hop sign-model excess, AN | -1.24 / -0.88 (paired subset) | -1.30 / -0.88 (all types; the paper now uses these) |
| Three-hop last-relay GABA excess, AN / MN (new) | not reported | +1.82 / -0.02 (MaleCNS); +1.12 / +1.00 (BANC) |
| BANC v2 split summed vs v2 unsplit edge list | n/a | identical (all pairs, all counts); reproduces the v2 BANC numbers: pooled 0.6793 / 0.5309; type excess +0.0603 / -0.0281; AN>MN p = 7.49e-6; threshold 10 p = 0.14506 |
| MaleCNS split table summed vs version 2 | n/a | pooled 0.6111 / 0.4020 and per-neuron excess +0.0813 / -0.0037 identical to version 2 |

Agreement is exact wherever the definitions coincide. The verification script `verify_paper4_v3.py` was extended to recompute
every version-3 macro that it can (see `verification.txt`). It checks the BANC v2-synapse macros only for consistency with my
output.

Bibliography check (Crossref, 11 Dec 2026). The following DOIs resolve to the cited titles, venues and pages:
- 10.1038/s41586-025-08925-z
- 10.1016/j.cub.2024.01.071
- 10.7554/eLife.96084 (VoR title updated)
- 10.1038/s41586-025-09554-2
- 10.1101/2025.10.09.680999
- 10.1038/s41586-026-10735-w
- 10.1016/j.cell.2024.03.016
- 10.7554/eLife.43701
- 10.7554/eLife.12059

Roy and Vetterli (EUSIPCO 2007) has no DOI and was not checked. Licences: MaleCNS download page "licensed under CC-BY";
BANC Dataverse CC BY 4.0.

## List of changes (all inside `papers/paper4_v3/`)

- `paper4_v3.tex` rewritten:
  - Version-2 text and results kept verbatim where possible, and the version-2 title restored.
  - New abstract (247 words).
  - New Data paragraphs on the compartment tables and labelling conventions, and on lineage-assigned labels.
  - New Methods paragraphs.
  - New Sections 4.6-4.8, condensed and reframed.
  - Discussion and Limitations updated.
  - Scope of verification, Changes from version 2, prescribed AI statement.
  - Author block and date as specified; references updated.
- `make_tables_figs.py` rewritten. It builds every macro, both new tables (`tab_compartment.tex`, `tab_threehop.tex`) and
  both new figures (`fig4_compartments_controls.pdf`, `fig5_hemilineages_matched_types.pdf`) from the analysis JSON files.
  It formats minus signs and p-values consistently, and excess is given in percentage points.
- Removed: `tab_compartment_verified.tex`, `tab_threehop_homolog.tex`, `fig4_compartment_and_verified_nt.pdf`,
  `fig5_hemilineage_and_cross_sex.pdf`, `fig6_three_hop_disinhibition.pdf`.
- `numbers.tex` regenerated (122 macros).
  - Unchanged values: all version-2 macros and all retained follow-up macros.
  - Changed definition: `mcThreeHopEx` / `bcThreeHopEx` are now means over all AN types with three-hop paths, giving -1.30
    instead of -1.24; BANC is unchanged at -0.88.
  - Rounded: `homologShareRho` / `homologExRho` to 2 decimals.
  - Dropped: `*AllPct`, `*VSensBase`, `*AttenDelta`, `manc*`.
- `verify_paper4_v3.py` updated to match (final run: 97 macros recomputed and matched, 12 BANC v2-synapse macros consistent with the referee output, 2 bootstrap intervals within 0.15 points; see `verification.txt`). It adds checks for the new macros, normalises LaTeX in macro values and drops
  checks for removed macros.
- `README.md` and `zenodo_metadata.json` rewritten. `SHA256SUMS.txt` regenerated.
- `review/`: this report; `recompute_v3_claims.py`, `input_composition.py`, `gt_label_structure.py` and their JSON outputs;
  page renders before and after the edits.

## Remaining caveats

1. **Provenance of the MaleCNS compartment-split edge list is not recorded** (no URL or splitting method in the pipeline;
   only its SHA-256). Its sensory and motor labels follow different conventions from BANC. The AN results agree between the
   datasets, but the source should be documented.
2. The compartment labels come from an automated flow-centrality split with an unknown error rate. In the BANC v2 split
   table, 31% of GABAergic INT synapses onto ANs carry neither label (1.4% in MaleCNS, 3.9% in BANC v3).
3. The MaleCNS and BANC-v3 compartment numbers rest on the intermediate extracted tables. My re-implementation shares that
   extraction step; only the BANC v2 replication started from a raw table.
4. Not re-implemented: the bootstrap CIs (checked within 0.15 points for the dendritic excess) and the leave-one-hemilineage-out
   ablations, taken from the pipeline.
5. p-values over cell types and hemilineages are approximate, because the units are not independent.
6. BANC remains the weaker dataset. On the v2 synapse set, the all-compartment AN>MN test at threshold 10 is p = 0.145 and the
   dendritic one p = 0.018.

## Decisions for the coordinating session

- **Required before publishing:** add the download source of `malecns_09_split_edgelist.feather` (and `malecns_09_meta.feather`)
  to the README and Data section, or confirm it. I could not find it in the pipeline, the logs searched or the BANC Dataverse.
- Optional: the main BANC compartment numbers use the v3 synapse set (as in the draft), and the v2 set is reported as a
  replication. If you prefer v2 as the main set for consistency with Tables 2-3, the v2 numbers are in
  `review/recompute_results.json`. The text would need small changes, and the conclusions are the same.

## Final title

Descending cholinergic pathways reach ascending neurons through disproportionately GABAergic interneurons: a controlled
analysis of two whole-CNS *Drosophila* connectomes

## Final Zenodo description (1,162 characters)

Version 3 of a preprint analysing two whole-CNS Drosophila connectomes (MaleCNS v0.9, male; BANC v888, female). Two-synapse
pathways from cholinergic descending neurons (DNs) reach ascending neurons (ANs) through more GABAergic VNC interneurons than
pathways onto motor neurons (MNs). Most of this difference is a property of the targets; after subtracting each target's own
baseline, a DN-specific excess of about 6-8 percentage points remains. It is robust in MaleCNS and weaker in BANC, where at a
stricter synapse threshold it is not significantly larger than the MN excess. Version 3 adds analyses by postsynaptic
compartment (about 91% of labelled GABAergic interneuron synapses onto ANs are dendritic, and the excess is found in this
dendritic input), relays restricted to lineage-assigned transmitters, glutamate sign sensitivity, aggregation over AN
hemilineages, a comparison of 398 matched AN cell types (Spearman rho = 0.66 for the excess), three-synapse paths (where the
excess largely disappears), and a repeat of the BANC compartment analyses on the v2 synapse set. These are anatomical
results; functional effects are untested. Not peer reviewed.
