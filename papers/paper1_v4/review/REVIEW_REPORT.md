# Referee and editor report: paper 1, version 4 (11 December 2026)

Manuscript: `papers/paper1_v4/paper1_v4.tex` (merge of the published v3, doi:10.5281/zenodo.25047107,
with a follow-up draft on 3D overlap and membrane contact).
Reviewer/editor: Claude (Opus 5.5), acting as skeptical referee and as editor. Nothing was published,
pushed or committed.

## Verdict

**Publish after the edits made here** (all edits are already in `papers/paper1_v4/`).

The v3 core is sound and is unchanged. The new 3D material contains one useful, robust result and
several over-interpretations. As submitted, the draft presented a scale-dependent split of the
preference ("three-quarters to four-fifths geometry", "1.63-fold local synaptic conversion") as a
fixed property of the connection, while its own outputs (and the membrane-contact data) show that the
unexplained part shrinks towards 1 as the spatial scale shrinks, and that per unit of membrane contact
ER5 makes *fewer* synapses with EL than with EPG. It also contained a counting bug, a wrong reference
author, causal language ("active avoidance", "local synaptic conversion", "mechanism") and a
"zero-shared-code" verifier that had reproduced the same bug. After the edits the paper reports the
scale dependence instead of a single fraction, uses neutral language, corrects the bug, and restores
the careful v3 text that the merge had compressed away.

## Issues found (severity)

### Major
1. **Resolution-dependent decomposition presented as a fixed fraction.** The draft's own JSON shows the
   geometric share of the log ratio rising from 0.29/0.32 (8 um kernel) to 0.71/0.72 (4 um) to 0.94/0.95
   (2 um) and 0.98/0.97 (4-um voxels) in hemibrain/FlyWire, and from 0.65 (8 um) to 0.84 (4 um) and
   0.92 (2 um) for cable overlap. The draft reported the 4-um values as "primary" and did not report the
   4-um voxel PSD model at all (unexplained factor 1.03 and 1.07). My re-implementation adds 1-um voxels
   (0.93; unexplained factor 1.17). Fixed: the text, Table 5 and Figure 3 now show the whole curve and
   state plainly that the split depends on scale; no fixed fraction is claimed.
2. **"Local synaptic conversion" contradicted by the membrane-contact data.** In the same 18 EL and 46 EPG
   hemibrain cells, the ER5 share of membrane contact differs 8.77-fold but the ER5 share of synaptic
   input only 6.02-fold. Pooled over pairs, there are 2.10 times more contact voxels per ER5->EL synapse
   than per ER5->EPG synapse (0.48 times as many synapses per unit contact; 1.85-fold if synapses in both
   directions are counted, which matters because EL->ER5 synapses share the same contact). The draft
   presented the 2.33-fold per-pair median as making the preference "sharper"; in fact it says contact
   reveals no extra synapse-forming preference for EL. Fixed with neutral wording and the caveats
   (whole-neuron, undirected contact; one brain).
3. **Counting bug (contact voxels per synapse).** The hemibrain edge extract has rows with `roi='*'` (all
   synapses of a pair) and `roi='EB'` (subset). The draft pipeline summed both, doubling every synapse
   count, so the reported medians 5,163 and 2,212 voxels per synapse are half the correct 10,314 and
   4,425 (ratio 2.33 unchanged). The draft's "zero-shared-code independent verifier" reproduced the same
   bug, so it was not independent. Fixed in the text; the verifier was rewritten.
4. **"Active avoidance" by ER3m, "EL-rich 3D space".** At 4 um the PSD model gives ER3m a predicted ratio
   of 1.18/1.10, i.e. neutral, not "EL-rich"; the radial histogram shows ER3m sites mostly inward of the
   EL PSD peak. Causal language removed. My cable-overlap re-analysis strengthens the observation:
   ER3m's EL/EPG synapse ratio (0.107, 92 vs 1,206 synapses, FlyWire) is 12-18 times lower than its
   skeleton overlap predicts (predicted 1.3-1.9) at every voxel size. This is now used as the key
   positive control showing that the overlap measure does not simply reproduce observed ratios.
5. **Cross-brain "replication" of 11-class residuals (Spearman rho = 0.855).** n = 11 types, two brains,
   same model, labels from one typology. The observed EB ratios correlate as well or better
   (rho = 0.89), so this mostly restates the v3 result. The quoted Pearson r = 0.992 was computed after
   dropping ER6 (with ER6, r = 0.67; the pipeline FINDINGS file said 0.985). Condensed to one sentence
   with the observed-ratio comparison; Table 6 and the 11-class figure were removed.

### Moderate
6. **Bibliography:** "J. D. Seelig and V. Jayamanne" (introduced in the v4 draft; v3 was correct) ->
   "V. Jayaraman". All 22 DOIs (19 cited before + 3 added: Mishchenko 2010, Kasthuri 2015, Udvary 2022)
   were checked against Crossref (`review/crossref_check.txt`): titles, journals, volumes and pages
   match. Barnes et al. 2022 is about synaptic (cleft) contact area vs synapse count in larvae, not total
   membrane contact; now described accurately.
7. **Wolff et al. 2025 "confirmed GABA ... expression in ER5"** was an overstatement; reverted to v3 wording
   (Dh31 expression; GABA from FlyWire annotation and image prediction).
8. **v3 content lost in the merge** (measures and uncertainty paragraphs, the 2,000 multinomial
   reallocations, the robustness section, the hemibrain/BANC explanation, limitations 1-7 and the
   original AI statement). Restored from v3 verbatim where possible.
9. **Pre-registration.** The manuscript makes no pre-registration claim. The internal plan file
   (`pipelines/paper6_eb_3d_overlap_v1/ON_ANALIZ_PLANI.md`, Turkish, calls itself "on-kayitli",
   lock time 07:36 UTC 11 Dec) is not public; results were written about nine minutes later. Nothing in
   the paper calls the analysis pre-registered, and the Holm "m = 5" family language was dropped.
10. **Membrane-contact method and "AUC = 1.00".** The unit is one value per target neuron (ER5 share of
    that neuron's total contact voxels), n = 18 EL vs 46 EPG in one brain. The groups are trivially
    separable (lowest EL 6.2 %, highest EPG 1.8 %); the synapse share has AUC = 1.00 in the same brain
    anyway, and the permutation p-value is bounded by the number of permutations. The method is
    segmentation adjacency from the public hemibrain contact-size table (10,719,510 pairs; each unordered
    pair listed once; no self-pairs), independent of synapse detection but not of the EM volume; it is
    whole-neuron (not EB-restricted), undirected, and its voxel size is not documented with the table, so
    "contact area" in um^2 cannot be claimed. Wording changed to "membrane contact" and caveats added.
11. **PSD-model circularity** was acknowledged only for sigma <= 2 um; it applies at every finite scale.
    My exact-kernel check with PSDs within 1 um of each T-bar excluded changes the hemibrain
    prediction by at most 0.5 % at sigma = 4, 2 and 1 um (4 um: 3.437 -> 3.420), so immediate
    self-inclusion is negligible; neighbouring ER5 synapses still enter the field, and the text says the
    fine-scale values may overstate what geometry explains. (The r3 run was stopped for time after
    ER5 at 4/2/1 um and ER3m at 4 um; `r3_log_to_json.py` converts its log to the JSON used by the build,
    and `r3_psd_kernel.py` now writes its JSON after every step.)
12. **FlyWire EB region** is a bounding box (not a neuropil mesh), and FlyWire "total input" is restricted
    to the 434 ring and columnar neurons. Sensitivity (occupancy mask, four grid offsets) changes the ER5
    geometric share by at most 0.04; stated in text and limitations.
13. **Hype and jargon** ("resolve the main anatomical caveats", "physical EM membrane contact area",
    "mechanism", "radial-shell co-stratification advantage", "p_Holm5", "zero-shared-code") removed.
    The abstract is 242 words.

### Minor
14. The draft's figures 2, 4 and 5 (copied from the separate draft) were replaced by one new Figure 3
    drawn by `make_tables_figs.py` from the re-derived outputs; the radial-distance histogram (3D distance
    from the centroid of a torus, which mixes radial and axial position) was dropped.
15. Zenodo metadata: affiliation "Turkiye" -> "Türkiye", version "4.0", description rewritten
    (1,002 characters), AI note made balanced, Hulse et al. added as a referenced identifier.
16. README rewritten; "51/51 zero-shared-code checks" claim removed.

## What I recomputed (code written from scratch, in `review/`)

| Claim (draft) | Data used | My value | Agreement |
|---|---|---|---|
| ER5 share of membrane contact, EL vs EPG: 7.92 % vs 0.90 %, 8.77x, CI 7.76-9.96, AUC 1.00 | raw hemibrain `traced-uncropped-contact-sizes.csv.gz` (161 MB, all 10.7 M rows) + v3 extracts | 7.92 % vs 0.904 %, 8.77x, CI 7.74-9.98 (different bootstrap seed), AUC 1.00 | exact |
| contact voxels per synapse 5,163 vs 2,212 (2.33x) | same | **10,314 vs 4,425** (2.33x); pooled 2.10x; both directions 1.85x | values wrong by 2x (bug), ratio exact |
| cable exposure ratio 6.58 (4 um), 8.13 (2 um) | stored FlyWire skeleton extract (3.6 M edges; raw CATMAID not re-downloaded) | 6.58 and 8.11 (0.1-um vs 0.4-um subdivision) | agree |
| synapses per overlap, pooled 1.41 (4 um), 1.19 (2 um); cell-mean 1.63 | stored FlyWire skeleton + link extracts | 1.412, 1.193; cell-mean 1.62; new: 2.15 (8 um), 1.17 (1 um) | agree; scale-dependent |
| PSD model, hemibrain 4 um: R_spatial 3.43, residual 1.66 (2 um: 5.15, 1.10) | stored hemibrain EB synapse points (intermediate; 1.8 GB raw feather not kept) | exact k-d-tree kernel sum: 4 um 3.437/1.653, 2 um 5.158/1.101, new 1 um 5.513/1.030; ER3m 4 um 1.183/0.131; excluding PSDs within 1 um of each T-bar changes R_spatial by <= 0.5 % | agree |
| ER3m residual 0.13/0.10 at 4 um | FlyWire skeletons (new analysis) | cable overlap: 0.057-0.082 at 8-1 um | direction confirmed, stronger |
| Spearman rho 0.855 (11 classes) | pipeline JSON | 0.855; observed ratios 0.891; Pearson with ER6 0.669, without 0.992 | agree; interpretation changed |
| FlyWire links reproduce v783 counts | stored links | 5,493 ER5->EL, 841 ER5->EPG = v3 table | exact |

The other synapse-position values (8 and 2 um kernels, 4-um voxels, FlyWire) were checked only for
internal consistency against the pipeline JSON, not re-implemented; the paper says so.

`verify_paper1_v4.py` (rewritten) recomputes 87 numbers from the extracts (four-connectome counts and
share ratios; all membrane-contact numbers; cable overlap for ER5 and ER3m at 8/4/2/1 um with a
different subdivision step and a 3 % tolerance; PSD values and rank correlations against the JSON) and
passes 87/87 (`verification.txt`).

## Changes made (all inside `papers/paper1_v4/`)
- `paper1_v4.tex`: rebuilt on the v3 text; v3 title kept; new Section 4.4 (membrane contact, synapse-
  position model, cable overlap, ER3m control, other ring types), new Methods paragraph, new related-work
  paragraph on Peters' rule, revised abstract, discussion and limitation (5), Data and code availability,
  "Scope of verification", the requested AI statement, "Changes from version 3", corrected bibliography.
- `make_tables_figs.py`: builds `tab_scale.tex`, `fig3_scale.pdf` and the new `\num{g.*}` macros from the
  pipeline JSON and `review/r1_*.json`, `review/r2_*.json`; v3 figures copied under new numbers.
- `numbers.tex`, `tab_scale.tex`, `fig3_scale.pdf`, `fig2_matrix.pdf`, `fig4_budget_threshold.pdf`:
  regenerated. Draft files no longer used were moved to `review/superseded/` (with the original tex,
  numbers, build script, verifier, README and metadata).
- `verify_paper1_v4.py`, `verification.txt`, `README.md`, `zenodo_metadata.json`, `SHA256SUMS.txt`: rewritten.
- PDF: pdflatex twice, 15 pages, 0 undefined references, 0 overfull boxes; pages inspected visually.

## Remaining caveats
- The finer-scale controls exist for two female brains only, and the PSD model is partly circular.
- In FlyWire an unexplained factor of about 1.2 remains at 1-2 um; in the hemibrain, membrane contact
  leaves none. These are different animals and measures; the paper does not try to reconcile them.
- The voxel size of the hemibrain contact-size table is undocumented; only ratios are used.
- FlyWire skeletons and links come from the public CATMAID mirror via the stored extracts; they were not
  re-downloaded. Licence of the CATMAID-served skeletons was not checked separately; no skeleton data are
  redistributed (only aggregate numbers).
- No human peer review.

## Final title
ER5 ring neurons contact EL neurons far more strongly than EPG compass neurons: a controlled comparison
across four *Drosophila* connectomes (unchanged from v3).

## Final Zenodo description (as in `zenodo_metadata.json`, HTML paragraphs stripped)
Version 4 (version 3: doi:10.5281/zenodo.25047107). In four public adult Drosophila connectomes
(hemibrain v1.2, FlyWire v783, MaleCNS v0.9, BANC v888), without a synapse threshold, ER5 ring neurons
supply 6–14% of the synaptic input of EL neurons and 0.4–2.4% of that of EPG compass neurons (ratio
6.0–13.2; 82 of 83 ER5 cells prefer EL). The connection was described qualitatively by Hulse et al.
(2021); this work quantifies it. Among other ring types only ER3a shows a similar preference.
Version 4 adds finer-scale opportunity controls. In the hemibrain, ER5 accounts for 7.9% of the
membrane contact of EL neurons and 0.90% of that of EPG neurons. In FlyWire, skeleton overlap explains a
growing part of the preference as the spatial scale shrinks (unexplained factor 2.2 at 8 µm, about 1.2
at 1–2 µm), so the split between arbor overlap and the remainder depends on scale. ER3m, by contrast,
synapses onto EL far less than its overlap predicts. The analysis is anatomical only; not peer reviewed.
