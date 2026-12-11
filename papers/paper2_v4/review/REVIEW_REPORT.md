# Referee and editorial report: paper2_v4 (version 4 of Zenodo 10.5281/zenodo.25047234)

Date: 11 December 2026. Reviewer: Claude (Opus 5.5), acting as a sceptical referee and as the editor
who revised the manuscript. Nothing was published, pushed or committed.

## Verdict

**Publish after my edits** (the version now in `papers/paper2_v4/`).

The draft v4 was not publishable as it stood. Its column-data numbers are computationally correct: I
re-derived every central number from the raw public files with code written from scratch, and all
agree. But the draft cut much of the audited v3 text, put model-derived "delays" in the title and
abstract as if they were findings, presented a mathematical identity (shared-trunk cancellation) as a
result, made a false statement about label disagreement, reported a non-interpretable "loop
covariance", and had a wrong reference title. The revised version restores the v3 text almost word
for word and adds one section (4.7) that reports the column analyses as checks, with their model
assumptions stated. The new analyses do not change any conclusion of v3. They add (i) a confirmation
with expert labels that turns out to be nearly redundant, (ii) a model with radius-dependent velocity
that leaves a 7% residual, and (iii) distance measured along the target dendrite. That is modest but
honest, and it answers three of the limitations listed in v3.

## Issues found in the draft (severity)

**Major**

1. **v3 core diluted.** The draft dropped or compressed most of v3's methods, the robustness section,
   the "what the dispersions would mean in time" section, 4 of 9 limitations (including "path length
   is not delay"), and the paragraph on a decisive timing test. It also rewrote the title to claim
   "calibre-weighted delay dispersion ... follow 3D spatial spread". *Fixed:* v3 title and text
   restored. The only wording changes in the v3 text are "exactly as much" changed to "as much"
   (abstract) and short cross-references to the new section.
2. **Delays are model outputs, not measurements, and add little beyond path length.** The draft
   computes a delay as the sum of Δs/v(r) with v = 0.5 m/s·√(r/0.2 µm). Three points:
   - The skeleton radii are per-segment equivalent-cylinder estimates (segment volume/length on a
     2×2×20 µm chunked graph). The data providers say to read them as averages over a stretch of
     neurite (column `readme.md`, "Known issues" 2). On axons the segment volume includes boutons.
     Calling them "EM equivalent-cylinder radii along both axons" and "terminal axonal radius"
     overstates what they are.
   - PV basket-cell axons are partly myelinated (Micheva 2016; Stedehouder 2017, 2019). An
     unmyelinated √r model does not apply to them, and the "hybrid" model (4× faster on thick or
     proximal edges, +30 µs per branch point) uses invented parameters.
   - The "98.1% collapse of class variance" is the path-length result again: in the same
     connections the path-length analogue is 99.5%. The D_E-adjusted DTC/PTC ratio is 0.98 for path
     length and 1.07 for model delay. The gap is roughly the radius difference passed through √
     (connection-level radius ratio DTC/PTC 0.85, √(1/0.85) ≈ 1.08).

   *Fixed:* all delay material is now in one section, labelled "model delay" throughout, with the
   assumptions in Methods and Limitation 2. The path-length contrast in the same connections is
   reported next to the model-delay contrast, so the reader can see where the 7% comes from.
3. **"Shared-trunk myelin cancellation (41.5%, 1.087×)" is an identity.** For any delay model that
   adds along the path, the soma-to-LCA part cancels in sibling differences by construction. The
   "1.087×" is just the hybrid-model contrast, and its "passes ±15% equivalence" framing hides that
   the CI (1.02–1.16) excludes 1 (p = 0.008 against 1). The pipeline's own direct check (manual
   myelin annotations, only 3 column PTCs) found annotated myelin both upstream and downstream of
   the typical LCA. *Fixed:* reduced to one sentence ("for any model in which delays add along the
   path, only the separate branches contribute …"). The 42% trunk share is kept as a description,
   and the hybrid model is reported as a sensitivity ratio with its CI.
4. **"+5.2 nm, zero compensatory thickening".** The value is a mean over 111,772 non-independent
   pairs. At the level of cells (144 cells with ≥ 10 pairs) it is +3.1 nm (95% CI 1.3–4.9 nm). That
   is slightly positive, not zero. It is comparable to the 4 nm xy voxel and far below the 40 nm
   section thickness, and it comes from segment-level radius estimates. Equalising arrival times
   would require a radius ratio equal to (length ratio)², e.g. 1.21 for 100 versus 110 µm. *Fixed:*
   reported at the cell level as "about 1–2% of a typical radius, ~1% change in model velocity", with
   no claim of "zero" and no claim of "ruling out".
5. **"k ≥ 4 loop covariance (+0.140)" is not interpretable; deleted.** What was computed: for each
   connection with k ≥ 4, ρ_cov = 2·Cov(L_pre, L_post)/(Var L_pre + Var L_post). L_pre is the axonal
   path length to each sibling synapse and L_post its dendritic path length to the target soma; ρ_cov
   is then averaged. Positive values just mean that synapses farther out on the axon also tend to be
   farther out on the target dendrite. That is expected from geometry: DTC +0.22 (ascending axons to
   apical tufts), PTC +0.06. The draft gives no null model. The "delay" version assumes a dendritic
   "velocity" of 0.25 µm/µs, which has no physical basis for passive PSP spread. "Refuting somatic
   delay-line compensation" refutes a hypothesis nobody proposed for inhibitory connections.
6. **"3D spread governs dispersion 6.1× more strongly than the dendritic geodesic".** This is the
   ratio of partial regression coefficients for two strongly collinear predictors (Spearman 0.90
   between D_E and D_L,post). Alone, D_E gives R² = 0.51 and D_L,post gives 0.47. Alone, D_L,post has
   a coefficient of 0.68. "6.1× more strongly" is not a meaningful statement. Note also that D_E is
   measured between synapse positions, which lie on the presynaptic axon, so it is closer to the
   quantity being explained. *Fixed:* both single-predictor fits are reported, plus the joint
   coefficients (0.68 vs 0.11) and the D_L,post-adjusted class ratio (0.95, CI 0.90–1.01). The
   conclusion is now stated modestly: using dendritic distance does not change the conclusions.
7. **False statement about labels.** The draft introduction says the automated classes "differ for
   roughly one-fifth of cells from expert manual basket and Martinotti curations". In the column data
   they nearly coincide: 58/58 PTC are BC, 41/54 DTC are MC, and the rest of the DTCs are Unsure,
   BPC or NGC. The "one-fifth" in v3 refers to the volume-table classifier versus the census labels.
   The MC/BC comparison therefore repeats DTC/PTC; it is not an independent validation. *Fixed* in
   the text and in Limitation 6.
8. **Wrong reference.** The `stedehouder2019` title in the draft ("Local axonal myelination regulates
   cortical interneuron response properties and local circuit inhibition") does not exist. The DOI
   10.7554/eLife.48615 is "Local axonal morphology guides the topography of interneuron myelination
   in mouse and human neocortex". *Fixed.*
9. **Methods text did not match the code.** The text said the myelin rule was "within 150 µm and
   r ≥ 0.25 µm"; the code uses "r ≥ 0.25 µm anywhere, or r ≥ 0.20 µm within 150 µm". *Fixed:* the
   text now describes the code, and the parameter values are flagged as illustrative.
10. **Figures 4–6 of the draft.** They showed internal codes in panel titles (H2–H5), overlapping
    tick labels, a single axis mixing µs and µm, and the panel title "98.1% M-type R^2 collapse".
    *Replaced* by one figure (fig4_column.pdf) built from the recomputed outputs.

**Moderate / minor**

- p-values such as 9.68×10⁻¹²⁴ test β(D_E) = 0, a trivial null. The Holm family mixed unrelated
  tests, and p-value strings were typed by hand into `make_tables_figs.py`. *Removed:* effect sizes
  and CIs are reported instead. Units of replication are now explicit: regressions on connections
  with SEs clustered by presynaptic cell; the within-axon and branch-radius results at cell level.
- "p = 0.050" (MC/BC model delay) is now reported as 1.06 (CI 1.00–1.12, p = 0.05), with no
  significance language.
- **Pre-registration.** The column pipeline (FINDINGS, plan, JSON, paper9 manuscript) calls its plan
  "pre-registered". The plan carries a self-reported lock time of 14:22 UTC on 11 Dec 2026. It was
  committed together with the results (commit 121ed78, 14:50 UTC) and was never public. It is not a
  pre-registration. The revised v4 does not use the term; the draft v4 did not either, but the
  pipeline files do.
- The draft said "completely proofread 1 µm-spaced SWC skeletons". The column readme says axonal
  reconstructions are "not necessarily complete". Removed.
- The draft's AI statement included "zero-shared-code second implementations". Replaced by the
  required paragraph plus a factual "Scope of verification" paragraph. Affiliation: "Independent
  researcher". "Codex" removed from the Zenodo notes: I found no evidence that it contributed to these
  files.
- "6.98×10⁻¹¹ µm affine residual" is irrelevant precision. Removed.

## What I recomputed and agreement

Script: `review/recompute_column_independent.py`, written from scratch. It uses Euler-tour plus
sparse-table LCA (the pipeline uses binary lifting) and statsmodels cluster-robust OLS (the pipeline
uses its own sandwich). Input: the raw public column files, SHA-256 identical to those listed by the
pipeline. Output: `recompute_column_independent.json`, `.npz` and `column_connections.csv.gz`.
Runtime about 4–12 min.

| Quantity | Draft / pipeline | Recomputed |
| --- | --- | --- |
| dual-snapped synapses / k≥2 connections / k≥4 | 75,909 / 15,207 / 6,304 | 75,909 / 15,207 / 6,304 |
| cell-median model-delay dispersion PTC / DTC | 46.4 / 90.4 µs | 46.45 / 90.43 µs |
| cell-median radius at synapses PTC / DTC | 0.218 / 0.171 µm | 0.2178 / 0.1711 µm |
| DTC/PTC model delay raw → adjusted | 2.23 → 1.07 (1.01–1.13), p 0.020 | 2.235 → 1.071 (1.011–1.134), p 0.0198 |
| MC/BC model delay raw → adjusted | 2.27 → 1.06 (1.00–1.12), p 0.050 | 2.272 → 1.059 (0.9996–1.121), p 0.0504 |
| *new:* DTC/PTC **path length**, same connections | not reported | 2.08 → 0.975 (0.92–1.03) |
| *new:* MC/BC path length | not reported | 2.12 → 0.968 (0.91–1.02) |
| unique class R² collapse, delay / path length | 98.1% / – | 98.09% / 99.52% |
| hybrid model adjusted DTC/PTC | 1.087 (1.02–1.16) | 1.087 (1.022–1.156); p vs 1 = 0.008 |
| within-axon sibling/non-sibling, model delay | 0.972 (0.941–1.004), 144 cells, ≤ 900 random synapses per axon | same cap: 0.971 (0.941–1.002); all pairs (used in text): 0.971 (t-CI 0.940–1.004); path length, all pairs: 0.975 (0.944–1.006) |
| shared trunk share / length | 41.5% / 84.9 µm | 41.51% / 84.93 µm |
| asymmetric branch pairs; mean Δr (pairs) | 111,772; +5.2 nm (PTC +1.3, DTC +8.1) | 111,772; +5.19 nm (1.33, 8.13); cell level +3.1 nm (1.3–4.9) |
| D_E vs D_L,post joint coefficients | 0.679 / 0.112, diff t = 10.62, n = 14,925 | 0.6786 / 0.1117, t = 10.62, n = 14,925 |
| *new:* Spearman(D_E, D_L,post); R² alone | not reported | 0.90; 0.509 vs 0.471 |
| ρ_cov (k≥4) | +0.140 (0.105–0.175) | +0.1404 (0.1055–0.1753) |

Volume-wide (v3) numbers: all 467 v3 macros in `numbers.tex` are byte-identical to
`paper2_v3/numbers.tex`. Tables 1–4 and Figures 1–3 are byte-identical to v3.

`verify_paper2_v4.py` was rewritten to check the new macro set. It is a third implementation
(heavy-light decomposition LCA, QR-based cluster-robust OLS), originally written alongside the draft.
It checks:
- every `\cr…` macro, recomputed from the raw files;
- the rows of Tables 5 and 6;
- the column pipeline JSON, for the quantities it contains;
- the headline volume macros (from `arrays.npz`);
- that all v3 macros are unchanged.

Result: **99/99 checks passed** (`verification.txt`). One methodological change came out of this: the draft subsampled axons with more than 900 synapses at random, and the path-length version of the within-axon ratio then depended on the subsample (0.972 versus 0.98 in two implementations with different seeds). The text now uses all pairs and a t-based CI over cells, which is deterministic; both implementations agree.

## Changes made (all inside papers/paper2_v4/)

- `paper2_v4.tex`:
  - v3 text restored, with a new Methods paragraph and a new Section 4.7, "Axon radius, expert
    labels and target dendrites in the column data".
  - New Tables 5–6 and Figure 4.
  - Short additions to the abstract (241 words), introduction, related work (myelination of PV
    axons) and discussion.
  - Limitations 2, 6 and 7 updated; "Changes from version 3", "Scope of verification" and the
    required AI paragraph added; data and code availability updated.
  - Bibliography: `stedehouder2019` corrected; `micheva2016`, `hodgkin1954` and `stedehouder2019`
    cited where used. All DOIs resolved via Crossref or DataCite.
  - Title reverted to v3's. Date line "11 December 2026 (version 4)".
- `make_tables_figs.py`: v3 part kept; draft column part replaced. Column numbers, Tables 5–6 and
  Figure 4 now come from `review/recompute_column_independent.{json,npz}`. Hand-typed p-value strings
  are gone.
- `numbers.tex`: the draft's 79 column macros are replaced by 58 `\cr…` macros; v3 macros unchanged.
- Removed: `tab_controls_horserace.tex`, `tab_mtypes_calibre_lca.tex` and the draft
  `fig4_calibre_delay_collapse.pdf`, `fig5_within_axon_and_lca_myelin.pdf` and
  `fig6_dendritic_geodesic_and_loop_cov.pdf`.
- `verify_paper2_v4.py`: new checks, as listed above. `verification.txt` regenerated.
- `README.md` and `zenodo_metadata.json` rewritten. Metadata: version "4.0", 939-character plain
  description, affiliation "Independent researcher, Istanbul, Türkiye", CC BY 4.0, related
  identifiers incl. Reimann 2025.
- `SHA256SUMS.txt` regenerated.

## Remaining caveats (for the coordinator)

- The repository path `pipelines/paper9_column_calibre_lca_v1/` appears in the Data and code
  availability section. It contains the internal name "paper9", but it is the real path.
- The pipeline files outside this directory (FINDINGS.md, analysis plan, paper9 manuscript and
  metadata) still say "pre-registered" and use internal codes. I did not touch them (out of scope).
  They should not be uploaded as part of this record.
- The radius-based model remains a model. The 7% residual should not be described as a timing
  advantage in any announcement.
- Single animal; no human peer review.

## Final title and Zenodo description

**Title:** Axonal path-length dispersion among sibling synapses of cortical interneurons follows their
spatial spread, not the presynaptic cell class: a controlled analysis of the MICrONS volume

**Description (939 characters):** Version 4. In the MICrONS mouse visual cortex volume, sibling synapses
of perisomatic-targeting interneurons differ half as much in axonal path length from the soma as those
of distal-targeting interneurons (cell medians 22.3 versus 44.4 µm). The difference follows the spatial
spread of the synapses: adjusted for spread, the class ratio is 0.98 (95% CI 0.92-1.03), and within an
axon sibling synapses differ as much as other boutons at the same separation. Version 4 adds a second
analysis of the census column data. The conclusions hold with the experts' manual cell labels and with
distance measured along the target dendrite. A model velocity that grows with the skeleton radius leaves
a class ratio of 1.07 (1.01-1.13) at equal spread, reflecting slightly larger radius estimates of
perisomatic-targeting axons. All times are model conversions, not measurements. The volume-wide results
of version 3 are unchanged. Not peer reviewed.
