# Referee and editor report: Paper 3, version 2 (Zenodo new version of 10.5281/zenodo.24984722)

Reviewer: Claude (Opus 5.5), acting as referee and editor, 11 December 2026.
Manuscript: `papers/paper3_v4/paper3_v4.tex` (built PDF `paper3_v4.pdf`, 11 pages).

## Verdict

**Publish after the edits made here (already applied).**

The draft I received was not publishable as written. It added several claims that did not survive
re-analysis or source checking: an "independent HCN sag" effect that is mostly built into how the
variables are defined, a temperature "calibration" from a cohort that is not matched, a
"sub-isopotential cable law" that measurement error alone can explain, and "conserved primate membrane
resistivity" from 9 macaque cells, supported by a citation that reports the opposite. I removed or
reworded these. The edited version keeps the published composition analysis unchanged. It adds one
section on cells with same-cell reconstructions, and every statement in that section was re-derived
from the source tables with code written for this review. The title is the published title.

## Issues found (severity)

| # | Severity | Issue | Action |
|---|---|---|---|
| 1 | Critical | **Sag result is definitional.** IPFX sag = (V_peak - V_ss)/(V_peak - V_base), measured on the same hyperpolarising response as steady-state R_in, so R_ss ~ R_peak(1 - sag). That alone gives d log2 R_ss / d sag of about -1.4 to -1.9. Within subclasses the reported beta = -2.44 (R^2 = 0.754, versus 0.689 without sag). For the implied peak resistance R_ss/(1-sag) it falls to -0.52 (95% CI -1.41 to 0.37, p = 0.25). The 0.754 is also the R^2 of the full model with subclass and area, not "sag vs R_in". | Claim and figure panel removed. |
| 2 | Critical | **Temperature "calibration" is confounded and irrelevant.** Scala et al. 2021 (Methods, checked in the full text) recorded the main data set at 25 C. The 34 C follow-up used *added synaptic blockers* (kynurenic acid, picrotoxin), several cells per slice and no morphology recovery. The local tables show it ran on 12 days in April 2020 (main set: Dec 2017 to Mar 2020), used 8 mice, covered L5 only and was mostly SST+ Cre (125/185). "Matched solutions" is false. The non-significant C_app shift (+0.141 oct, p = 0.117) was presented as "thermally invariant". Scala et al. already report this comparison (Extended Data Fig. 6). Berg et al. (32-34 C, 350 um slices) and the Allen cross-species data are not at 25 C, so the analysis does not bear on any comparison in the paper. | Section, table rows and figure panel removed. |
| 3 | Major | **"Rallian / sub-isopotential 3D cable scaling" (beta = -0.846 differs from -1).** Both log2 R_in and log2 A_3D carry error, and A_3D is also hit by truncation and tracing, so OLS attenuates the slope toward 0. The reverse regression implies -1.62 (pooled) and -1.58 (within subclass). The data bracket -1 and cannot identify departure from it. The perisomatic-vs-apical split (-0.474 vs -0.365) uses two collinear regressors with the same error problem. The regression is not circular: R_in and A_3D are measured independently. | Reported descriptively with both slopes; decomposition and "law" language removed. |
| 4 | Major | **R_m,eff = R_in x A_3D was called "effective membrane resistance", a "primate-versus-rodent membrane shift" or "jump".** It equals R_m only for a complete, compact, uniform cell. Spines are excluded and truncation, cable structure and axial resistance all enter. eta_vis assumes c_m = 1 uF/cm^2 on spine-free area (Eyal et al. 2016 report ~0.5 in human L2/3), so its values above 1 cannot be interpreted. | Renamed "R_in A_3D (area-scaled resistance)" and explicitly not R_m; eta_vis removed. |
| 5 | Major | **Truncation bias in R_in x A_3D (your question).** Within human subclasses, depth raises log2 A_3D (+0.701 oct/100 um) and lowers log2 R_in (-0.777). The product shows no detectable depth dependence: -0.072 oct/100 um (95% CI -0.468 to +0.323, p = 0.72). Truncation therefore does not obviously bias the product *within* this cohort, though the CI is wide. Between species the extent of truncation differs with cell size, and this cannot be tested for L2/3 (no depth data). | Added as a result with that caveat. |
| 6 | Major | **Z_cut definition and handling.** Source: Allen `cell_depth_from_cut_surface.csv`, each value flagged `lims` (measured) or `estimated`. The providers' notebook takes absolute values and drops depths >350 um. The pipeline instead dropped depths <=0 (2 cells, both estimated, -59 and -70 um). In the reconstructed subsets no depth exceeds 151 um. All 18 macaque depths are "estimated". Results are robust: providers' convention +0.704/-0.777; measured only (269 cells) +0.768/-0.714; with donor fixed effects +0.92/-0.86. Depth varies by subclass (Kruskal p = 2e-9), so subclass fixed effects are needed (they were used). Species is not a confound, since this analysis is human only. | Definitions, flags and sensitivity analyses stated in Methods and Results; causal wording ("therefore truncate... inflate") softened. |
| 7 | Major | **n = 9 macaque L5 IT cells (7 animals): the null was read as "no residual divergence" and, through Beaulieu-Laroche 2021, as "consistent with conserved primate membrane resistivity".** That paper reports that human L5 neurons have *much lower* K and HCN conductances than allometry predicts (abstract checked), so the citation was wrong. Human/macaque R_in A_3D = 1.08 (donor-bootstrap 95% interval 0.88 to 1.39, p = 0.91). | Reported as "not detected; compatible with -12% to +39%; does not show similarity". Mis-citation removed. |
| 8 | Major | **"Thicker human cortex -> smaller recovered human A_3D almost certainly reflects severing."** Unsupported. Depths were similar (63 vs 68 um, macaque estimated), and selection for reconstruction or true size differences could also explain it. The reconstructed human L5 IT cells also have lower R_in than the full human L5 IT sample (163.4 vs 181.4 MOhm), so the subset may not be representative. | Hedged; representativeness caveat added. |
| 9 | Major | **Published v1 mislabelled the Berg et al. supragranular cohorts as "human MTG" and "mouse VISp".** The merged human table is 219/316 MTG plus STG, TemL, MFG, SPL, SFG, PRG, IFGtr and ITG; the mouse table includes VISpm, VISl and VISam. Same in the 3D subset (75/96 human MTG; 44/53 mouse VISp). | Table 1, Methods and Results corrected; noted in "Changes". Numbers unchanged. |
| 10 | Moderate | **"Pre-registered" / Holm m = 5.** The pipeline's FINDINGS.md has a "Pre-Registration Lock". The plan was written the same day and only hashed locally; it was never publicly registered. Two of the five "primary hypotheses" are now dropped. | No pre-registration or Holm-family language in the paper. The morphology analyses are labelled exploratory with nominal p. The key p-values are <= 0.0017, except macaque/mouse R_in A_3D (0.019) and human/macaque A_3D (0.012). |
| 11 | Moderate | Table conventions: 42 cells carry the human-hierarchical L5 IT label (cell medians) and 34 cells are in the cross-species L5 IT table (donor means). | Captions now state the convention. **The 34 are a subset of the 42** (checked); the draft implied they were different cells. |
| 12 | Minor | Title over-claimed ("slice-truncation controls"); labels said "version 4"/"4.0.0"; affiliation capitalisation; internal codes (H1-H5, Study 81) in figure titles; truncated figure titles; "jump", "conservation", "almost certainly", "essential". | Published title restored; "version 2"/"2.0"; Figures 3-4 redrawn from the re-analysis; Figure 5 dropped. |
| 13 | Minor | The Zenodo notes claimed "zero-shared-code independent second-implementation verifiers". The data manifest lacked URLs for the dendrite and cut-depth files. | Factual scope-of-verification paragraph; `data_sources_v2.json` added (URL + SHA-256). |

Units of replication: species comparisons use donor means (Mann-Whitney, donor bootstrap). Cell-level
regressions use donor-clustered CR1 SEs with t(G-1). This is appropriate. One human donor contributes
several cells, but donor fixed effects did not change the depth result.

Novelty: the manuscript makes no priority claim. Prior work is now cited for the human L2/3 and L5
membrane specialisations (Eyal 2016; Kalmbach 2018; Beaulieu-Laroche 2018, 2021). The human > mouse
L2/3 R_in and tau differences are also visible in Berg et al. 2021's own data, so the new element is
only the same-cell normalisation by reconstructed area.

## What I recomputed (from scratch: `review/reanalysis.py`, statsmodels cluster OLS, own merges)

All source files matched their recorded SHA-256.

| Quantity | Pipeline / draft | My re-derivation | Agreement |
|---|---|---|---|
| Human cohort N, donors, subclasses | 281, 88, 9 | 281, 88, 9 | yes |
| log2 A_3D per 100 um depth (within subclass) | +0.701 [0.305, 1.097] | +0.701 [0.305, 1.097], p = 6.9e-4 | yes |
| log2 R_in per 100 um | -0.777 [-1.254, -0.299] | same, p = 0.0017 | yes |
| log2(R_in A_3D) per 100 um | not reported | -0.072 [-0.468, 0.323], p = 0.72 | new |
| R_in vs A_3D slope pooled / within | -0.846 (R^2 0.524) / -0.681 | same; reverse-regression slopes -1.62 / -1.58 | yes (+ bracket) |
| Sag coefficient (within subclass) | -2.44, R^2 0.754 | -2.44; implied-peak R_in -0.52 [-1.41, 0.37] | reproduced but definitional |
| Berg L2/3: A_3D, R_in, R_in A_3D ratios | 1.68, 2.05, 3.00 | 1.68 [1.46,1.92], 2.05 [1.60,2.66], 3.00 [2.51,3.60] | yes |
| Berg R_in A_3D human / mouse | 16.25 / 5.41 | 16.25 / 5.41, p = 1.9e-11 | yes |
| L5 IT R_in A_3D human / macaque / mouse | 30.47 / 28.19 / 19.93 | same; ratios 1.08 [0.88,1.39], 1.53 [1.31,1.78], 1.41 [1.11,1.71] | yes |
| L5 IT A_3D human / macaque | 20,323 / 29,033 | same; ratio 0.70 [0.57,0.88], p = 0.012 | yes |
| 3-species model human-macaque coefficient | +0.006 [-0.373, 0.386], p = 0.974 (70 cells, 49 donors) | same | yes |
| Scala cohorts | 1,328 @25 C / 184 @34 C, "matched" | 1,329/185 meta rows; 34 C set has blockers, 2020, 8 mice, L5 only, mostly SST+ | numbers yes, "matched" no |

`verify_paper3_v4.py` (a third implementation, QR-based) now recomputes 51 deterministic macros and passes 51/51.
Bootstrap intervals come only from `reanalysis.py` (seeded).

Bibliography: all 10 DOIs resolved on Crossref, with matching titles, volumes and pages (Dalley 2026 Cell Rep 45:118269;
Berg 2021; Kalmbach 2021; Kalmbach 2018; Dembrow 2024; Beaulieu-Laroche 2018, 2021; Moradi Chameh 2021;
Golowasch 2009; Eyal 2016). I checked the abstracts of Eyal 2016, Kalmbach 2018 and Beaulieu-Laroche 2021 for the claims attributed to them.
Removed: Rall 1959 (only used for the dropped "law"), Scala 2021 (temperature section dropped).

## Changes made (all inside `papers/paper3_v4/`)

- `paper3_v4.tex`: rebuilt on the published v1 text (Sections 1-3.4, Discussion para 1, Tables 1-3,
  Figures 1-2 unchanged, apart from the Table 1 region labels). New: an intro paragraph with prior work, a Methods
  paragraph on reconstructions and depth plus a statistics paragraph, Section 3.5 (depth; R_in vs area;
  L2/3 human vs mouse; L5 IT three species), two Discussion paragraphs, Scope of verification,
  the AI statement as specified, and Changes from the previous version. Abstract 242 words. Date line
  "11 December 2026 (version 2)"; affiliation "Independent researcher, Istanbul, Türkiye".
- Removed: sag regression, temperature section, eta_vis, perisomatic/apical split, Holm m = 5, Figure 5,
  `tab_cross_species_and_temp.tex`, old fig3/fig4/fig5 PDFs.
- New: `fig3_depth_and_area.pdf`, `fig4_species_area_rin.pdf`, `tab_human_subclasses_morpho.tex` (regenerated,
  adds depth and R_in A_3D, drops C_anat/sag), `tab_cross_species_morpho.tex`, `data_sources_v2.json`,
  `review/reanalysis.py`, `review/reanalysis_results.json`, `review/reanalysis_stdout.txt`.
- `make_tables_figs.py`: rewritten. It builds `numbers.tex` (109 macros) and Tables 4-5 from the re-analysis JSON
  and applies the Table 1 region correction.
- `numbers.tex`: dropped the sag, temperature, eta, perisom and apical macros. Kept values are unchanged
  (281/88, +0.701, -0.777, -0.846, 0.524, -0.681, Berg and L5 values). Added CI, p and ratio macros.
  `lFiveHumMacAdjP` is now 0.97 (was 0.974, rounding only).
- `verify_paper3_v4.py`: Scala and sag code removed; checks added for the new macros; output relabelled.
- `zenodo_metadata.json` (version 2.0, description 1,196 characters), `README.md`, `SHA256SUMS.txt` regenerated.
- Build: pdflatex x2, 0 errors, 0 undefined references, 0 Overfull hbox (two harmless Underfull boxes in the URL paragraph).

## Remaining caveats (stated in the paper)

R_in A_3D is not R_m. The macaque depths are estimates. The reconstructed L5 IT subset is small and may not be
representative. The L2/3 comparison confounds species with area. Spines are not reconstructed. All
morphology analyses are exploratory. No human peer review.

## Final title

Subclass composition and within-subclass differences in layer-5 input resistance across human, macaque and mouse cortex

## Final Zenodo description (1,196 characters)

Version 2 of this preprint (version 1.0 published 8 December 2026). We re-analysed public cortical Patch-seq data (Allen Institute; Dalley et al. 2026, Kalmbach et al. 2021, Berg et al. 2021). Intratelencephalic (IT) neurons made up 92.9% of sampled human layer-5 cells (241 cells, 97 donors) and 48.8% of macaque cells (80 cells, 34 donors). Including subclass in a donor-clustered regression attenuated the human-macaque input-resistance coefficient from 80.6 to 32.3 MOhm; within L5 IT the human donor mean remained 39.9 MOhm higher. Version 2 adds exploratory analyses of cells with same-cell dendritic reconstructions: within human subclasses, cells deeper below the slice surface had larger reconstructed area and lower input resistance; human L2/3 IT cells had larger reconstructed area and higher input resistance than mouse cells; in a small L5 IT subset (34 human, 9 macaque cells) human cells had smaller reconstructed area and no human-macaque difference in area-scaled resistance was detected, with an interval too wide to establish similarity. Files: preprint PDF, LaTeX source, analysis and verification code, aggregate outputs. No source data are redistributed. Not peer reviewed.

## For the coordinating session

1. `zenodo_metadata.json` uses the legacy deposit fields. The v1 record was created with the InvenioRDM schema
   (`.draft_metadata.json` in the first-submission folder). Map the fields (rights cc-by-4.0, version "2.0",
   affiliation, ORCID) when you create the new version from record 24984722.
2. Reproducibility zip: include `papers/paper3_v4/` (with `review/`) and the unchanged `papers/paper3_v3/` code and manifest.
   **Do not** include `pipelines/paper8_patchseq_morpho_v1/` or `papers/paper8_v1/` as they are. Their FINDINGS and plan
   still use "pre-registration lock" wording, and the paper8 draft contains the sag and temperature claims rejected above.
   If they must be included, add a note.
3. `review/reanalysis.py` reads the source CSVs from `/var/tmp/...` paths. That is fine for the archive, but `fetch`
   instructions exist only via the manifests (no download script for the version-2 files).
4. Alp may want to know that v1's "human MTG / mouse VISp" label for the Berg cohorts was inaccurate. It is corrected in v2,
   and no number changes.
