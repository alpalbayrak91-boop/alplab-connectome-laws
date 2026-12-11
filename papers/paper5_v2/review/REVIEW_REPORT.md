# Referee report and editorial changes: Paper 5 (larval *Drosophila* sibling-synapse path lengths)

Reviewer: Claude (AI referee and editor, working for the coordinating session), 11 December 2026.
Manuscript: `papers/paper5_v2/paper5_v2.tex` (never published before this revision).

## Verdict

**Publish after the edits made here.** The data handling is sound and every number I recomputed from the raw download agreed with the manuscript. The original text, however, presented a mathematical identity and several geometric expectations as findings, lacked null models for its most striking claim, called an internal plan "pre-registered", and misstated the data licence. After rewriting, the paper is a short descriptive study whose claims match the evidence. The results are modest: most of the headline relation is expected from arbor geometry, and the paper now says so.

## Issues found

| # | Severity | Issue | Action |
|---|---|---|---|
| 1 | Major | "Exact 0.0000000000 µm unipolar trunk cancellation across 36,573 connections" was presented as a result. For two synapses beyond the split node, the soma-to-split cable cancels in \|L(i) − L(j)\| by construction. My code gives a maximum difference of 1e-12 µm, which is floating-point noise. | Deleted as a result; one sentence in Methods states that D_L does not depend on the choice of root along the shared trunk, and calls it an identity. |
| 2 | Major | "Strongly bimodal (51.6% with \|r\| > 0.8)" was presented without a null. For n = 4 the null distribution of Pearson r is uniform, and the median k is 6. Under within-connection permutation of L_post, 9.7% of connections are expected above 0.8 (analytic normal null 8.4%). The excess is real but geometric: contacts are nearly collinear (median 90% of positional variance on the first axis). The fraction with \|r\| > 0.8 rises from 32% (null 7%) to 72% (null 14%) across linearity terciles. Straight-line soma-to-contact distances, which contain no neurite information, give \|r_E\| > 0.8 in 58.7%. | Reframed as the expected consequence of contacts strung along co-running neurites, with the null and the geometric controls reported and shown in Fig. 2B–C. The word "bimodal" is no longer used as a finding. |
| 3 | Major | Ipsilateral vs contralateral "polarity inversion" and "counter-directional fasciculation passively stabilising L_pre + L_post". The mean difference is real (ρ_cov +0.129 vs −0.140; t = −20.1, reproduced). But laterality explains only 3.3% of the variance in ρ_cov, and both signs are common in both groups. The straight-line proxy reproduces the direction of the difference (r_E +0.21 vs −0.20) and accounts for about a quarter of it. Nothing supports "stabilising". The split was a post hoc follow-up. | Interpretive phrases were removed. The difference is described as where the somata lie relative to the contacts, and it is labelled exploratory. |
| 4 | Major | "Isometric scaling β = 1.020, 97.6% collapse of 16-class variance." The coefficient and the R² values reproduce exactly, but: (a) class alone explained only 4.3% of the variance, so the "collapse" is of a small quantity; (b) D_L and D_E come from the same synapse pairs, and along a single unbranched stretch \|ΔL\| ≥ Euclidean distance, so a slope near 1 mainly says that tortuosity does not change with scale; (c) D_E alone gives R² = 0.742. It is not a strict identity: \|ΔL\| ≤ D_E in 35% of two-contact connections. | Reframed as largely expected from geometry. The informative quantity, the ratio D_L/D_E, is now emphasised: class medians range 1.00–1.24, and class explains 0.5% of its variance. "Isometric", "collapse" and "law-like" wording was removed. |
| 5 | Moderate | TOST equivalence. The unit is the neuron (correct, no pseudo-replication at the contact level). The ±10% margin was set internally and has no external justification. The p-values of 10^-120 were uninformative. 34% of presynaptic and 50% of postsynaptic arbors lie outside ±10%, and the 40–100 µm postsynaptic bin is 0.881, outside the margin. The 2–4% departure is not a binning artefact: within-bin separation ratios are 0.996 and 0.993, and separation-normalised ratios are 0.981 and 0.961. | The text reports CIs inside the margin, states that equivalence holds for the population average only, reports the neuron-level spread, and describes the margin as a convention. "Twig sharing" is now labelled an untested explanation. |
| 6 | Moderate | Bilateral homolog ρ = 0.523 (507 pairs; within-class null mean 0.08). Reproduced, but 3D spread alone correlates more strongly between homologs (ρ = 0.557). The spread-adjusted residual gives ρ = 0.285 (null upper 95% 0.13). "Neuroblast lineage geometry specifies arbor dispersion" was unsupported. | Added the D_E and residual correlations (Fig. 3B) and removed the lineage claim. Note: L–R homologs are not independent replicates (N = 1 animal). |
| 7 | Major | "Pre-registered (Holm m = 5, SEED = 20261211)". The plan file (`ON_ANALIZ_PLANI.md`) has mtime 06:32:45 UTC; the first raw batch is 06:36 UTC. So it was written about 4 minutes before the download, but it is internal, unpublished, and was first committed to git together with the results (commit 4442938, 07:24 UTC). The bimodality and ipsi/contra analyses are not in the plan. | Now described as "an internal analysis plan … not publicly registered", with a list of the analyses added after the first results. Holm/SEED language removed (all five planned p < 0.001, so correction is moot). |
| 8 | Moderate | Licence. The paper said the L1EM data are CC BY-SA 4.0. Virtual Fly Brain lists the Winding, Pedigo et al. (2023) data set as **CC-BY_4.0**. Some neurons on the same server also belong to earlier data sets listed as CC-BY-SA_4.0 (e.g. the VFB page for L1EM:2935173 shows both). | Text corrected. The paper stays **CC BY-SA 4.0**: it is compatible with both source licences, it is the safe choice if any redistributed derivative (the repository's subsample fixtures) comes from CC BY-SA neurons, and it matches the author's other papers. |
| 9 | Minor | "3,066 neurons". Winding et al. report 3,016. The extra 50 skeletons carry "mw brain accessory neurons" (3,016 = "mw brain and inputs"). | Now explained; sensitivity analysis without the 50 gives slope 1.023 and class ΔR² 0.0012. |
| 10 | Minor | Bibliography. All 10 original DOIs exist with correct authors, year and journal (Crossref). But the Albayrak 2026 entry carried the title of an unpublished later revision, not that of DOI 10.5281/zenodo.25047234 (checked via the Zenodo API). The intro also attributed calibre-weighted delay results to that DOI, and they are not in the published record. The claim "Schneider-Mizell 2025 measured 15 µm bouton clumping" could not be verified. | Title corrected; claims restricted to what the published record and abstracts state. Added Liu et al. 2022 *Curr. Biol.* (synapse location and PSP amplitude in adult fly), verified via Crossref and Europe PMC. |
| 11 | Minor | Fig. 1A drew the multivariable slope with an arbitrary intercept (0.04) over a bivariate plot. Fig. 3B was titled "Lineage stereotypy". | Figures regenerated: actual bivariate least-squares fit; neutral titles; null ranges shown. |
| 12 | Minor | The H4 variance-ratio statistic (mean log2 −0.66 vs median ratio 1.077) looked contradictory. Its log-mean is dominated by connections with ρ_cov near −1. | Replaced by the equivalent ρ_cov (mean +0.043, CI +0.028 to +0.058, reproduced). |
| 13 | Minor | Hype and unsupported asides: "600 million years", "ruling out brain-wide active delay-line equalization", "first … whole-brain", the Kenyon-cell lobe explanation, the spike-initiation-zone generalisation, "definitive". | Removed. |
| 14 | Check | "First-instar female": confirmed. Winding et al. methods: 6-hour-old female first-instar larva. | Kept. |
| 15 | Check | "434 without soma = sensory": confirmed. All 434 have class "sensories". Classes are mutually exclusive (35 skeletons have none). All 3,066 skeletons are connected trees. 30 skeletons have several soma tags. | Stated in Methods. |

## Recomputation (independent of the pipeline)

The scripts in `review/` were written from scratch and do not import or copy pipeline code.

- `fetch_annotations_anon.py` re-fetches annotations from the public CATMAID server anonymously (CSRF cookie only, no token).
- `build_tables_from_raw.py` parses the 52 cached raw `compact-detail` batches and computes geodesics with `scipy.sparse.csgraph.dijkstra`. The pipeline uses a hand-written BFS.
- `recompute_claims.py` runs the regressions with statsmodels cluster-robust SEs and adds new nulls and controls.
- `h5_pipeline_pairs.py` and `supplementary_checks.py` add the homolog extras, the ρ_cov CI and the extended pair set.

Agreement with the manuscript:

| Quantity | Manuscript | Re-derivation |
|---|---|---|
| skeletons / soma / split | 3,066 / 2,632 / 2,971 | identical |
| links / unique contacts / merged / autapses | 354,596 / 334,472 / 20,124 / 786 | identical |
| connections k≥2 / k≥4 / zero-D_E before dedup | 58,116 / 26,343 / 938 | identical |
| median D_L,pre / D_L,post / D_E | 3.58 / 3.37 / 3.37 | identical |
| H1 n, neurons, classes | 54,837, 2,447, 16 | identical (see note) |
| R² class / +k,L / D_E,k,L / full | 0.0433 / 0.0935 / 0.7430 / 0.7441 | identical |
| β log2 D_E (95% CI) | 1.020 (1.013–1.028) | 1.0205 (1.0133–1.0276) |
| class table (16 rows × 5 values) | Table 1 | identical |
| within-arbor pre: n, geo, CI, median | 2,244; 0.978; 0.972–0.984; 0.989 | identical |
| within-arbor post: n, geo, CI, median | 2,397; 0.957; 0.949–0.964; 0.974 | identical |
| k≥4: n, mean ρ_cov, CI | 24,392; +0.043; +0.028 to +0.058 | identical |
| \|r\|>0.8 / >0.8 / <−0.8 | 51.6 / 27.9 / 23.7% | identical |
| ipsi n, ρ_cov / contra n, ρ_cov / diff, t | 16,595, +0.129 / 7,753, −0.140 / −0.269, −20.1 | identical |
| homolog pairs, ρ D_L, ρ tortuosity, null | 507, 0.523, 0.289, 0.082 | 507 pairs (pipeline list): 0.523, 0.289, 0.083; own parsing: 508 pairs, 0.523 |
| extended pairs, ρ | 601, 0.503 | own parsing: 602, 0.505 |

Note: my first H1 run included one connection with \|ΔL\| < 1e-6 µm (floating-point zero, log2 ≈ −40). That inflated residual variance (R² 0.7355). With the pipeline's 1e-6 threshold the agreement is exact. The 1-pair differences in homolog parsing come from a handful of neurons with ambiguous, multiple pair annotations.

New quantities computed only in the re-analysis:
- permutation null 9.7%
- linearity terciles
- r_E
- adjusted contra effect −0.20
- laterality R² 3.3%
- separation-normalised ratios 0.981 / 0.961
- neurons outside ±10%: 34% / 50%
- homolog ρ for D_E (0.557) and residual (0.285)
- 35% \|ΔL\| ≤ D_E for k = 2
- class R² on tortuosity 0.5%

`verify_paper5_v2.py` (updated) recomputes 35 of the original values plus 14 new ones from the pipeline's intermediate tables, checks the Monte Carlo null within 0.3 percentage points, and checks the remaining 61 review-derived macros against `review/*.json`. Every macro used in the text is covered: **110/110 checks pass**.

## Changes made (all inside `papers/paper5_v2/`)

- `paper5_v2.tex`:
  - Rewritten throughout, shorter in claims.
  - New title. Abstract 245 words.
  - Exact author block; date "11 December 2026" (no "version 2").
  - Related work rewritten with a modest novelty statement.
  - Methods: data provenance, 3,016 vs 3,066, licence, identity remark, analysis-plan paragraph.
  - Results reframed as above, with the new controls.
  - Discussion with seven limitations.
  - New "Scope of verification" section.
  - The prescribed AI-use paragraph.
  - Bibliography corrected and one entry added.
  - Internal codes (Study 66, H1–H5, KONU, "zero-shared-code", file names) removed.
- `make_tables_figs.py`: rewritten. Builds `numbers.tex` (110 macros, typographic minus), both tables, and three regenerated figures from the pipeline JSON plus the review outputs.
- `numbers.tex`, `tab_*.tex`, `fig*.pdf`, `paper5_v2.pdf`: regenerated. pdflatex ×2 gives 0 undefined references, 0 overfull boxes, 9 pages.
- `verify_paper5_v2.py`, `verification.txt`: updated as described.
- `zenodo_metadata.json`:
  - version "1.0"
  - relation to 10.5281/zenodo.25047234 changed from "continues" to "references"; added "references" to the Winding DOI
  - new title and description (1,177 characters)
  - affiliation "Independent researcher, Istanbul, Türkiye"
  - licence cc-by-sa-4.0
  - notes rewritten
- `README.md`: rewritten.
- `review/`: scripts, outputs, this report.
- `SHA256SUMS.txt`: regenerated.

## Remaining caveats

- One animal; cable length is not delay; the ±10% margin is a convention. The pre/post and spread-adjusted homolog analyses are exploratory.
- Table 2 (distance-binned profile) and the five planned p-values come from the original analysis only. I reproduced the per-neuron summaries, not the coarse-bin table.
- Reproduction needs the raw download (about 140 MB) in `/var/tmp`; figures and macros read cached tables there.
- The pipeline's fetch script (outside this directory, not edited) contains a hard-coded CATMAID API token. Anonymous access works for reading (see `review/fetch_annotations_anon.py`). The coordinator may want to remove the token before the repository is public.
- The paper cites `https://github.com/alpalbayrak91-boop/alplab-connectome-laws` paths. The local `main` was 12 commits ahead of `origin` when I started, so the files must be pushed before publication.
- The old metadata listed Codex among the AI systems. The new text names Claude and Gemini, as in the prescribed paragraph; the coordinator should confirm.

## Final title

Path-length differences among sibling synapses in the larval *Drosophila* brain connectome largely follow their spatial spread

## Final Zenodo description

Descriptive analysis of path-length differences among sibling synapses (several synapses from one neuron onto the same partner) in the public whole-brain connectome of a first-instar Drosophila larva (Winding et al. 2023, Science 379:eadd9330; 3,066 skeletons, 58,116 connections with at least two contacts). Across 54,837 connections in 16 cell classes, presynaptic path-length dispersion closely tracks the 3D spread of the synapses (slope 1.02 on log scales; spread explains 74% of the variance, cell class adds 0.1%), a relation largely expected from arbor geometry. Within arbors, sibling and distance-matched non-sibling pairs differ in path length by similar amounts (ratios 0.98 presynaptic, 0.96 postsynaptic). Strong within-connection correlations between presynaptic and postsynaptic path lengths (52% of connections with |r| > 0.8, versus 10% by chance) are consistent with contacts lying along co-running neurites. Left-right homologous neurons have similar dispersion (Spearman rho 0.52, 507 pairs). Path lengths are cable lengths, not conduction delays. The numbers were checked by an independent re-analysis of the raw data; the work has not been peer reviewed.
