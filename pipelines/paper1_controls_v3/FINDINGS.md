# Paper 1: independent audit and control analysis (December 2026)

## Verdict
The paper is reduced to one finding, the Drosophila connectome result. It survives, as a smaller and honestly
positioned claim: ER5 ring neurons supply 6-14% of the synaptic input of an EL neuron and 0.4-2.4% of that of an
EPG neuron, in four connectomes. The qualitative observation is already in Hulse et al. 2021; we add effect size,
replication in three more animals, baselines and nulls. The human/mouse gene part, the C. elegans part and the
sleep simulation are dropped.

## Headline numbers (no synapse threshold)
| | Hemibrain v1.2 | FlyWire v783 | MaleCNS v0.9 | BANC v888 |
|---|---|---|---|---|
| ER5 share of EL input | 14.2 % | 12.6 % | 13.4 % | 5.9 % |
| ER5 share of EPG input | 2.37 % | 1.14 % | 1.52 % | 0.45 % |
| Share ratio [95 % CI] | 6.0 [5.4, 6.7] | 11.0 [8.8, 14.0] | 8.8 [7.5, 10.5] | 13.2 [8.5, 20.8] |
| Synapses-per-target ratio | 7.0 | 18.1 | 8.0 | 10.8 |
| ER5 cells preferring EL | 20/20 | 21/21 | 21/21 | 20/21 |

A separate short script (orchestrator cross-check, not in the repo) reproduced the BANC row from the raw edge list:
841 ER5->EL and 194 ER5->EPG synapses, mean cell share 5.88 % vs 0.45 %.

## What was recomputed
- `extract.py` streams the full edge lists (hemibrain 3.6 M rows, FlyWire 16.8 M, MaleCNS 151.9 M, BANC 11.8 M) and
  keeps every connection touching a ring (ER*, ExR*) or EB columnar neuron, no threshold, autapses removed.
- `analyze.py` computes per-target counts, input shares, per-ER5-cell preference, bootstrap CIs (10,000 resamples),
  AUC, thresholds 1/3/5/10, left/right subsets, second-source labels, the type-by-type matrix, two proportional
  nulls, the EB-restricted share, input composition and the ER5 output budget.
- No logic was taken from the earlier `controls_p1.py`; the earlier three-connectome numbers are reproduced exactly.
- Hemibrain source: `https://storage.googleapis.com/hemibrain/v1.2/exported-traced-adjacencies-v1.2.tar.gz`,
  sha256 `07d8946eb0c4e3a5cb23d5769c9817847494f9fcadbc0ca239eed7bbd5555cf7` (no credentials).

## Claims: before -> after
- ER5 -> EL >> ER5 -> EPG: HOLDS. Share ratio 8.8-13.2 (3 brains) -> 6.0-13.2 (4 brains, geometric mean 9.4);
  per-target ratio 8.0-18.1 -> 7.0-18.1; 82/83 ER5 cells prefer EL; AUC over target cells 1.00, 1.00, 1.00, 0.99.
- Threshold artefact: HOLDS. A >= 5-synapse threshold inflates the ratio 1.5-8.1x (BANC 87.5x reproduced).
- Specificity: SHRUNK. Ring neurons as a class slightly favour EPG (0.81-0.89), so the preference is not generic;
  but it is not unique to ER5: ER3a shows it too (5.7-13.4x), as do the two ExR3 cells. ER6 has no consistent
  preference by input share (0.6-2.4). EL is one of three main ER5 targets: other ER5 cells take 29-60 % of ER5
  output, EL 13-32 %, ExR1 16-29 %, EPG 3-12 %.
- Spatial opportunity: survives a coarse control. Only synapses inside the EB: 5.7 (hemibrain), 9.6 (FlyWire).
  Against an EB-wide proportional null ER5->EL is 2.5x and 2.1x expected, ER5->EPG 0.44x and 0.25x. MaleCNS and
  BANC tables have no region column, so two datasets only. Ring-proportional null (all four): ER5->EL 2.7-4.6x
  expected, ER5->EPG 0.23-0.40x.
- Sides and labels: left/right subsets 5.9-15.4; BANC with FAFB-derived labels (three more ER5 cells) 10.8
  instead of 13.2.
- Sleep simulation, "write protection", "bilinear gate", "plasticity teacher": DROPPED. The simulation is a model
  parameterised by the same numbers and adds no evidence; EL's function is unknown and it has never been recorded.
- Human/mouse receptor genes and HTR3A: DROPPED. Hodge et al. 2019 already state "the mouse CGE interneuron marker
  HTR3A was not expressed in human CGE types" and list HTR3A/HTR3B among the most divergent genes.
- C. elegans: DROPPED. By the draft's own numbers the unc-31 excess is not significant against unconnected pairs
  (p = 0.144, 0.526, >= 0.98), the ser-4 effect rests on 8 worms and vanishes for normalised correlation, and the
  receptor comparison has n = 16 pairs.

## Three closest works and our difference
1. Hulse et al. 2021 (eLife 10:e66039): the qualitative observation in one brain, including "ER5 neurons also
   synapse onto EL neurons... This may allow ER5 neurons to impact activity throughout the EB circuit". We add
   effect size with CIs, three more animals including a male, baselines and nulls, the output budget and the
   threshold effect. We do not claim the discovery of the connection.
2. Liu et al. 2016, Raccuglia et al. 2019, Donlea et al. 2018: sleep physiology of ER5 and helicon cells (ExR1).
   None analyses EL; ours is anatomy only.
3. Wolff et al. 2025 (eLife 14:RP104764): transmitter expression and a sleep screen; lists EL as "likely to play a
   role"; reports that ER5 makes Dh31. Does not quantify the connection.

## Label audit
- ER5: predicted GABA in FlyWire, MaleCNS and BANC; FlyWire annotation also records Dh31. "Sleep-promoting" comes
  from physiology, not the connectome; the paper says "linked to sleep homeostasis".
- EL: FlyWire prediction GABA (17/17); MaleCNS and BANC octopamine (18/18 each); FlyWire `known_nt` octopamine,
  citing Sinakevitch & Strausfeld 2006 and Wolff et al. The paper says "probably octopaminergic, not verified
  independently".
- EPG: cholinergic in all datasets.
- Cell counts (hemibrain/FlyWire/MaleCNS/BANC): ER5 20/21/21/21, EL 18/17/18/18, EPG 46/47/46/45.
- All four typings descend from the hemibrain typology, so they are not independent.

## Limitations
- n = 4 brains, three female, twofold spread in the ratio; cells within a brain are not independent animals.
- Synapse detection differs: BANC has about 12x fewer ER5->EL synapses than hemibrain or MaleCNS.
- Denominators differ slightly between datasets (traced-only, proofread-only, untyped bodies included).
- The opportunity control is at whole-EB level and in two datasets only.
- Synapse counts are not strengths; the animals' sleep history is unknown. p-values are within-brain, uncorrected.

## Could not verify
- "Plitt et al. 2026" (cited in the earlier draft) was not found in Crossref or by web search; it is not cited.
- Berg et al. as a 2026 Cell paper was not confirmed; the bioRxiv preprint is cited.
- The EL-specific panel of Wolff et al. and the exact wording of Liu et al. 2016 on activation were not re-read.
- All 15 bibliography entries were checked against Crossref. Sinakevitch & Strausfeld is cited as 2006 (vol. 494);
  Crossref gives the online year 2005.
- `extracts/` (2.9 MB) holds derived subsets of the four public datasets; check their licences before the
  repository is pushed publicly, or delete the folder and regenerate with `extract.py`.
