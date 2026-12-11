# Paper 5 (v1) — Cross-phylum whole-brain audit: sibling-synapse cable dispersion in larval Drosophila (L1EM, Winding et al. 2023)

## Scope and relationship to Zenodo Paper 2 (`10.5281/zenodo.25047234`)
Paper 2 (`papers/paper2_v3/paper2_v3.pdf`) established in mouse visual cortex (`MICrONS`, `349,476` synapses, `59,168` multi-synapse connections) that between-class differences in sibling-synapse axonal path-length dispersion collapse onto 3D Euclidean bouton spread (`0.98x`, `p = 0.39`) and that within-axon sibling boutons match distance-matched non-sibling boutons (`1.00x`). Paper 2 noted three unresolved limits:
1. Single volume and species (mammalian multipolar neocortex only).
2. Coarse skeleton snapping (`<= 5 um` tolerance) and incomplete axons.
3. Presynaptic path length (`L_pre`) only, without postsynaptic dendritic path length (`L_post`) or total pre+post cable variance.

Paper 5 tests all three open questions on the complete first-instar *Drosophila melanogaster* brain connectome (`L1EM`, Winding et al., *Science* 379:eadd9330, 2023; `3,066` neurons, `334,472` deduplicated `(pre, post, T-bar)` contacts, `58,116` multi-synapse `k >= 2` connections), where every synaptic site is manually wired to its exact presynaptic and postsynaptic treenode.

## Claim -> Data -> Script -> Output -> Figure Provenance Table
| Claim | Source data | Script | JSON key | Manuscript target |
| :--- | :--- | :--- | :--- | :--- |
| `3,066` neurons (`2,632` soma-tagged, `2,971` `mw axon split`), `334,472` unique T-bar contacts (`20,124` same-T-bar multi-twigs collapsed; `938 -> 0` zero-`D_E` edges) | VFB L1EM CATMAID `22372397` (`CC BY-SA 4.0`) | `fetch_l1em_winding2023.py` | `dataset_summary`, `positive_and_methodological_controls` | Abstract, Sec. 2, Sec. 3.1 |
| Unipolar algebraic tree-trunk cancellation (`36,573` pure-axonal connections: `max |D_L_soma - D_L_split| = 0.0000000000 um`; `1,352` cross-split mixed: median `1.0767 um`) | `multisynapse_connections_winding2023.parquet` | `analyze_l1em_sibling_dispersion_study66.py` | `positive_and_methodological_controls` | Sec. 3.1, Fig. 3B |
| Isometric scaling `beta_{log2 D_E} = 1.02046` (`[1.01331, 1.02760]`, `R^2 = 0.74304`) and `97.58%` collapse of `16`-class `R^2` (`0.04332 -> 0.00105`, `54,837` connections) | `54,837` soma-tagged connections across `16` `ctd` classes | `analyze_l1em_sibling_dispersion_study66.py` | `H1_spatial_spread_and_class_collapse` | Table 1, Fig. 1A-B |
| Within-arbor sibling vs distance-matched non-sibling equivalence: presynaptic `0.97791` (median `0.98862`, `N = 2,244`, `+-10%` TOST `p < 1e-120`) and postsynaptic `0.95653` (median `0.97416`, `N = 2,397`, `+-10%` TOST `p < 1e-46`) | `334,472` unique T-bar contacts | `analyze_l1em_sibling_dispersion_study66.py` | `H2_*`, `H3_*` | Table 2, Fig. 2A |
| Bimodal `k >= 4` pre+post correlation (`51.63%` `|r| > 0.80`, `24,392` connections) and ipsilateral (`+0.12901`, `16,595` edges) vs contralateral (`-0.14046`, `7,753` edges; `t_CR1 = -20.14`) fasciculation inversion | `24,392` `k >= 4` soma-tagged connections | `analyze_l1em_sibling_dispersion_study66.py` | `H4_*` + `study66_fasciculation_bimodality_followup.json` | Sec. 3.4, Fig. 2B |
| Bilateral Left-Right homologous neuron-pair stereotypy (`507` strict pairs: `Spearman rho = 0.52300`, tortuosity `rho = 0.28931`, `p <= 0.00010` vs `0.08196` within-class shuffle and `-0.00010` global null) | `pair_partner_strict` (`507` pairs) & `extended` (`601` pairs) | `analyze_l1em_sibling_dispersion_study66.py` | `H5_bilateral_left_right_homolog_stereotypy` | Sec. 3.5, Fig. 3A |

## Closest published work (verified via Crossref)
1. Schneider-Mizell et al., *eLife* 5, e12059 (2016), `doi:10.7554/eLife.12059` — polyadic CATMAID connectors, synapse flow centrality (`mw axon split`), and multi-twig distribution in larval abdominal segments; no `D_L` vs `D_E` scaling or sibling vs non-sibling test.
2. Winding, Pedigo et al., *Science* 379, eadd9330 (2023), `doi:10.1126/science.add9330`, and Betzel, Puxeddu & Seguin, *PNAS* 121, e2320177121 (2024), `doi:10.1073/pnas.2320177121` — whole-brain L1EM connectome, 18 discrete cell classes, and shortest-path backbone wiring cost; no within-connection sibling dispersion or pre+post fasciculation polarity.
3. Schneider-Mizell et al., *Nature* 640, 448-458 (2025), `doi:10.1038/s41586-024-07780-8`, and Albayrak, Zenodo `doi:10.5281/zenodo.25047234` (2026) — presynaptic `D_L -> D_E` collapse in mouse V1 (`MICrONS`).

## Limitations
- Cable length (`um`) is not conduction or electrotonic delay (`ms`); neurite diameter is uncalibrated in L1EM skeletons and larval *Drosophila* lacks myelin.
- `N = 1` first-instar female larval brain (`507` bilateral homologous pairs within one animal).
- Small (`2.2%` presynaptic, `4.3%` postsynaptic) sub-unity local twig-sharing ratios are statistically detectable at `N > 2,200` cells even though well inside `+-10%` TOST equivalence.
