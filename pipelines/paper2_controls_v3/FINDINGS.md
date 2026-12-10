# Paper 2: independent audit and control analysis (December 2026)

## Verdict
The raw observation holds: sibling synapses (k >= 2 from one presynaptic cell onto one excitatory target) of
perisomatic-targeting cells (PTC) differ about half as much in axonal path length as those of distal-targeting
cells (DTC). The earlier interpretation does not hold. The difference is explained by the spatial spread of the
siblings; at equal spread the class difference vanishes, and within an axon siblings differ exactly as much as any
two boutons at the same separation. There is no evidence of class-specific isochronicity.

## What was recomputed
- `controls.py` -> `controls.json`, `arrays.npz` (input: `synapses_3d_all.parquet`, `nodes_v_all.parquet`; new code).
- `column_replication.py` -> `column_replication.json`, `column_arrays.npz` (input: Zenodo doi:10.5281/zenodo.16905603,
  `cell_types.csv`, `inhibitory_synapses_onto_column.csv`, `skeletons_swc.zip`; no credentials; not redistributed).
- `papers/paper2_v3/make_tables_figs.py` builds all tables, figures and `numbers.tex`.

Primary quantity: D_L = mean absolute pairwise difference of soma-to-bouton axonal path length among siblings (um);
D_E = mean pairwise straight-line distance between siblings. One value per presynaptic cell (median over >= 3
connections). 349,476 synapses retained (within 5 um of the axon skeleton), 59,168 multi-synapse connections.

A third, separate short script (orchestrator cross-check, not in the repo) reproduced the headline numbers from the
same table: PTC 83 cells 22.3 um, DTC 62 cells 44.4 um, Mann-Whitney p = 3.1e-15, D_E 27.4 vs 63.6 um, fold 1.85
unadjusted -> 0.98 after adjusting for log2 D_E.

## Claims: before -> after
| Claim in the earlier draft | Verdict | Numbers |
|---|---|---|
| PTC 2.0-2.7x tighter "arrival-time" dispersion than DTC (53.1 vs 117.3 microseconds, p = 8e-17) | HOLDS as morphology in um; times dropped as findings | D_L 22.3 um (83 PTC) vs 44.4 um (62 DTC); ratio 1.99, CI 1.73-2.25; p = 3e-15; AUC 0.88. SD: 17.8 vs 35.4 um. Column data: 24.7 vs 47.4 um, ratio 1.92 (CI 1.60-2.22), 58/54 cells |
| Gap is "intrinsic" (survives path-length, soma-distance, multiplicity controls; "101.3% preserved") | KILLED | D_E 27.4 vs 63.6 um (ratio 2.32). Regression (42,047 connections, 145 cells): fold 1.81 unadjusted; 1.83 with k and path length; 0.98 (CI 0.92-1.03, p = 0.39) with log2 D_E; 1.03 (CI 0.98-1.07) flexible; 1.00 (CI 0.91-1.10) with target-soma distance alone. Column: 2.10 -> 0.96 (p = 0.22). Strata of D_E: 1.00 below 20 um, 1.10 at 20-40, 1.23 at 40-80, 1.26 above 80 |
| (implied) PTC axons equalise delays to a target | NO EVIDENCE | Sibling / matched non-sibling ratio 1.00 (CI 0.98-1.02) for PTC (80 cells) and DTC (57 cells); mean percentile 0.506 in both |
| (new) residual arbor difference | NEW, modest | Two boutons 32-160 um apart: DTC 1.15-1.25x PTC (66.7 vs 54.3 um at 100-130 um, p = 2e-7); same for siblings and non-siblings |
| PTC tighter than excitatory axons (1.54x) | SHRUNK / reversed by compartment | Raw 22.3 vs 29.7 um (1.33, p = 0.003). Same compartment: excitatory smaller (22.3 vs 26.0; 33.9 vs 40.9 um). At equal spread excitatory 1.09x PTC |
| FFI coincidence window (+0.615 ms) | DROPPED | depends on assumed velocities and dendritic landing distance |
| Chandelier cartridges | DROPPED | not in local tables |
| GCaMP, Neuropixels, refractory bias, LFP, resolvent | DROPPED | unrelated to the core claim; not recomputed |
| Time conversion | labelled conversion only | 0.25 / 0.5 / 1.5 m/s: PTC 89 / 45 / 15, DTC 177 / 89 / 30 microseconds |

Robustness: 18 subsets, ratio 1.58-2.88, no CI includes 1; spread ratio always >= dispersion ratio. STC (7) and
ITC (12) too few to interpret.

## Closest published work
1. Schneider-Mizell et al., Nature 640, 448-458 (2025), doi:10.1038/s41586-024-07780-8. Same volume; "clumped"
   feature (siblings within 15 um along the axon). Per-cell clumped fraction computed from their table: 0.50 PTC vs
   0.30 DTC. Largely implies our raw result. No soma-to-bouton path length, no within-connection dispersion, no
   timing, no sibling vs non-sibling test.
2. Budd et al., PLoS Comput Biol 6, e1000711 (2010). Whole-arbor latency dispersion of basket cells about half that
   of spiny cells; not per target, no dendrite-targeting cells.
3. Micheva et al., Cereb Cortex 31, 3374-3392 (2021). Latency vs path length and myelin in single PV connections;
   no dispersion statistics, no class comparison.

## Checks on the input table
- No duplicate synapse ids; no duplicate positions within a presynaptic cell.
- Path length never more than 5 um shorter than straight-line distance (median ratio 1.91).
- 70,027 synapses shared with the column data: r = 0.999, median abs. difference 0.002 um, 90th pct 1.4 um,
  2.8% differ by > 10 um. Same skeleton files in effect.
- Per-cell D_L agreement Spearman 0.92 (125 cells); class labels agree for 80% of 160 shared cells.

## Limitations / not verified
- Single volume and animal; the column data is not a second dataset. H01 lacks class labels; V1DD tables not open.
- Table not rebuilt from the segmentation (CAVE token not used); fallback-skeleton cells not recorded.
- Only 3 PTC with fully extended axon. Skeleton distances below ~5 um imprecise.
- Path length is not delay. p-values uncorrected.
- Bibliography (13 entries) checked against Crossref / Zenodo API. Velocity values: Hu and Jonas 2014 (full text),
  Schmidt-Hieber 2008 (abstract only). The census text uses PeriTC/DistTC/SparTC/InhTC; PTC/DTC/STC/ITC are the
  public-table labels.
- Neuropixels data were not inspected.
