# Paper 4, version 3

**Descending cholinergic pathways reach ascending neurons through disproportionately GABAergic interneurons: a controlled analysis of two whole-CNS *Drosophila* connectomes**

Alp Albayrak, independent researcher, Istanbul, Türkiye (ORCID 0009-0008-9737-4477). Version 3, 11 December 2026.
New version of Zenodo record 10.5281/zenodo.24954412 (concept DOI 10.5281/zenodo.24945667).

Version 3 keeps the analyses and numbers of version 2 unchanged and adds: analyses by postsynaptic
compartment (axon/dendrite split edge lists), relays restricted to lineage-assigned transmitter labels,
glutamate counted as excitatory, aggregation over AN hemilineages, a comparison of matched AN cell types
between the two datasets, three-synapse paths, and a repeat of the BANC compartment analyses on the v2
synapse set. The manuscript keeps the version-2 caveat that the BANC result is weaker and threshold-sensitive.

## Files

| File | Content |
| --- | --- |
| `paper4_v3.tex`, `paper4_v3.pdf` | manuscript |
| `numbers.tex`, `tab_*.tex`, `fig*.pdf` | every number macro, table and figure, built by `make_tables_figs.py` |
| `make_tables_figs.py` | builds the above from the analysis outputs (no hand-typed numbers) |
| `verify_paper4_v3.py`, `verification.txt` | second implementation that recomputes the version-3 macros from the intermediate compartment tables |
| `review/` | referee report and the referee's own re-implementation (`recompute_v3_claims.py`, `input_composition.py`, `gt_label_structure.py`) with outputs |
| `zenodo_metadata.json` | deposit metadata |
| `LICENSE-code.txt`, `SHA256SUMS.txt` | MIT licence for the code; checksums |

## Rebuild

From this directory, with the repository's Python environment (numpy, scipy, pandas, pyarrow, matplotlib) and TeX Live:

```sh
python ../../pipelines/paper7_neck_compartment_v1/extract_neck_compartment_tables.py   # needs the raw split tables (see below)
python ../../pipelines/paper7_neck_compartment_v1/analyze_neck_controls_study76.py
python review/recompute_v3_claims.py --out review/recompute_results.json            # needs the BANC split v2 table
python review/input_composition.py
python make_tables_figs.py
python verify_paper4_v3.py
pdflatex paper4_v3.tex && pdflatex paper4_v3.tex
```

The version-2 analyses are in `../../pipelines/neck_controls_claude/` (`controls.py mcns|banc [threshold] [glu]`).

## Upstream data (not redistributed)

- MaleCNS v0.9 (Janelia FlyEM, https://male-cns.janelia.org/download/, CC BY): annotation table, transmitter table
  (`consensus_nt`, `ground_truth`), body-to-body weights; compartment-split edge list `malecns_09_split_edgelist.feather`
  and metadata `malecns_09_meta.feather` (SHA-256 in `../../pipelines/paper7_neck_compartment_v1/study76_neck_controls_results.json`;
  source: `gs://lee-lab_brain-and-nerve-cord-fly-connectome/compiled_data/malecns_09/`, the BANC team's compiled data, object dated 2026-05-06, 4,951,221,930 bytes).
- BANC v888 (Harvard Dataverse, doi:10.7910/DVN/7WTH1N, CC BY 4.0): `banc_888_meta.feather`,
  `banc_888_edgelist_simple_v2.feather` (used by version 2), `banc_888_edgelist_split_v3.feather` (main compartment analyses),
  `banc_888_edgelist_split_v2.feather` (replication; SHA-256 `eedae975bca274db439f085707808aec3615b6bcc26448a21f300b7d93bc17d7`).
