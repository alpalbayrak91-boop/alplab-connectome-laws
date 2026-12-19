# Layer-5 input resistance across human, macaque and mouse cortex (version 2.1)

Version 2.1 of Zenodo concept DOI `10.5281/zenodo.24984721` (version 2.0: `10.5281/zenodo.25104866`, in `../paper3_v4/`; version 1.0: `10.5281/zenodo.24984722`).

## Changes in version 2.1
- **Critical erratum (Section 3.4):** Replaced the erroneous `36/162` human hierarchical L5 IT cluster count (and removed the accompanying `26 donors / 176.9 MOhm / p=0.016` subset), which came from a misaligned `cluster_label_Hierarchical` column in `exc2026_human_ephys.csv` (`8.24%` agreement with metadata). Joining on `specimen_id = cell_id` to `exc2026_human_meta.csv` confirms `162/162` measured and `224/224` total cross-species L5 IT cells map 100% to human `L5 IT_1`--`L5 IT_7`.
- **Tissue paradigm stratification:** Separated acute brain slices from organotypic cultures (`cross_paradigm`), reporting both mean of donor means and mean of donor medians, plus paradigm-stratified `Z_cut` depth regressions and first-order pre-sag `Rin,peak` sensitivity.
- **Consolidated provenance:** `data_sources_v2_1.json` verifies SHA-256 digests and acquisition/re-verification dates for all 18 public Allen Institute source CSVs.
- **Ethics & attribution:** Added secondary-analysis ethics note and Allen Institute attribution.

## Rebuild
```sh
python compute_v2_1_audit.py
python verify_paper3_v4_1.py
pdflatex -interaction=nonstopmode paper3_v4_1.tex
pdflatex -interaction=nonstopmode paper3_v4_1.tex
```

Licences: text CC BY 4.0; code MIT (`LICENSE-code.txt`); Allen Institute source data are not redistributed.
