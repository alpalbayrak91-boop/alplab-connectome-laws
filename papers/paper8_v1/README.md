# Same-cell 3D morphology, electrotonic capacitance visibility, vibratome cut-depth truncation and recording-temperature calibration across mammalian cortical Patch-seq cohorts

Companion follow-up preprint (`v1.0`) by **Alp Albayrak** ([ORCID: 0009-0008-9737-4477](https://orcid.org/0009-0008-9737-4477)), extending Paper 3 (Layer-5 Patch-seq input resistance across human, macaque and mouse cortex, DOI: 10.5281/zenodo.24984722).

## Package Contents

- `paper8_v1.pdf` and `paper8_v1.tex`: compiled manuscript and LaTeX source (zero hardcoded empirical numbers; all quantities imported via `numbers.tex`).
- `numbers.tex`, `tab_human_subclasses_morpho.tex`, `tab_cross_species_and_temp.tex`, and `fig1_cut_depth_and_cable_scaling.pdf`, `fig2_cross_species_rm_eff_and_visibility.pdf`, `fig3_sag_and_temperature_calibration.pdf`: programmatically generated LaTeX macros, tables, and vector figures built by `make_tables_figs.py`.
- `verify_paper8.py` and `verification.txt`: zero-shared-code independent second-implementation verifier and its line-by-line parity log (`0` discrepancies against `numbers.tex`).
- `zenodo_metadata.json`: turnkey Zenodo REST deposit metadata linking companion DOI `10.5281/zenodo.24984722` (`relation: continues`).
- `LICENSE-code.txt` and `SHA256SUMS.txt`: MIT code license and cryptographic SHA-256 manifest covering every release artifact in this directory.

## Data Provenance

No cell-level donor or animal source CSVs are redistributed in this archive, respecting Allen Institute and Berg et al. terms of use; exact upstream URLs and 20 SHA-256 digests are listed in pipelines/paper8_patchseq_morpho_v1/data_sources_paper8.json.

## Reproduce

From this directory (`papers/paper8_v1/`), with Python 3.11+ (`numpy`, `scipy`, `pandas`, `pyarrow`, `matplotlib`) and TeX Live (`pdflatex`, `lmodern`, `booktabs`, `microtype`, `xurl`):

```sh
python ../../pipelines/paper8_patchseq_morpho_v1/analyze_patchseq_morpho_study81.py
python verify_paper8.py
python make_tables_figs.py
pdflatex -interaction=nonstopmode -halt-on-error paper8_v1.tex
pdflatex -interaction=nonstopmode -halt-on-error paper8_v1.tex
sha256sum -c SHA256SUMS.txt
```
