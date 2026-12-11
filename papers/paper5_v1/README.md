# Sibling-synapse cable-length dispersion follows 3D spatial spread across a whole insect brain, with commissural polarity inversion of pre-plus-post neurite paths

Companion follow-up preprint (`v1.0`) by **Alp Albayrak** ([ORCID: 0009-0008-9737-4477](https://orcid.org/0009-0008-9737-4477)), extending Paper 2 (MICrONS cortical interneuron sibling-synapse dispersion, DOI: 10.5281/zenodo.25047234).

## Package Contents

- `paper5_v1.pdf` and `paper5_v1.tex`: compiled manuscript and LaTeX source (zero hardcoded empirical numbers; all quantities imported via `numbers.tex`).
- `numbers.tex`, `tab_classes.tex`, `tab_within_arbor.tex`, and `fig1_scaling_collapse.pdf`, `fig2_within_arbor_and_fasciculation.pdf`, `fig3_bilateral_homologs.pdf`: programmatically generated LaTeX macros, tables, and vector figures built by `make_tables_figs.py`.
- `verify_paper5.py` and `verification.txt`: zero-shared-code independent second-implementation verifier and its line-by-line parity log (`0` discrepancies against `numbers.tex`).
- `zenodo_metadata.json`: turnkey Zenodo REST deposit metadata linking companion DOI `10.5281/zenodo.25047234` (`relation: continues`).
- `LICENSE-code.txt` and `SHA256SUMS.txt`: MIT code license and cryptographic SHA-256 manifest covering every release artifact in this directory.

## Data Provenance

Primary CATMAID tree skeletons and polyadic connectors from Winding et al. (2023, Science 379:eadd9330, Virtual Fly Brain L1EM, CC BY 4.0). No raw third-party source tables are bundled in this folder; exact SHA-256 digests are recorded in pipelines/paper5_l1em_controls_v1/fetch_manifest_sha256.json.

## Reproduce

From this directory (`papers/paper5_v1/`), with Python 3.11+ (`numpy`, `scipy`, `pandas`, `pyarrow`, `matplotlib`) and TeX Live (`pdflatex`, `lmodern`, `booktabs`, `microtype`, `xurl`):

```sh
python ../../pipelines/paper5_l1em_controls_v1/fetch_l1em_winding2023.py && python ../../pipelines/paper5_l1em_controls_v1/analyze_l1em_sibling_dispersion_study66.py
python verify_paper5.py
python make_tables_figs.py
pdflatex -interaction=nonstopmode -halt-on-error paper5_v1.tex
pdflatex -interaction=nonstopmode -halt-on-error paper5_v1.tex
sha256sum -c SHA256SUMS.txt
```
