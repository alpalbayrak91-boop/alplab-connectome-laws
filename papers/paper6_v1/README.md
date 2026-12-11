# Two-stage 3D resolution of ER5 to EL versus EPG connectivity in the Drosophila ellipsoid body: radial-shell overlap, local synaptic conversion and EM membrane contact area

Companion follow-up preprint (`v1.0`) by **Alp Albayrak** ([ORCID: 0009-0008-9737-4477](https://orcid.org/0009-0008-9737-4477)), extending Paper 1 (ER5 -> EL vs EPG across four Drosophila connectomes, DOI: 10.5281/zenodo.25047107).

## Package Contents

- `paper6_v1.pdf` and `paper6_v1.tex`: compiled manuscript and LaTeX source (zero hardcoded empirical numbers; all quantities imported via `numbers.tex`).
- `numbers.tex`, `tab_multiscale.tex`, `tab_ring_classes.tex`, and `fig1_membrane_and_multiscale.pdf`, `fig2_cable_overlap_and_radial_shells.pdf`, `fig3_eleven_ring_classes_cross_brain.pdf`: programmatically generated LaTeX macros, tables, and vector figures built by `make_tables_figs.py`.
- `verify_paper6.py` and `verification.txt`: zero-shared-code independent second-implementation verifier and its line-by-line parity log (`0` discrepancies against `numbers.tex`).
- `zenodo_metadata.json`: turnkey Zenodo REST deposit metadata linking companion DOI `10.5281/zenodo.25047107` (`relation: continues`).
- `LICENSE-code.txt` and `SHA256SUMS.txt`: MIT code license and cryptographic SHA-256 manifest covering every release artifact in this directory.

## Data Provenance

Derived from Janelia Hemibrain v1.2 (Scheffer et al. 2020; Hulse et al. 2021, CC BY 4.0) and FlyWire FAFB m783 (Dorkenwald et al. 2024; Schlegel et al. 2024, CC BY 4.0). Upstream attribution is documented in pipelines/paper1_controls_v3/extracts/LICENSE_AND_ATTRIBUTION.md.

## Reproduce

From this directory (`papers/paper6_v1/`), with Python 3.11+ (`numpy`, `scipy`, `pandas`, `pyarrow`, `matplotlib`) and TeX Live (`pdflatex`, `lmodern`, `booktabs`, `microtype`, `xurl`):

```sh
python ../../pipelines/paper6_eb_3d_overlap_v1/extract_hemibrain_eb_3d.py && python ../../pipelines/paper6_eb_3d_overlap_v1/fetch_flywire_eb_3d.py && python ../../pipelines/paper6_eb_3d_overlap_v1/analyze_eb_3d_overlap_study71.py --out-dir ../../pipelines/paper6_eb_3d_overlap_v1
python verify_paper6.py
python make_tables_figs.py
pdflatex -interaction=nonstopmode -halt-on-error paper6_v1.tex
pdflatex -interaction=nonstopmode -halt-on-error paper6_v1.tex
sha256sum -c SHA256SUMS.txt
```
