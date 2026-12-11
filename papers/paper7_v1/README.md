# Somatodendritic locus, ground-truth neurotransmitter verification, developmental hemilineage independence and three-hop disinhibitory cancellation of descending-to-ascending gating across the Drosophila neck connective

Companion follow-up preprint (`v1.0`) by **Alp Albayrak** ([ORCID: 0009-0008-9737-4477](https://orcid.org/0009-0008-9737-4477)), extending Paper 4 (Descending cholinergic pathways to ascending neurons across whole-CNS Drosophila connectomes, DOI: 10.5281/zenodo.24954412).

## Package Contents

- `paper7_v1.pdf` and `paper7_v1.tex`: compiled manuscript and LaTeX source (zero hardcoded empirical numbers; all quantities imported via `numbers.tex`).
- `numbers.tex`, `tab_compartment_verified.tex`, `tab_threehop_homolog.tex`, and `fig1_compartment_and_verified_nt.pdf`, `fig2_hemilineage_and_cross_sex.pdf`, `fig3_three_hop_disinhibition.pdf`: programmatically generated LaTeX macros, tables, and vector figures built by `make_tables_figs.py`.
- `verify_paper7.py` and `verification.txt`: zero-shared-code independent second-implementation verifier and its line-by-line parity log (`0` discrepancies against `numbers.tex`).
- `zenodo_metadata.json`: turnkey Zenodo REST deposit metadata linking companion DOI `10.5281/zenodo.24954412` (`relation: continues`).
- `LICENSE-code.txt` and `SHA256SUMS.txt`: MIT code license and cryptographic SHA-256 manifest covering every release artifact in this directory.

## Data Provenance

Derived from compartment-split MaleCNS v0.9 and BANC v888 releases (Bates et al. 2025, Harvard Dataverse doi:10.7910/DVN/7WTH1N, CC BY 4.0). Exact upstream SHA-256 digests are recorded in pipelines/paper7_neck_compartment_v1/study76_neck_controls_results.json.

## Reproduce

From this directory (`papers/paper7_v1/`), with Python 3.11+ (`numpy`, `scipy`, `pandas`, `pyarrow`, `matplotlib`) and TeX Live (`pdflatex`, `lmodern`, `booktabs`, `microtype`, `xurl`):

```sh
python ../../pipelines/paper7_neck_compartment_v1/extract_neck_compartment_tables.py && python ../../pipelines/paper7_neck_compartment_v1/analyze_neck_controls_study76.py
python verify_paper7.py
python make_tables_figs.py
pdflatex -interaction=nonstopmode -halt-on-error paper7_v1.tex
pdflatex -interaction=nonstopmode -halt-on-error paper7_v1.tex
sha256sum -c SHA256SUMS.txt
```
