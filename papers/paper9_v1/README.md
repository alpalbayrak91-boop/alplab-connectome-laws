# Calibre-weighted axonal delay, lowest-common-ancestor trunk cancellation, and postsynaptic dendritic geodesics among sibling synapses of a cortical column

Companion follow-up preprint (`v1.0`) by **Alp Albayrak** ([ORCID: 0009-0008-9737-4477](https://orcid.org/0009-0008-9737-4477)), resolving mammalian cortical Limitations 2, 6, 7, 9 and the concluding within-axon timing test of Paper 2 (MICrONS cortical interneuron sibling-synapse dispersion, DOI: 10.5281/zenodo.25047234).

## Package Contents

- `paper9_v1.pdf` and `paper9_v1.tex`: compiled 9-page manuscript and LaTeX source (zero hardcoded empirical numbers; all 79 empirical quantities imported via `numbers.tex`).
- `numbers.tex`, `tab_mtypes_calibre_lca.tex`, `tab_controls_horserace.tex`, and `fig1_calibre_delay_collapse.pdf`, `fig2_within_axon_and_lca_myelin.pdf`, `fig3_dendritic_geodesic_and_loop_cov.pdf`: programmatically generated LaTeX macros, tables, and vector figures built by `make_tables_figs.py`.
- `verify_paper9.py` and `verification.txt`: zero-shared-code independent second-implementation verifier (Heavy-Light Decomposition tree LCA + Householder QR Liang-Zeger CR1 + rank-based Spearman) and its line-by-line 79/79 parity log (`0` discrepancies against `numbers.tex`).
- `zenodo_metadata.json`: turnkey Zenodo REST deposit metadata linking companion DOI `10.5281/zenodo.25047234` (`relation: continues`) and source archive DOI `10.5281/zenodo.16905603` (`relation: isDerivedFrom`).
- `LICENSE-code.txt` and `SHA256SUMS.txt`: MIT code license and cryptographic SHA-256 manifest covering every release artifact in this directory.

## Data Provenance

Primary 1-micrometre SWC skeletons (`skeletons_swc.zip`), dual automated/manual cell-type annotations (`cell_types.csv`), and column inhibitory synapses (`inhibitory_synapses_onto_column.csv`) from Schneider-Mizell et al. (2025, Nature 640:448-458, Zenodo DOI: 10.5281/zenodo.16905603, CC BY 4.0), cross-referenced against `vortex_manual_myelination_v0` from MICrONS v1412 (DOI: 10.1038/s41586-025-08790-w). No raw third-party source tables are bundled in this folder; exact SHA-256 digests are recorded in `../../pipelines/paper9_column_calibre_lca_v1/study97_column_calibre_lca_results.json`.

## Reproduce

From this directory (`papers/paper9_v1/`), with Python 3.11+ (`numpy`, `scipy`, `pandas`, `pyarrow`, `matplotlib`) and TeX Live (`pdflatex`, `lmodern`, `booktabs`, `microtype`, `xurl`):

```sh
python ../../pipelines/paper9_column_calibre_lca_v1/analyze_column_calibre_lca_dendritic_study97.py
python verify_paper9.py
python make_tables_figs.py
pdflatex -interaction=nonstopmode -halt-on-error paper9_v1.tex
pdflatex -interaction=nonstopmode -halt-on-error paper9_v1.tex
sha256sum -c SHA256SUMS.txt
```
