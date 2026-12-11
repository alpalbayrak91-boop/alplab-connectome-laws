# Layer-5 input resistance across human, macaque and mouse cortex (version 2)

Source of version 2 of the preprint by Alp Albayrak, "Subclass composition and within-subclass
differences in layer-5 input resistance across human, macaque and mouse cortex".
Version 1.0 is Zenodo record 10.5281/zenodo.24984722 (8 December 2026); its analysis code is in
`papers/paper3_v3/` of this repository and is unchanged.

Version 2 adds exploratory analyses of cells with same-cell dendritic reconstructions and of each
cell's depth below the slice surface (Section 3.5, Tables 4-5, Figures 3-4).

## Files

- `paper3_v4.tex`, `numbers.tex`, `tab_*.tex`, `fig*.pdf`: manuscript source; `paper3_v4.pdf`: built preprint.
- `make_tables_figs.py`: copies the version-1 tables and Figures 1-2 from `papers/paper3_v3/` and generates
  `numbers.tex` and Tables 4-5 from `review/reanalysis_results.json`. All numbers of the version-2 analyses
  enter the text through these files; the version-1 text and its numbers are unchanged.
- `review/reanalysis.py`: analysis of the reconstructed cells (statsmodels, donor-clustered OLS, donor
  bootstrap); writes `review/reanalysis_results.json` and Figures 3-4.
- `verify_paper3_v4.py`: separate implementation that recomputes the deterministic macros in `numbers.tex`
  from the source tables and writes `verification.txt` (bootstrap intervals are not recomputed).
- `review/REVIEW_REPORT.md`: referee report and list of changes for version 2.
- Source files, upstream URLs and SHA-256 digests: `papers/paper3_v3/data_sources.json` (version-1 files)
  and `data_sources_v2.json` (dendrite features, L2/3 morphology features and the tables of cell depth below
  the slice surface from https://github.com/AllenInstitute/human_patchseq_excitatory). No source data are
  redistributed.

## Rebuild

```sh
python review/reanalysis.py            # needs the source CSVs (paths at the top of the script)
python make_tables_figs.py
python verify_paper3_v4.py             # must end with "ALL n/n MACRO CHECKS PASSED."
pdflatex -interaction=nonstopmode paper3_v4.tex
pdflatex -interaction=nonstopmode paper3_v4.tex
```

The analyses are exploratory and use nominal p-values. Code is under the MIT license (`LICENSE-code.txt`);
the source data keep their providers' terms.
