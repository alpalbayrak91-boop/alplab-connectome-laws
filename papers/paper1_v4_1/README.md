# ER5 ring neurons contact EL neurons far more strongly than EPG compass neurons: a controlled comparison across four *Drosophila* connectomes (version 4.1)

Version 4.1 of Zenodo concept DOI `10.5281/zenodo.25047106` (version 4.0: `10.5281/zenodo.25104924`, in `../paper1_v4/`).
All version-4.0 synapse counts and Table 5 opportunity controls are unchanged.

## Changes in version 4.1
- Added Ho et al. (2022, *Curr. Biol.* 32(22):4957-4966.e5, `doi:10.1016/j.cub.2022.09.048`) and revised transmitter interpretation in Sections 1, 4.7 and 5 to reconcile EM/transcriptomic GABA annotations with cholinergic physiological R5-to-EPG evidence.
- Added two-way dyadic bootstrap 95% CIs (seed `20261220`, 20,000 resamples drawing ER5 and target cells simultaneously), descriptive `n=4` brain-level geometric mean (`9.36`, 95% `t_3` CI `[5.5, 16.0]`, exact sign-flip floor `p=1/16=0.0625`), and zero-ER5-input EPG counts (`0/46`, `7/47`, `2/46`, `11/45`).
- Updated MaleCNS (`Cell` 189(18):5504-5526.e15, 2026, `doi:10.1016/j.cell.2026.08.015`) and BANC (`Nature` 656(8129):957-970, 2026, `doi:10.1038/s41586-026-10735-w`) citations while noting analysed data releases (v0.9 and v888).
- Added PCI Neuroscience-compliant Ethics, Conflict of interest, line numbering (`lineno`), deterministic-figure AI disclosure note, and permanent Zenodo concept DOI references.
- Made `verify_paper1_v4_1.py` portable via `PAPER1_3D_CACHE_DIR` and `--skip-3d-cache`, and added automated checks for all v4.1 additions.

## Reproduction
```sh
python compute_v4_1_stats.py
python verify_paper1_v4_1.py                 # full check (uses PAPER1_3D_CACHE_DIR or repo/var-tmp cache)
python verify_paper1_v4_1.py --skip-3d-cache # portable check using v3 extracts only
pdflatex paper1_v4_1.tex && pdflatex paper1_v4_1.tex
```

Licences: text CC BY 4.0; code MIT (`LICENSE-code.txt`).
