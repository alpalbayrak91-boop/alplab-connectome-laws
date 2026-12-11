# Layer-5 input resistance across human, macaque and mouse cortex

Supplement to the preprint by Alp Albayrak.

- `layer5_patchseq.tex` and the accompanying PDF figures and TeX tables build the manuscript.
- `controls_p3.py` regenerates the aggregate statistics and donor-level plotting arrays.
- `verify_patchseq.py` is a separate implementation of the primary donor contrasts, donor bootstrap intervals, donor linkage checks and sensitivity analyses.
- `controls_p3.json`, `arrays_p3.npz` and `verification.txt` are aggregate outputs. No original source data are included.
- `data_sources.json` lists the exact source files, upstream URLs and SHA-256 digests. The input files retain their source licenses. Analysis code is under the MIT license in `LICENSE-code.txt`.

## Reproduce

Use Python 3.11, the packages in `requirements.txt` and a TeX Live installation that includes pdfLaTeX, lmodern, booktabs, microtype and xurl. From the folder containing this README, run the following commands.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_data.py
python controls_p3.py
python verify_patchseq.py data > verification.txt
python make_tables_figs.py
pdflatex -interaction=nonstopmode -halt-on-error layer5_patchseq.tex
pdflatex -interaction=nonstopmode -halt-on-error layer5_patchseq.tex
```

The data fetch checks all SHA-256 digests before analysis. The exact elapsed time and PDF metadata can vary across runs. The statistical tests are exploratory and use nominal p-values. Resampling uses a fixed seed. The two human L5 source tables overlap at identifiable public donor and specimen names.
