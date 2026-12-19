# Paper 1 (Version 4.0) — ER5->EL vs EPG Four-Connectome Comparison, Physical EM Membrane Contact & 3D Radial-Shell Overlap

Consolidated version 4 upgrade of Zenodo record `10.5281/zenodo.25047107`, merging the four-connectome unthresholded synapse-share comparison (`paper1_v3`) with the Hemibrain physical EM membrane-apposition and Hemibrain/FlyWire 3D radial-shell synapse-opportunity and axon-dendrite cable-overlap controls (`paper6_v1`).

## Reproduction & Independent Verification
- Build all tables, figures, and `numbers.tex`: `python3 make_tables_figs.py`
- Compile PDF: `pdflatex paper1_v4.tex && pdflatex paper1_v4.tex`
- Run zero-shared-code independent verifier (`51/51` deterministic checks, `0` discrepancies): `python3 verify_paper1_v4.py`
