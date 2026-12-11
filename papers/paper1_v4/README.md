# ER5 ring neurons contact EL neurons far more strongly than EPG compass neurons: a controlled comparison across four *Drosophila* connectomes (version 4)

Version 4 of Zenodo record `10.5281/zenodo.25047107` (version 3 is in `../paper1_v3/`).
Version 4 keeps all version-3 results unchanged and adds finer-scale opportunity controls
(Section 4.4, Table 5, Figure 3): hemibrain membrane-contact shares, a synapse-position model
(hemibrain and FlyWire) and skeleton cable overlap (FlyWire).

## Files
- `paper1_v4.tex`, `paper1_v4.pdf` — manuscript; `numbers.tex`, `tab_*.tex`, `fig*.pdf` — generated.
- `make_tables_figs.py` — builds every table, figure and in-text number from:
  - `../../pipelines/paper1_controls_v3/results.json`, `arrays.npz` (four-connectome counts, as in v3);
  - `../../pipelines/paper6_eb_3d_overlap_v1/study71_eb_3d_overlap_results.json`
    (synapse-position models; extraction scripts for hemibrain EB synapse points, the hemibrain
    contact-size table and FlyWire CATMAID skeletons and synaptic links are in the same directory);
  - `review/r1_membrane_contact.json`, `review/r2_cable_overlap.json` and
    `review/r3_psd_kernel_from_log.json` (re-implemented analyses; the last is parsed from the log of an
    exact-kernel run that was stopped after ER5 and ER3m at 4 um, see `review/r3_log_to_json.py`).
- `verify_paper1_v4.py` — recomputes the main numbers from the extracts and compares them with
  `numbers.tex` (87 checks; output in `verification.txt`).
- `review/` — referee re-derivations (`r1_membrane_contact.py`, `r2_cable_overlap.py`,
  `r3_psd_kernel.py`), their outputs, the Crossref check of the bibliography and the review report.
  `review/superseded/` keeps the files of the earlier v4 draft that were replaced.

## Reproduction
```
python3 review/r1_membrane_contact.py      # needs the hemibrain v1.2 contact-size table (161 MB)
python3 review/r2_cable_overlap.py         # needs the stored FlyWire skeleton/link extracts
python3 make_tables_figs.py
pdflatex paper1_v4.tex && pdflatex paper1_v4.tex
python3 verify_paper1_v4.py
```
The large inputs are read from `/var/tmp/paper1_3d_overlap_cache/` (see the extraction scripts for
their public sources: `https://storage.googleapis.com/hemibrain/v1.2/` and
`https://fafb-flywire.catmaid.org`). Raw connectome tables are not redistributed.

Licences: text CC BY 4.0; code MIT (`LICENSE-code.txt`).
