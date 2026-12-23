# alplab-connectome-laws

Analysis code, manuscripts and verification scripts for four neuroscience preprints by Alp Albayrak
(independent researcher, Istanbul, Türkiye; ORCID [0009-0008-9737-4477](https://orcid.org/0009-0008-9737-4477)).
All analyses use public datasets. The preprints have not been peer reviewed.

## Preprints (concept DOIs in the right-hand column always resolve to the latest version)

| Preprint | Latest version in this repository | Zenodo (all versions) |
|---|---|---|
| ER5 ring neurons contact EL neurons far more strongly than EPG compass neurons: a controlled comparison across four *Drosophila* connectomes | [`papers/paper1_v4_1/`](papers/paper1_v4_1/) (version 4.1: [10.5281/zenodo.25454247](https://doi.org/10.5281/zenodo.25454247)) | [10.5281/zenodo.25047106](https://doi.org/10.5281/zenodo.25047106) |
| Axonal path-length dispersion among sibling synapses of cortical interneurons follows their spatial spread, not the presynaptic cell class: a controlled analysis of the MICrONS volume | [`papers/paper2_v4/`](papers/paper2_v4/) (version 4: [10.5281/zenodo.25104932](https://doi.org/10.5281/zenodo.25104932)) | [10.5281/zenodo.25047233](https://doi.org/10.5281/zenodo.25047233) |
| Subclass composition and within-subclass differences in layer-5 input resistance across human, macaque and mouse cortex | [`papers/paper3_v4_1/`](papers/paper3_v4_1/) (version 2.1: [10.5281/zenodo.25442242](https://doi.org/10.5281/zenodo.25442242)) | [10.5281/zenodo.24984721](https://doi.org/10.5281/zenodo.24984721) |
| Descending cholinergic pathways reach ascending neurons through disproportionately GABAergic interneurons: a controlled analysis of two whole-CNS *Drosophila* connectomes | [`papers/paper4_v3/`](papers/paper4_v3/) (version 3: [10.5281/zenodo.25104956](https://doi.org/10.5281/zenodo.25104956)) | [10.5281/zenodo.24945667](https://doi.org/10.5281/zenodo.24945667) |

Earlier versions on Zenodo: paper 1 version 4 [10.5281/zenodo.25104924](https://doi.org/10.5281/zenodo.25104924), version 3 [10.5281/zenodo.25047107](https://doi.org/10.5281/zenodo.25047107); paper 2 version 3 [10.5281/zenodo.25047234](https://doi.org/10.5281/zenodo.25047234); paper 3 version 2 [10.5281/zenodo.25104866](https://doi.org/10.5281/zenodo.25104866), version 1 [10.5281/zenodo.24984722](https://doi.org/10.5281/zenodo.24984722); paper 4 version 2 [10.5281/zenodo.24954412](https://doi.org/10.5281/zenodo.24954412).

Each paper directory contains the PDF and LaTeX source, `make_tables_figs.py` (builds every table, figure and
number in the text from the stored analysis outputs), a verification script (`verify_*.py`) that recomputes the
quoted numbers, `SHA256SUMS.txt`, and `review/` with the editorial review of 11 December 2026: a referee-style
report and separately written re-implementations of the central new analyses.

## Running the checks

Core registry, provenance, and manifest checks run with the Python 3.10+ standard library; full subsample tests and per-paper verifiers use `numpy`, `scipy`, `pandas`, `pyarrow`, and `statsmodels` against the derived extracts stored in this repository:

```text
PYTHONPATH=src python3 -m unittest tests/test_alplab_connectome_laws.py tests/test_provenance_audit.py tests/test_zenodo_published_suite.py -v
python3 -m pip install "numpy>=1.24" "scipy>=1.10" "pandas>=2.0" "pyarrow>=14.0" "statsmodels>=0.14"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 papers/paper1_v4_1/verify_paper1_v4_1.py
python3 papers/paper2_v4/verify_paper2_v4.py
python3 papers/paper3_v4_1/verify_paper3_v4_1.py
python3 papers/paper4_v3/verify_paper4_v3.py
make verify-lean
```

Re-extracting from the full raw connectome and Patch-seq archives is optional (`python3 pipelines/download_all_full_data.py --paper all --download`).

## What the papers do and do not show (short)

- **ER5 → EL (paper 1).** Across four connectomes ER5 ring neurons supply a much larger share of EL input than of
  EPG input; the qualitative observation is due to Hulse et al. (2021). How much of the preference follows from
  arbor overlap depends on the spatial scale of the overlap measure. Anatomical only; no claim about sleep.
- **MICrONS sibling synapses (paper 2).** The class difference in path-length dispersion disappears once the spatial
  spread of the synapses is taken into account: a controlled negative result. Times are model conversions, not
  measurements.
- **Layer-5 input resistance (paper 3).** Distinguishes sampled subclass composition from within-subclass
  differences; the morphology analyses are exploratory and limited by slicing.
- **Descending cholinergic pathways (paper 4).** A residual GABAergic relay excess after target-baseline
  adjustment, robust in MaleCNS and weaker in BANC; connectome evidence, not a demonstration of gating.

## Other material

- `papers/paper5_v2/`: reviewed manuscript on the larval *Drosophila* connectome, **not released** (its results are
  largely what arbor geometry predicts).
- Directories with `SUPERSEDED.md` hold internal drafts that were merged into the papers above; several of their
  statements were withdrawn in review. Do not cite them.
- `pipelines/`: analysis and control code; `tests/`: automated tests; `formal/`: small Lean lemmas (they check
  algebra only, not biological conclusions).
- The previous README (pre-review, 11 December 2026) is kept at `docs/README_ARCHIVE_pre_review_v3.0.0.md`.

## Use of AI systems

The author initiated and directed this project: he set its goals and priorities, built and supervised the workflow
of AI systems used here (Claude, Gemini, GPT), decided which results to release, and is responsible for the content.
Within that workflow the AI systems contributed substantially to the analyses, to writing and running the programs,
and to drafting the text.

## Upstream datasets and licences

- **Papers 1 and 4 (*Drosophila* connectomes):** Janelia FlyEM Hemibrain v1.2 (Scheffer et al., 2020), FlyWire v783 / FAFB (Dorkenwald et al., 2024; Schlegel et al., 2024), Janelia MaleCNS v0.9 (Berg et al., 2025), and BANC v888 (Bates et al., 2025) under CC BY 4.0; derived-subset attribution is in [`pipelines/paper1_controls_v3/extracts/LICENSE_AND_ATTRIBUTION.md`](pipelines/paper1_controls_v3/extracts/LICENSE_AND_ATTRIBUTION.md).
- **Paper 2 (mouse visual cortex EM):** MICrONS Consortium `mm3` cortical volume and inhibitory column census (The MICrONS Consortium, 2025; Schneider-Mizell et al., 2025; Reimann, 2025).
- **Paper 3 (human, macaque, and mouse Patch-seq):** Public Allen Institute for Brain Science and DANDI cortical Patch-seq cohorts (Berg et al., 2021; Kalmbach et al., 2021; Dembrow et al., 2024; Dalley et al., 2026); full claim-to-dataset provenance is in [`docs/PROVENANCE_AND_NOVELTY_AUDIT.md`](docs/PROVENANCE_AND_NOVELTY_AUDIT.md).

Manuscripts and figures: CC BY 4.0. Code: MIT (see [`LICENSE`](LICENSE)). Upstream data remain under their providers' terms.
