# Contributing to alplab-connectome-laws

Thank you for your interest in contributing to `alplab-connectome-laws`.
This repository provides deterministic open-data verification pipelines and
Lean 4 algebraic checks for computational neuroscience studies.

## Ways to Contribute

- Report numerical, provenance, or pipeline issues via `.github/ISSUE_TEMPLATE/`.
- Propose independent replication scripts, falsification tests, or Lean 4
  soundness lemmas.
- Improve citation metadata (`CITATION.cff`, `.zenodo.json`) and documentation.

## Development Workflow

1. Fork the repository and create a focused topic branch from `main`.
2. Run the full Python unittest suite before opening a PR:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python3 -W error::DeprecationWarning -m unittest discover -s tests -v
PYTHONPATH=src python3 -m alplab_connectome_laws.cli --verify-all
```

3. If you modify any Lean 4 file under `formal/`, verify clean compilation with
   `lean --trust=0 -DwarningAsError=true`.
4. Preserve `LICENSE` (MIT) and `CITATION.cff`.

## Code of Conduct

Participation is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
