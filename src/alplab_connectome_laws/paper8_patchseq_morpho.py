"""Paper #8 (v1.0 Draft): Same-cell 3D morphology, capacitance visibility, vibratome cut-depth & temperature controls."""
from __future__ import annotations

import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PIPE_DIR = _REPO_ROOT / "pipelines" / "paper8_patchseq_morpho_v1"


def load_paper8_patchseq_morpho_registry() -> dict:
    res = json.loads((_PIPE_DIR / "study81_patchseq_morpho_results.json").read_text(encoding="utf-8"))
    return {
        "status": "preprint_draft_v1_awaiting_coi0_review",
        "extends_zenodo_doi": "10.5281/zenodo.24984722",
        "upstream_datasets": [
            "Dalley et al. 2026 Allen Human/Macaque/Mouse Patch-seq + 3D morphology + cut-surface depth",
            "Berg et al. 2021 Human/Mouse L2/3 IT Patch-seq + 3D morphology",
            "Scala et al. 2021 Mouse M1 34C vs 25C Patch-seq",
        ],
        "results": res,
    }


PAPER8_PATCHSEQ_MORPHO_REGISTRY = load_paper8_patchseq_morpho_registry()
