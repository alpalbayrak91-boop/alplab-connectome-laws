"""Paper #5 (v1.0 Draft): Cross-phylum whole-brain sibling-synapse cable dispersion in larval Drosophila (L1EM, Winding et al. 2023)."""
from __future__ import annotations

import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PIPE_DIR = _REPO_ROOT / "pipelines" / "paper5_l1em_controls_v1"


def load_paper5_l1em_registry() -> dict:
    res = json.loads((_PIPE_DIR / "study66_l1em_results.json").read_text(encoding="utf-8"))
    fup = json.loads((_PIPE_DIR / "study66_fasciculation_bimodality_followup.json").read_text(encoding="utf-8"))
    return {
        "status": "preprint_draft_v1_awaiting_coi0_review",
        "extends_zenodo_doi": "10.5281/zenodo.25047234",
        "upstream_dataset": "Winding, Pedigo et al. (2023) Science 379:eadd9330 (Virtual Fly Brain L1EM CATMAID, CC BY-SA 4.0)",
        "results": res,
        "fasciculation_followup": fup,
    }


PAPER5_L1EM_WHOLEBRAIN_REGISTRY = load_paper5_l1em_registry()
