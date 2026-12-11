"""Paper #7 (v1.0 Draft): Subcellular compartment, verified-NT, hemilineage, cross-sex homolog & 3-hop disinhibition controls."""
from __future__ import annotations

import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PIPE_DIR = _REPO_ROOT / "pipelines" / "paper7_neck_compartment_v1"


def load_paper7_neck_compartment_registry() -> dict:
    res = json.loads((_PIPE_DIR / "study76_neck_controls_results.json").read_text(encoding="utf-8"))
    return {
        "status": "preprint_draft_v1_awaiting_coi0_review",
        "extends_zenodo_doi": "10.5281/zenodo.24954412",
        "upstream_datasets": [
            "Janelia FlyEM MaleCNS v0.9 + compartment-split edgelist (CC BY 4.0)",
            "Harvard/Princeton BANC v888 compartment-split edgelist v3 (CC BY 4.0)",
        ],
        "results": res,
    }


PAPER7_NECK_COMPARTMENT_REGISTRY = load_paper7_neck_compartment_registry()
