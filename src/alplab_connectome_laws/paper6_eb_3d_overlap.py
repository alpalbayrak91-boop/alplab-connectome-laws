"""Paper #6 (v1.0 Draft): Two-stage 3D resolution of ER5 -> EL vs EPG specificity in the Drosophila ellipsoid body."""
from __future__ import annotations

import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PIPE_DIR = _REPO_ROOT / "pipelines" / "paper6_eb_3d_overlap_v1"


def load_paper6_eb_3d_registry() -> dict:
    res = json.loads((_PIPE_DIR / "study71_eb_3d_overlap_results.json").read_text(encoding="utf-8"))
    return {
        "status": "preprint_draft_v1_awaiting_coi0_review",
        "extends_zenodo_doi": "10.5281/zenodo.25047107",
        "upstream_datasets": [
            "Janelia FlyEM Hemibrain v1.2 (CC BY 4.0)",
            "FlyWire FAFB m783 CATMAID (CC BY 4.0)",
        ],
        "results": res,
    }


PAPER6_EB_3D_OVERLAP_REGISTRY = load_paper6_eb_3d_registry()
