"""Paper #9 (v1.0 Companion Preprint, KONU-16 Study 97): Mammalian cortical column axonal calibre delay, LCA trunk/myelin cancellation, postsynaptic dendritic geodesic spread & pre+post loop covariance."""
from __future__ import annotations

import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PIPE_DIR = _REPO_ROOT / "pipelines" / "paper9_column_calibre_lca_v1"


def load_paper9_column_calibre_lca_registry() -> dict:
    res = json.loads((_PIPE_DIR / "study97_column_calibre_lca_results.json").read_text(encoding="utf-8"))
    return {
        "status": "companion_preprint_v1_0_verified",
        "extends_zenodo_doi": "10.5281/zenodo.25047234",
        "manuscript_pdf": "papers/paper9_v1/paper9_v1.pdf",
        "independent_verifier": "papers/paper9_v1/verify_paper9.py",
        "lean4_soundness_module": "formal/Paper9LcaTrunkAndGeodesicSoundness.lean",
        "upstream_datasets": [
            "Schneider-Mizell et al. 2025 Nature 640:448-458 (Zenodo 10.5281/zenodo.16905603, 1,350 SWC trees + 80,114 synapses)",
            "IARPA MICrONS Consortium Nature 640:435-447 (v1412 vortex_manual_myelination_v0)",
        ],
        "results": res,
    }


PAPER9_COLUMN_CALIBRE_LCA_REGISTRY = load_paper9_column_calibre_lca_registry()
