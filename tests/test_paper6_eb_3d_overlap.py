"""End-to-end verification tests for Paper #6 (v1.0 Draft): 3D synapse-position, axon-dendrite overlap & EM membrane contact controls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from alplab_connectome_laws import PAPER6_EB_3D_OVERLAP_REGISTRY
from alplab_connectome_laws.cli import run_all_invariant_checks

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_VENV = Path("/var/tmp/microns_2p_lab/.venv/bin/python")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


class TestPaper6EB3DOverlap(unittest.TestCase):
    def test_01_registry_matches_hardened_json_and_holm5(self) -> None:
        res = PAPER6_EB_3D_OVERLAP_REGISTRY["results"]
        h1 = res["H1_hemibrain_em_membrane_contact_area"]["all_membrane_apposition_share"]
        self.assertAlmostEqual(h1["ratio_of_means"], 8.768, places=3)
        self.assertEqual(h1["auc_EL_gt_EPG"], 1.0)
        self.assertTrue(all(item["significant_fwer05"] for item in res["holm_bonferroni_m5_summary"]))
        h4 = res["H4_flywire_3d_axon_dendrite_cable_overlap"]["4um_primary"]
        self.assertGreater(h4["cable_exposure_ratio_EL_over_EPG"], 6.0)
        self.assertGreater(h4["synapses_per_overlap_test"]["ratio_of_means"], 1.5)
        h5 = res["H5_cross_brain_11_ring_classes_3d_residual_replication"]
        self.assertGreater(h5["spearman_rho_log2_residual"], 0.85)

    def test_02_manuscript_bundle_sha256_and_zero_ascii36(self) -> None:
        p6_dir = REPO_ROOT / "papers" / "paper6_v1"
        sha_file = p6_dir / "SHA256SUMS.txt"
        self.assertTrue((p6_dir / "paper6_v1.pdf").exists())
        self.assertGreater((p6_dir / "paper6_v1.pdf").stat().st_size, 250_000)
        self.assertTrue((REPO_ROOT / "papers" / "figures" / "fig6_eb_3d_overlap_and_membrane_controls.png").exists())
        for line in sha_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel = line.strip().split(None, 1)
            self.assertEqual(_sha256(p6_dir / rel), digest)
        for folder in [p6_dir, REPO_ROOT / "pipelines" / "paper6_eb_3d_overlap_v1", REPO_ROOT / "tests" / "fixtures" / "paper6_v1_eb_3d_subsample"]:
            for fp in folder.rglob("*"):
                if fp.suffix in {".py", ".md", ".json", ".tex", ".txt"}:
                    self.assertNotIn(chr(36), fp.read_text(encoding="utf-8"), f"ASCII-36 found in {fp}")

    def test_03_live_e2e_subsample_recomputation(self) -> None:
        py_exe = str(PY_VENV) if PY_VENV.exists() else sys.executable
        script = REPO_ROOT / "pipelines" / "paper6_eb_3d_overlap_v1" / "analyze_eb_3d_overlap_study71.py"
        fix_dir = REPO_ROOT / "tests" / "fixtures" / "paper6_v1_eb_3d_subsample"
        ext_dir = REPO_ROOT / "pipelines" / "paper1_controls_v3" / "extracts"
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(
                [py_exe, str(script), "--cache-dir", str(fix_dir), "--extracts-dir", str(ext_dir), "--out-dir", td, "--permutations", "200", "--grid-step", "2.5"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            out = json.loads((Path(td) / "study71_eb_3d_overlap_results.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(out["H1_hemibrain_em_membrane_contact_area"]["all_membrane_apposition_share"]["ratio_of_means"], 8.768, places=3)
            self.assertGreater(out["H4_flywire_3d_axon_dendrite_cable_overlap"]["4um_primary"]["cable_exposure_ratio_EL_over_EPG"], 4.0)

    def test_04_cli_verifier_includes_paper6_summary(self) -> None:
        rep = run_all_invariant_checks()
        self.assertTrue(rep["all_invariants_passed"])
        self.assertIn("paper6_draft_v1_eb_3d_overlap", rep)
        self.assertAlmostEqual(rep["paper6_draft_v1_eb_3d_overlap"]["hemibrain_em_membrane_contact_ratio"], 8.768, places=3)


if __name__ == "__main__":
    unittest.main()
