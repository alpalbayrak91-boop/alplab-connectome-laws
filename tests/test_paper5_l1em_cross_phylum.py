"""End-to-end verification tests for Paper #5 (v1.0 Draft): Larval Drosophila whole-brain sibling-synapse cable dispersion."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from alplab_connectome_laws import PAPER5_L1EM_WHOLEBRAIN_REGISTRY
from alplab_connectome_laws.cli import run_all_invariant_checks

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_VENV = Path("/var/tmp/microns_2p_lab/.venv/bin/python")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


class TestPaper5L1EMCrossPhylum(unittest.TestCase):
    def test_01_registry_matches_hardened_json_and_holm5(self) -> None:
        res = PAPER5_L1EM_WHOLEBRAIN_REGISTRY["results"]
        fup = PAPER5_L1EM_WHOLEBRAIN_REGISTRY["fasciculation_followup"]
        self.assertEqual(res["dataset_summary"]["n_neurons_total"], 3066)
        self.assertEqual(res["dataset_summary"]["n_unique_tbar_contacts"], 334472)
        self.assertEqual(res["positive_and_methodological_controls"]["zero_DE_connections_after_tbar_dedup"], 0)
        self.assertEqual(res["positive_and_methodological_controls"]["tree_trunk_cancellation_max_abs_diff_um"], 0.0)
        h1 = res["H1_spatial_spread_and_class_collapse"]
        self.assertAlmostEqual(h1["beta_log2_DE"], 1.02046, places=4)
        self.assertGreater(h1["class_r2_collapse_pct"], 97.0)
        self.assertTrue(all(item["significant_fwer05"] for item in res["holm_bonferroni_m5_summary"]))
        self.assertGreater(fup["ipsilateral_connections"]["mean_rho_cov"], 0.10)
        self.assertLess(fup["contralateral_connections"]["mean_rho_cov"], -0.10)

    def test_02_manuscript_bundle_sha256_and_zero_ascii36(self) -> None:
        p5_dir = REPO_ROOT / "papers" / "paper5_v1"
        sha_file = p5_dir / "SHA256SUMS.txt"
        self.assertTrue((p5_dir / "paper5_v1.pdf").exists())
        self.assertGreater((p5_dir / "paper5_v1.pdf").stat().st_size, 250_000)
        self.assertTrue((REPO_ROOT / "papers" / "figures" / "fig5_l1em_cross_phylum_cable_dispersion.png").exists())
        for line in sha_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel = line.strip().split(None, 1)
            self.assertEqual(_sha256(p5_dir / rel), digest)
        for folder in [p5_dir, REPO_ROOT / "pipelines" / "paper5_l1em_controls_v1", REPO_ROOT / "tests" / "fixtures" / "paper5_v1_l1em_subsample"]:
            for fp in folder.rglob("*"):
                if fp.suffix in {".py", ".md", ".json", ".tex", ".txt"}:
                    self.assertNotIn(chr(36), fp.read_text(encoding="utf-8"), f"ASCII-36 found in {fp}")

    def test_03_live_e2e_subsample_recomputation(self) -> None:
        py_exe = str(PY_VENV) if PY_VENV.exists() else sys.executable
        script = REPO_ROOT / "pipelines" / "paper5_l1em_controls_v1" / "analyze_l1em_sibling_dispersion_study66.py"
        fix_dir = REPO_ROOT / "tests" / "fixtures" / "paper5_v1_l1em_subsample"
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(
                [py_exe, str(script), "--data-dir", str(fix_dir), "--out-dir", td, "--min-class-neurons", "3", "--min-matched-sib", "3", "--permutations", "400"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            out = json.loads((Path(td) / "study66_l1em_results.json").read_text(encoding="utf-8"))
            self.assertGreater(out["H1_spatial_spread_and_class_collapse"]["beta_log2_DE"], 0.80)
            self.assertEqual(out["positive_and_methodological_controls"]["zero_DE_connections_after_tbar_dedup"], 0)
            self.assertAlmostEqual(out["positive_and_methodological_controls"]["tree_trunk_cancellation_max_abs_diff_um"], 0.0, places=7)

    def test_04_cli_verifier_includes_paper5_summary(self) -> None:
        rep = run_all_invariant_checks()
        self.assertTrue(rep["all_invariants_passed"])
        self.assertIn("paper5_draft_v1_l1em_cross_phylum", rep)
        self.assertEqual(rep["paper5_draft_v1_l1em_cross_phylum"]["n_neurons"], 3066)


if __name__ == "__main__":
    unittest.main()
