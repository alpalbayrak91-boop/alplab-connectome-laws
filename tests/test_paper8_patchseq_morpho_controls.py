"""End-to-end verification tests for Paper #8 (v1.0 Draft): Same-cell 3D morphology, capacitance visibility, cut-depth & temperature controls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from alplab_connectome_laws import PAPER8_PATCHSEQ_MORPHO_REGISTRY
from alplab_connectome_laws.cli import run_all_invariant_checks

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_VENV = Path("/var/tmp/microns_2p_lab/.venv/bin/python")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


class TestPaper8PatchseqMorphoControls(unittest.TestCase):
    def test_01_registry_matches_hardened_json_and_holm5(self) -> None:
        res = PAPER8_PATCHSEQ_MORPHO_REGISTRY["results"]
        self.assertEqual(len(res["holm_bonferroni_family_m5"]), 5)
        self.assertTrue(all(item["significant_0p05"] for item in res["holm_bonferroni_family_m5"]))
        b23 = res["H3_capacitance_visibility_and_Rm_eff"]["berg2021_L23_IT_same_cell_3D_human_vs_mouse"]
        self.assertGreater(b23["Rm_eff_kOhm_cm2"]["donor_ratio_human_over_mouse"], 2.9)
        mv = res["H1_vibratome_cut_depth_audit"]["three_species_L5_multivariable_Rin_with_A3D_and_Zcut_CR1"]["terms"]
        self.assertLess(abs(mv["human_vs_macaque_oct"]["beta"]), 0.05)
        h5 = res["H5_recording_temperature_34C_vs_25C_scala2021"]
        self.assertLess(h5["UDR"]["fold_34C_over_25C_adjusted"], 0.70)
        self.assertGreater(h5["C_app_pF"]["cr1_log2_shift_34C_minus_25C"]["p_two_sided"], 0.05)

    def test_02_manuscript_bundle_sha256_and_zero_ascii36(self) -> None:
        p8_dir = REPO_ROOT / "papers" / "paper8_v1"
        sha_file = p8_dir / "SHA256SUMS.txt"
        self.assertTrue((p8_dir / "paper8_v1.pdf").exists())
        self.assertGreater((p8_dir / "paper8_v1.pdf").stat().st_size, 300_000)
        self.assertTrue((REPO_ROOT / "papers" / "figures" / "fig8_patchseq_3d_morphology_capacitance_temp.png").exists())
        for line in sha_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel = line.strip().split(None, 1)
            self.assertEqual(_sha256(p8_dir / rel), digest)
        for folder in [p8_dir, REPO_ROOT / "pipelines" / "paper8_patchseq_morpho_v1", REPO_ROOT / "tests" / "fixtures" / "paper8_v1_patchseq_synthetic_fixture"]:
            for fp in folder.rglob("*"):
                if fp.suffix in {".py", ".md", ".json", ".tex", ".txt", ".csv"}:
                    self.assertNotIn(chr(36), fp.read_text(encoding="utf-8"), f"ASCII-36 found in {fp}")

    def test_03_live_e2e_synthetic_cable_fixture_recomputation(self) -> None:
        py_exe = str(PY_VENV) if PY_VENV.exists() else sys.executable
        script = REPO_ROOT / "pipelines" / "paper8_patchseq_morpho_v1" / "analyze_patchseq_morpho_study81.py"
        fix_dir = REPO_ROOT / "tests" / "fixtures" / "paper8_v1_patchseq_synthetic_fixture"
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "sub_out8.json"
            subprocess.run(
                [py_exe, str(script), "--data-dir", str(fix_dir), "--cut-dir", str(fix_dir), "--out-json", str(out_p), "--n-boot", "100"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            out = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(len(out["holm_bonferroni_family_m5"]), 5)
            self.assertLess(out["H2_same_cell_3D_cable_scaling"]["bivariate_log2_Rin_on_log2_A3D_CR1"]["terms"]["log2_A_3D"]["beta"], -0.5)

    def test_04_cli_verifier_includes_paper8_summary(self) -> None:
        rep = run_all_invariant_checks()
        self.assertTrue(rep["all_invariants_passed"])
        self.assertIn("paper8_draft_v1_patchseq_morpho", rep)
        self.assertGreater(rep["paper8_draft_v1_patchseq_morpho"]["berg_l23_human_over_mouse_rm_eff_ratio"], 2.9)


if __name__ == "__main__":
    unittest.main()
