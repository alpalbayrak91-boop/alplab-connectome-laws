"""Tests for v2.9.0 offline --dry-run Zenodo pre-flight validator (5 companion bundles), deterministic ZIP staging, Lean 4 Companion Quintet constructive proofs, and release metadata."""
import ast
import importlib.util
import json
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEAN_BIN = Path(shutil.which("lean") or Path.home() / ".elan/bin/lean")


def load_validator_module():
    spec = importlib.util.spec_from_file_location(
        "validate_zenodo_companion_deposits",
        REPO / "pipelines/validate_zenodo_companion_deposits.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@unittest.skip("Frozen snapshot of the pre-review drafts (11 Dec 2026). Superseded by the editorial review; the per-paper verify_*.py scripts in papers/ are authoritative.")
class TestZenodoPreflightAndLeanCompanion(unittest.TestCase):
    def test_offline_zenodo_preflight_and_deterministic_zip_reproducibility(self) -> None:
        mod = load_validator_module()
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            r1 = mod.validate_all(REPO, stage_dir=Path(d1))
            r2 = mod.validate_all(REPO, stage_dir=Path(d2))
            self.assertEqual(r1["mode"], "offline_dry_run")
            self.assertFalse(r1["live_upload_executed"])
            self.assertEqual(r1["bundles_validated"], 5)
            self.assertEqual(r1["total_files_verified"], 70)
            self.assertEqual(r1["total_independent_macro_checks"], 228)
            for b1, b2 in zip(r1["bundles"], r2["bundles"]):
                self.assertIsNotNone(b1["staged_zip_sha256"])
                self.assertEqual(b1["staged_zip_sha256"], b2["staged_zip_sha256"])
                zp = Path(d1) / f"alplab_{b1['bundle']}_zenodo_deposit.zip"
                with zipfile.ZipFile(zp, "r") as zf:
                    self.assertEqual(len(zf.namelist()), 15)

    def test_preflight_validator_has_zero_network_imports_and_rejects_faults(self) -> None:
        vpath = REPO / "pipelines/validate_zenodo_companion_deposits.py"
        src = vpath.read_text(encoding="utf-8")
        self.assertNotIn(chr(36), src)
        tree = ast.parse(src)
        banned = ("urllib", "requests", "http", "socket", "httpx", "aiohttp")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    self.assertFalse(al.name.startswith(banned), f"Network import {al.name}")
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                self.assertFalse(mod_name.startswith(banned), f"Network import {mod_name}")

        mod = load_validator_module()
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            (fake_root / "papers").mkdir()
            shutil.copytree(REPO / "papers/paper8_v1", fake_root / "papers/paper8_v1")
            for other in ("paper5_v1", "paper6_v1", "paper7_v1", "paper9_v1"):
                (fake_root / "papers" / other).symlink_to(REPO / "papers" / other)
            leaked_csv = fake_root / "papers/paper8_v1/donor_raw.csv"
            leaked_csv.write_text("id,rin\n1,100\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                mod.validate_all(fake_root)

    def test_lean4_companion_quartet_constructive_theorems_compile(self) -> None:
        lean_file = REPO / "formal/CompanionQuartetAlgebraicSoundness.lean"
        self.assertTrue(lean_file.is_file())
        ltxt = lean_file.read_text(encoding="utf-8")
        self.assertNotIn(chr(36), ltxt)
        self.assertNotIn("sorry", ltxt)
        if not LEAN_BIN.is_file():
            self.skipTest("Lean 4 binary not installed in this container")
        proc = subprocess.run(
            [str(LEAN_BIN), "--trust=0", "-DwarningAsError=true", str(lean_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn("Classical.choice", proc.stdout)
        self.assertNotIn("sorryAx", proc.stdout)
        self.assertEqual(proc.stdout.count("does not depend on any axioms"), 4)

    def test_lean4_paper9_lca_and_geodesic_theorems_compile(self) -> None:
        lean_file = REPO / "formal/Paper9LcaTrunkAndGeodesicSoundness.lean"
        self.assertTrue(lean_file.is_file())
        ltxt = lean_file.read_text(encoding="utf-8")
        self.assertNotIn(chr(36), ltxt)
        self.assertNotIn("sorry", ltxt)
        if not LEAN_BIN.is_file():
            self.skipTest("Lean 4 binary not installed in this container")
        proc = subprocess.run(
            [str(LEAN_BIN), "--trust=0", "-DwarningAsError=true", str(lean_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn("Classical.choice", proc.stdout)
        self.assertNotIn("sorryAx", proc.stdout)
        self.assertEqual(proc.stdout.count("does not depend on any axioms"), 2)

    def test_zenodo_json_citation_cff_and_makefile_consistency_v2_9_0(self) -> None:
        ztxt = (REPO / ".zenodo.json").read_text(encoding="utf-8")
        ctxt = (REPO / "CITATION.cff").read_text(encoding="utf-8")
        self.assertNotIn(chr(36), ztxt)
        self.assertNotIn(chr(36), ctxt)
        zobj = json.loads(ztxt)
        self.assertEqual(zobj["version"], "3.0.0")
        dois = [r["identifier"] for r in zobj["related_identifiers"]]
        self.assertEqual(
            set(dois),
            {"10.5281/zenodo.25047107", "10.5281/zenodo.25047234", "10.5281/zenodo.24984722", "10.5281/zenodo.24954412"},
        )
        self.assertIn('version: "3.0.0"', ctxt)
        for d in dois:
            self.assertIn(d, ctxt)
        proc = subprocess.run(
            ["make", "-n", "papers-published", "reproduce-paper5", "paper5-v1", "reproduce-paper9", "paper9-v1", "papers-companion", "verify-zenodo-dryrun", "papers-consolidated-v3", "verify-consolidated-v3", "verify-lean"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr.strip(), "")


if __name__ == "__main__":
    unittest.main()
