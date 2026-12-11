"""Tests for the Consolidated 5-Paper v3.0.0 Neuroscience Portfolio (4 Zenodo Version Upgrades + 1 Standalone Cross-Phylum Whole-Brain Preprint)."""
import ast
import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path

import alplab_connectome_laws as acl

REPO = Path(__file__).resolve().parents[1]


def load_v3_validator():
    spec = importlib.util.spec_from_file_location(
        "validate_consolidated_5paper_portfolio",
        REPO / "pipelines/validate_consolidated_5paper_portfolio.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@unittest.skip("Frozen snapshot of the pre-review drafts (11 Dec 2026). Superseded by the editorial review; the per-paper verify_*.py scripts in papers/ are authoritative.")
class TestConsolidated5PaperV3Portfolio(unittest.TestCase):
    def test_v3_version_seal(self) -> None:
        self.assertEqual(acl.__version__, "3.0.0")

    def test_all_five_consolidated_manuscripts_pass_270_checks_and_deterministic_zips(self) -> None:
        mod = load_v3_validator()
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            r1 = mod.validate_consolidated_portfolio(REPO, stage_dir=Path(d1))
            r2 = mod.validate_consolidated_portfolio(REPO, stage_dir=Path(d2))
            self.assertEqual(r1["portfolio_version"], "3.0.0")
            self.assertEqual(r1["mode"], "offline_dry_run")
            self.assertFalse(r1["live_upload_executed"])
            self.assertEqual(r1["consolidated_manuscripts"], 5)
            self.assertEqual(r1["total_files_verified"], 97)
            self.assertEqual(r1["total_independent_macro_checks"], 270)
            rels = [(b["bundle"], b["relation"], b["target_zenodo_doi"]) for b in r1["bundles"]]
            self.assertEqual(
                rels,
                [
                    ("paper1_v4", "isNewVersionOf", "10.5281/zenodo.25047107"),
                    ("paper2_v4", "isNewVersionOf", "10.5281/zenodo.25047234"),
                    ("paper3_v4", "isNewVersionOf", "10.5281/zenodo.24984722"),
                    ("paper4_v3", "isNewVersionOf", "10.5281/zenodo.24954412"),
                    ("paper5_v2", "continues", "10.5281/zenodo.25047234"),
                ],
            )
            for b1, b2 in zip(r1["bundles"], r2["bundles"]):
                self.assertEqual(b1["staged_zip_sha256"], b2["staged_zip_sha256"])
                zp = Path(d1) / f"alplab_{b1['bundle']}_zenodo_deposit.zip"
                with zipfile.ZipFile(zp, "r") as zf:
                    self.assertEqual(len(zf.namelist()), b1["files_verified"] + 1)

    def test_v3_validator_zero_network_imports_and_zero_ascii36(self) -> None:
        vpath = REPO / "pipelines/validate_consolidated_5paper_portfolio.py"
        src = vpath.read_text(encoding="utf-8")
        self.assertNotIn(chr(36), src)
        tree = ast.parse(src)
        banned = ("urllib", "requests", "http", "socket", "httpx", "aiohttp")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    self.assertFalse(al.name.startswith(banned))
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                self.assertFalse(mod_name.startswith(banned))


if __name__ == "__main__":
    unittest.main()
