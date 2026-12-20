"""Regression tests for P16 (paper1_v4_1) and P18 (paper3_v4_1) Zenodo staging integrity and --skip-3d-cache protection."""
from __future__ import annotations

import ast
import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
P1_DIR = REPO / "papers" / "paper1_v4_1"
P3_DIR = REPO / "papers" / "paper3_v4_1"
EXPECTED_VERIFICATION_SHA256 = "42d65cbe62b2888f6f7e1522f693836649a8363df68e090a559428f39b2b37d5"


class TestPaper1V41AndPaper3V41Staging(unittest.TestCase):
    def _verify_sha256sums_manifest(self, pdir: Path, expected_count: int = 23) -> None:
        sha_file = pdir / "SHA256SUMS.txt"
        self.assertTrue(sha_file.is_file(), f"Missing {sha_file}")
        lines = [ln.strip() for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), expected_count)
        for ln in lines:
            digest, rel = ln.split(None, 1)
            rel_clean = rel.lstrip("*")
            target = (pdir / rel_clean).resolve()
            self.assertTrue(target.is_file(), f"Missing file {target}")
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            self.assertEqual(actual, digest, f"SHA256 mismatch on {target}")

    def test_01_source_hygiene_zero_ascii36_and_zero_assert(self) -> None:
        for path in (
            P1_DIR / "verify_paper1_v4_1.py",
            Path(__file__).resolve(),
        ):
            src = path.read_text(encoding="utf-8")
            self.assertNotIn(chr(36), src)
            for node in ast.walk(ast.parse(src)):
                self.assertNotIsInstance(node, ast.Assert)

    def test_02_paper1_v4_1_and_paper3_v4_1_sha256sums_23_of_23(self) -> None:
        self._verify_sha256sums_manifest(P1_DIR, 23)
        self._verify_sha256sums_manifest(P3_DIR, 23)
        ver_txt = (P1_DIR / "verification.txt").read_text(encoding="utf-8")
        self.assertIn("110/110 checks passed", ver_txt)
        self.assertNotIn("FAIL ", ver_txt)

    def test_03_skip_3d_cache_does_not_clobber_verification_txt(self) -> None:
        ver_path = P1_DIR / "verification.txt"
        before_sha = hashlib.sha256(ver_path.read_bytes()).hexdigest()
        self.assertEqual(before_sha, EXPECTED_VERIFICATION_SHA256)

        proc = subprocess.run(
            [sys.executable, str(P1_DIR / "verify_paper1_v4_1.py"), "--skip-3d-cache"],
            cwd=str(P1_DIR),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("69/69 checks passed", proc.stdout)
        self.assertIn("preserving committed verification.txt", proc.stdout)

        after_sha = hashlib.sha256(ver_path.read_bytes()).hexdigest()
        self.assertEqual(after_sha, EXPECTED_VERIFICATION_SHA256)
        self._verify_sha256sums_manifest(P1_DIR, 23)

        with tempfile.TemporaryDirectory() as td:
            partial_out = Path(td) / "partial_verification.txt"
            proc_out = subprocess.run(
                [
                    sys.executable,
                    str(P1_DIR / "verify_paper1_v4_1.py"),
                    "--skip-3d-cache",
                    "--out",
                    str(partial_out),
                ],
                cwd=str(P1_DIR),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc_out.returncode, 0, msg=proc_out.stderr or proc_out.stdout)
            self.assertIn("69/69 checks passed", partial_out.read_text(encoding="utf-8"))
            self.assertEqual(hashlib.sha256(ver_path.read_bytes()).hexdigest(), EXPECTED_VERIFICATION_SHA256)


if __name__ == "__main__":
    unittest.main()
