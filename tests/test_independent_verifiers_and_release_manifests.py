"""Tests for v2.9.0 zero-shared-code independent verifiers, turnkey Zenodo release manifests, SHA-256 digests, and Markdown link integrity across Papers #5-#9."""
import ast
import hashlib
import json
import re
import unittest
from pathlib import Path

import alplab_connectome_laws as acl

REPO = Path(__file__).resolve().parents[1]

COMPANION_PAPERS = [
    (5, "paper5_v1", "10.5281/zenodo.25047234", 39),
    (6, "paper6_v1", "10.5281/zenodo.25047107", 35),
    (7, "paper7_v1", "10.5281/zenodo.24954412", 39),
    (8, "paper8_v1", "10.5281/zenodo.24984722", 36),
    (9, "paper9_v1", "10.5281/zenodo.25047234", 79),
]


def parse_numbers_tex(path: Path) -> dict[str, str]:
    out = {}
    pfx = chr(92) + "newcommand{" + chr(92)
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith(pfx) and s.endswith("}") and "}{" in s:
            k, v = s[len(pfx):-1].split("}{", 1)
            out[k] = v
    return out


class TestIndependentVerifiersAndReleaseManifests(unittest.TestCase):
    def test_package_version_v2_9_0(self) -> None:
        self.assertEqual(acl.__version__, "3.0.0")
        pyp = (REPO / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('version = "3.0.0"', pyp)
        self.assertNotIn(chr(36), pyp)

    def test_zero_shared_code_independent_verifiers_and_logs(self) -> None:
        for idx, dname, _, min_checks in COMPANION_PAPERS:
            pdir = REPO / "papers" / dname
            vscript = pdir / f"verify_paper{idx}.py"
            vlog = pdir / "verification.txt"
            self.assertTrue(vscript.is_file(), f"Missing {vscript}")
            self.assertTrue(vlog.is_file(), f"Missing {vlog}")

            src = vscript.read_text(encoding="utf-8")
            self.assertNotIn(chr(36), src)
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith(("pipelines", "alplab_connectome_laws")))
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertFalse(mod.startswith(("pipelines", "alplab_connectome_laws")))

            macros = parse_numbers_tex(pdir / "numbers.tex")
            log_txt = vlog.read_text(encoding="utf-8")
            self.assertNotIn(chr(36), log_txt)
            self.assertIn("0 DISCREPANCIES", log_txt)
            pass_lines = [ln for ln in log_txt.splitlines() if ln.startswith("PASS ")]
            self.assertEqual(len(pass_lines), min_checks)
            for ln in pass_lines:
                body = ln[len("PASS "):]
                mname, rest = body.split(": independent=", 1)
                got, exp = rest.split(" == numbers.tex=", 1)
                self.assertEqual(got, exp)
                self.assertEqual(macros[mname], exp)

    def test_turnkey_zenodo_manifests_and_sha256sums_14_files(self) -> None:
        for idx, dname, parent_doi, _ in COMPANION_PAPERS:
            pdir = REPO / "papers" / dname
            for fname in ("zenodo_metadata.json", "README.md", "LICENSE-code.txt", "SHA256SUMS.txt"):
                fpath = pdir / fname
                self.assertTrue(fpath.is_file(), f"Missing {fpath}")
                self.assertNotIn(chr(36), fpath.read_text(encoding="utf-8"))

            zmeta = json.loads((pdir / "zenodo_metadata.json").read_text(encoding="utf-8"))["metadata"]
            self.assertEqual(zmeta["upload_type"], "publication")
            self.assertEqual(zmeta["publication_type"], "preprint")
            self.assertEqual(zmeta["creators"][0]["orcid"], "0009-0008-9737-4477")
            rel_dois = [r["identifier"] for r in zmeta["related_identifiers"] if r.get("relation") == "continues"]
            self.assertIn(parent_doi, rel_dois)

            sha_lines = [ln.strip() for ln in (pdir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(sha_lines), 14, f"Expected 14 checksummed files in {dname}, got {len(sha_lines)}")
            seen_files = set()
            for ln in sha_lines:
                digest, rel_name = ln.split(None, 1)
                rel_name = rel_name.lstrip("*")
                seen_files.add(rel_name)
                target = pdir / rel_name
                self.assertTrue(target.is_file(), f"Missing checksum target {target}")
                actual = hashlib.sha256(target.read_bytes()).hexdigest()
                self.assertEqual(actual, digest, f"SHA-256 mismatch on {target}")
            for must in (f"{dname}.pdf", f"{dname}.tex", "numbers.tex", f"verify_paper{idx}.py", "verification.txt", "zenodo_metadata.json", "README.md", "LICENSE-code.txt"):
                self.assertIn(must, seen_files)

    def test_markdown_links_and_zero_ascii36_in_updated_docs(self) -> None:
        bs = chr(92)
        link_pat = re.compile(bs + "[[^" + bs + "]]+" + bs + "]" + bs + "(([^)]+)" + bs + ")")
        md_files = [
            REPO / "README.md",
            REPO / "docs/PROVENANCE_AND_NOVELTY_AUDIT.md",
            REPO / "docs/BIORXIV_SUBMISSION_AND_COVER_LETTERS.md",
            REPO / "docs/PORTFOLIO_SHOWCASE_TR_EN.md",
            REPO / "docs/SESSION_HANDOVER_AND_SCHEDULE_V3_0_0.md",
        ] + [REPO / "papers" / d / "README.md" for d in ("paper1_v4", "paper2_v4", "paper3_v4", "paper4_v3", "paper5_v2")] + [REPO / "papers" / d / "README.md" for _, d, _, _ in COMPANION_PAPERS]
        for md in md_files:
            txt = md.read_text(encoding="utf-8")
            self.assertNotIn(chr(36), txt, f"ASCII-36 found in {md}")
            for raw_target in link_pat.findall(txt):
                t = raw_target.strip().split("#")[0]
                if not t or t.startswith(("http://", "https://", "mailto:")):
                    continue
                resolved = (md.parent / t).resolve()
                self.assertTrue(resolved.exists(), f"Broken link {raw_target} in {md}")


if __name__ == "__main__":
    unittest.main()
