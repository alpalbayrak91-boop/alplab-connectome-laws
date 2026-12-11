"""Verification suite for the four live Zenodo-published preprints (DOIs 25047107, 25047234, 24984722, 24954412)."""

from __future__ import annotations

import hashlib
import math
import unittest
from pathlib import Path

from alplab_connectome_laws.falsifications_ledger import scan_text_for_resurrected_claims
from alplab_connectome_laws.paper1_bilinear_gpcr import THREE_PHYLUM_PAPER1_REGISTRY
from alplab_connectome_laws.paper2_cortical_delay import PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY
from alplab_connectome_laws.paper3_allometric_patchseq import PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY
from alplab_connectome_laws.paper4_neck_bottleneck import PAPER4_NECK_BOTTLENECK_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[1]
ZENODO_DOIS = (
    "10.5281/zenodo.25047107",
    "10.5281/zenodo.25047234",
    "10.5281/zenodo.24984722",
    "10.5281/zenodo.24954412",
)


def _assert_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise AssertionError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{path}[{i}]")


class TestZenodoPublishedSuite(unittest.TestCase):
    def test_all_four_zenodo_dois_documented_and_kural3_clean(self) -> None:
        for rel in (
            "README.md",
            "docs/PORTFOLIO_SHOWCASE_TR_EN.md",
            "docs/BIORXIV_SUBMISSION_AND_COVER_LETTERS.md",
            "docs/PROVENANCE_AND_NOVELTY_AUDIT.md",
            "pipelines/paper1_controls_v3/extracts/LICENSE_AND_ATTRIBUTION.md",
        ):
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing {rel}")
            txt = p.read_text(encoding="utf-8")
            self.assertEqual(txt.count(chr(36)), 0, f"ASCII-36 found in {rel}")
            self.assertEqual(scan_text_for_resurrected_claims(txt), [], f"Resurrected claim in {rel}")
            if not rel.endswith("LICENSE_AND_ATTRIBUTION.md"):
                for doi in ZENODO_DOIS:
                    doi_tail = doi.split(".")[-1]
                    self.assertIn(doi_tail, txt, f"Missing Zenodo record {doi_tail} in {rel}")

    def test_all_four_zenodo_pdfs_sources_and_p3_sha256_manifest(self) -> None:
        pairs = (
            ("papers/paper1_v3/paper1_v3.tex", "papers/paper1_v3/paper1_v3.pdf"),
            ("papers/paper2_v3/paper2_v3.tex", "papers/paper2_v3/paper2_v3.pdf"),
            ("papers/paper3_v3/layer5_patchseq.tex", "papers/paper3_v3/layer5_patchseq.pdf"),
            ("papers/paper4_v2/paper4_v2.tex", "papers/paper4_v2/paper4_v2.pdf"),
        )
        for tex_rel, pdf_rel in pairs:
            tex = REPO_ROOT / tex_rel
            pdf = REPO_ROOT / pdf_rel
            self.assertTrue(tex.exists(), f"Missing {tex_rel}")
            self.assertTrue(pdf.exists() and pdf.stat().st_size > 200_000, f"Missing or undersized {pdf_rel}")

        sha_file = REPO_ROOT / "papers/paper3_v3/SHA256SUMS.txt"
        self.assertTrue(sha_file.exists())
        checked = 0
        for line in sha_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            digest, fname = line.split(None, 1)
            fname = fname.lstrip("*")
            actual = hashlib.sha256((sha_file.parent / fname).read_bytes()).hexdigest()
            self.assertEqual(actual, digest, f"SHA-256 mismatch for papers/paper3_v3/{fname}")
            checked += 1
        self.assertEqual(checked, 17)

    def test_paper1_and_paper2_zenodo_v3_registries(self) -> None:
        n1 = THREE_PHYLUM_PAPER1_REGISTRY["paper1_v3_zenodo_25047107"]
        _assert_finite(n1)
        self.assertEqual(float(n1["hb.shratio"]), 6.0)
        self.assertEqual(float(n1["fw.shratio"]), 11.0)
        self.assertEqual(float(n1["mc.shratio"]), 8.8)
        self.assertEqual(float(n1["ba.shratio"]), 13.2)
        self.assertEqual(n1["hb.pref"], "20/20")
        self.assertEqual(n1["ba.pref"], "20/21")

        c2 = PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY["paper2_v3_zenodo_25047234"]
        _assert_finite(c2)
        pc = c2["main"]["per_class"]
        self.assertAlmostEqual(pc["PTC"]["D_L_median"], 22.3, delta=0.15)
        self.assertAlmostEqual(pc["DTC"]["D_L_median"], 44.4, delta=0.15)
        self.assertAlmostEqual(pc["PTC"]["D_E_median"], 27.4, delta=0.15)
        self.assertAlmostEqual(pc["DTC"]["D_E_median"], 63.6, delta=0.15)
        reg_de = c2["regression"]["plus_spread"]
        self.assertAlmostEqual(reg_de["fold_DTC_over_PTC"], 0.98, delta=0.03)
        self.assertGreater(reg_de["DTC"]["p"], 0.25)

    def test_paper3_v3_and_paper4_v2_zenodo_registries(self) -> None:
        p3 = PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY["paper3_v3_zenodo_24984722"]
        _assert_finite(p3)
        c3 = p3["controls"]
        self.assertEqual(c3["allen2026_temporal_L5_counts"]["human"]["n_donors"], 97)
        self.assertEqual(c3["allen2026_temporal_L5_counts"]["macaque"]["n_donors"], 34)
        self.assertEqual(c3["allen2026_temporal_L5_counts"]["mouse"]["n_donors"], 27)
        rin_it = c3["allen2026_strata"]["R_in_MOhm"]["L5_IT"]["species"]
        self.assertAlmostEqual(rin_it["human"]["donor_mean"] - rin_it["macaque"]["donor_mean"], 39.9, delta=0.15)

        p4 = PAPER4_NECK_BOTTLENECK_REGISTRY["paper4_v2_zenodo_24954412"]
        _assert_finite(p4)
        self.assertLess(p4["mcns_syn5"]["two_hop"]["DN_ACh"]["type_level_excess"]["p_AN_gt_MN"], 1e-6)
        self.assertLess(p4["banc_syn5"]["two_hop"]["DN_ACh"]["type_level_excess"]["p_AN_gt_MN"], 1e-5)


if __name__ == "__main__":
    unittest.main()
