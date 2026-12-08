"""Verification suite for controlled v2 preprints (Paper #3 v2 donor controls & Paper #4 v2 target-baseline controls)."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from alplab_connectome_laws.falsifications_ledger import scan_text_for_resurrected_claims
from alplab_connectome_laws.paper3_allometric_patchseq import PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY
from alplab_connectome_laws.paper4_neck_bottleneck import PAPER4_NECK_BOTTLENECK_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[1]


def _assert_no_nan_inf(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise AssertionError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_inf(v, f"{path}[{i}]")


class TestV2ControlledPreprints(unittest.TestCase):
    def test_paper3_v2_donor_controls_and_registry(self) -> None:
        c3 = PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY["paper3_v2_donor_controls"]
        _assert_no_nan_inf(c3)
        cnt = c3["allen2026_temporal_L5_counts"]
        self.assertEqual(cnt["human"]["n_donors"], 97)
        self.assertEqual(cnt["macaque"]["n_donors"], 34)
        self.assertEqual(cnt["mouse"]["n_donors"], 27)

        rin = c3["allen2026_strata"]["R_in_MOhm"]
        self.assertAlmostEqual(rin["pooled_L5"]["species"]["human"]["donor_mean"], 167.64, delta=0.1)
        self.assertAlmostEqual(rin["pooled_L5"]["species"]["macaque"]["donor_mean"], 103.25, delta=0.1)
        self.assertAlmostEqual(rin["L5_ET"]["species"]["human"]["donor_mean"], 35.72, delta=0.1)
        self.assertAlmostEqual(rin["L5_ET"]["species"]["macaque"]["donor_mean"], 49.02, delta=0.1)
        self.assertAlmostEqual(rin["L5_ET"]["species"]["mouse"]["donor_mean"], 108.26, delta=0.1)

        fres = c3["allen2026_strata"]["f_res_Hz"]
        self.assertAlmostEqual(fres["L5_ET"]["species"]["human"]["donor_mean"], 3.89, delta=0.02)
        self.assertAlmostEqual(fres["L5_ET"]["species"]["macaque"]["donor_mean"], 3.26, delta=0.02)
        self.assertGreater(fres["L5_ET"]["donor_tests"]["human_vs_macaque"]["donor_mannwhitney_p_two_sided"], 0.30)
        self.assertAlmostEqual(fres["L5_ET"]["species"]["mouse"]["cell_median"], 0.80, delta=0.01)
        self.assertEqual(len(c3["mouse_chirp_raw_audit"]["L5_ET_values_Hz"]), 4)

        mv = c3["primate_multivariable_cr1"]
        self.assertEqual(mv["R_in_MOhm"]["adjusted_y_on_human_plus_IT"]["n_donors"], 105)
        self.assertGreater(mv["f_res_Hz"]["adjusted_y_on_human_plus_IT"]["p_t_df_G_minus_1"][1], 0.25)

        bg = c3["berg2021_human_mouse_L23"]
        self.assertLess(bg["width_ms"]["tost_25oct"]["p_tost"], 1e-5)
        self.assertLess(c3["allen2026_strata"]["UDR"]["L5_IT"]["donor_tests"]["human_vs_macaque"]["tost_25oct"]["p_tost"], 0.01)

    def test_paper4_v2_target_baseline_controls_and_registry(self) -> None:
        p4v2 = PAPER4_NECK_BOTTLENECK_REGISTRY["paper4_v2_target_baseline_controls"]
        _assert_no_nan_inf(p4v2)
        mc5 = p4v2["mcns_syn5"]
        bc5 = p4v2["banc_syn5"]
        self.assertAlmostEqual(mc5["baseline_one_hop_INT_gaba_share"]["AN"]["pooled"], 0.5628, places=3)
        self.assertAlmostEqual(bc5["baseline_one_hop_INT_gaba_share"]["AN"]["pooled"], 0.6475, places=3)
        self.assertLess(mc5["two_hop"]["DN_ACh"]["type_level_excess"]["p_AN_gt_MN"], 1e-6)
        self.assertLess(bc5["two_hop"]["DN_ACh"]["type_level_excess"]["p_AN_gt_MN"], 1e-5)
        self.assertGreater(mc5["two_hop"]["VNC_sensory"]["type_level_excess"]["p_AN_gt_MN"], 0.80)
        self.assertGreater(bc5["two_hop"]["VNC_sensory"]["type_level_excess"]["p_AN_gt_MN"], 0.90)
        self.assertLess(p4v2["mcns_syn5_glu"]["two_hop"]["DN_ACh"]["type_level_excess"]["p_AN_gt_MN"], 1e-4)
        self.assertLess(p4v2["banc_syn5_glu"]["two_hop"]["DN_ACh"]["type_level_excess"]["p_AN_gt_MN"], 5e-4)
        self.assertLess(mc5["effective_rank_equal_k"]["MN"]["obs_over_null"], 0.20)
        self.assertGreater(mc5["effective_rank_equal_k"]["AN"]["obs_over_null"], 0.45)

    def test_v2_manuscripts_pdfs_and_kural3_docs_clean(self) -> None:
        for sub in ("paper3_v2", "paper4_v2"):
            tex = REPO_ROOT / "papers" / sub / f"{sub}.tex"
            pdf = REPO_ROOT / "papers" / sub / f"{sub}.pdf"
            self.assertTrue(tex.exists(), f"Missing {tex}")
            self.assertTrue(pdf.exists() and pdf.stat().st_size > 100_000, f"Missing or empty {pdf}")
            raw = tex.read_text(encoding="utf-8")
            self.assertNotIn("**", raw)
            self.assertIn("Use of AI systems", raw)
            self.assertEqual(scan_text_for_resurrected_claims(raw), [])

        for rel in (
            "README.md",
            "docs/PROVENANCE_AND_NOVELTY_AUDIT.md",
            "docs/BIORXIV_SUBMISSION_AND_COVER_LETTERS.md",
            "pipelines/patchseq_controls_v2/controls_p3.py",
            "papers/paper3_v2/make_tables_figs.py",
            "pipelines/generate_readme_figures.py",
        ):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertEqual(txt.count(chr(36)), 0, f"ASCII-36 found in {rel}")
            if rel.endswith(".md"):
                self.assertEqual(scan_text_for_resurrected_claims(txt), [], f"Resurrected claim in {rel}")


if __name__ == "__main__":
    unittest.main()
