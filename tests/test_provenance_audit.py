"""Automated verification of docs/PROVENANCE_AND_NOVELTY_AUDIT.md and JSON provenance pointers."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from alplab_connectome_laws.falsifications_ledger import scan_text_for_resurrected_claims

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_DOC = REPO_ROOT / "docs" / "PROVENANCE_AND_NOVELTY_AUDIT.md"


class TestProvenanceAndNoveltyAudit(unittest.TestCase):
    def test_audit_doc_exists_kural3_and_falsification_clean(self) -> None:
        self.assertTrue(AUDIT_DOC.exists())
        txt = AUDIT_DOC.read_text(encoding="utf-8")
        self.assertNotIn("$", txt, "Markdown audit ledger must contain zero ASCII-36 characters")
        self.assertEqual(scan_text_for_resurrected_claims(txt), [])
        for required_prior in (
            "Dallmann et al.",
            "Cheong et al.",
            "Sturner",
            "BANC v888",
            "MaleCNS v0.9",
            "Beaulieu-Laroche et al.",
            "Kalmbach et al.",
            "Dalley et al.",
            "Campagnola et al.",
        ):
            self.assertIn(required_prior, txt)

    def test_every_referenced_repo_file_and_json_key_exists(self) -> None:
        txt = AUDIT_DOC.read_text(encoding="utf-8")
        rel_paths = set(
            re.findall(r"`((?:pipelines|papers|formal|src|tests)/[A-Za-z0-9_./-]+\.(?:py|cpp|json|tex|lean))`", txt)
        )
        self.assertGreaterEqual(len(rel_paths), 25)
        for rel in sorted(rel_paths):
            self.assertTrue((REPO_ROOT / rel).exists(), f"Missing repo file referenced in provenance table: {rel}")

        # Spot-check exact JSON provenance chains for all 4 papers
        p1 = json.loads((REPO_ROOT / "pipelines/wave11_results/paper1_expanded_empirical.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(
            p1["validation_1_celegans_pleiotropy_and_wildtype_acute_controls"]["dag2023_wildtype_acute_5ht_shunt"]["nsm_deconfounded_residual_covariance_pure_gap_shunt"]["ser4_GiO_gap_pairs"]["pct_cov_unmasking_when_nsm_drops"],
            48.96,
            delta=0.05,
        )

        p2 = json.loads((REPO_ROOT / "pipelines/wave11_results/microns_presyn_cell_and_cdfs.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(
            p2["presynaptic_cell_level_no_pseudoreplication"]["PTC_cell_med_sd_ax_us"],
            53.10,
            delta=0.05,
        )

        p3 = json.loads((REPO_ROOT / "pipelines/wave11_results/kural9_paper3_hardened.json").read_text(encoding="utf-8"))
        rin = p3["CrossSpecies_L5_DonorClustered_and_Simpson"]["combined_input_resistance_SS"]
        self.assertAlmostEqual(rin["POOLED_Blind_L5_Human_vs_Macaque"]["mean_a"], 172.48, delta=0.05)
        self.assertAlmostEqual(rin["STRATIFIED_L5_ET_Human_vs_Macaque"]["mean_a"], 36.49, delta=0.05)

        p4 = json.loads((REPO_ROOT / "pipelines/wave11_results/kural9_paper4_hardened.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(p4["MaleCNS_v0.9"]["thresholds"]["w_ge_5"]["equal_k_ratio_mean"], 3.387, places=3)
        self.assertAlmostEqual(
            p4["BANC_v888"]["thresholds"]["w_ge_5"]["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"],
            0.67915,
            places=4,
        )

    def test_latex_manuscripts_free_of_markdown_bold_and_resurrected_claims(self) -> None:
        tex_files = sorted((REPO_ROOT / "papers").glob("paper*.tex"))
        self.assertEqual(len(tex_files), 4)
        for tf in tex_files:
            raw = tf.read_text(encoding="utf-8")
            self.assertNotIn("**", raw, f"Unconverted Markdown ** bold marker in {tf.name}")
            self.assertEqual(scan_text_for_resurrected_claims(raw), [], f"Resurrected claim in {tf.name}")

    def test_bibliography_entries_use_verbatim_pubmed_titles_and_ai_disclosure(self) -> None:
        banned_paraphrases = (
            "eLife:100238",
            "A.~Aguirre",
            "Y.~Hiramatsu",
            "Z.~Yan",
            "M.~Sawchuk",
            "Whole-central-nervous-system connectome of adult male",
            "The Brain and Nerve Cord (BANC) connectome of adult female",
            "Two-factor presynaptic plasticity and sub-2-",
            "Transcriptomic determinants of fast action-potential repolarization",
            "Cross-species Patch-seq atlas of human, macaque, and mouse",
        )
        for tf in sorted((REPO_ROOT / "papers").glob("paper*.tex")):
            raw = tf.read_text(encoding="utf-8")
            self.assertIn("Use of AI systems.", raw, f"Missing AI disclosure in {tf.name}")
            for bad in banned_paraphrases:
                self.assertNotIn(bad, raw, f"Paraphrased/mismatched bibliography token {bad!r} in {tf.name}")


if __name__ == "__main__":
    unittest.main()
