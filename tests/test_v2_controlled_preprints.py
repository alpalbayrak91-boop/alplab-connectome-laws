"""Verification suite for all four controlled v2 preprints (Papers #1 v2, #2 v2, #3 v2, and #4 v2)."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from alplab_connectome_laws.falsifications_ledger import scan_text_for_resurrected_claims
from alplab_connectome_laws.paper1_bilinear_gpcr import THREE_PHYLUM_PAPER1_REGISTRY
from alplab_connectome_laws.paper2_cortical_delay import PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY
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
    def test_paper1_v2_target_input_share_and_baseline_controls(self) -> None:
        c1 = THREE_PHYLUM_PAPER1_REGISTRY["paper1_v2_deconfounded_controls"]
        _assert_no_nan_inf(c1)
        dros = c1["drosophila_target_input_share_controls"]
        for bkey in ("FlyWire_v783", "MaleCNS_v09", "BANC_v888"):
            t1 = dros["connectomes"][bkey]["thresholds"]["syn_ge_1"]
            self.assertGreater(t1["target_input_share_ratio_EL_over_EPG"], 8.0)
            self.assertLess(t1["target_input_share_mannwhitney_p"], 1e-8)
            self.assertGreaterEqual(t1["per_ER5_cell_favoring_EL"], 20)
            self.assertGreater(dros["nontautological_4h_sleep_compass_simulation"][bkey]["fidelity_4h_pct"]["full_4motif_bilinear"], 90.0)
        al = c1["allen_human_mouse_specificity_controls"]
        self.assertAlmostEqual(al["gene_demeaned_specificity_MTG_vs_Mouse_r"], 0.5626, places=3)
        self.assertEqual(al["n_genes_positively_conserved"], 41)
        cel = c1["celegans_deconfounded_baseline_controls"]
        self.assertGreater(cel["wormneuroatlas_unc31_vs_unconnected_baseline"]["Witvliet_Adult8"]["p_mannwhitney_gap_excess_over_unconnected"], 0.10)
        dg = cel["dag2023_speed_residualized_controls"]
        self.assertLess(dg["p_mannwhitney_gap_ser4_vs_unconn_ser4"], 1e-4)
        self.assertEqual(dg["per_worm_positive_excess_count"], 8)
        self.assertLess(dg["per_worm_wilcoxon_p"], 0.01)

    def test_paper2_v2_pathlength_multiplicity_and_myelin_controls(self) -> None:
        c2 = PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY["paper2_v2_deconfounded_controls"]
        _assert_no_nan_inf(c2)
        st = c2["deconfounded_presyn_cell_strata"]
        self.assertLess(st["all_k_ge_2_nt3"]["p_mannwhitney_PTC_vs_DTC_cv_ax"], 1e-8)
        self.assertLess(st["exact_k2_nt3"]["p_mannwhitney_PTC_vs_DTC_sd_ax"], 1e-10)
        self.assertLess(st["matched_Laxon_150_300um_nt2"]["p_mannwhitney_PTC_vs_DTC_sd_ax"], 1e-8)
        self.assertLess(st["matched_dsoma_50_150um_nt2"]["p_mannwhitney_PTC_vs_DTC_sd_ax"], 1e-9)
        cr = c2["multivariable_presyn_clustered_cr1_octaves"]["adjusted_Laxon_dsoma_k"]
        self.assertGreater(cr["beta"][1], 1.0)
        self.assertLess(cr["p_t_df_G_minus_1"][1], 1e-15)
        ffi = c2["ffi_interneuron_collapsed_controls"]
        self.assertLess(ffi["myelin_calibrated_cell_mannwhitney_p"], 1e-15)
        self.assertLess(ffi["unmyelinated_cable_only_cell_mannwhitney_p"], 1e-9)
        self.assertGreater(ffi["pct_split_retained_without_myelination"], 60.0)

    def test_paper3_v2_donor_controls_and_registry(self) -> None:
        c3 = PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY["paper3_v2_donor_controls"]
        _assert_no_nan_inf(c3)
        cnt = c3["allen2026_temporal_L5_counts"]
        self.assertEqual(cnt["human"]["n_donors"], 97)
        self.assertEqual(cnt["macaque"]["n_donors"], 34)
        self.assertEqual(cnt["mouse"]["n_donors"], 27)
        rin = c3["allen2026_strata"]["R_in_MOhm"]
        self.assertAlmostEqual(rin["pooled_L5"]["species"]["human"]["donor_mean"], 167.64, delta=0.1)
        self.assertAlmostEqual(rin["L5_ET"]["species"]["human"]["donor_mean"], 35.72, delta=0.1)
        fres = c3["allen2026_strata"]["f_res_Hz"]
        self.assertGreater(fres["L5_ET"]["donor_tests"]["human_vs_macaque"]["donor_mannwhitney_p_two_sided"], 0.30)
        self.assertAlmostEqual(fres["L5_ET"]["species"]["mouse"]["cell_median"], 0.80, delta=0.01)
        self.assertEqual(len(c3["mouse_chirp_raw_audit"]["L5_ET_values_Hz"]), 4)

    def test_paper4_v2_target_baseline_controls_and_registry(self) -> None:
        p4v2 = PAPER4_NECK_BOTTLENECK_REGISTRY["paper4_v2_target_baseline_controls"]
        _assert_no_nan_inf(p4v2)
        mc5 = p4v2["mcns_syn5"]
        bc5 = p4v2["banc_syn5"]
        self.assertLess(mc5["two_hop"]["DN_ACh"]["type_level_excess"]["p_AN_gt_MN"], 1e-6)
        self.assertLess(bc5["two_hop"]["DN_ACh"]["type_level_excess"]["p_AN_gt_MN"], 1e-5)
        self.assertGreater(mc5["two_hop"]["VNC_sensory"]["type_level_excess"]["p_AN_gt_MN"], 0.80)
        self.assertGreater(bc5["two_hop"]["VNC_sensory"]["type_level_excess"]["p_AN_gt_MN"], 0.90)

    def test_all_four_v2_manuscripts_pdfs_and_kural3_docs_clean(self) -> None:
        for sub in ("paper1_v2", "paper2_v2", "paper3_v2", "paper4_v2"):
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
            "docs/PORTFOLIO_SHOWCASE_TR_EN.md",
            "pipelines/paper1_controls_v2/controls_p1.py",
            "pipelines/microns_controls_v2/controls_p2.py",
            "pipelines/patchseq_controls_v2/controls_p3.py",
            "papers/paper1_v2/make_tables_figs.py",
            "papers/paper2_v2/make_tables_figs.py",
            "papers/paper3_v2/make_tables_figs.py",
            "pipelines/generate_readme_figures.py",
        ):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertEqual(txt.count(chr(36)), 0, f"ASCII-36 found in {rel}")
            if rel.endswith(".md"):
                self.assertEqual(scan_text_for_resurrected_claims(txt), [], f"Resurrected claim in {rel}")


if __name__ == "__main__":
    unittest.main()
