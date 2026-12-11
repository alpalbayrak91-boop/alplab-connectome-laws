"""Tests for Paper #9 (v1.0 Companion Preprint, KONU-16 Study 97): Mammalian cortical column axonal calibre delay, LCA trunk/myelin cancellation, postsynaptic dendritic geodesic spread & pre+post loop covariance."""
import hashlib
import importlib.util
import unittest
from pathlib import Path
import numpy as np

import alplab_connectome_laws as acl
from alplab_connectome_laws.cli import run_all_invariant_checks

REPO = Path(__file__).resolve().parents[1]
PIPE = REPO / "pipelines/paper9_column_calibre_lca_v1"
P9_DIR = REPO / "papers/paper9_v1"


class TestPaper9ColumnCalibreLCA(unittest.TestCase):
    def test_01_registry_and_holm5_all_significant(self) -> None:
        reg = acl.PAPER9_COLUMN_CALIBRE_LCA_REGISTRY
        self.assertEqual(reg["status"], "companion_preprint_v1_0_verified")
        self.assertEqual(reg["extends_zenodo_doi"], "10.5281/zenodo.25047234")
        self.assertTrue((REPO / reg["manuscript_pdf"]).is_file())
        self.assertTrue((REPO / reg["independent_verifier"]).is_file())
        self.assertTrue((REPO / reg["lean4_soundness_module"]).is_file())
        res = reg["results"]
        fam = res["holm_bonferroni_family_m5"]
        self.assertEqual(len(fam), 5)
        for item in fam:
            self.assertTrue(item["significant_0p05"])
            self.assertLess(item["p_holm5"], 0.05)

    def test_02_preregistration_sha256_and_zero_ascii36(self) -> None:
        for fn in ("ON_ANALIZ_PLANI.md", "FINDINGS.md", "analyze_column_calibre_lca_dendritic_study97.py", "study97_column_calibre_lca_results.json"):
            fp = PIPE / fn
            self.assertTrue(fp.is_file())
            self.assertNotIn(chr(36), fp.read_text(encoding="utf-8"))
        sha = hashlib.sha256((PIPE / "ON_ANALIZ_PLANI.md").read_bytes()).hexdigest()
        self.assertEqual(sha, "fc680fe2faeb57055bc5c1d5c06a41607b4da0d297692569238f4f8dea3635b3")

    def test_03_synthetic_swc_lca_and_calibre_delay_engine(self) -> None:
        spec = importlib.util.spec_from_file_location("p9_s97", PIPE / "analyze_column_calibre_lca_dendritic_study97.py")
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        nl = chr(10)
        swc = nl.join([
            "0 1 0.0 0.0 0.0 5.00 -1",
            "1 2 0.0 0.0 160.0 0.60 0",
            "2 2 0.0 0.0 200.0 0.16 1",
            "3 2 30.0 0.0 240.0 0.16 2",
            "4 2 -60.0 0.0 280.0 0.16 2",
        ])
        tr = mod.parse_swc_with_lca(swc)
        lca = mod.lca_vec(np.array([3]), np.array([4]), tr["up"], tr["depth"])
        self.assertEqual(int(lca[0]), 2)
        self.assertGreater(float(tr["tau_sqrt"][4]), float(tr["tau_sqrt"][3]))

    def test_04_cli_verify_all_includes_paper9_summary(self) -> None:
        rep = run_all_invariant_checks()
        self.assertTrue(rep["all_invariants_passed"])
        p9 = rep["paper9_study97_column_calibre_lca"]
        self.assertEqual(p9["n_column_swc_trees"], 1350)
        self.assertGreater(p9["calibre_delay_mtype_r2_collapse_pct"], 98.0)

    def test_05_hld_lca_verifier_matches_binary_lifting_on_branched_and_multiroot_trees(self) -> None:
        spec_a = importlib.util.spec_from_file_location("p9_s97_a", PIPE / "analyze_column_calibre_lca_dendritic_study97.py")
        mod_a = importlib.util.module_from_spec(spec_a)
        assert spec_a.loader is not None
        spec_a.loader.exec_module(mod_a)

        spec_v = importlib.util.spec_from_file_location("p9_ver", P9_DIR / "verify_paper9.py")
        mod_v = importlib.util.module_from_spec(spec_v)
        assert spec_v.loader is not None
        spec_v.loader.exec_module(mod_v)

        nl = chr(10)
        swc = nl.join([
            "10 1 0.0 0.0 0.0 4.50 -1",
            "20 2 0.0 0.0 50.0 0.35 10",
            "30 2 20.0 0.0 90.0 0.22 20",
            "40 2 -20.0 0.0 90.0 0.18 20",
            "50 2 35.0 10.0 130.0 0.15 30",
            "60 2 10.0 -15.0 140.0 0.16 30",
            "70 3 0.0 40.0 0.0 0.80 10",
            "90 3 100.0 100.0 0.0 1.20 -1",
            "95 3 120.0 100.0 0.0 0.50 90",
        ])
        tr_bin = mod_a.parse_swc_with_lca(swc)
        tr_hld = mod_v.load_swc_hld(swc.encode("utf-8"))
        np.testing.assert_allclose(tr_bin["plen"], tr_hld["plen"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(tr_bin["tau_sqrt"], tr_hld["tau_sqrt"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(tr_bin["tau_hyb"], tr_hld["tau_hyb"], rtol=0, atol=1e-12)

        ia, ib = np.triu_indices(9, k=1)
        w_bin = mod_a.lca_vec(ia, ib, tr_bin["up"], tr_bin["depth"])
        w_hld = mod_v.hld_lca(ia, ib, tr_hld)
        np.testing.assert_allclose(tr_bin["plen"][w_bin], tr_hld["plen"][w_hld], rtol=0, atol=1e-12)

    def test_06_paper9_v1_bundle_pdf_and_300dpi_showcase_png(self) -> None:
        pdf_p = P9_DIR / "paper9_v1.pdf"
        png_p = REPO / "papers/figures/fig9_column_calibre_lca_dendritic_geodesic.png"
        self.assertTrue(pdf_p.is_file())
        self.assertTrue(png_p.is_file())
        self.assertTrue(png_p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(png_p.stat().st_size, 50_000)

    def test_07_paper9_verifier_79_checks_and_uncapped_h2_seal(self) -> None:
        vlog = (P9_DIR / "verification.txt").read_text(encoding="utf-8")
        self.assertNotIn(chr(36), vlog)
        self.assertIn("ALL 79/79 PAPER 9 INDEPENDENT MACRO CHECKS PASSED (0 DISCREPANCIES).", vlog)
        self.assertIn("uncapped_all_pairs_H2_geomean = 0.971", vlog)


if __name__ == "__main__":
    unittest.main()
