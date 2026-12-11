"""End-to-end verification tests for Paper #7 (v1.0 Draft): Subcellular compartment, verified-NT, hemilineage, cross-sex homolog & 3-hop disinhibition controls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from alplab_connectome_laws import PAPER7_NECK_COMPARTMENT_REGISTRY
from alplab_connectome_laws.cli import run_all_invariant_checks

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_VENV = Path("/var/tmp/microns_2p_lab/.venv/bin/python")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


class TestPaper7NeckCompartmentControls(unittest.TestCase):
    def test_01_registry_matches_hardened_json_and_holm5(self) -> None:
        res = PAPER7_NECK_COMPARTMENT_REGISTRY["results"]
        self.assertEqual(len(res["holm_bonferroni_family_m5"]), 5)
        self.assertTrue(all(item["significant_0p05"] for item in res["holm_bonferroni_family_m5"]))
        for ds in ["MaleCNS_v09", "BANC_v888"]:
            h1 = res[ds]["H1_compartment_analysis"]
            self.assertGreater(h1["gaba_synapse_compartment_budget"]["AN"]["frac_dendritic_among_polarized"], 0.90)
            self.assertGreater(h1["axo_dendritic_AN"]["type_ex_mean"], 0.065)
            h2 = res[ds]["H2_verified_nt_and_sign_sensitivity"]
            self.assertGreater(h2["ground_truth_verified_relays_AN"]["type_ex_mean"], 0.065)
            h5 = res[ds]["H5_three_hop_signed_motifs"]["AN"]
            self.assertGreater(h5["pooled_motif_shares"]["GABA_to_GABA_disinh_pos"], 0.28)
            self.assertGreater(h5["paired_2hop_vs_3hop"]["attenuation_e2_minus_e3"], 0.069)
        h4 = res["H4_cross_sex_homolog_conservation"]["shared_malecns_cell_type_AN"]
        self.assertGreater(h4["two_hop_gaba_share_spearman"]["rho"], 0.72)

    def test_02_manuscript_bundle_sha256_and_zero_ascii36(self) -> None:
        p7_dir = REPO_ROOT / "papers" / "paper7_v1"
        sha_file = p7_dir / "SHA256SUMS.txt"
        self.assertTrue((p7_dir / "paper7_v1.pdf").exists())
        self.assertGreater((p7_dir / "paper7_v1.pdf").stat().st_size, 300_000)
        self.assertTrue((REPO_ROOT / "papers" / "figures" / "fig7_neck_compartment_hemilineage_3hop.png").exists())
        for line in sha_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel = line.strip().split(None, 1)
            self.assertEqual(_sha256(p7_dir / rel), digest)
        for folder in [p7_dir, REPO_ROOT / "pipelines" / "paper7_neck_compartment_v1", REPO_ROOT / "tests" / "fixtures" / "paper7_v1_neck_compartment_subsample"]:
            for fp in folder.rglob("*"):
                if fp.suffix in {".py", ".md", ".json", ".tex", ".txt"}:
                    self.assertNotIn(chr(36), fp.read_text(encoding="utf-8"), f"ASCII-36 found in {fp}")

    def test_03_live_e2e_subsample_recomputation(self) -> None:
        py_exe = str(PY_VENV) if PY_VENV.exists() else sys.executable
        script = REPO_ROOT / "pipelines" / "paper7_neck_compartment_v1" / "analyze_neck_controls_study76.py"
        fix_dir = REPO_ROOT / "tests" / "fixtures" / "paper7_v1_neck_compartment_subsample"
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "sub_out.json"
            subprocess.run(
                [py_exe, str(script), "--data-dir", str(fix_dir), "--out-json", str(out_p), "--n-boot", "40"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            out = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(len(out["holm_bonferroni_family_m5"]), 5)
            self.assertGreater(out["MaleCNS_v09"]["H1_compartment_analysis"]["gaba_synapse_compartment_budget"]["AN"]["frac_dendritic_among_polarized"], 0.85)
            self.assertGreater(out["BANC_v888"]["H1_compartment_analysis"]["gaba_synapse_compartment_budget"]["AN"]["frac_dendritic_among_polarized"], 0.85)

    def test_04_cli_verifier_includes_paper7_summary(self) -> None:
        rep = run_all_invariant_checks()
        self.assertTrue(rep["all_invariants_passed"])
        self.assertIn("paper7_draft_v1_neck_compartment", rep)
        self.assertGreater(rep["paper7_draft_v1_neck_compartment"]["cross_sex_398_homolog_an_spearman_rho"], 0.72)


if __name__ == "__main__":
    unittest.main()
