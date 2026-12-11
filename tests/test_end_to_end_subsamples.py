"""End-to-end subsample recomputation tests for Papers 1-4.

Each test executes the corresponding `pipelines/**/run_*.py` script's
`--subsample-input` CLI entrypoint on a small, deterministic fixed-seed
(`seed = 20261207`) real-data subsample committed under `tests/fixtures/` and
verifies recomputed statistics within numerical tolerance.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


def _invoke_run_script_cli_inproc(rel_script: str, cli_args: list[str]) -> dict:
    """Execute a `run_*.py` script's `__main__` CLI entrypoint (`--subsample-input`) end-to-end."""
    script_path = REPO_ROOT / rel_script
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out_path = Path(tmp.name)
    argv = [str(script_path), *cli_args, "--output", str(out_path)]
    buf = io.StringIO()
    try:
        spec = importlib.util.spec_from_file_location("__main__", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        with patch.object(sys, "argv", argv), redirect_stdout(buf):
            try:
                spec.loader.exec_module(mod)
            except SystemExit as exc:
                if exc.code not in (0, None):
                    raise RuntimeError(f"{rel_script} exited with {exc.code}") from exc
        assert out_path.exists(), f"Output JSON not written by {rel_script}"
        return json.loads(out_path.read_text(encoding="utf-8"))
    finally:
        out_path.unlink(missing_ok=True)


class TestEndToEndSubsampleRecomputation(unittest.TestCase):
    def test_paper1_celegans_witvliet8_subsample_e2e(self) -> None:
        fixture = FIXTURES_DIR / "paper1_celegans_witvliet8_sub.json"
        self.assertTrue(fixture.exists())
        res = _invoke_run_script_cli_inproc(
            "pipelines/wave11_results/run_v1_celegans.py",
            ["--subsample-input", str(fixture), "--seed", "20261207", "--n-perm", "1000"],
        )
        self.assertEqual(res["n_neurons"], 150)
        self.assertEqual(res["n_pure_gap_pairs"], 19)
        self.assertAlmostEqual(res["wt_mean_abs_dff"], 0.06028, places=4)
        self.assertAlmostEqual(res["unc31_mean_abs_dff"], 0.07600, places=4)
        self.assertAlmostEqual(res["delta_abs_dff"], 0.01571, places=4)
        self.assertAlmostEqual(res["pct_change"], 26.07, delta=0.15)
        self.assertGreater(res["unc31_mean_abs_dff"], res["wt_mean_abs_dff"])

    def test_paper2_microns_3d_presyn_collapse_subsample_e2e(self) -> None:
        fixture = FIXTURES_DIR / "paper2_microns_3d_synapses_sub.csv"
        self.assertTrue(fixture.exists())
        res = _invoke_run_script_cli_inproc(
            "pipelines/microns_3d_2p/run_p2_microns_presyn_collapse.py",
            ["--subsample-input", str(fixture)],
        )
        ps = res["presynaptic_cell_level_no_pseudoreplication"]
        self.assertEqual(ps["PTC_valid_cells_n"], 20)
        self.assertEqual(ps["DTC_valid_cells_n"], 17)
        self.assertEqual(ps["EXC_valid_ax_cells_n"], 13)
        self.assertAlmostEqual(ps["PTC_cell_med_sd_ax_us"], 49.92, delta=0.1)
        self.assertAlmostEqual(ps["DTC_cell_med_sd_ax_us"], 143.20, delta=0.1)
        self.assertAlmostEqual(ps["EXC_cell_med_sd_ax_us"], 86.52, delta=0.1)
        self.assertAlmostEqual(ps["PTC_cell_med_sd_tot_us"], 67.50, delta=0.1)
        self.assertAlmostEqual(ps["DTC_cell_med_sd_tot_us"], 159.08, delta=0.1)
        self.assertLess(ps["PTC_cell_med_sd_ax_us"], ps["EXC_cell_med_sd_ax_us"])
        self.assertLess(ps["EXC_cell_med_sd_ax_us"], ps["DTC_cell_med_sd_ax_us"])
        self.assertLess(ps["p_mannwhitney_presyn_cell_PTC_vs_DTC_ax"], 1.0e-3)
        self.assertLess(ps["p_mannwhitney_presyn_cell_PTC_vs_DTC_tot"], 5.0e-3)

    def test_paper3_allen2026_l5_patchseq_subsample_e2e(self) -> None:
        fixture = FIXTURES_DIR / "paper3_allen2026_l5_patchseq_sub.csv"
        self.assertTrue(fixture.exists())
        res = _invoke_run_script_cli_inproc(
            "pipelines/wave11_results/run_kural9_fast.py",
            ["--subsample-input", str(fixture), "--n-boot", "1000", "--seed", "20261207"],
        )
        rin = res["combined_input_resistance_SS"]
        pooled = rin["POOLED_Blind_L5_Human_vs_Macaque"]
        et_hm = rin["STRATIFIED_L5_ET_Human_vs_Macaque"]
        et_hmo = rin["STRATIFIED_L5_ET_Human_vs_Mouse"]

        self.assertEqual(pooled["n_cells_a"], 73)
        self.assertEqual(pooled["n_clusters_a"], 48)
        self.assertAlmostEqual(pooled["mean_a"], 169.982, delta=0.05)
        self.assertAlmostEqual(pooled["mean_b"], 91.871, delta=0.05)
        self.assertLess(pooled["cr1_p"], 1.0e-5)

        self.assertAlmostEqual(et_hm["mean_a"], 36.493, delta=0.05)
        self.assertAlmostEqual(et_hm["mean_b"], 47.896, delta=0.05)
        self.assertAlmostEqual(et_hmo["mean_b"], 122.014, delta=0.05)
        self.assertLess(et_hm["mean_a"], et_hm["mean_b"])
        self.assertLess(et_hm["mean_b"], et_hmo["mean_b"])
        self.assertLess(et_hmo["cr1_p"], 1.0e-6)

    def test_paper4_banc_neck_subgraph_subsample_e2e(self) -> None:
        fixture = FIXTURES_DIR / "paper4_banc_neck_subgraph.json"
        self.assertTrue(fixture.exists())
        res = _invoke_run_script_cli_inproc(
            "pipelines/wave11_results/run_p4_instant.py",
            ["--subsample-input", str(fixture), "--n-draws", "10", "--n-perm", "500"],
        )

        self.assertEqual(res["n_DN"], 250)
        self.assertEqual(res["n_AN_pure_no_SA"], 300)
        self.assertEqual(res["n_MOTOR"], 250)
        self.assertEqual(res["n_VNC_INT"], 900)
        w5 = res["thresholds"]["w_ge_5"]
        self.assertEqual(w5["equal_k"], 200)
        self.assertAlmostEqual(w5["equal_k_R_eff_AN_mean"], 25.599, delta=0.05)
        self.assertAlmostEqual(w5["equal_k_R_eff_MOTOR_mean"], 9.555, delta=0.05)
        self.assertAlmostEqual(w5["equal_k_ratio_mean"], 2.705, delta=0.05)
        self.assertGreater(w5["equal_k_R_eff_AN_mean"], 2.0 * w5["equal_k_R_eff_MOTOR_mean"])
        self.assertAlmostEqual(w5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"], 0.70599, delta=1e-3)
        self.assertAlmostEqual(w5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"], 0.63484, delta=1e-3)
        self.assertGreater(
            w5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"],
            w5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"],
        )

    def test_paper1_v3_four_connectome_extracts_e2e(self) -> None:
        import importlib.util, shutil, subprocess, sys, tempfile
        py_exe = sys.executable
        if importlib.util.find_spec("pyarrow") is None:
            alt = Path("/var/tmp/microns_2p_lab/.venv/bin/python")
            if alt.exists():
                py_exe = str(alt)
            else:
                self.skipTest("pyarrow not installed in current interpreter")
        extracts = REPO_ROOT / "pipelines/paper1_controls_v3/extracts"
        committed = json.loads((REPO_ROOT / "pipelines/paper1_controls_v3/results.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            shutil.copy2(REPO_ROOT / "pipelines/paper1_controls_v3/analyze.py", td_p / "analyze.py")
            subprocess.run([py_exe, "-I", str(td_p / "analyze.py"), str(extracts)], check=True, stdout=subprocess.DEVNULL)
            fresh = json.loads((td_p / "results.json").read_text(encoding="utf-8"))
        for ds in ("hemibrain", "flywire", "malecns", "banc"):
            r_fresh = fresh["datasets"][ds]["main"]["thr1"]["share_ratio_of_means"]["ratio"]
            r_comm = committed["datasets"][ds]["main"]["thr1"]["share_ratio_of_means"]["ratio"]
            self.assertAlmostEqual(r_fresh, r_comm, places=9)

    def test_paper2_v3_microns_spatial_spread_controls_e2e(self) -> None:
        import importlib.util, shutil, subprocess, sys, tempfile
        py_exe = sys.executable
        if importlib.util.find_spec("pyarrow") is None or importlib.util.find_spec("statsmodels") is None:
            alt = Path("/var/tmp/microns_2p_lab/.venv/bin/python")
            if alt.exists():
                py_exe = str(alt)
            else:
                self.skipTest("pyarrow/statsmodels not installed in current interpreter")
        fix_dir = FIXTURES_DIR / "paper2_v3_microns_subsample"
        self.assertTrue((fix_dir / "synapses_3d_all.parquet").exists())
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            shutil.copy2(REPO_ROOT / "pipelines/paper2_controls_v3/controls.py", td_p / "controls.py")
            subprocess.run([py_exe, "-I", str(td_p / "controls.py"), str(fix_dir)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            fresh = json.loads((td_p / "controls.json").read_text(encoding="utf-8"))
        pc = fresh["main"]["per_class"]
        rg = fresh["regression"]
        self.assertEqual(pc["PTC"]["n_cells"], 12)
        self.assertEqual(pc["DTC"]["n_cells"], 12)
        self.assertAlmostEqual(pc["PTC"]["D_L_median"], 23.233, delta=0.05)
        self.assertAlmostEqual(pc["DTC"]["D_L_median"], 43.332, delta=0.05)
        self.assertGreater(rg["unadjusted"]["fold_DTC_over_PTC"], 1.8)
        self.assertAlmostEqual(rg["plus_spread"]["fold_DTC_over_PTC"], 0.986, delta=0.05)
        self.assertGreater(rg["plus_spread"]["DTC"]["p"], 0.50)


if __name__ == "__main__":
    unittest.main()
