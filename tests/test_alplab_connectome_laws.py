from __future__ import annotations

import math
import unittest

from alplab_connectome_laws import (
    FALSIFIED_HYPOTHESES_LEDGER,
    PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY,
    THREE_PHYLUM_PAPER1_REGISTRY,
    benjamini_hochberg_fdr,
    calcium_lowpass_power_transfer,
    command_circuit_commutator_frobenius,
    compute_stark_abeles_ccg,
    compute_vinck_ppc,
    interpolate_fwhm_ms,
    multi_bouton_centroid_variance_us2,
    opponent_channel_net_drive,
    ris_autocrine_steady_state_flp11_um,
    scan_text_for_resurrected_claims,
    sweep_drosophila_cx_write_protect_1250_grid,
    sweep_mammalian_nrem_two_compartment_grid,
    tsodyks_markram_steady_state_gain,
)
from alplab_connectome_laws.cli import main as cli_main, run_all_invariant_checks


class TestAlpLabConnectomeLawsSuite(unittest.TestCase):
    def test_01_falsification_guard_blocks_all_8_deadends(self) -> None:
        self.assertEqual(len(FALSIFIED_HYPOTHESES_LEDGER), 8)
        bad_draft = (
            "We show a 5.55x selective wired tyramine brake on pC1 and "
            "visual gratings suppress beta PPC in V1 via linear resolvent."
        )
        hits = scan_text_for_resurrected_claims(bad_draft)
        codes = {h["code"] for h in hits}
        self.assertIn("FALS-06-FLYWIRE-PC1-TYRAMINE", codes)
        self.assertIn("FALS-08-NEUROPIXELS-NP2-LINEAR-BETA-GAMMA", codes)
        clean_draft = "Bilateral ER5->EL sleep write-protection and VIP->SST 25.21x cortical gating."
        self.assertEqual(scan_text_for_resurrected_claims(clean_draft), [])

    def test_02_celegans_autocrine_and_lie_torque(self) -> None:
        u_open = ris_autocrine_steady_state_flp11_um(1.5, 0.0)
        u_auto = ris_autocrine_steady_state_flp11_um(1.5, 2.0)
        self.assertAlmostEqual(u_open, 1.5, places=3)
        self.assertAlmostEqual(u_auto, 0.5, places=3)
        w_cmd = [[0.0, 2.0, 1.0], [2.0, 0.0, 0.5], [1.0, 0.5, 0.0]]
        # Symmetric pan-command clamp (DMSR-7) commutes (norm == 0); asymmetric (DMSR-1) generates torque > 0
        self.assertAlmostEqual(command_circuit_commutator_frobenius(w_cmd, [0.4, 0.4, 0.4]), 0.0, places=9)
        self.assertGreater(command_circuit_commutator_frobenius(w_cmd, [0.15, 0.95, 0.40]), 1.5)
        ce = THREE_PHYLUM_PAPER1_REGISTRY["celegans_live_optogenetics"]
        self.assertGreater(ce["pure_gap_nomono_pct_unmask"], 20.0)
        self.assertLess(ce["pure_gap_nomono_p"], 0.02)

    def test_03_drosophila_opponent_and_1250_grid(self) -> None:
        self.assertLess(opponent_channel_net_drive(0.0), 0.0)
        self.assertGreater(opponent_channel_net_drive(2.0), 0.0)
        audit = sweep_drosophila_cx_write_protect_1250_grid()
        self.assertEqual(audit.total_grid_points, 1250)
        self.assertEqual(audit.two_cell_feasible, 0)
        self.assertGreater(audit.full_architecture_feasible, audit.ionotropic_only_feasible)
        self.assertGreater(audit.hill1_linear_feasible, 0)
        cx = THREE_PHYLUM_PAPER1_REGISTRY["drosophila_flywire_cx_and_opponent"]
        self.assertGreater(cx["er5_to_el_left_syn"], 2500)
        self.assertGreater(cx["er5_to_el_right_syn"], 2800)
        self.assertEqual(cx["er3abc_to_epg_syn"], 0)

    def test_04_mammalian_v1_compartment_and_nrem_double_dissociation(self) -> None:
        grid = sweep_mammalian_nrem_two_compartment_grid()
        self.assertEqual(grid["total_points"], 225)
        self.assertEqual(grid["somatic_pv_pass"], 0)
        self.assertEqual(grid["wired_dtc_only_pass"], 0)
        self.assertEqual(grid["dual_wireless_apical_pass"], 207)
        self.assertEqual(grid["dual_wireless_hill1_pass"], 69)
        mam = THREE_PHYLUM_PAPER1_REGISTRY["mammalia_mouse_v1_patchseq_microns"]
        self.assertGreater(mam["vip_to_sst_global_fold"], 25.0)
        self.assertGreater(mam["stc_lamp5_apical_pct"], 80.0)

    def test_05_microns_delay_clamp_calcium_filter_and_stp(self) -> None:
        att_50hz = 1.0 / calcium_lowpass_power_transfer(50.0, 218.0)
        self.assertGreater(att_50hz, 4680.0)
        v_pv = multi_bouton_centroid_variance_us2(67.8, 150.0, 6)
        v_dtc = multi_bouton_centroid_variance_us2(166.4, 150.0, 6)
        self.assertGreater(v_dtc / v_pv, 3.7)
        # PV->E depresses at 40 Hz while SST->E facilitates at 20-40 Hz (Campagnola et al. 2022)
        g_pv_40 = tsodyks_markram_steady_state_gain(40.0, 0.52, 0.18, 0.015)
        g_sst_25 = tsodyks_markram_steady_state_gain(25.0, 0.10, 0.06, 0.450)
        self.assertLess(g_pv_40, 0.60)
        self.assertGreater(g_sst_25, 1.80)

    def test_06_neuropixels_ppc_fdr_and_stark_abeles_ccg(self) -> None:
        # Unbiased PPC: uniform circle ~ -1/(N-1) -> near 0; locked phase = 1.0
        unif = [2.0 * math.pi * k / 80.0 for k in range(80)]
        self.assertLess(abs(compute_vinck_ppc(unif)), 0.02)
        self.assertAlmostEqual(compute_vinck_ppc([0.5] * 40), 1.0, places=9)
        q = benjamini_hochberg_fdr([0.001, 0.04, 0.80])
        self.assertAlmostEqual(q[0], 0.003, places=6)
        self.assertLess(q[1], 0.065)
        # Synthetic monosynaptic excitatory lag at +1.50 ms detected by Stark & Abeles interval jitter
        pre = [0.020 * k for k in range(1, 250)]
        post = [t + 0.0015 for t in pre[::2]] + [0.013 * k for k in range(1, 300)]
        rep = compute_stark_abeles_ccg(pre, post, n_perm=120, is_inhibitory=False, seed=42)
        self.assertTrue(1.20 <= rep.extremum_lag_ms <= 1.80)
        self.assertLess(rep.p_global, 0.02)
        self.assertGreater(rep.fwhm_ms, 0.05)
        np_reg = PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY["neuropixels_30khz_12mice_105m_spikes"]
        self.assertLessEqual(abs(np_reg["conduction_delta_ms"] - np_reg["microns_predicted_delta_ms"]), 0.05)
        self.assertTrue(np_reg["np2_linear_beta_braking_falsified"])

    def test_07_cli_verify_all_and_guard_exit_codes(self) -> None:
        rep = run_all_invariant_checks()
        self.assertTrue(rep["all_invariants_passed"])
        self.assertEqual(cli_main(["--verify-all"]), 0)
        self.assertEqual(cli_main(["--scan-text", "5.55x selective wired tyramine brake on pC1"]), 1)
        self.assertEqual(cli_main(["--scan-text", "ER5->EL bilateral sleep write-protection"]), 0)


if __name__ == "__main__":
    unittest.main()
