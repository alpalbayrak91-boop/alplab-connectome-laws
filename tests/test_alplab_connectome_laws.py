from __future__ import annotations

import math
import unittest

from alplab_connectome_laws import (
    FALSIFIED_HYPOTHESES_LEDGER,
    PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY,
    PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY,
    PAPER4_NECK_BOTTLENECK_REGISTRY,
    THREE_PHYLUM_PAPER1_REGISTRY,
    audit_bottleneck_source_corollary_pruning,
    audit_two_group_simpson_paradox,
    benjamini_hochberg_fdr,
    calcium_lowpass_power_transfer,
    command_circuit_commutator_frobenius,
    compute_spectral_participation_and_effective_rank,
    compute_stark_abeles_ccg,
    compute_vinck_ppc,
    exact_rlc_q_factor,
    exact_rlc_resonance_freq_hz,
    linearized_hcn_impedance_mohm,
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
    def test_01_falsification_guard_blocks_all_10_deadends(self) -> None:
        self.assertEqual(len(FALSIFIED_HYPOTHESES_LEDGER), 10)
        bad_draft = (
            "We show a 5.55x selective wired tyramine brake on pC1, "
            "visual gratings suppress beta PPC in V1 via linear resolvent, "
            "1-hop DN->AN selective GABA corollary cancellation, and "
            "uniform inhibitory glutamate Glu=-1 validates closed-loop neck return."
        )
        hits = scan_text_for_resurrected_claims(bad_draft)
        codes = {h["code"] for h in hits}
        self.assertIn("FALS-06-FLYWIRE-PC1-TYRAMINE", codes)
        self.assertIn("FALS-08-NEUROPIXELS-NP2-LINEAR-BETA-GAMMA", codes)
        self.assertIn("FALS-09-NECK-1HOP-BRAIN-ENTRY-CANCEL", codes)
        self.assertIn("FALS-10-NECK-GLU-MINUS1-CLOSED-LOOP-TRACE", codes)
        clean_draft = (
            "Bilateral ER5->EL sleep write-protection, VIP->SST 25.21x cortical gating, "
            "allometric HCN1 ~3.9 Hz resonance locking, and VNC 2-hop pure-GABA gating."
        )
        self.assertEqual(scan_text_for_resurrected_claims(clean_draft), [])

    def test_02_celegans_autocrine_and_lie_torque(self) -> None:
        u_open = ris_autocrine_steady_state_flp11_um(1.5, 0.0)
        u_auto = ris_autocrine_steady_state_flp11_um(1.5, 2.0)
        self.assertAlmostEqual(u_open, 1.5, places=3)
        self.assertAlmostEqual(u_auto, 0.5, places=3)
        w_cmd = [[0.0, 2.0, 1.0], [2.0, 0.0, 0.5], [1.0, 0.5, 0.0]]
        self.assertAlmostEqual(command_circuit_commutator_frobenius(w_cmd, [0.4, 0.4, 0.4]), 0.0, places=9)
        self.assertGreater(command_circuit_commutator_frobenius(w_cmd, [0.15, 0.95, 0.40]), 1.5)
        ce = THREE_PHYLUM_PAPER1_REGISTRY["celegans_live_optogenetics"]
        self.assertGreater(ce["pure_gap_nomono_pct_unmask"], 20.0)
        self.assertLess(ce["pure_gap_nomono_p_1000perm"], 0.02)
        self.assertLess(ce["pure_gap_nomono_p_2000perm"], 0.026)
        self.assertAlmostEqual(ce["dag2023_wt_ser4_pct_unmask"], 48.96, places=2)

    def test_03_drosophila_opponent_and_1250_grid(self) -> None:
        self.assertLess(opponent_channel_net_drive(0.0), 0.0)
        self.assertGreater(opponent_channel_net_drive(2.0), 0.0)
        audit = sweep_drosophila_cx_write_protect_1250_grid()
        self.assertEqual(audit.total_grid_points, 1250)
        self.assertEqual(audit.two_cell_feasible, 0)
        self.assertGreater(audit.full_architecture_feasible, audit.ionotropic_only_feasible)
        self.assertGreater(audit.hill1_linear_feasible, 0)
        cx = THREE_PHYLUM_PAPER1_REGISTRY["drosophila_flywire_cx_and_opponent"]
        self.assertEqual(cx["malecns_er5_to_el_syn"], 10073)
        self.assertAlmostEqual(cx["banc_er5_el_vs_epg_ratio"], 87.5, places=1)
        self.assertEqual(cx["banc_er3abc_to_epg_syn"], 0)
        self.assertGreater(cx["sleep_4h_fidelity_flywire_4motif"], 0.98)

    def test_04_mammalian_v1_compartment_and_nrem_double_dissociation(self) -> None:
        grid = sweep_mammalian_nrem_two_compartment_grid()
        self.assertEqual(grid["total_points"], 225)
        self.assertEqual(grid["somatic_pv_pass"], 0)
        self.assertEqual(grid["wired_dtc_only_pass"], 0)
        self.assertEqual(grid["dual_wireless_apical_pass"], 207)
        self.assertEqual(grid["dual_wireless_hill1_pass"], 69)
        mam = THREE_PHYLUM_PAPER1_REGISTRY["mammalia_mouse_v1_patchseq_microns"]
        self.assertAlmostEqual(mam["human_mtg_vs_mouse_abc_46gene_r"], 0.83319, places=4)
        self.assertAlmostEqual(mam["vip_htr3a_mouse_vs_human_mtg_m1"][0], 4.3151, places=3)
        self.assertLess(mam["vip_htr3a_mouse_vs_human_mtg_m1"][1], 0.10)
        self.assertLess(max(mam["nrem_peak_apical_mv_l23_l5it_l5et"]), -42.0)

    def test_05_microns_delay_clamp_calcium_filter_and_stp(self) -> None:
        att_50hz = 1.0 / calcium_lowpass_power_transfer(50.0, 218.0)
        self.assertGreater(att_50hz, 4680.0)
        v_pv = multi_bouton_centroid_variance_us2(67.8, 150.0, 6)
        v_dtc = multi_bouton_centroid_variance_us2(166.4, 150.0, 6)
        self.assertGreater(v_dtc / v_pv, 3.7)
        g_pv_40 = tsodyks_markram_steady_state_gain(40.0, 0.52, 0.18, 0.015)
        g_sst_25 = tsodyks_markram_steady_state_gain(25.0, 0.10, 0.06, 0.450)
        self.assertLess(g_pv_40, 0.60)
        self.assertGreater(g_sst_25, 1.80)

    def test_06_neuropixels_ppc_fdr_and_stark_abeles_ccg(self) -> None:
        unif = [2.0 * math.pi * k / 80.0 for k in range(80)]
        self.assertLess(abs(compute_vinck_ppc(unif)), 0.02)
        self.assertAlmostEqual(compute_vinck_ppc([0.5] * 40), 1.0, places=9)
        q = benjamini_hochberg_fdr([0.001, 0.04, 0.80])
        self.assertAlmostEqual(q[0], 0.003, places=6)
        self.assertLess(q[1], 0.065)
        pre = [0.020 * k for k in range(1, 250)]
        post = [t + 0.0015 for t in pre[::2]] + [0.013 * k for k in range(1, 300)]
        rep = compute_stark_abeles_ccg(pre, post, n_perm=120, is_inhibitory=False, seed=42)
        self.assertTrue(1.20 <= rep.extremum_lag_ms <= 1.80)
        self.assertLess(rep.p_global, 0.02)
        self.assertGreater(rep.fwhm_ms, 0.05)
        np_reg = PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY["neuropixels_30khz_v1"]
        self.assertLessEqual(abs(np_reg["conduction_delta_ms"] - np_reg["microns_predicted_delta_ms"]), 0.05)
        self.assertTrue(np_reg["np2_linear_beta_braking_falsified"])

    def test_07_cli_verify_all_and_guard_exit_codes(self) -> None:
        rep = run_all_invariant_checks()
        self.assertTrue(rep["all_invariants_passed"])
        self.assertEqual(cli_main(["--verify-all"]), 0)
        self.assertEqual(cli_main(["--scan-text", "5.55x selective wired tyramine brake on pC1"]), 1)
        self.assertEqual(cli_main(["--scan-text", "1-hop DN->AN selective GABA corollary cancellation"]), 1)
        self.assertEqual(cli_main(["--scan-text", "ER5->EL bilateral sleep write-protection"]), 0)

    def test_08_paper3_allometric_inductive_resonance_and_simpson(self) -> None:
        # 1. Proportional inductive scaling locks f_res (~3.85 Hz) and Q when L5 ET area scales s = 3.34x (R_in 122 -> 36.5 MOhm)
        f_m = exact_rlc_resonance_freq_hz(180.0, 5.2, 3.0, 40.0)
        q_m = exact_rlc_q_factor(180.0, 5.2, 3.0, 40.0)
        z0_m = linearized_hcn_impedance_mohm(0.0, 180.0, 5.2, 3.0, 40.0)
        f_h = exact_rlc_resonance_freq_hz(601.2, 17.368, 10.02, 40.0)
        q_h = exact_rlc_q_factor(601.2, 17.368, 10.02, 40.0)
        z0_h = linearized_hcn_impedance_mohm(0.0, 601.2, 17.368, 10.02, 40.0)
        self.assertTrue(3.6 <= f_m <= 4.1)
        self.assertGreater(q_m, 1.10)
        self.assertAlmostEqual(f_m, f_h, places=10)
        self.assertAlmostEqual(q_m, q_h, places=10)
        self.assertAlmostEqual(z0_m / z0_h, 3.34, places=10)
        # 2. Zero HCN1 (g_h = 0) and uncompensated 3.34x area scaling collapse interior resonance to 0 Hz
        self.assertEqual(exact_rlc_resonance_freq_hz(601.2, 17.368, 0.0, 40.0), 0.0)
        self.assertEqual(exact_rlc_resonance_freq_hz(601.2, 17.368, 3.0, 40.0), 0.0)
        self.assertEqual(exact_rlc_q_factor(601.2, 17.368, 0.0, 40.0), 1.0)
        z_low = linearized_hcn_impedance_mohm(1.0, 601.2, 17.368, 0.0, 40.0)
        z_high = linearized_hcn_impedance_mohm(10.0, 601.2, 17.368, 0.0, 40.0)
        self.assertGreater(z_low, z_high)
        # 3. Simpson reversal on L2/3 upstroke/downstroke ratio + empirical registries
        simp = audit_two_group_simpson_paradox(
            [(240.0, 4.200), (341.0, 4.544)],
            [(450.0, 3.052), (834.0, 4.000)],
        )
        self.assertGreater(simp.slope_group_a, 0.0)
        self.assertGreater(simp.slope_group_b, 0.0)
        self.assertGreater(simp.mean_x_diff_b_minus_a, 350.0)
        self.assertLess(simp.mean_y_diff_b_minus_a, -0.80)
        self.assertTrue(simp.is_simpson_reversal)
        et = PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY["allen2026_three_species_excitatory"]
        self.assertGreater(et["l5_et_rin_mouse_mohm"] / et["l5_et_rin_human_mohm"], 3.30)
        self.assertLess(abs(et["l5_et_fres_human_hz"] - et["l5_et_fres_mouse_hz"]), 0.10)
        mv = PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY["multivariable_cr1_deconfounding"]
        self.assertGreater(mv["rin_pct_blind_gap_explained_by_IT_mixture"], 55.0)
        self.assertLess(mv["log2_rin_species_x_IT_interaction_cr1_p"], 0.005)
        self.assertGreater(mv["fres_adjusted_human_cr1_p"], 0.30)
        mrna = PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY["single_cell_mrna_regime_switch"]
        self.assertLess(mrna["kcnc1_ap_width_all_34c_rho"], -0.55)
        self.assertGreater(mrna["kcnc1_ap_width_human_l5_pyr_rho"], 0.0)
        self.assertGreater(mrna["scn8a_upstroke_human_l5_pyr_rho"], 0.40)

    def test_09_paper4_neck_spectral_asymmetry_and_gaba_gate(self) -> None:
        # Uniform 4-mode spectrum gives PR = 4.0 and R_eff = 4.0; rank-1 gives PR = 1.0, R_eff = 1.0
        s_unif = compute_spectral_participation_and_effective_rank([2.0, 2.0, 2.0, 2.0])
        s_r1 = compute_spectral_participation_and_effective_rank([5.0])
        self.assertAlmostEqual(s_unif["participation_ratio"], 4.0, places=9)
        self.assertAlmostEqual(s_unif["effective_rank"], 4.0, places=9)
        self.assertAlmostEqual(s_r1["participation_ratio"], 1.0, places=9)
        prun = audit_bottleneck_source_corollary_pruning(65.0, 50.0, 31.0, 100.0)
        self.assertLess(prun.pre_bottleneck_flux, prun.post_bottleneck_flux)
        self.assertLess(prun.pre_bottleneck_energy, prun.post_bottleneck_energy)
        self.assertTrue(prun.post_saturates_channel)
        self.assertFalse(prun.pre_saturates_channel)
        self.assertTrue(prun.decoded_sensory_residual_identical)
        mc = PAPER4_NECK_BOTTLENECK_REGISTRY["malecns_v09_syn5"]
        bc = PAPER4_NECK_BOTTLENECK_REGISTRY["banc_v888_female_syn5"]
        self.assertAlmostEqual(mc["equal_k_eff_rank_ratio"], 3.387, places=3)
        self.assertAlmostEqual(bc["equal_k_eff_rank_ratio"], 1.991, places=3)
        self.assertAlmostEqual(mc["disynaptic_gaba_only_to_an"], 0.61877, places=4)
        self.assertAlmostEqual(mc["disynaptic_gaba_only_to_motor"], 0.43138, places=4)
        self.assertAlmostEqual(bc["disynaptic_gaba_only_to_an"], 0.67915, places=4)
        self.assertAlmostEqual(bc["disynaptic_gaba_only_to_motor"], 0.53861, places=4)
        self.assertAlmostEqual(bc["disynaptic_delta_gaba_only"], 0.14054, places=4)
        self.assertAlmostEqual(bc["disynaptic_perm1000_p_upper"], 0.001998, places=6)
        # FALS-10: Glu=0 strict GABA-only closed-loop trace is non-significant in MaleCNS
        self.assertGreater(mc["fals10_glu0_gaba_only_trace_p"], 0.25)


if __name__ == "__main__":
    unittest.main()
