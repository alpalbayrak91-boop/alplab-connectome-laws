import unittest
import json
from pathlib import Path

from alplab_connectome_laws import (
    FALSIFIED_HYPOTHESES_LEDGER,
    PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY,
    PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY,
    PAPER4_NECK_BOTTLENECK_REGISTRY,
    THREE_PHYLUM_PAPER1_REGISTRY,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = REPO_ROOT / "pipelines" / "wave11_results" / "paper1_expanded_empirical.json"


def test_wave11_expanded_empirical_json_integrity_and_kural3():
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    raw = JSON_PATH.read_text(encoding="utf-8")
    assert chr(36) not in raw, "KURAL-3 violation: currency symbol found in JSON"
    data = json.loads(raw)
    assert data["metadata"]["kural3_currency_symbol_count"] == 0

    v1 = data["validation_1_celegans_pleiotropy_and_wildtype_acute_controls"]
    assert v1["multi_connectome_gap_unmasking"]["paper1_baseline_nonmono277_n150_with_self"]["pct_change"] == 24.4
    assert len(v1["cengen_4threshold_controls"]) == 4
    for _, d in v1["cengen_4threshold_controls"].items():
        assert d["pure_gap_nonmono277_innexin_and_beets_gpcr_verified"]["pct_change"] > 25.0
        assert d["pure_gap_ultra_strict_no_cengen_tph1_cat2_tdc1_tbh1"]["pct_change"] > 25.0
    dag_cov = v1["dag2023_wildtype_acute_5ht_shunt"]["nsm_deconfounded_residual_covariance_pure_gap_shunt"]
    assert dag_cov["ser4_GiO_gap_pairs"]["pct_cov_unmasking_when_nsm_drops"] > 40.0
    assert dag_cov["ser4_GiO_gap_pairs"]["z_2000perm"] > 6.0

    v2 = data["validation_2_drosophila_plitt2026_2factor_16wedge_3brain_sleep"]
    ep = v2["four_hour_sleep_endpoints_summary"]
    assert ep["AllBrains_Unrealistic_ER0Hz_Ungated"]["final_4h_map_erasure_frac"] == 0.0
    assert ep["Ungated_Sleep_SpontER_3p5Hz"]["erasure_1h_frac"] > 0.85
    assert ep["FlyWire_v783_Female1_Full4Motif_Gate_3p5Hz"]["final_4h_map_erasure_frac"] < 0.03
    assert ep["MaleCNS_v09_Male_Full4Motif_Gate_3p5Hz"]["final_4h_map_erasure_frac"] < 0.03
    assert ep["BANC_v888_Female2_Full4Motif_Gate_3p5Hz"]["final_4h_map_erasure_frac"] < 0.05

    v3 = data["validation_3_human_neocortex_vs_mouse_abc_46gene_ortholog_matrix"]
    assert len(v3["genes_46_list"]) == 46
    g9 = v3["global_ortholog_matrix_correlations"]["9subclass_x_46genes_414entries"]
    assert g9["Human_MTG_SEAAD_vs_Mouse_ABC_WMB10X"]["pearson_r"] > 0.80
    assert g9["Human_M1_10x_vs_Mouse_ABC_WMB10X"]["pearson_r"] > 0.74
    htr3a = v3["focal_biological_conservation_and_divergence_audit"]["divergent_or_broken_genes_exact_profiles"]["HTR3A"]
    assert htr3a["mouse_abc_log2cpm"]["VIP"] > 4.0
    assert htr3a["human_mtg_seaad_log2cpm"]["VIP"] < 0.2

    v4 = data["validation_4_tamas_larkum_calibrated_mouse_v1_wake_nrem_rem_phase_surface"]
    assert v4["biophysical_constants_reference"]["Schulz_Larkum_2021_mV_per_2x_transfer_gain"] == 28.7
    for sc in ("L2/3_IT", "L5_IT", "L5_ET"):
        st_nrem = v4["five_state_millivolt_simulations_and_time_series"][sc]["NREM"]
        assert st_nrem["peak_V_apical_mV"] < -42.0
        assert st_nrem["somatic_firing_rate_Hz"] > 10.0


def test_all_four_registries_match_hardened_jsons_and_strict_rfc8259():
    for p in sorted(REPO_ROOT.glob("pipelines/**/*.json")):
        raw = p.read_text(encoding="utf-8")
        assert chr(36) not in raw, f"KURAL-3 violation in {p}"
        json.loads(
            raw,
            parse_constant=lambda tok: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 token {tok} in {p}")),
        )

    p4_json = json.loads((REPO_ROOT / "pipelines/wave11_results/kural9_paper4_hardened.json").read_text(encoding="utf-8"))
    mc_reg = PAPER4_NECK_BOTTLENECK_REGISTRY["malecns_v09_syn5"]
    bc_reg = PAPER4_NECK_BOTTLENECK_REGISTRY["banc_v888_female_syn5"]
    assert mc_reg["equal_k_an_eff_rank"] == p4_json["MaleCNS_v0.9"]["thresholds"]["w_ge_5"]["equal_k_R_eff_AN_mean"]
    assert mc_reg["equal_k_motor_eff_rank"] == p4_json["MaleCNS_v0.9"]["thresholds"]["w_ge_5"]["equal_k_R_eff_MOTOR_mean"]
    assert mc_reg["equal_k_eff_rank_ratio"] == p4_json["MaleCNS_v0.9"]["thresholds"]["w_ge_5"]["equal_k_ratio_mean"]
    assert bc_reg["disynaptic_gaba_only_to_an"] == p4_json["BANC_v888"]["thresholds"]["w_ge_5"]["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"]
    assert bc_reg["disynaptic_gaba_only_to_motor"] == p4_json["BANC_v888"]["thresholds"]["w_ge_5"]["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"]
    assert bc_reg["disynaptic_perm1000_p_upper"] == p4_json["BANC_v888"]["thresholds"]["w_ge_5"]["twohop_GABA_perm1000_p"]
    assert "67.92% vs 53.86% BANC" in [r for r in FALSIFIED_HYPOTHESES_LEDGER if r.code.startswith("FALS-09")][0].biophysical_root_cause

    p3_json = json.loads((REPO_ROOT / "pipelines/wave11_results/kural9_paper3_hardened.json").read_text(encoding="utf-8"))
    p3_reg = PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY["allen2026_three_species_excitatory"]
    rin = p3_json["CrossSpecies_L5_DonorClustered_and_Simpson"]["combined_input_resistance_SS"]
    assert p3_reg["pooled_l5_rin_human_mohm"] == rin["POOLED_Blind_L5_Human_vs_Macaque"]["mean_a"]
    assert p3_reg["l5_et_rin_human_mohm"] == rin["STRATIFIED_L5_ET_Human_vs_Macaque"]["mean_a"]

    p2_json = json.loads((REPO_ROOT / "pipelines/wave11_results/microns_presyn_cell_and_cdfs.json").read_text(encoding="utf-8"))
    p2_reg = PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY["microns_3d_em_5way_controls"]
    assert p2_reg["presyn_ptc_med_sd_ax_us"] == p2_json["presynaptic_cell_level_no_pseudoreplication"]["PTC_cell_med_sd_ax_us"]
    assert p2_reg["presyn_ptc_vs_dtc_ax_p"] < 1e-16

    p1_reg = THREE_PHYLUM_PAPER1_REGISTRY["celegans_live_optogenetics"]
    assert p1_reg["dag2023_wt_ser4_pct_unmask"] == 48.96


class TestWave11ExpandedEmpirical(unittest.TestCase):
    def test_wave11_json_integrity_and_kural3(self) -> None:
        test_wave11_expanded_empirical_json_integrity_and_kural3()

    def test_all_four_registries_and_rfc8259(self) -> None:
        test_all_four_registries_match_hardened_jsons_and_strict_rfc8259()


if __name__ == "__main__":
    unittest.main()
