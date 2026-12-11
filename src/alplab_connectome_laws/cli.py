"""Dogfooded CLI Guard & Reproducibility Verifier for AlpLab Neuroscience Papers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .falsifications_ledger import FALSIFIED_HYPOTHESES_LEDGER, scan_text_for_resurrected_claims
from .paper1_bilinear_gpcr import (
    THREE_PHYLUM_PAPER1_REGISTRY,
    opponent_channel_net_drive,
    ris_autocrine_steady_state_flp11_um,
    sweep_drosophila_cx_write_protect_1250_grid,
    sweep_mammalian_nrem_two_compartment_grid,
)
from .paper2_cortical_delay import (
    PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY,
    calcium_lowpass_power_transfer,
    multi_bouton_centroid_variance_us2,
)
from .paper3_allometric_patchseq import (
    PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY,
    audit_two_group_simpson_paradox,
    exact_rlc_resonance_freq_hz,
)
from .paper5_l1em_cable_dispersion import PAPER5_L1EM_WHOLEBRAIN_REGISTRY
from .paper6_eb_3d_overlap import PAPER6_EB_3D_OVERLAP_REGISTRY
from .paper7_neck_compartment import PAPER7_NECK_COMPARTMENT_REGISTRY
from .paper8_patchseq_morpho import PAPER8_PATCHSEQ_MORPHO_REGISTRY
from .paper9_column_calibre_lca import PAPER9_COLUMN_CALIBRE_LCA_REGISTRY
from .paper4_neck_bottleneck import (
    PAPER4_NECK_BOTTLENECK_REGISTRY,
    audit_bottleneck_source_corollary_pruning,
)


def run_all_invariant_checks() -> dict:
    cx_audit = sweep_drosophila_cx_write_protect_1250_grid()
    mam_audit = sweep_mammalian_nrem_two_compartment_grid()
    att_50hz = 1.0 / calcium_lowpass_power_transfer(50.0, 218.0)
    u_ris = ris_autocrine_steady_state_flp11_um(1.5, 2.0)
    val_flip = (opponent_channel_net_drive(0.0) < 0.0) and (opponent_channel_net_drive(2.0) > 0.0)
    pv_vs_dtc_var_ratio = multi_bouton_centroid_variance_us2(166.4, 150.0, 6) / multi_bouton_centroid_variance_us2(67.8, 150.0, 6)

    # Paper #3: Allometric RLC resonance locking vs low-pass collapse & L2/3 Simpson reversal
    f_mouse = exact_rlc_resonance_freq_hz(180.0, 5.2, 3.0, 40.0)
    f_human_scaled = exact_rlc_resonance_freq_hz(601.2, 17.368, 10.02, 40.0)
    f_collapse = exact_rlc_resonance_freq_hz(601.2, 17.368, 0.0, 40.0)
    simpson_l23 = audit_two_group_simpson_paradox(
        [(240.0, 4.200), (341.0, 4.544)],
        [(450.0, 3.052), (834.0, 4.000)],
    )
    p3_et = PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY["allen2026_three_species_excitatory"]

    # Paper #4: Bottleneck source-level VNC corollary pruning vs post-bottleneck saturation
    pruning = audit_bottleneck_source_corollary_pruning(
        sensory_surprise=65.0,
        reafferent_drive=50.0,
        vnc_gaba_pruning=31.0,
        channel_capacity=100.0,
    )
    p4_mc = PAPER4_NECK_BOTTLENECK_REGISTRY["malecns_v09_syn5"]
    p4_bc = PAPER4_NECK_BOTTLENECK_REGISTRY["banc_v888_female_syn5"]
    neck_rank_expansion_male = p4_mc["equal_k_eff_rank_ratio"]
    neck_rank_expansion_female = p4_bc["equal_k_eff_rank_ratio"]

    p1_z = THREE_PHYLUM_PAPER1_REGISTRY["paper1_v3_zenodo_25047107"]
    p2_z = PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY["paper2_v3_zenodo_25047234"]
    p3_z = PAPER3_ALLOMETRIC_PATCHSEQ_REGISTRY["paper3_v3_zenodo_24984722"]["controls"]
    p4_z = PAPER4_NECK_BOTTLENECK_REGISTRY["paper4_v2_zenodo_24954412"]
    p5_r = PAPER5_L1EM_WHOLEBRAIN_REGISTRY["results"]
    p5_f = PAPER5_L1EM_WHOLEBRAIN_REGISTRY["fasciculation_followup"]
    p6_r = PAPER6_EB_3D_OVERLAP_REGISTRY["results"]
    p7_r = PAPER7_NECK_COMPARTMENT_REGISTRY["results"]
    p8_r = PAPER8_PATCHSEQ_MORPHO_REGISTRY["results"]
    p9_r = PAPER9_COLUMN_CALIBRE_LCA_REGISTRY["results"]
    z_ok = (
        float(p1_z["hb.shratio"]) == 6.0 and float(p1_z["ba.shratio"]) == 13.2
        and abs(p2_z["regression"]["plus_spread"]["fold_DTC_over_PTC"] - 0.98) < 0.05
        and p3_z["allen2026_temporal_L5_counts"]["human"]["n_donors"] == 97
        and p4_z["mcns_syn5"]["two_hop"]["DN_ACh"]["type_level_excess"]["p_AN_gt_MN"] < 1e-6
        and p5_r["H1_spatial_spread_and_class_collapse"]["class_r2_collapse_pct"] > 95.0
        and p5_f["contralateral_minus_ipsilateral_rho_cov"]["t_cr1"] < -15.0
        and p6_r["H1_hemibrain_em_membrane_contact_area"]["all_membrane_apposition_share"]["ratio_of_means"] > 8.0
        and p6_r["H5_cross_brain_11_ring_classes_3d_residual_replication"]["spearman_rho_log2_residual"] > 0.80
        and p9_r["H1_calibre_weighted_delay_and_class_collapse"]["mtype_unique_r2_collapse_pct"] > 95.0
        and p9_r["H4_extracellular_3D_vs_postsynaptic_dendritic_geodesic"]["contrast_beta_DE_minus_beta_DL_post_tree"]["t_cr1"] > 10.0
    )

    ok = (
        z_ok and
        len(FALSIFIED_HYPOTHESES_LEDGER) == 10
        and cx_audit.two_cell_feasible == 0
        and cx_audit.full_architecture_feasible > cx_audit.ionotropic_only_feasible
        and cx_audit.hill1_linear_feasible > 0
        and mam_audit["somatic_pv_pass"] == 0
        and mam_audit["wired_dtc_only_pass"] == 0
        and mam_audit["dual_wireless_apical_pass"] >= 200 and mam_audit["dual_wireless_hill1_pass"] >= 65
        and att_50hz > 4680.0
        and abs(u_ris - 0.5) < 1e-4
        and val_flip
        and pv_vs_dtc_var_ratio > 3.7
        and f_mouse > 3.0
        and abs(f_mouse - f_human_scaled) < 1e-9
        and f_collapse == 0.0
        and simpson_l23.is_simpson_reversal
        and abs(p3_et["l5_et_fres_human_hz"] - p3_et["l5_et_fres_mouse_hz"]) < 0.15
        and pruning.post_saturates_channel and (not pruning.pre_saturates_channel)
        and pruning.decoded_sensory_residual_identical
        and neck_rank_expansion_male > 3.30 and neck_rank_expansion_female > 1.95
    )
    return {
        "all_invariants_passed": ok,
        "falsified_hypotheses_guarded": len(FALSIFIED_HYPOTHESES_LEDGER),
        "zenodo_published_suite": {
            "paper1_doi_10.5281/zenodo.25047107_er5_el_epg_share_ratios": {
                "hemibrain": float(p1_z["hb.shratio"]),
                "flywire": float(p1_z["fw.shratio"]),
                "malecns": float(p1_z["mc.shratio"]),
                "banc": float(p1_z["ba.shratio"]),
            },
            "paper2_doi_10.5281/zenodo.25047234_spread_adjusted_dtc_ptc_fold": round(p2_z["regression"]["plus_spread"]["fold_DTC_over_PTC"], 4),
            "paper3_doi_10.5281/zenodo.24984722_within_l5_it_human_minus_macaque_mohm": round(
                p3_z["allen2026_strata"]["R_in_MOhm"]["L5_IT"]["species"]["human"]["donor_mean"]
                - p3_z["allen2026_strata"]["R_in_MOhm"]["L5_IT"]["species"]["macaque"]["donor_mean"], 2
            ),
            "paper4_doi_10.5281/zenodo.24954412_dn_ach_type_excess_p": {
                "malecns_syn5": p4_z["mcns_syn5"]["two_hop"]["DN_ACh"]["type_level_excess"]["p_AN_gt_MN"],
                "banc_syn5": p4_z["banc_syn5"]["two_hop"]["DN_ACh"]["type_level_excess"]["p_AN_gt_MN"],
            },
        },
        "paper5_draft_v1_l1em_cross_phylum": {
            "n_neurons": p5_r["dataset_summary"]["n_neurons_total"],
            "n_unique_tbar_contacts": p5_r["dataset_summary"]["n_unique_tbar_contacts"],
            "beta_log2_DE": p5_r["H1_spatial_spread_and_class_collapse"]["beta_log2_DE"],
            "class_r2_collapse_pct": p5_r["H1_spatial_spread_and_class_collapse"]["class_r2_collapse_pct"],
            "presyn_sibling_nonsibling_geomean": p5_r["H2_within_presynaptic_arbor_sibling_vs_nonsibling"]["geomean_ratio"],
            "postsyn_sibling_nonsibling_geomean": p5_r["H3_within_postsynaptic_arbor_sibling_vs_nonsibling"]["geomean_ratio"],
            "ipsilateral_vs_contralateral_rho_cov": [p5_f["ipsilateral_connections"]["mean_rho_cov"], p5_f["contralateral_connections"]["mean_rho_cov"]],
            "bilateral_lr_507_pairs_spearman_rho": p5_r["H5_bilateral_left_right_homolog_stereotypy"]["strict_reciprocal_pairs"]["spearman_rho_dL"],
        },
        "paper8_draft_v1_patchseq_morpho": {
            "cut_depth_per_100um_log2_area_and_rin_betas": [
                p8_r["H1_vibratome_cut_depth_audit"]["human_log2_A3D_on_Zcut_within_subclass_CR1"]["Z_cut_per_100um"]["beta"],
                p8_r["H1_vibratome_cut_depth_audit"]["human_log2_Rin_on_Zcut_within_subclass_CR1"]["Z_cut_per_100um"]["beta"],
            ],
            "human_3d_cable_slope_beta": p8_r["H2_same_cell_3D_cable_scaling"]["bivariate_log2_Rin_on_log2_A3D_CR1"]["terms"]["log2_A_3D"]["beta"],
            "berg_l23_human_over_mouse_rm_eff_ratio": p8_r["H3_capacitance_visibility_and_Rm_eff"]["berg2021_L23_IT_same_cell_3D_human_vs_mouse"]["Rm_eff_kOhm_cm2"]["donor_ratio_human_over_mouse"],
            "primate_l5_human_vs_macaque_adj_octaves": p8_r["H1_vibratome_cut_depth_audit"]["three_species_L5_multivariable_Rin_with_A3D_and_Zcut_CR1"]["terms"]["human_vs_macaque_oct"]["beta"],
            "scala_34c_vs_25c_udr_and_capp_octaves": [
                p8_r["H5_recording_temperature_34C_vs_25C_scala2021"]["UDR"]["cr1_log2_shift_34C_minus_25C"]["beta"],
                p8_r["H5_recording_temperature_34C_vs_25C_scala2021"]["C_app_pF"]["cr1_log2_shift_34C_minus_25C"]["beta"],
            ],
        },
        "paper7_draft_v1_neck_compartment": {
            "malecns_vs_banc_an_dendritic_gaba_fraction": [
                p7_r["MaleCNS_v09"]["H1_compartment_analysis"]["gaba_synapse_compartment_budget"]["AN"]["frac_dendritic_among_polarized"],
                p7_r["BANC_v888"]["H1_compartment_analysis"]["gaba_synapse_compartment_budget"]["AN"]["frac_dendritic_among_polarized"],
            ],
            "axo_dendritic_an_excess": [
                p7_r["MaleCNS_v09"]["H1_compartment_analysis"]["axo_dendritic_AN"]["type_ex_mean"],
                p7_r["BANC_v888"]["H1_compartment_analysis"]["axo_dendritic_AN"]["type_ex_mean"],
            ],
            "verified_ground_truth_nt_an_excess": [
                p7_r["MaleCNS_v09"]["H2_verified_nt_and_sign_sensitivity"]["ground_truth_verified_relays_AN"]["type_ex_mean"],
                p7_r["BANC_v888"]["H2_verified_nt_and_sign_sensitivity"]["ground_truth_verified_relays_AN"]["type_ex_mean"],
            ],
            "cross_sex_398_homolog_an_spearman_rho": p7_r["H4_cross_sex_homolog_conservation"]["shared_malecns_cell_type_AN"]["two_hop_gaba_share_spearman"]["rho"],
            "three_hop_disinhibition_share": [
                p7_r["MaleCNS_v09"]["H5_three_hop_signed_motifs"]["AN"]["pooled_motif_shares"]["GABA_to_GABA_disinh_pos"],
                p7_r["BANC_v888"]["H5_three_hop_signed_motifs"]["AN"]["pooled_motif_shares"]["GABA_to_GABA_disinh_pos"],
            ],
        },
        "paper9_study97_column_calibre_lca": {
            "n_column_swc_trees": p9_r["dataset_summary"]["n_column_swc_trees_loaded"],
            "n_multisynapse_connections": p9_r["dataset_summary"]["n_multisynapse_connections_k_ge_2"],
            "calibre_delay_mtype_r2_collapse_pct": round(p9_r["H1_calibre_weighted_delay_and_class_collapse"]["mtype_unique_r2_collapse_pct"], 2),
            "within_axon_sibling_over_nonsibling_delay_ratio": round(p9_r["H2_within_axon_calibre_delay_equivalence_and_branch_radius"]["geomean_sibling_over_nonsibling_delay_ratio"], 4),
            "median_lca_trunk_share": round(p9_r["H3_LCA_trunk_myelination_and_branch_point_controls"]["overall_median_LCA_trunk_share"], 4),
            "beta_3d_DE_vs_dendritic_geodesic": [round(p9_r["H4_extracellular_3D_vs_postsynaptic_dendritic_geodesic"]["horse_race_cr1"]["terms"]["log2_DE"]["beta"], 4), round(p9_r["H4_extracellular_3D_vs_postsynaptic_dendritic_geodesic"]["horse_race_cr1"]["terms"]["log2_DL_post_tree"]["beta"], 4)],
            "mammalian_k_ge_4_mean_rho_cov": round(p9_r["H5_mammalian_k_ge_4_pre_plus_post_loop_covariance"]["overall_cr1"]["terms"]["mean_rho_cov"]["beta"], 4),
        },
        "paper6_draft_v1_eb_3d_overlap": {
            "hemibrain_em_membrane_contact_ratio": p6_r["H1_hemibrain_em_membrane_contact_area"]["all_membrane_apposition_share"]["ratio_of_means"],
            "hemibrain_4um_spatial_vs_residual": [p6_r["H2_hemibrain_3d_synapse_position_opportunity"]["scales"]["4.0"]["pooled_R_spatial_opportunity"], p6_r["H2_hemibrain_3d_synapse_position_opportunity"]["scales"]["4.0"]["pooled_R_residual_specificity"]],
            "flywire_4um_cable_exposure_vs_syn_per_um2": [p6_r["H4_flywire_3d_axon_dendrite_cable_overlap"]["4um_primary"]["cable_exposure_ratio_EL_over_EPG"], p6_r["H4_flywire_3d_axon_dendrite_cable_overlap"]["4um_primary"]["synapses_per_overlap_test"]["ratio_of_means"]],
            "cross_brain_11_ring_classes_spearman_rho": p6_r["H5_cross_brain_11_ring_classes_3d_residual_replication"]["spearman_rho_log2_residual"],
        },
        "paper1_drosophila_1250_grid": cx_audit.__dict__,
        "paper1_mammalian_225_grid": mam_audit,
        "paper2_gcamp6s_50hz_power_attenuation_fold": round(att_50hz, 2),
        "paper2_pv_vs_dtc_k6_centroid_var_ratio": round(pv_vs_dtc_var_ratio, 3),
        "paper3_rlc_scaled_resonance_hz": round(f_human_scaled, 4),
        "paper3_l23_simpson_reversal": simpson_l23.is_simpson_reversal,
        "paper4_equal_k800_neck_vs_motor_eff_rank_ratio": {
            "malecns_v09": round(neck_rank_expansion_male, 3),
            "banc_v888": round(neck_rank_expansion_female, 3),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AlpLab Connectome Laws Verifier & Falsification Guard")
    parser.add_argument("--verify-all", action="store_true", help="Run deterministic invariant & grid audits")
    parser.add_argument("--list-falsified", action="store_true", help="List all 10 falsified hypotheses")
    parser.add_argument("--scan-file", type=str, default="", help="Scan a draft file for resurrected false claims")
    parser.add_argument("--scan-text", type=str, default="", help="Scan inline text for resurrected false claims")
    args = parser.parse_args(argv)

    if args.list_falsified:
        print(json.dumps([r.__dict__ for r in FALSIFIED_HYPOTHESES_LEDGER], indent=2))
        return 0
    if args.scan_file:
        txt = Path(args.scan_file).read_text(encoding="utf-8")
        hits = scan_text_for_resurrected_claims(txt)
        print(json.dumps({"file": args.scan_file, "violations": hits}, indent=2))
        return 1 if hits else 0
    if args.scan_text:
        hits = scan_text_for_resurrected_claims(args.scan_text)
        print(json.dumps({"violations": hits}, indent=2))
        return 1 if hits else 0

    rep = run_all_invariant_checks()
    print(json.dumps(rep, indent=2))
    return 0 if rep["all_invariants_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
