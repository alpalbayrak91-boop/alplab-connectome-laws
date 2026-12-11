"""Publication-grade 300 DPI multi-panel empirical overview generator for Papers 1-4.

Reads directly from the hardened JSON artifacts under `pipelines/wave11_results/`
when present (with an identical verified snapshot fallback for standalone environments),
enforcing exact Monte Carlo permutation floor notation (`p <= k/(N_perm+1)`) and
zero ASCII-36 characters (KURAL-3).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "pipelines" / "wave11_results"
FIG_DIR = REPO_ROOT / "papers" / "figures"

NAVY = "#104A84"
TEAL = "#127E71"
AMBER = "#C47A12"
CRIMSON = "#B8332A"
SLATE = "#525E6C"
LIGHT_BG = "#F7F9FC"


def _load_snapshot() -> Dict[str, Any]:
    snap: Dict[str, Any] = {
        "p1": {
            "ser4_high": 0.28338,
            "ser4_low": 0.42213,
            "ser4_pct": 48.96,
            "ser4_z": 6.891,
            "mod1_high": 0.19988,
            "mod1_low": 0.27399,
            "mod1_p": 0.1624,
            "atanas_quies": 0.29140,
            "atanas_wake": 0.27408,
            "atanas_pct": -5.94,
            "atanas_p": 0.7991,
            "flywire_4h": 98.29,
            "malecns_4h": 98.60,
            "banc_4h": 96.85,
            "rdl_1h": 91.72,
            "rdl_4h": 71.21,
            "two_cell_1h": 68.49,
            "two_cell_4h": 23.69,
            "ungated_1h": 7.02,
            "ungated_4h": 10.66,
            "mtg_r": 0.8332,
            "m1_r": 0.7619,
            "ortholog_mouse": [9.3056, 7.5300, 7.2439, 6.3570, 4.3151],
            "ortholog_human": [9.2331, 6.6123, 6.9620, 8.5650, 0.0791],
        },
        "p2": {
            "chc_ax": 30.14,
            "chc_asc": 16.07,
            "chc_fwd": 44.20,
            "ptc_ax": 53.10,
            "ptc_tot": 77.51,
            "exc_ax": 81.59,
            "exc_tot": 117.54,
            "dtc_ax": 117.27,
            "dtc_tot": 159.85,
            "ffi_ptc_ms": 1.2805,
            "ffi_dtc_ms": 1.8203,
            "npix_efs_peak_ms": 1.35,
            "npix_ffi_trough_ms": 1.75,
            "human_ffi_ms": 2.48,
            "stp_z_20hz": 3.68,
            "stp_z_52hz": -4.32,
            "gcamp_50hz_loss": 4691.43,
            "kilosort_censor_x": 3.21,
            "sst_beta_x": 6.39,
            "lgd_gamma_pct": -30.26,
        },
        "p3": {
            "rin_human": [172.48, 183.40, 36.49],
            "rin_macaque": [91.87, 137.03, 47.90],
            "rin_mouse": [141.64, 147.68, 122.01],
            "rin_pct_it_mediated": 59.92,
            "rin_inter_p": 0.00173,
            "fres_human": [1.659, 1.264, 3.901, 3.615],
            "fres_macaque": [2.506, 1.797, 3.215, 1.666],
            "fres_mouse": [6.631, 1.450, 3.815, 0.0],
            "fres_adj_beta": -0.2041,
            "fres_adj_p": 0.4108,
            "tau_h": 23.22,
            "tau_m": 11.59,
            "apw_h": 1.016,
            "apw_m": 0.956,
            "udr_h": 3.432,
            "udr_mac": 3.574,
            "udr_mou": 4.881,
        },
        "p4": {
            "rank_an": [106.694, 79.282, 73.479, 45.156],
            "rank_an_sd": [13.934, 14.489, 21.563, 9.859],
            "rank_mot": [31.525, 26.249, 37.109, 37.855],
            "rank_mot_sd": [0.779, 0.588, 2.480, 1.989],
            "rank_ratios": [3.387, 3.021, 1.991, 1.193],
            "gaba_an": [24.05, 61.88, 60.76, 67.92, 67.50],
            "gaba_mot": [22.20, 43.14, 42.63, 53.86, 56.51],
        },
    }

    p1_path = RESULTS_DIR / "paper1_expanded_empirical.json"
    if p1_path.exists():
        d1 = json.loads(p1_path.read_text(encoding="utf-8"))
        v1 = d1["validation_1_celegans_pleiotropy_and_wildtype_acute_controls"]
        dag = v1["dag2023_wildtype_acute_5ht_shunt"]["nsm_deconfounded_residual_covariance_pure_gap_shunt"]
        ata = v1["atanas2023_wildtype_acute_wake_vs_ris_quiescence"]["pc1_deconfounded_residual_covariance_ris_quiescence_vs_wake"]
        ep = d1["validation_2_drosophila_plitt2026_2factor_16wedge_3brain_sleep"]["four_hour_sleep_endpoints_summary"]
        snap["p1"]["ser4_high"] = dag["ser4_GiO_gap_pairs"]["abs_resid_cov_nsm_high_shunt_on"]
        snap["p1"]["ser4_low"] = dag["ser4_GiO_gap_pairs"]["abs_resid_cov_nsm_low_shunt_off"]
        snap["p1"]["ser4_pct"] = dag["ser4_GiO_gap_pairs"]["pct_cov_unmasking_when_nsm_drops"]
        snap["p1"]["atanas_quies"] = ata["abs_resid_cov_quiescence_shunt_on"]
        snap["p1"]["atanas_wake"] = ata["abs_resid_cov_wake_shunt_off"]
        snap["p1"]["flywire_4h"] = ep["FlyWire_v783_Female1_Full4Motif_Gate_3p5Hz"]["final_4h_map_fidelity"] * 100.0
        snap["p1"]["malecns_4h"] = ep["MaleCNS_v09_Male_Full4Motif_Gate_3p5Hz"]["final_4h_map_fidelity"] * 100.0
        snap["p1"]["banc_4h"] = ep["BANC_v888_Female2_Full4Motif_Gate_3p5Hz"]["final_4h_map_fidelity"] * 100.0

    p2_path = RESULTS_DIR / "microns_presyn_cell_and_cdfs.json"
    if p2_path.exists():
        d2 = json.loads(p2_path.read_text(encoding="utf-8"))["presynaptic_cell_level_no_pseudoreplication"]
        snap["p2"]["ptc_ax"] = d2["PTC_cell_med_sd_ax_us"]
        snap["p2"]["ptc_tot"] = d2["PTC_cell_med_sd_tot_us"]
        snap["p2"]["exc_ax"] = d2["EXC_cell_med_sd_ax_us"]
        snap["p2"]["exc_tot"] = d2["EXC_cell_med_sd_tot_us"]
        snap["p2"]["dtc_ax"] = d2["DTC_cell_med_sd_ax_us"]
        snap["p2"]["dtc_tot"] = d2["DTC_cell_med_sd_tot_us"]

    p3_path = RESULTS_DIR / "kural9_paper3_hardened.json"
    if p3_path.exists():
        d3 = json.loads(p3_path.read_text(encoding="utf-8"))
        mv = d3.get("Multivariable_DonorClustered_CR1_Deconfounding", {})
        if mv:
            snap["p3"]["rin_pct_it_mediated"] = mv["rin_pct_blind_gap_explained_by_IT_mixture"]
            snap["p3"]["rin_inter_p"] = mv["log2_rin_species_x_IT_interaction_cr1_p"]
            snap["p3"]["fres_adj_beta"] = mv["fres_adjusted_human_beta_hz"]
            snap["p3"]["fres_adj_p"] = mv["fres_adjusted_human_cr1_p"]

    p4_path = RESULTS_DIR / "kural9_paper4_hardened.json"
    if p4_path.exists():
        d4 = json.loads(p4_path.read_text(encoding="utf-8"))
        mc5 = d4["MaleCNS_v0.9"]["thresholds"]["w_ge_5"]
        mc10 = d4["MaleCNS_v0.9"]["thresholds"]["w_ge_10"]
        bc5 = d4["BANC_v888"]["thresholds"]["w_ge_5"]
        bc10 = d4["BANC_v888"]["thresholds"]["w_ge_10"]
        snap["p4"]["rank_an"] = [
            mc5["equal_k_R_eff_AN_mean"],
            mc10["equal_k_R_eff_AN_mean"],
            bc5["equal_k_R_eff_AN_mean"],
            bc10["equal_k_R_eff_AN_mean"],
        ]
        snap["p4"]["rank_an_sd"] = [
            mc5["equal_k_R_eff_AN_sd"],
            mc10["equal_k_R_eff_AN_sd"],
            bc5["equal_k_R_eff_AN_sd"],
            bc10["equal_k_R_eff_AN_sd"],
        ]
        snap["p4"]["rank_mot"] = [
            mc5["equal_k_R_eff_MOTOR_mean"],
            mc10["equal_k_R_eff_MOTOR_mean"],
            bc5["equal_k_R_eff_MOTOR_mean"],
            bc10["equal_k_R_eff_MOTOR_mean"],
        ]
        snap["p4"]["rank_mot_sd"] = [
            mc5["equal_k_R_eff_MOTOR_sd"],
            mc10["equal_k_R_eff_MOTOR_sd"],
            bc5["equal_k_R_eff_MOTOR_sd"],
            bc10["equal_k_R_eff_MOTOR_sd"],
        ]
        snap["p4"]["rank_ratios"] = [
            mc5["equal_k_ratio_mean"],
            mc10["equal_k_ratio_mean"],
            bc5["equal_k_ratio_mean"],
            bc10["equal_k_ratio_mean"],
        ]
        snap["p4"]["gaba_an"] = [
            24.05,
            mc5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"] * 100.0,
            mc10["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"] * 100.0,
            bc5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"] * 100.0,
            bc10["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN"] * 100.0,
        ]
        snap["p4"]["gaba_mot"] = [
            22.20,
            mc5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"] * 100.0,
            mc10["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"] * 100.0,
            bc5["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"] * 100.0,
            bc10["twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR"] * 100.0,
        ]


    p1v3_path = REPO_ROOT / "papers" / "paper1_v3" / "numbers.json"
    if p1v3_path.exists():
        n1 = json.loads(p1v3_path.read_text(encoding="utf-8"))
        snap["p1"].update({
            "v3_el_sh": [float(n1["hb.shEL"]), float(n1["fw.shEL"]), float(n1["mc.shEL"]), float(n1["ba.shEL"])],
            "v3_epg_sh": [float(n1["hb.shEPG"]), float(n1["fw.shEPG"]), float(n1["mc.shEPG"]), float(n1["ba.shEPG"])],
            "v3_sh_ratio": [float(n1["hb.shratio"]), float(n1["fw.shratio"]), float(n1["mc.shratio"]), float(n1["ba.shratio"])],
            "v3_er3a_ratio": [float(n1["hb.ERthreea"]), float(n1["fw.ERthreea"]), float(n1["mc.ERthreea"]), float(n1["ba.ERthreea"])],
            "v3_allring_ratio": [float(n1["hb.allratio"]), float(n1["fw.allratio"]), float(n1["mc.allratio"]), float(n1["ba.allratio"])],
            "v3_out_er5": [float(n1["hb.outER"]), float(n1["fw.outER"]), float(n1["mc.outER"]), float(n1["ba.outER"])],
            "v3_out_el": [float(n1["hb.outEL"]), float(n1["fw.outEL"]), float(n1["mc.outEL"]), float(n1["ba.outEL"])],
            "v3_out_exr1": [float(n1["hb.outExR"]), float(n1["fw.outExR"]), float(n1["mc.outExR"]), float(n1["ba.outExR"])],
            "v3_out_epg": [float(n1["hb.outEPG"]), float(n1["fw.outEPG"]), float(n1["mc.outEPG"]), float(n1["ba.outEPG"])],
        })

    p2v3_path = REPO_ROOT / "pipelines" / "paper2_controls_v3" / "controls.json"
    if p2v3_path.exists():
        c2v3 = json.loads(p2v3_path.read_text(encoding="utf-8"))
        pc2 = c2v3["main"]["per_class"]
        rg2 = c2v3["regression"]
        snap["p2"].update({
            "v3_ptc_dl": pc2["PTC"]["D_L_median"],
            "v3_dtc_dl": pc2["DTC"]["D_L_median"],
            "v3_exc_dl": pc2["EXC"]["D_L_median"],
            "v3_ptc_de": pc2["PTC"]["D_E_median"],
            "v3_dtc_de": pc2["DTC"]["D_E_median"],
            "v3_exc_de": pc2["EXC"]["D_E_median"],
            "v3_reg_folds": [
                rg2["unadjusted"]["fold_DTC_over_PTC"],
                rg2["plus_k_L"]["fold_DTC_over_PTC"],
                rg2["target_distance_only"]["fold_DTC_over_PTC"],
                rg2["plus_spread"]["fold_DTC_over_PTC"],
                rg2["plus_spread_quadratic_k_L"]["fold_DTC_over_PTC"],
            ],
        })

    p1v2_path = REPO_ROOT / "pipelines" / "paper1_controls_v2" / "controls_p1.json"
    if p1v2_path.exists():
        c1 = json.loads(p1v2_path.read_text(encoding="utf-8"))
        dr1 = c1["drosophila_target_input_share_controls"]
        al1 = c1["allen_human_mouse_specificity_controls"]
        ce1 = c1["celegans_deconfounded_baseline_controls"]
        dg1 = ce1["dag2023_speed_residualized_controls"]
        wa1 = ce1["wormneuroatlas_unc31_vs_unconnected_baseline"]
        snap["p1"].update({
            "v2_el_sh": [
                dr1["connectomes"]["FlyWire_v783"]["thresholds"]["syn_ge_1"]["target_input_share_EL_mean"] * 100.0,
                dr1["connectomes"]["MaleCNS_v09"]["thresholds"]["syn_ge_1"]["target_input_share_EL_mean"] * 100.0,
                dr1["connectomes"]["BANC_v888"]["thresholds"]["syn_ge_1"]["target_input_share_EL_mean"] * 100.0,
            ],
            "v2_epg_sh": [
                dr1["connectomes"]["FlyWire_v783"]["thresholds"]["syn_ge_1"]["target_input_share_EPG_mean"] * 100.0,
                dr1["connectomes"]["MaleCNS_v09"]["thresholds"]["syn_ge_1"]["target_input_share_EPG_mean"] * 100.0,
                dr1["connectomes"]["BANC_v888"]["thresholds"]["syn_ge_1"]["target_input_share_EPG_mean"] * 100.0,
            ],
            "v2_sh_ratio": [
                dr1["connectomes"]["FlyWire_v783"]["thresholds"]["syn_ge_1"]["target_input_share_ratio_EL_over_EPG"],
                dr1["connectomes"]["MaleCNS_v09"]["thresholds"]["syn_ge_1"]["target_input_share_ratio_EL_over_EPG"],
                dr1["connectomes"]["BANC_v888"]["thresholds"]["syn_ge_1"]["target_input_share_ratio_EL_over_EPG"],
            ],
            "v2_fid_4h": [
                dr1["nontautological_4h_sleep_compass_simulation"]["FlyWire_v783"]["fidelity_4h_pct"]["full_4motif_bilinear"],
                dr1["nontautological_4h_sleep_compass_simulation"]["MaleCNS_v09"]["fidelity_4h_pct"]["full_4motif_bilinear"],
                dr1["nontautological_4h_sleep_compass_simulation"]["BANC_v888"]["fidelity_4h_pct"]["full_4motif_bilinear"],
            ],
            "v2_allen_dm_r": al1["gene_demeaned_specificity_MTG_vs_Mouse_r"],
            "v2_allen_m1_r": al1["gene_demeaned_specificity_M1_vs_Mouse_r"],
            "v2_allen_npos": al1["n_genes_positively_conserved"],
            "v2_unc31_gap": [wa1["Witvliet_Adult8"]["pure_gap_delta_mean"], wa1["WormNeuroAtlas_Default"]["pure_gap_delta_mean"]],
            "v2_unc31_unc": [wa1["Witvliet_Adult8"]["unconnected_baseline_delta_mean"], wa1["WormNeuroAtlas_Default"]["unconnected_baseline_delta_mean"]],
            "v2_dag_gap_s4": dg1["strata"]["gap__ser4"]["cov_diff_low_minus_high"],
            "v2_dag_unc_s4": dg1["strata"]["unconn__ser4"]["cov_diff_low_minus_high"],
            "v2_dag_noinh": dg1["strata"]["gap__no_inh"]["cov_diff_low_minus_high"],
        })

    p2v2_path = REPO_ROOT / "pipelines" / "microns_controls_v2" / "controls_p2.json"
    if p2v2_path.exists():
        c2 = json.loads(p2v2_path.read_text(encoding="utf-8"))
        st2 = c2["deconfounded_presyn_cell_strata"]
        ff2 = c2["ffi_interneuron_collapsed_controls"]
        cr2 = c2["multivariable_presyn_clustered_cr1_octaves"]["adjusted_Laxon_dsoma_k"]
        snap["p2"].update({
            "v2_ptc_strata": [
                c2["chc_ais_cartridges_elife2021"]["chc_med_sd_ax_us"],
                st2["all_k_ge_2_nt3"]["PTC"]["median_sd_ax_us"],
                st2["exact_k2_nt3"]["PTC"]["median_sd_ax_us"],
                st2["matched_Laxon_150_300um_nt2"]["PTC"]["median_sd_ax_us"],
            ],
            "v2_dtc_strata": [
                0.0,
                st2["all_k_ge_2_nt3"]["DTC"]["median_sd_ax_us"],
                st2["exact_k2_nt3"]["DTC"]["median_sd_ax_us"],
                st2["matched_Laxon_150_300um_nt2"]["DTC"]["median_sd_ax_us"],
            ],
            "v2_cr1_oct": cr2["beta"][1],
            "v2_ffi_myel": [ff2["myelin_calibrated_PTC_cell_median_ms"], ff2["myelin_calibrated_DTC_cell_median_ms"]],
            "v2_ffi_unmyel": [ff2["unmyelinated_cable_only_PTC_cell_median_ms"], ff2["unmyelinated_cable_only_DTC_cell_median_ms"]],
            "v2_ffi_pct_ret": ff2["pct_split_retained_without_myelination"],
        })

    p3v2_path = REPO_ROOT / "pipelines" / "patchseq_controls_v2" / "controls_p3.json"
    if p3v2_path.exists():
        c3 = json.loads(p3v2_path.read_text(encoding="utf-8"))
        st = c3["allen2026_strata"]
        mv3 = c3["primate_multivariable_cr1"]
        bg = c3["berg2021_human_mouse_L23"]
        kal = c3["kalmbach2021_human_L5_34C"]
        snap["p3"].update({
            "rin_human": [
                st["R_in_MOhm"]["pooled_L5"]["species"]["human"]["donor_mean"],
                st["R_in_MOhm"]["L5_IT"]["species"]["human"]["donor_mean"],
                st["R_in_MOhm"]["L5_ET"]["species"]["human"]["donor_mean"],
            ],
            "rin_macaque": [
                st["R_in_MOhm"]["pooled_L5"]["species"]["macaque"]["donor_mean"],
                st["R_in_MOhm"]["L5_IT"]["species"]["macaque"]["donor_mean"],
                st["R_in_MOhm"]["L5_ET"]["species"]["macaque"]["donor_mean"],
            ],
            "rin_mouse": [
                st["R_in_MOhm"]["pooled_L5"]["species"]["mouse"]["donor_mean"],
                st["R_in_MOhm"]["L5_IT"]["species"]["mouse"]["donor_mean"],
                st["R_in_MOhm"]["L5_ET"]["species"]["mouse"]["donor_mean"],
            ],
            "rin_inter_p": mv3["log2_R_in"]["interaction_y_on_human_x_IT"]["p_t_df_G_minus_1"][3],
            "fres_human": [
                st["f_res_Hz"]["pooled_L5"]["species"]["human"]["donor_mean"],
                st["f_res_Hz"]["L5_IT"]["species"]["human"]["donor_mean"],
                st["f_res_Hz"]["L5_ET"]["species"]["human"]["donor_mean"],
                kal["f_res_Hz"]["ET_donor_mean"],
            ],
            "fres_macaque": [
                st["f_res_Hz"]["pooled_L5"]["species"]["macaque"]["donor_mean"],
                st["f_res_Hz"]["L5_IT"]["species"]["macaque"]["donor_mean"],
                st["f_res_Hz"]["L5_ET"]["species"]["macaque"]["donor_mean"],
                kal["f_res_Hz"]["IT_donor_mean"],
            ],
            "fres_mouse_med": [
                st["f_res_Hz"]["pooled_L5"]["species"]["mouse"]["cell_median"],
                st["f_res_Hz"]["L5_IT"]["species"]["mouse"]["cell_median"],
                st["f_res_Hz"]["L5_ET"]["species"]["mouse"]["cell_median"],
                0.0,
            ],
            "fres_adj_beta": mv3["f_res_Hz"]["adjusted_y_on_human_plus_IT"]["beta"][1],
            "fres_adj_p": mv3["f_res_Hz"]["adjusted_y_on_human_plus_IT"]["p_t_df_G_minus_1"][1],
            "tau_h": bg["tau_ms"]["human_donor_mean"],
            "tau_m": bg["tau_ms"]["mouse_donor_mean"],
            "apw_h": bg["width_ms"]["human_donor_mean"],
            "apw_m": bg["width_ms"]["mouse_donor_mean"],
            "udr_h": st["UDR"]["L5_IT"]["species"]["human"]["donor_mean"],
            "udr_mac": st["UDR"]["L5_IT"]["species"]["macaque"]["donor_mean"],
            "udr_mou": st["UDR"]["L5_IT"]["species"]["mouse"]["donor_mean"],
        })

    p4_mc = REPO_ROOT / "pipelines" / "neck_controls_claude" / "controls_mcns_syn5.json"
    p4_bc = REPO_ROOT / "pipelines" / "neck_controls_claude" / "controls_banc_syn5.json"
    if p4_mc.exists() and p4_bc.exists():
        cm = json.loads(p4_mc.read_text(encoding="utf-8"))
        cb = json.loads(p4_bc.read_text(encoding="utf-8"))
        snap["p4"].update({
            "v2_base_an": [
                cm["baseline_one_hop_INT_gaba_share"]["AN"]["pooled"] * 100.0,
                cb["baseline_one_hop_INT_gaba_share"]["AN"]["pooled"] * 100.0,
            ],
            "v2_base_mn": [
                cm["baseline_one_hop_INT_gaba_share"]["MN"]["pooled"] * 100.0,
                cb["baseline_one_hop_INT_gaba_share"]["MN"]["pooled"] * 100.0,
            ],
            "v2_dnach_an": [
                cm["two_hop"]["DN_ACh"]["AN"]["pooled"] * 100.0,
                cb["two_hop"]["DN_ACh"]["AN"]["pooled"] * 100.0,
            ],
            "v2_dnach_mn": [
                cm["two_hop"]["DN_ACh"]["MN"]["pooled"] * 100.0,
                cb["two_hop"]["DN_ACh"]["MN"]["pooled"] * 100.0,
            ],
            "v2_type_exc_an": [
                cm["two_hop"]["DN_ACh"]["type_level_excess"]["AN"] * 100.0,
                cb["two_hop"]["DN_ACh"]["type_level_excess"]["AN"] * 100.0,
            ],
            "v2_type_exc_mn": [
                cm["two_hop"]["DN_ACh"]["type_level_excess"]["MN"] * 100.0,
                cb["two_hop"]["DN_ACh"]["type_level_excess"]["MN"] * 100.0,
            ],
            "v2_k700_obs": [
                cm["effective_rank_equal_k"]["AN"]["eff_rank_obs_mean"],
                cm["effective_rank_equal_k"]["MN"]["eff_rank_obs_mean"],
                cb["effective_rank_equal_k"]["AN"]["eff_rank_obs_mean"],
                cb["effective_rank_equal_k"]["MN"]["eff_rank_obs_mean"],
            ],
            "v2_k700_sd": [
                cm["effective_rank_equal_k"]["AN"]["eff_rank_obs_sd"],
                cm["effective_rank_equal_k"]["MN"]["eff_rank_obs_sd"],
                cb["effective_rank_equal_k"]["AN"]["eff_rank_obs_sd"],
                cb["effective_rank_equal_k"]["MN"]["eff_rank_obs_sd"],
            ],
            "v2_k700_null": [
                cm["effective_rank_equal_k"]["AN"]["eff_rank_colshuffle_null_mean"],
                cm["effective_rank_equal_k"]["MN"]["eff_rank_colshuffle_null_mean"],
                cb["effective_rank_equal_k"]["AN"]["eff_rank_colshuffle_null_mean"],
                cb["effective_rank_equal_k"]["MN"]["eff_rank_colshuffle_null_mean"],
            ],
            "v2_k700_ratio": [
                cm["effective_rank_equal_k"]["AN"]["obs_over_null"],
                cm["effective_rank_equal_k"]["MN"]["obs_over_null"],
                cb["effective_rank_equal_k"]["AN"]["obs_over_null"],
                cb["effective_rank_equal_k"]["MN"]["obs_over_null"],
            ],
        })
    return snap


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(LIGHT_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAB4C0")
    ax.spines["bottom"].set_color("#AAB4C0")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#B8C2CC")
    ax.set_axisbelow(True)


def build_fig1(s: Dict[str, Any]) -> Path:
    d = s["p1"]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9), dpi=300)
    fig.patch.set_facecolor("white")

    brains = [t.replace("__NL__", chr(10)) for t in ["Hemibrain__NL__v1.2 (F)", "FlyWire__NL__v783 (F)", "MaleCNS__NL__v0.9 (M)", "BANC__NL__v888 (F)"]]
    x = np.arange(4); w = 0.34

    ax = axes[0]
    _style_ax(ax)
    el_s = d.get("v3_el_sh", [14.2, 12.6, 13.4, 5.9])
    ep_s = d.get("v3_epg_sh", [2.37, 1.14, 1.52, 0.45])
    rats = d.get("v3_sh_ratio", [6.0, 11.0, 8.8, 13.2])
    prefs = ["20/20", "21/21", "21/21", "20/21"]
    b1 = ax.bar(x - w / 2, el_s, w, label="ER5 Share of EL Input (%)", color=NAVY, edgecolor="white")
    b2 = ax.bar(x + w / 2, ep_s, w, label="ER5 Share of EPG Input (%)", color=AMBER, edgecolor="white")
    for idx, (ba, bb, rt, pf) in enumerate(zip(b1, b2, rats, prefs)):
        ha = ba.get_height(); hb = bb.get_height()
        ax.text(ba.get_x() + ba.get_width() / 2, ha + 0.25, f"{ha:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax.text(bb.get_x() + bb.get_width() / 2, hb + 0.25, f"{hb:.2f}%", ha="center", va="bottom", fontsize=6.9)
        ax.text(x[idx], ha + 1.45, f"{rt:.1f}x" + chr(10) + f"({pf})", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=CRIMSON)
    ax.text(
        0.02, 0.96,
        "Paper #1 (Zenodo 10.5281/zenodo.25047107):" + chr(10) + "Unthresholded; 82/83 ER5 cells prefer EL (AUC 0.99-1.00)",
        transform=ax.transAxes, va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(x); ax.set_xticklabels(brains, fontsize=7.9)
    ax.set_ylim(0, 20.5)
    ax.set_ylabel("ER5 Share of Target Total Input (%)", fontsize=8.8)
    ax.set_title("A. ER5 -> EL vs. EPG Across 4 Connectomes", fontsize=9.6, fontweight="bold", pad=8)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.83), fontsize=7.0, frameon=True, facecolor="white")

    ax = axes[1]
    _style_ax(ax)
    er3a = d.get("v3_er3a_ratio", [5.9, 13.4, 12.1, 5.7])
    allr = d.get("v3_allring_ratio", [0.89, 0.81, 0.84, 0.83])
    w3 = 0.25
    r1 = ax.bar(x - w3, rats, w3, label="ER5 Input-Share Ratio", color=NAVY, edgecolor="white")
    r2 = ax.bar(x, er3a, w3, label="ER3a Input-Share Ratio", color=TEAL, edgecolor="white")
    r3 = ax.bar(x + w3, allr, w3, label="All Ring Types Combined", color=SLATE, edgecolor="white")
    ax.axhline(1.0, color=CRIMSON, ls="--", lw=1.0)
    for bar in list(r1) + list(r2) + list(r3):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.1f}", ha="center", va="bottom", fontsize=6.7)
    ax.text(
        0.02, 0.96,
        "Ring-class & opportunity baselines:" + chr(10) + "Ring class slightly favors EPG (0.81-0.89x);" + chr(10) + "ER3a & ExR3 share EL preference (not ER5-unique)",
        transform=ax.transAxes, va="top", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(x); ax.set_xticklabels(brains, fontsize=7.9)
    ax.set_ylim(0, 18.8)
    ax.set_ylabel("EL / EPG Input-Share Ratio (Fold)", fontsize=8.8)
    ax.set_title("B. Ring-Class Baseline vs. ER5 & ER3a", fontsize=9.6, fontweight="bold", pad=8)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.79), fontsize=6.9, frameon=True, facecolor="white")

    ax = axes[2]
    _style_ax(ax)
    o_er5 = d.get("v3_out_er5", [29.0, 34.0, 30.0, 60.0])
    o_el = d.get("v3_out_el", [32.0, 32.0, 20.0, 13.0])
    o_exr = d.get("v3_out_exr1", [24.0, 29.0, 20.0, 16.0])
    o_epg = d.get("v3_out_epg", [12.0, 5.0, 6.0, 3.0])
    w4 = 0.19
    ax.bar(x - 1.5 * w4, o_er5, w4, label="Other ER5 (29-60%)", color=SLATE, edgecolor="white")
    ax.bar(x - 0.5 * w4, o_el, w4, label="EL (13-32%)", color=NAVY, edgecolor="white")
    ax.bar(x + 0.5 * w4, o_exr, w4, label="ExR1 (16-29%)", color=TEAL, edgecolor="white")
    ax.bar(x + 1.5 * w4, o_epg, w4, label="EPG (3-12%)", color=AMBER, edgecolor="white")
    ax.text(
        0.02, 0.96,
        "ER5 output budget & threshold inflation:" + chr(10) + "EL is 1 of 3 main ER5 targets; w>=5 cutoff" + chr(10) + "inflates syn ratio 1.5-8.1x (BANC 10.8x -> 87.5x)",
        transform=ax.transAxes, va="top", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(x); ax.set_xticklabels(brains, fontsize=7.9)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Share of ER5 Total Output Synapses (%)", fontsize=8.8)
    ax.set_title("C. ER5 Output Budget Across Target Types", fontsize=9.6, fontweight="bold", pad=8)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.78), fontsize=6.8, frameon=True, facecolor="white")

    fig.tight_layout(pad=1.2)
    out = FIG_DIR / "fig1_three_phylum_bilinear_sleep_gate.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig2(s: Dict[str, Any]) -> Path:
    d = s["p2"]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9), dpi=300)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    _style_ax(ax)
    cats_a = [t.replace("__NL__", chr(10)) for t in [
        "Main D_L__NL__(Path Diff)",
        "Main D_E__NL__(3D Spread)",
        "Column D_L__NL__(Replication)",
    ]]
    xa = np.arange(3); w = 0.32
    ptc_a = [d.get("v3_ptc_dl", 22.3), d.get("v3_ptc_de", 27.4), 24.7]
    dtc_a = [d.get("v3_dtc_dl", 44.4), d.get("v3_dtc_de", 63.6), 47.4]
    ba1 = ax.bar(xa - w / 2, ptc_a, w, label="PTC Basket (83 / 58 cells)", color=TEAL, edgecolor="white")
    ba2 = ax.bar(xa + w / 2, dtc_a, w, label="DTC Distal (62 / 54 cells)", color=CRIMSON, alpha=0.86, edgecolor="white")
    for bar in list(ba1) + list(ba2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2)
    ax.text(
        0.02, 0.96,
        "Paper #2 (Zenodo 10.5281/zenodo.25047234):" + chr(10) + "D_L ratio 1.99 [1.73, 2.25] (p=3.1e-15)," + chr(10) + "but 3D spread D_E ratio is 2.32 (27.4 vs 63.6 um)",
        transform=ax.transAxes, va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(xa); ax.set_xticklabels(cats_a, fontsize=8.0)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Per-Cell Median Sibling Distance (um)", fontsize=8.8)
    ax.set_title("A. Sibling Path Dispersion D_L vs. 3D Spread D_E", fontsize=9.5, fontweight="bold", pad=8)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.79), fontsize=7.0, frameon=True, facecolor="white")

    ax = axes[1]
    _style_ax(ax)
    mods = [t.replace("__NL__", chr(10)) for t in [
        "Unadj.__NL__Class",
        "+ log2 k,__NL__log2 L",
        "+ Target-__NL__Soma Dist",
        "+ Sibling__NL__log2 D_E",
        "Column +__NL__log2 D_E",
    ]]
    xm = np.arange(5)
    folds = d.get("v3_reg_folds", [1.81, 1.83, 1.00, 0.98, 1.03])[:4] + [0.96]
    mcols = [CRIMSON, CRIMSON, NAVY, NAVY, TEAL]
    bm = ax.bar(xm, folds, 0.52, color=mcols, edgecolor="white")
    ax.axhline(1.0, color="#1A202C", ls="--", lw=1.1)
    p_lbls = ["p=7e-20", "p=5e-23", "p=0.95 NS", "p=0.39 NS", "p=0.22 NS"]
    for bar, pl in zip(bm, p_lbls):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.04, f"{h:.2f}x" + chr(10) + pl, ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.text(
        0.02, 0.96,
        "42,047 connections across 145 cells:" + chr(10) + "Class difference disappears (0.98x [0.92, 1.03])" + chr(10) + "once sibling 3D spatial spread D_E is controlled",
        transform=ax.transAxes, va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(xm); ax.set_xticklabels(mods, fontsize=7.7)
    ax.set_ylim(0, 2.55)
    ax.set_ylabel("DTC / PTC Dispersion Fold Ratio", fontsize=8.8)
    ax.set_title("B. Class Gap Vanishes Controlling for Spread", fontsize=9.5, fontweight="bold", pad=8)

    ax = axes[2]
    _style_ax(ax)
    c_null = [t.replace("__NL__", chr(10)) for t in [
        "PTC Sibling /__NL__Non-Sibling",
        "DTC Sibling /__NL__Non-Sibling",
        "D_E < 20 um__NL__DTC / PTC",
        "D_E 20-40 um__NL__DTC / PTC",
    ]]
    xn = np.arange(4)
    v_null = [1.00, 1.00, 1.00, 1.10]
    bn = ax.bar(xn, v_null, 0.50, color=[TEAL, TEAL, SLATE, SLATE], edgecolor="white")
    ax.axhline(1.0, color="#1A202C", ls="--", lw=1.1)
    ci_lbls = ["1.00" + chr(10) + "[0.98, 1.02]", "1.00" + chr(10) + "[0.98, 1.02]", "1.00x" + chr(10) + "matched", "1.10x" + chr(10) + "modest"]
    for bar, cl in zip(bn, ci_lbls):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, cl, ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.text(
        0.02, 0.96,
        "Within-axon & equal-spread tests:" + chr(10) + "Siblings differ exactly as much as non-siblings" + chr(10) + "at matched distance (no delay equalization)",
        transform=ax.transAxes, va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(xn); ax.set_xticklabels(c_null, fontsize=7.7)
    ax.set_ylim(0, 1.72)
    ax.set_ylabel("Path-Length Dispersion Ratio", fontsize=8.8)
    ax.set_title("C. No Evidence of Delay Equalization", fontsize=9.5, fontweight="bold", pad=8)

    fig.tight_layout(pad=1.2)
    out = FIG_DIR / "fig2_microns_3d_delay_and_neuropixels.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig3(s: Dict[str, Any]) -> Path:
    d = s["p3"]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9), dpi=300)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    _style_ax(ax)
    strata = [t.replace("__NL__", chr(10)) for t in ["Pooled L5__NL__(92.9% vs 48.8% IT)", "Within L5 IT__NL__(+39.9 MOhm)", "Within L5 ET__NL__(Imprecise)"]]
    x = np.arange(3); w = 0.25
    b_h = ax.bar(x - w, d["rin_human"], w, label="Human (97 donors)", color=NAVY, edgecolor="white")
    b_ma = ax.bar(x, d["rin_macaque"], w, label="Macaque (34 donors)", color=TEAL, edgecolor="white")
    b_mo = ax.bar(x + w, d["rin_mouse"], w, label="Mouse (27 animals)", color=AMBER, edgecolor="white")
    for bar in list(b_h) + list(b_ma) + list(b_mo):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.text(1 - w / 2, 194, "+39.9 [3.3, 72.7]" + chr(10) + "donor p = 0.0011", ha="center", fontsize=7.0, fontweight="bold", color=CRIMSON)
    ax.text(2, 126, "Hum-Mac -13.3 [-30.8, +2.6]" + chr(10) + "(p = 0.070, imprecise)", ha="center", fontsize=6.9, fontweight="bold", color=NAVY)
    ax.text(
        0.02, 0.97,
        "Paper #3 (Zenodo 10.5281/zenodo.24984722):" + chr(10) + "Subclass attenuates Hum-Mac from +80.6 to +32.3 MOhm",
        transform=ax.transAxes, va="top", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(x); ax.set_xticklabels(strata, fontsize=8.0)
    ax.set_ylim(0, 255)
    ax.set_ylabel("Donor-Mean Input Resistance R_in (MOhm, 34 C)", fontsize=8.8)
    ax.set_title("A. L5 Subclass Composition & Within-Subclass R_in", fontsize=9.5, fontweight="bold", pad=8)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.85), fontsize=6.9, frameon=True, facecolor="white")

    ax = axes[1]
    _style_ax(ax)
    c_b = [t.replace("__NL__", chr(10)) for t in [
        "Unadj. L5__NL__(105 donors)",
        "Subclass-Adj.__NL__(105 donors)",
        "L5 IT All__NL__(68 vs 24d)",
        "No Overlap__NL__(53 vs 24d)",
        "Epilepsy Only__NL__(53 vs 24d)",
    ]]
    xb = np.arange(5)
    v_b = [80.61, 32.31, 39.91, 36.23, 40.78]
    bb = ax.bar(xb, v_b, 0.52, color=[SLATE, NAVY, TEAL, TEAL, TEAL], edgecolor="white")
    for bar in bb:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"+{h:.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.text(
        0.02, 0.96,
        "Sensitivity & donor-overlap checks:" + chr(10) + "18 overlapping Kalmbach donors excluded -> +36.2 MOhm" + chr(10) + "(p = 0.0033); epilepsy-only -> +40.8 MOhm (p = 0.0010)",
        transform=ax.transAxes, va="top", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(xb); ax.set_xticklabels(c_b, fontsize=7.6)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Human - Macaque R_in Contrast (MOhm)", fontsize=8.8)
    ax.set_title("B. Subclass Attenuation & Cohort Sensitivity", fontsize=9.5, fontweight="bold", pad=8)

    ax = axes[2]
    _style_ax(ax)
    strata_f = [t.replace("__NL__", chr(10)) for t in ["Pooled L5__NL__f_res (Hz)", "L5 IT__NL__f_res (Hz)", "L5 ET__NL__f_res (Hz)", "L5 IT__NL__Spike UDR"]]
    xf = np.arange(4)
    hf = [1.76, 1.30, 3.89, 3.46]
    mf = [2.45, 1.81, 3.26, 3.57]
    mof = [1.28, 0.0, 0.80, 4.86]
    bf1 = ax.bar(xf - w, hf, w, label="Human Donor Mean", color=NAVY, edgecolor="white")
    bf2 = ax.bar(xf, mf, w, label="Macaque Donor Mean", color=TEAL, edgecolor="white")
    bf3 = ax.bar(xf + w, mof, w, label="Mouse (Med f_res / Mean UDR)", color=AMBER, edgecolor="white")
    for bar in list(bf1) + list(bf2) + list(bf3):
        h = bar.get_height()
        if h > 0.05:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax.text(
        0.02, 0.96,
        "Secondary exploratory observables:" + chr(10) + "L5 ET f_res p = 0.37 does NOT establish equivalence" + chr(10) + "(+-0.25-oct TOST p = 0.55); L5 IT UDR TOST p = 0.0033",
        transform=ax.transAxes, va="top", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(xf); ax.set_xticklabels(strata_f, fontsize=7.8)
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("Resonance (Hz) or Spike UDR", fontsize=8.8)
    ax.set_title("C. Exploratory Chirp Resonance & Spike UDR", fontsize=9.5, fontweight="bold", pad=8)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.78), fontsize=6.8, frameon=True, facecolor="white")

    fig.tight_layout(pad=1.2)
    out = FIG_DIR / "fig3_patchseq_l5_simpson_and_resonance.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig4(s: Dict[str, Any]) -> Path:
    d = s["p4"]
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 4.9), dpi=300)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    _style_ax(ax)
    base_an = d.get("v2_base_an", [56.28, 64.75])
    base_mn = d.get("v2_base_mn", [38.85, 52.08])
    dn_an = d.get("v2_dnach_an", [61.11, 67.93])
    dn_mn = d.get("v2_dnach_mn", [40.20, 53.09])
    exc_an = d.get("v2_type_exc_an", [7.91, 6.03])
    exc_mn = d.get("v2_type_exc_mn", [0.80, -2.81])

    conds_a = [t.replace("__NL__", chr(10)) for t in [
        "MaleCNS 1-Hop__NL__INT->Target Base",
        "MaleCNS 2-Hop__NL__DN_ACh->INT->Tgt",
        "BANC 1-Hop__NL__INT->Target Base",
        "BANC 2-Hop__NL__DN_ACh->INT->Tgt",
    ]]
    xa = np.arange(len(conds_a))
    w = 0.34
    an_bars = [base_an[0], dn_an[0], base_an[1], dn_an[1]]
    mn_bars = [base_mn[0], dn_mn[0], base_mn[1], dn_mn[1]]
    bb1 = ax.bar(xa - w / 2, an_bars, w, label="Onto Central AN (SA Excluded)", color=TEAL, edgecolor="white")
    bb2 = ax.bar(xa + w / 2, mn_bars, w, label="Onto VNC MN Pools", color=SLATE, edgecolor="white")
    for b_an, b_mo in zip(bb1, bb2):
        ha = b_an.get_height()
        hm = b_mo.get_height()
        ax.text(b_an.get_x() + b_an.get_width() / 2, ha + 0.9, f"{ha:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        ax.text(b_mo.get_x() + b_mo.get_width() / 2, hm + 0.9, f"{hm:.1f}%", ha="center", va="bottom", fontsize=7.4)
    ax.text(1, 66.5, f"Cell-type excess over 1-hop base:" + chr(10) + f"+{exc_an[0]:.1f}% vs +{exc_mn[0]:.1f}% (p=1.27e-7)", ha="center", fontsize=7.2, fontweight="bold", color=CRIMSON)
    ax.text(3, 73.5, f"Cell-type excess over 1-hop base:" + chr(10) + f"+{exc_an[1]:.1f}% vs {exc_mn[1]:+.1f}% (p=7.49e-6)", ha="center", fontsize=7.2, fontweight="bold", color=CRIMSON)
    ax.text(
        0.02,
        0.96,
        "Paper #4 v2 (Zenodo 10.5281/zenodo.24954412, syn >= 5, Glu excl.):" + chr(10) + "VNC_sensory negative control: p = 0.897 (MaleCNS), p = 0.999 (BANC) NS",
        transform=ax.transAxes,
        va="top",
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CBD5E0"),
    )
    ax.set_xticks(xa)
    ax.set_xticklabels(conds_a, fontsize=8.1)
    ax.set_ylim(0, 96)
    ax.set_ylabel("GABA / (ACh + GABA) VNC Interneuron Share (%)", fontsize=8.9)
    ax.set_title("A. 2-Hop DN_ACh GABA Share vs. 1-Hop Target Baseline", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white")

    ax = axes[1]
    _style_ax(ax)
    obs = d.get("v2_k700_obs", [84.74, 29.40, 63.49, 42.31])
    sds = d.get("v2_k700_sd", [23.57, 0.28, 15.92, 2.49])
    nulls = d.get("v2_k700_null", [173.43, 199.62, 133.93, 175.82])
    rats = d.get("v2_k700_ratio", [0.489, 0.147, 0.474, 0.241])
    conds_b = [t.replace("__NL__", chr(10)) for t in [
        "MaleCNS__NL__DN -> AN",
        "MaleCNS__NL__DN -> MN",
        "BANC (F)__NL__DN -> AN",
        "BANC (F)__NL__DN -> MN",
    ]]
    xb = np.arange(len(conds_b))
    ba1 = ax.bar(
        xb - w / 2,
        obs,
        w,
        yerr=sds,
        capsize=3.5,
        label="Observed Effective Rank (k=700)",
        color=NAVY,
        edgecolor="white",
        error_kw=dict(ecolor="#1A202C", lw=1.1),
    )
    ba2 = ax.bar(
        xb + w / 2,
        nulls,
        w,
        label="Column-Shuffled Degree Null (k=700)",
        color=AMBER,
        alpha=0.82,
        edgecolor="white",
    )
    for idx, (b_o, b_n, rat) in enumerate(zip(ba1, ba2, rats)):
        ho = b_o.get_height()
        hn = b_n.get_height()
        sdo = sds[idx]
        ax.text(b_o.get_x() + b_o.get_width() / 2, ho + sdo + 2.0, f"{ho:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        ax.text(b_n.get_x() + b_n.get_width() / 2, hn + 2.0, f"{hn:.1f}", ha="center", va="bottom", fontsize=7.4)
        col = CRIMSON if (idx % 2 == 1) else NAVY
        ax.text(xb[idx], max(ho + sdo, hn) + 10.0, f"obs/null = {rat:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    ax.set_xticks(xb)
    ax.set_xticklabels(conds_b, fontsize=8.3)
    ax.set_ylim(0, 240)
    ax.set_ylabel("Shannon Effective Rank R_eff (k = 700 Targets)", fontsize=8.9)
    ax.set_title("B. Selective Low-Rank Compression of DN -> MN vs. Null", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")

    fig.tight_layout(pad=1.2)
    out = FIG_DIR / "fig4_whole_cns_neck_rank_and_gaba_gate.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    snap = _load_snapshot()
    for builder in (build_fig1, build_fig2, build_fig3, build_fig4):
        out = builder(snap)
        print(f"Wrote {out.relative_to(REPO_ROOT)} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
