import json
from pathlib import Path

JSON_PATH = Path('/home/alp/workspace/alplab-connectome-laws/pipelines/wave11_results/paper1_expanded_empirical.json')


def test_wave11_expanded_empirical_json_integrity_and_kural3():
    assert JSON_PATH.exists(), f'Missing {JSON_PATH}'
    raw = JSON_PATH.read_text(encoding='utf-8')
    assert chr(36) not in raw, 'KURAL-3 violation: currency symbol found in JSON'
    data = json.loads(raw)
    assert data['metadata']['kural3_currency_symbol_count'] == 0

    # 1. C. elegans multi-connectome, 4 CeNGEN thresholds & WT Dag 2023 ser-4/mod-1
    v1 = data['validation_1_celegans_pleiotropy_and_wildtype_acute_controls']
    assert v1['multi_connectome_gap_unmasking']['paper1_baseline_nonmono277_n150_with_self']['pct_change'] == 24.4
    assert len(v1['cengen_4threshold_controls']) == 4
    for k, d in v1['cengen_4threshold_controls'].items():
        assert d['pure_gap_nonmono277_innexin_and_beets_gpcr_verified']['pct_change'] > 25.0
        assert d['pure_gap_ultra_strict_no_cengen_tph1_cat2_tdc1_tbh1']['pct_change'] > 25.0
    dag_cov = v1['dag2023_wildtype_acute_5ht_shunt']['nsm_deconfounded_residual_covariance_pure_gap_shunt']
    assert dag_cov['ser4_GiO_gap_pairs']['pct_cov_unmasking_when_nsm_drops'] > 40.0
    assert dag_cov['ser4_GiO_gap_pairs']['z_2000perm'] > 6.0

    # 2. Drosophila Plitt Nov 2026 2-factor ER x EL 16-wedge 4-hour sleep across 3 brains
    v2 = data['validation_2_drosophila_plitt2026_2factor_16wedge_3brain_sleep']
    ep = v2['four_hour_sleep_endpoints_summary']
    assert ep['AllBrains_Unrealistic_ER0Hz_Ungated']['final_4h_map_erasure_frac'] == 0.0
    assert ep['Ungated_Sleep_SpontER_3p5Hz']['erasure_1h_frac'] > 0.85
    assert ep['FlyWire_v783_Female1_Full4Motif_Gate_3p5Hz']['final_4h_map_erasure_frac'] < 0.03
    assert ep['MaleCNS_v09_Male_Full4Motif_Gate_3p5Hz']['final_4h_map_erasure_frac'] < 0.03
    assert ep['BANC_v888_Female2_Full4Motif_Gate_3p5Hz']['final_4h_map_erasure_frac'] < 0.05

    # 3. Human MTG SEA-AD & Human M1 vs Mouse ABC WMB-10X 46-gene ortholog matrix
    v3 = data['validation_3_human_neocortex_vs_mouse_abc_46gene_ortholog_matrix']
    assert len(v3['genes_46_list']) == 46
    g9 = v3['global_ortholog_matrix_correlations']['9subclass_x_46genes_414entries']
    assert g9['Human_MTG_SEAAD_vs_Mouse_ABC_WMB10X']['pearson_r'] > 0.80
    assert g9['Human_M1_10x_vs_Mouse_ABC_WMB10X']['pearson_r'] > 0.74
    htr3a = v3['focal_biological_conservation_and_divergence_audit']['divergent_or_broken_genes_exact_profiles']['HTR3A']
    assert htr3a['mouse_abc_log2cpm']['VIP'] > 4.0
    assert htr3a['human_mtg_seaad_log2cpm']['VIP'] < 0.2

    # 4. Tamas (2021) & Larkum (2021) calibrated Mouse V1 Wake/NREM/REM phase surface
    v4 = data['validation_4_tamas_larkum_calibrated_mouse_v1_wake_nrem_rem_phase_surface']
    assert v4['biophysical_constants_reference']['Schulz_Larkum_2021_mV_per_2x_transfer_gain'] == 28.7
    assert v4['biophysical_constants_reference']['Larkum_apical_Ca2plus_plateau_threshold_mV'] == -36.0
    assert v4['biophysical_constants_reference']['Jahr_Stevens_1990_NMDA_Mg2plus_unblock_threshold_mV'] == -42.0
    for sc in ('L2/3_IT', 'L5_IT', 'L5_ET'):
        st_nrem = v4['five_state_millivolt_simulations_and_time_series'][sc]['NREM']
        assert st_nrem['peak_V_apical_mV'] < -42.0
        assert st_nrem['somatic_firing_rate_Hz'] > 10.0
