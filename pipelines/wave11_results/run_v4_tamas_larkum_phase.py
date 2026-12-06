import json, math, time
import numpy as np
import pandas as pd

t0 = time.time()

# ============================================================================
# 4A. LIVE MICRONS v1412 3D DENDRITIC SKELETON & PATCH-SEQ SUBCLASS CALIBRATION
# ============================================================================
nodes = pd.read_parquet('/var/tmp/microns_2p_lab/data/nodes_v_all.parquet', columns=['node_idx', 'cell_type', 'is_pr_1871'])
syn = pd.read_parquet('/var/tmp/microns_2p_lab/data/synapses_3d_all.parquet', columns=['v_idx', 'v_in_pr1871', 'v_comp', 'L_dend_um', 'r_local_dend_um', 'r_path_dend_um'])
m = syn[syn['v_in_pr1871'] & (syn['v_comp'] == 3)].merge(nodes, left_on='v_idx', right_on='node_idx')

SUB_CT_MAP = {
    'L2/3_IT': ['L2a', 'L2b', 'L2c', 'L3a', 'L3b'],
    'L5_IT': ['L5a', 'L5b'],
    'L5_ET': ['L5ET'],
}

PATCHSEQ_AND_GPCR = {
    'L2/3_IT': {
        'R_in_MOhm': 77.99, 'tau_m_ms': 12.21, 'ih_sag_ratio': 0.026,
        'microns_ptc_syn_per_cell': round(12027/554, 3), 'microns_dtc_syn_per_cell': round(10231/554, 3), 'Adora1_log2cpm': 4.7699, 'Sstr2_log2cpm': 0.9543, 'Kcnj6_GIRK2_log2cpm': 4.7434,
        'Gabbr_dimer_log2cpm': 5.3067, 'Chrm1_log2cpm': 6.5252, 'Hcn1_abc_log2cpm': 6.3570,
    },
    'L5_IT': {
        'R_in_MOhm': 220.89, 'tau_m_ms': 23.79, 'ih_sag_ratio': 0.096,
        'microns_ptc_syn_per_cell': round(1660/98, 3), 'microns_dtc_syn_per_cell': round(822/98, 3), 'Adora1_log2cpm': 6.5310, 'Sstr2_log2cpm': 6.6284, 'Kcnj6_GIRK2_log2cpm': 3.6206,
        'Gabbr_dimer_log2cpm': 5.0092, 'Chrm1_log2cpm': 6.0736, 'Hcn1_abc_log2cpm': 8.0596,
    },
    'L5_ET': {
        'R_in_MOhm': 121.49, 'tau_m_ms': 17.44, 'ih_sag_ratio': 0.178,
        'microns_ptc_syn_per_cell': round(2676/63, 3), 'microns_dtc_syn_per_cell': round(1296/63, 3), 'Adora1_log2cpm': 5.1452, 'Sstr2_log2cpm': 5.1105, 'Kcnj6_GIRK2_log2cpm': 3.6600,
        'Gabbr_dimer_log2cpm': 4.2699, 'Chrm1_log2cpm': 5.4508, 'Hcn1_abc_log2cpm': 10.2574,
    },
}

def axial_conductance_ns(r_trunk_um, L_apical_um, R_i_ohm_cm):
    return 1e5 * math.pi * (r_trunk_um ** 2) / (np.asarray(R_i_ohm_cm) * L_apical_um)

subclass_biophysics = {}
for sc, cts in SUB_CT_MAP.items():
    sdf = m[m['cell_type'].isin(cts)].dropna(subset=['L_dend_um', 'r_path_dend_um'])
    med_L = float(sdf['L_dend_um'].median())
    p90_L = float(sdf['L_dend_um'].quantile(0.90))
    p95_L = float(sdf['L_dend_um'].quantile(0.95))
    med_r_path = float(sdf['r_path_dend_um'].median())
    g_ax_100 = float(axial_conductance_ns(med_r_path, p95_L, 100.0))
    g_ax_125 = float(axial_conductance_ns(med_r_path, p95_L, 125.0))
    g_ax_150 = float(axial_conductance_ns(med_r_path, p95_L, 150.0))
    ps = PATCHSEQ_AND_GPCR[sc]
    g_soma_leak_ns = 1000.0 / ps['R_in_MOhm']
    subclass_biophysics[sc] = {
        'n_microns_proofread_neurons': int(sdf['v_idx'].nunique()),
        'n_3d_dendritic_synapses': int(len(sdf)),
        'median_synapse_path_um': round(med_L, 2),
        'p90_distal_path_um': round(p90_L, 2),
        'p95_apical_tuft_path_um': round(p95_L, 2),
        'median_trunk_path_radius_um': round(med_r_path, 4),
        'g_axial_nS_at_Ri_100_Ohm_cm': round(g_ax_100, 4),
        'g_axial_nS_at_Ri_125_Ohm_cm': round(g_ax_125, 4),
        'g_axial_nS_at_Ri_150_Ohm_cm': round(g_ax_150, 4),
        'R_axial_MOhm_at_Ri_125_Ohm_cm': round(1000.0 / g_ax_125, 2),
        'somatic_g_leak_nS_patchseq': round(g_soma_leak_ns, 4),
        'electrotonic_isolation_ratio_Raxial_over_Rin_Ri125': round((1000.0 / g_ax_125) / ps['R_in_MOhm'], 4),
        **ps,
    }

# ============================================================================
# 4B. VECTORIZED BIOPHYSICAL CABLE ODE (TAMAS 2021 + SCHULZ & LARKUM 2021)
# ============================================================================
E_LEAK, E_K_GIRK, E_CL_GABAA, E_IH, E_EXC, E_CA = -72.0, -90.0, -73.0, -38.0, 0.0, 45.0
V_TH_NMDA_MV, V_TH_CA_MV, V_TH_SOMA_MV, LARKUM_GAIN_MV = -42.0, -36.0, -50.0, 28.7

def ozsvar_tamas_cloud_vec(r_bouton_um, stc_rate_vec, rho_l1=0.022):
    v_b = (4.0 / 3.0) * math.pi * (np.asarray(r_bouton_um) ** 3)
    return 1.0 - np.exp(-np.maximum(0.0, rho_l1 * v_b * 0.82353 * np.asarray(stc_rate_vec)))

ozsvar_tamas_sweep = {
    f'r_bouton_{rb:.1f}um': {
        'r_bouton_um': rb,
        'single_bouton_cloud_vol_um3': round((4.0 / 3.0) * math.pi * (rb ** 3), 3),
        'nrem_apical_gabab_occupancy': round(float(ozsvar_tamas_cloud_vec(rb, 1.40)), 4),
        'wake_apical_gabab_occupancy': round(float(ozsvar_tamas_cloud_vec(rb, 0.22)), 4),
    } for rb in (1.0, 1.5, 2.0, 2.5, 3.0)
}

def run_vectorized_batch(subclass, mode_wave, ach, ne5ht, adeno, cmt, stc_drv, R_i=125.0, r_bouton=2.0, shunt_scale=1.0, duration_ms=1400.0, dt_ms=0.50, record_series=False):
    sb = subclass_biophysics[subclass]
    ach, ne5ht, adeno, cmt, stc_drv, R_i, r_bouton, shunt_scale = [
        np.broadcast_arrays(ach, ne5ht, adeno, cmt, stc_drv, R_i, r_bouton, shunt_scale)[k].astype(np.float64)
        for k in range(8)
    ]
    B_shape = ach.shape
    ach_f, ne5ht_f, adeno_f, cmt_f, stc_f, Ri_f, rb_f, sh_f = [x.ravel() for x in (ach, ne5ht, adeno, cmt, stc_drv, R_i, r_bouton, shunt_scale)]
    M = len(ach_f)

    g_ax = axial_conductance_ns(sb['median_trunk_path_radius_um'], sb['p95_apical_tuft_path_um'], Ri_f)
    g_som_base = sb['somatic_g_leak_nS_patchseq']
    g_api_base = 0.55 * g_som_base
    g_ih_api = 22.0 * sb['ih_sag_ratio']

    vip_in = 0.18 + 0.42 * ach_f + 1.15 * ne5ht_f + 1.35 * cmt_f
    r_vip = np.maximum(0.0, vip_in / (1.0 + 0.30 * adeno_f))
    sst_in = 0.55 + 0.68 * ach_f - 0.45 * ne5ht_f
    r_sst = np.maximum(0.0, sst_in / (1.0 + 2.35 * r_vip + 0.35 * adeno_f))
    r_pv_tonic = 0.35 + 0.55 * ne5ht_f + 1.75 * cmt_f + 0.25 * ach_f

    adora_sstr_eff = ((sb['Adora1_log2cpm'] / 6.0) * adeno_f + 0.45 * (sb['Sstr2_log2cpm'] / 6.0) * r_sst) * (sb['Kcnj6_GIRK2_log2cpm'] / 4.2)
    g_girk_api = sh_f * 11.5 * adora_sstr_eff
    f_stc = ozsvar_tamas_cloud_vec(rb_f, stc_f * sh_f)
    g_gabab_stc = sh_f * 13.0 * f_stc * (sb['Gabbr_dimer_log2cpm'] / 5.0)
    m1_cl = 1.0 - 0.34 * ach_f * (sb['Chrm1_log2cpm'] / 6.5)
    g_api_leak = g_api_base * m1_cl
    g_som_leak = g_som_base * (1.0 - 0.22 * ach_f * (sb['Chrm1_log2cpm'] / 6.5))

    ptc_scale = sb['microns_ptc_syn_per_cell'] / 16.939
    dtc_scale = sb['microns_dtc_syn_per_cell'] / 15.80
    g_gabaa_api = 8.5 * dtc_scale * 0.36609 * r_sst + 3.0 * ptc_scale * 0.23974 * r_pv_tonic
    g_gabaa_som_base = 14.5 * ptc_scale * 0.76026 * r_pv_tonic + 4.5 * dtc_scale * 0.62347 * r_sst
    gabab_norm = (g_girk_api + g_gabab_stc) / 10.0

    C_som = g_som_base * sb['tau_m_ms']
    C_api = max(35.0, 0.45 * C_som)
    steps = int(round(duration_ms / dt_ms))

    v_som = np.full(M, -70.0, dtype=np.float64)
    v_api = np.full(M, -68.0, dtype=np.float64)
    ca_gate = np.zeros(M, dtype=np.float64)
    refrac = np.zeros(M, dtype=np.float64)
    n_nmda = np.zeros(M, dtype=np.int32)
    n_ca = np.zeros(M, dtype=np.int32)
    n_spk = np.zeros(M, dtype=np.int32)
    peak_vapi = np.full(M, -90.0, dtype=np.float64)
    peak_vsom = np.full(M, -90.0, dtype=np.float64)
    plast_int = np.zeros(M, dtype=np.float64)
    bap_factor = 4.2 * (g_ax / (g_ax + g_api_leak + g_girk_api + g_gabab_stc + 4.0))

    ts_t, ts_vsom, ts_vapi, ts_ca, ts_lg = [], [], [], [], []
    rec_every = int(round(20.0 / dt_ms))

    for st in range(steps):
        t_ms = st * dt_ms
        if mode_wave == 'Wake':
            w = 0.5 * (1.0 + math.sin(2.0 * math.pi * t_ms / 250.0)) ** 2
            ge_s, ge_a, gpv_f = (1.35 * g_som_base) * w, 11.5 * w, 3.5 * w
        elif mode_wave == 'NREM':
            w = max(0.0, math.sin(2.0 * math.pi * t_ms / 500.0)) ** 2
            ge_s, ge_a, gpv_f = (1.85 * g_som_base) * w, 11.8 * w, 2.2 * w
        else:
            w = max(0.0, math.sin(2.0 * math.pi * t_ms / 142.8)) ** 2
            ge_s, ge_a, gpv_f = (1.15 * g_som_base) * (0.35 + 0.65 * w), 13.8 * w, 1.8 * w

        b_nmda = 1.0 / (1.0 + (1.0 / 3.57) * np.exp(-0.062 * v_api))
        g_nmda = 0.65 * ge_a * b_nmda
        ca_inf = 1.0 / (1.0 + np.exp(-(v_api - V_TH_CA_MV) / 2.5))
        ca_gate += (dt_ms / 18.0) * (-ca_gate + ca_inf)
        g_ca = 5.8 * ca_gate

        lg = np.clip(2.0 ** ((v_api + 70.0 - 8.5 * gabab_norm) / LARKUM_GAIN_MV), 0.15, 3.2)

        I_api = (
            -g_api_leak * (v_api - E_LEAK)
            - g_ih_api * (v_api - E_IH)
            - (g_girk_api + g_gabab_stc) * (v_api - E_K_GIRK)
            - g_gabaa_api * (v_api - E_CL_GABAA)
            - (ge_a + g_nmda) * (v_api - E_EXC)
            - g_ca * (v_api - E_CA)
            + g_ax * (v_som - v_api)
        )
        I_som = (
            -g_som_leak * (v_som - E_LEAK)
            - 0.35 * g_ih_api * (v_som - E_IH)
            - (g_gabaa_som_base + gpv_f) * (v_som - E_CL_GABAA)
            - ge_s * (v_som - E_EXC)
            + g_ax * lg * (v_api - v_som)
        )

        v_api = np.clip(v_api + (dt_ms / C_api) * I_api, -92.0, 20.0)
        in_ref = refrac > 0.0
        refrac[in_ref] -= dt_ms
        v_som[in_ref] = -64.0
        act = ~in_ref
        v_som[act] = np.clip(v_som[act] + (dt_ms / C_som) * I_som[act], -92.0, 10.0)
        spiked = act & (v_som >= V_TH_SOMA_MV)
        if spiked.any():
            n_spk[spiked] += 1
            peak_vsom[spiked] = np.maximum(peak_vsom[spiked], -45.0)
            refrac[spiked] = 3.5
            v_api[spiked] = np.minimum(20.0, v_api[spiked] + bap_factor[spiked])

        peak_vapi = np.maximum(peak_vapi, v_api)
        peak_vsom = np.maximum(peak_vsom, v_som)
        n_nmda += (v_api >= V_TH_NMDA_MV)
        n_ca += (v_api >= V_TH_CA_MV)
        plast_int += dt_ms * ca_gate * b_nmda

        if record_series and (st % rec_every == 0):
            ts_t.append(round(t_ms, 1))
            ts_vsom.append(v_som.copy())
            ts_vapi.append(v_api.copy())
            ts_ca.append(ca_gate.copy())
            ts_lg.append(lg.copy())

    out = {
        'peak_V_apical_mV': peak_vapi.reshape(B_shape),
        'peak_V_soma_mV': peak_vsom.reshape(B_shape),
        'somatic_firing_rate_Hz': (n_spk / (duration_ms / 1000.0)).reshape(B_shape),
        'frac_NMDA': (n_nmda / float(steps)).reshape(B_shape),
        'frac_Ca': (n_ca / float(steps)).reshape(B_shape),
        'plast_int': (plast_int / (duration_ms / 1000.0)).reshape(B_shape),
        'r_vip': r_vip.reshape(B_shape),
        'r_sst': r_sst.reshape(B_shape),
        'g_girk': g_girk_api.reshape(B_shape),
        'g_stc': g_gabab_stc.reshape(B_shape),
        'g_ih': g_ih_api,
        'g_ax': g_ax.reshape(B_shape),
    }
    if record_series:
        out['ts'] = (ts_t, np.array(ts_vsom), np.array(ts_vapi), np.array(ts_ca), np.array(ts_lg))
    return out

# 4C. Five States Across L2/3_IT, L5_IT, L5_ET
STATE_PARAMS = {
    'Wake': ('Wake', 0.85, 0.85, 0.10, 0.0, 0.22),
    'NREM': ('NREM', 0.08, 0.05, 1.00, 0.0, 1.40),
    'NREM_NoWirelessShunt_Ablation': ('NREM', 0.08, 0.05, 0.00, 0.0, 0.05),
    'REM_Pure_ACh': ('REM', 0.95, 0.00, 0.15, 0.0, 0.20),
    'REM_ACh_plus_CMT_VIP_PV': ('REM', 0.95, 0.00, 0.15, 1.00, 0.15),
}

state_time_series = {sc: {} for sc in SUB_CT_MAP}
for sc in SUB_CT_MAP:
    for st_nm, (mw, ach, ne, ad, cm, stc) in STATE_PARAMS.items():
        r = run_vectorized_batch(sc, mw, ach, ne, ad, cm, stc, R_i=125.0, r_bouton=2.0, duration_ms=1600.0, dt_ms=0.50, record_series=True)
        t_arr, vs_arr, va_arr, ca_arr, lg_arr = r['ts']
        state_time_series[sc][st_nm] = {
            'peak_V_apical_mV': round(float(r['peak_V_apical_mV']), 3),
            'peak_V_soma_mV': round(float(r['peak_V_soma_mV']), 3),
            'somatic_firing_rate_Hz': round(float(r['somatic_firing_rate_Hz']), 3),
            'frac_time_apical_above_NMDA_minus42mV': round(float(r['frac_NMDA']), 4),
            'frac_time_apical_above_Ca_minus36mV': round(float(r['frac_Ca']), 4),
            'apical_plasticity_ca_nmda_integral': round(float(r['plast_int']), 5),
            'r_vip': round(float(r['r_vip']), 4),
            'r_sst': round(float(r['r_sst']), 4),
            'g_girk_apical_nS': round(float(r['g_girk']), 4),
            'g_gabab_stc_cloud_nS': round(float(r['g_stc']), 4),
            'g_ih_apical_nS': round(float(r['g_ih']), 4),
            'g_axial_nS': round(float(r['g_ax']), 4),
            'time_series_20ms': {
                't_ms': t_arr,
                'V_soma_mV': [round(float(x[0]), 3) for x in vs_arr],
                'V_apical_mV': [round(float(x[0]), 3) for x in va_arr],
                'Ca_plateau_gate': [round(float(x[0]), 4) for x in ca_arr],
                'Schulz_Larkum_transfer_gain': [round(float(x[0]), 4) for x in lg_arr],
            }
        }

# 4D. Vectorized NREM R_i (100-150 Ohm*cm) x Shunt Scale (0.0-1.8) Phase Surface
ri_grid = np.array([100.0, 112.5, 125.0, 137.5, 150.0])
sh_grid = np.round(0.15 * np.arange(13), 3)
RI_M, SH_M = np.meshgrid(ri_grid, sh_grid, indexing='ij')  # (5, 13)
nrem_phase_surface = {}
for sc in SUB_CT_MAP:
    r = run_vectorized_batch(sc, 'NREM', 0.08, 0.05, 1.00, 0.0, 1.40, R_i=RI_M, r_bouton=2.0, shunt_scale=SH_M, duration_ms=1000.0, dt_ms=0.50)
    crit_map = {}
    for i, ri_v in enumerate(ri_grid):
        ok_idx = np.where((r['peak_V_apical_mV'][i] < V_TH_NMDA_MV) & (r['somatic_firing_rate_Hz'][i] >= 2.0))[0]
        crit_map[f'Ri_{ri_v:.1f}_Ohm_cm'] = float(sh_grid[ok_idx[0]]) if len(ok_idx) > 0 else None
    nrem_phase_surface[sc] = {
        'Ri_Ohm_cm_axis': ri_grid.tolist(),
        'wireless_shunt_scale_axis': sh_grid.tolist(),
        'critical_shunt_scale_for_NMDA_write_protection': crit_map,
        'peak_V_apical_mV_grid': np.round(r['peak_V_apical_mV'], 3).tolist(),
        'somatic_replay_Hz_grid': np.round(r['somatic_firing_rate_Hz'], 3).tolist(),
        'apical_Ca_suprathreshold_frac_grid': np.round(r['frac_Ca'], 4).tolist(),
    }

# Also sweep Ozsvar & Tamas r_bouton (1.5, 2.0, 2.5 um) in NREM across L2/3_IT, L5_IT, L5_ET:
rb_axis = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
r_bouton_subclass_nrem = {}
for sc in SUB_CT_MAP:
    rb_res = run_vectorized_batch(sc, 'NREM', 0.08, 0.05, 1.00, 0.0, 1.40, R_i=125.0, r_bouton=rb_axis, shunt_scale=1.0, duration_ms=1000.0, dt_ms=0.50)
    r_bouton_subclass_nrem[sc] = {
        'r_bouton_um_axis': rb_axis.tolist(),
        'peak_V_apical_mV': np.round(rb_res['peak_V_apical_mV'], 3).tolist(),
        'somatic_replay_Hz': np.round(rb_res['somatic_firing_rate_Hz'], 3).tolist(),
        'g_gabab_stc_cloud_nS': np.round(rb_res['g_stc'], 4).tolist(),
    }

# 4E. Vectorized 2D Neuromodulatory Phase Surface: ACh [0..1] x CMT->(VIP+PV) [0..1]
ach_axis = np.round(0.1 * np.arange(11), 2)
cmt_axis = np.round(0.1 * np.arange(11), 2)
ACH_M, CMT_M = np.meshgrid(ach_axis, cmt_axis, indexing='ij')  # (11, 11)
AD_M = np.maximum(0.10, 1.0 - 0.85 * ACH_M)
STC_M = 1.35 * (1.0 - 0.85 * ACH_M)
rem_wake_nrem_phase_2d = {}
for sc in SUB_CT_MAP:
    r = run_vectorized_batch(sc, 'REM', ACH_M, 0.0, AD_M, CMT_M, STC_M, R_i=125.0, r_bouton=2.0, duration_ms=1000.0, dt_ms=0.50)
    decouple = ((r['peak_V_apical_mV'] >= V_TH_CA_MV) & (r['somatic_firing_rate_Hz'] <= 1.2)).astype(int)
    rem_wake_nrem_phase_2d[sc] = {
        'ach_axis': ach_axis.tolist(),
        'cmt_to_vip_pv_axis': cmt_axis.tolist(),
        'peak_V_apical_mV_surface': np.round(r['peak_V_apical_mV'], 3).tolist(),
        'somatic_firing_rate_Hz_surface': np.round(r['somatic_firing_rate_Hz'], 3).tolist(),
        'somato_dendritic_REM_decoupling_zone_binary': decouple.tolist(),
        'n_grid_points_in_REM_decoupling_zone_of_121': int(decouple.sum()),
    }

out_v4 = {
    'biophysical_constants_reference': {
        'R_i_range_Ohm_cm': [100.0, 125.0, 150.0],
        'Schulz_Larkum_2021_mV_per_2x_transfer_gain': LARKUM_GAIN_MV,
        'Larkum_apical_Ca2plus_plateau_threshold_mV': V_TH_CA_MV,
        'Jahr_Stevens_1990_NMDA_Mg2plus_unblock_threshold_mV': V_TH_NMDA_MV,
        'Somatic_spike_threshold_mV': V_TH_SOMA_MV,
        'Ozsvar_Tamas_2021_single_bouton_NGFC_cloud_sweep': ozsvar_tamas_sweep,
        'Ozsvar_Tamas_r_bouton_by_subclass_in_NREM': r_bouton_subclass_nrem,
    },
    'microns_v1412_3d_skeleton_and_patchseq_subclass_calibration': subclass_biophysics,
    'five_state_millivolt_simulations_and_time_series': state_time_series,
    'nrem_Ri_x_shunt_write_protection_phase_surface': nrem_phase_surface,
    'ach_x_cmt_somato_dendritic_decoupling_phase_surface': rem_wake_nrem_phase_2d,
}

with open('/var/tmp/paper1_wave11/v4_tamas_larkum.json', 'w') as f:
    json.dump(out_v4, f, indent=2)

print('V4 VECTORIZED DONE in', round(time.time() - t0, 2), 's', flush=True)
for sc in SUB_CT_MAP:
    print('=== SUBCLASS:', sc, '===')
    print('  Cable:', {k: subclass_biophysics[sc][k] for k in ('n_microns_proofread_neurons','p95_apical_tuft_path_um','median_trunk_path_radius_um','R_axial_MOhm_at_Ri_125_Ohm_cm','R_in_MOhm','electrotonic_isolation_ratio_Raxial_over_Rin_Ri125','ih_sag_ratio')})
    print('  NREM crit shunt:', nrem_phase_surface[sc]['critical_shunt_scale_for_NMDA_write_protection'])
    print('  REM decoupling points / 121:', rem_wake_nrem_phase_2d[sc]['n_grid_points_in_REM_decoupling_zone_of_121'])
    for st_nm in STATE_PARAMS:
        d = {k: v for k, v in state_time_series[sc][st_nm].items() if k != 'time_series_20ms'}
        print(f'  [{st_nm}] ->', d)
