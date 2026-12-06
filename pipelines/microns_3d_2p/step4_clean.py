import os, time, json, math, ctypes, pickle
import numpy as np, pandas as pd
from scipy import stats
import numpy as _np
def multipletests(pvals, method="fdr_bh"):
    p = _np.asarray(pvals, dtype=_np.float64)
    n = len(p)
    if n == 0:
        return None, p, None, None
    order = _np.argsort(p)
    ranked = p[order] * n / _np.arange(1, n + 1)
    q_ord = _np.minimum.accumulate(ranked[::-1])[::-1]
    q_ord = _np.clip(q_ord, 0.0, 1.0)
    q = _np.empty_like(p)
    q[order] = q_ord
    return q < 0.05, q, None, None


DATA_DIR = '/var/tmp/microns_2p_lab/data'
LIB_PATH = '/var/tmp/microns_2p_lab/libperm.so'

lib = ctypes.CDLL(LIB_PATH)
lib.stratified_perm_corr.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_double),
]
lib.qap_node_perm_pairs.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_double),
]

def demean_by_strata(M, s_int, counts):
    # M is (n,) or (n, k)
    if M.ndim == 1:
        means = np.bincount(s_int, weights=M, minlength=len(counts)) / counts
        return M - means[s_int]
    out = np.empty_like(M, dtype=np.float64)
    for j in range(M.shape[1]):
        means = np.bincount(s_int, weights=M[:, j], minlength=len(counts)) / counts
        out[:, j] = M[:, j] - means[s_int]
    return out

def run_freedman_lane_perm(x, y, Z_df, strata_raw, n_perm=10000, seed=20261205, use_ranks=False):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if use_ranks:
        x = stats.rankdata(x)
        y = stats.rankdata(y)
        Z_mat = np.column_stack([stats.rankdata(Z_df[c].values) if Z_df[c].nunique() > 2 else Z_df[c].values.astype(np.float64) for c in Z_df.columns])
    else:
        Z_mat = Z_df.values.astype(np.float64)
    uniq_s, s_int = np.unique(strata_raw, return_inverse=True)
    s_int = s_int.astype(np.int32)
    n_strata = int(len(uniq_s))
    counts = np.maximum(np.bincount(s_int, minlength=n_strata), 1).astype(np.float64)
    n = len(x)

    xt = demean_by_strata(x, s_int, counts)
    yt = demean_by_strata(y, s_int, counts)
    Zt = demean_by_strata(Z_mat, s_int, counts)

    Q, R_qr = np.linalg.qr(Zt, mode='reduced')
    keep_q = np.abs(np.diag(R_qr)) > 1e-10
    Q = Q[:, keep_q]
    xr = np.ascontiguousarray(xt - Q @ (Q.T @ xt), dtype=np.float64)
    yr = np.ascontiguousarray(yt - Q @ (Q.T @ yt), dtype=np.float64)

    out = np.zeros(5, dtype=np.float64)
    lib.stratified_perm_corr(
        xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s_int.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(n),
        ctypes.c_int32(n_strata),
        ctypes.c_int32(n_perm),
        ctypes.c_uint64(seed),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    sxx = float(np.dot(xr, xr))
    syy = float(np.dot(yr, yr))
    if sxx > 1e-15 and syy > 1e-15:
        beta = float(np.dot(xr, yr)) / sxx
        e = yr - beta * xr
        h = np.clip((xr * xr) / sxx + np.sum(Q * Q, axis=1) + (1.0 / counts[s_int]), 0.0, 0.99)
        se_hc3 = math.sqrt(float(np.sum((xr * e / (1.0 - h)) ** 2))) / sxx
        t_hc3 = beta / max(se_hc3, 1e-15)
        df_res = max(n - n_strata - Q.shape[1] - 1, 1)
        p_hc3 = float(2.0 * stats.t.sf(abs(t_hc3), df=df_res))
    else:
        t_hc3, p_hc3 = 0.0, 1.0
    return {
        'n': int(n),
        'r_part': float(out[0]),
        'null_sd': float(out[2]),
        'p_perm_2s': float(out[3]),
        'p_perm_left': float(out[4]),
        't_hc3': t_hc3,
        'p_hc3': p_hc3,
    }

def build_single_confounders(sub, include_rate=True):
    cols = {}
    cols['y_z'] = (sub['y'].values - sub['y'].mean()) / max(sub['y'].std(), 1.0)
    cols['y_z2'] = cols['y_z'] ** 2
    cols['r_col'] = (sub['r_col_horiz_um'].values - sub['r_col_horiz_um'].mean()) / max(sub['r_col_horiz_um'].std(), 1.0)
    cols['r_col2'] = cols['r_col'] ** 2
    cols['log_exc_w'] = np.log1p(sub['exc_w_syn'].fillna(0.0).values)
    cols['log_ptc_w'] = np.log1p(sub['ptc_w_syn'].fillna(0.0).values)
    cols['log_dtc_w'] = np.log1p(sub['dtc_w_syn'].fillna(0.0).values)
    cols['exc_k'] = sub['exc_k_syn'].fillna(0.0).values
    cols['ptc_k'] = sub['ptc_k_syn'].fillna(0.0).values
    cols['dtc_k'] = sub['dtc_k_syn'].fillna(0.0).values
    cols['ptc_frac_w'] = sub['ptc_frac_w'].fillna(sub['ptc_frac_w'].median() if sub['ptc_frac_w'].notna().any() else 0.5).values
    cols['d_ptc'] = sub['ptc_mean_d_soma'].fillna(sub['ptc_mean_d_soma'].median() if sub['ptc_mean_d_soma'].notna().any() else 100.0).values
    cols['d_exc'] = sub['exc_mean_d_soma'].fillna(sub['exc_mean_d_soma'].median() if sub['exc_mean_d_soma'].notna().any() else 150.0).values
    cols['is_v1'] = (sub['brain_area'].fillna('V1').astype(str).isin(['V1', 'VISp'])).astype(np.float64).values
    if include_rate and 'mean_rate_30hz' in sub.columns:
        cols['log_rate'] = np.log1p(np.maximum(sub['mean_rate_30hz'].fillna(0.0).values, 0.0))
    return pd.DataFrame(cols, index=sub.index)

def run_single_neuron_battery(df, cohort_label, min_oracle=-1.0, v1_only=False):
    work = df.copy()
    if v1_only:
        ba = work['ding_brain_area'].fillna(work['brain_area']).fillna('V1').astype(str)
        work = work[ba.isin(['V1', 'VISp'])].copy()
    if min_oracle > 0.0:
        work = work[work['oracle_emp_30hz'].fillna(-1.0) >= min_oracle].copy()

    predictors = [
        ('ptc_sd_tau_all_cal', 'SD(tau_PTC->v) [pooled, k>=3]'),
        ('ptc_ms2_sd_cal', 'SD_within(tau_PTC->v) [k>=2]'),
        ('ptc_ms3_sd_cal', 'SD_within(tau_PTC->v) [k>=3, 106us clamp]'),
        ('med_dT_ptc_cal', 'med dT_cal(u->PTC->v)'),
        ('med_dT_ptc_myel', 'med dT_myel(u->PTC->v)'),
        ('sd_dT_ptc_cal', 'SD(dT_cal) across FFI triangles'),
        ('frac_tight_ptc_myel', 'Frac tight PTC FFI (0.8-2.0 ms)'),
        ('med_dT_dtc_minus_ptc_myel', 'dT(DTC) - dT(PTC) gap'),
        ('ptc_frac_w', '[STATIC CTRL] PTC/(PTC+DTC) weight ratio'),
    ]
    outcomes = [
        ('onset_tsi_clip', 'Onset Transience (Clip 0.1-0.6s TSI)', True),
        ('onset_tsi_scenecut', 'Onset Transience (Scene-Cut TSI)', True),
        ('temp_sharpness_hf', 'Temporal Sharpness (HF diff/SD)', True),
        ('lifetime_sparseness', 'Lifetime Sparseness (30 Hz)', True),
        ('acf_tau50_ms', 'Response Window ACF tau_50 (ms)', True),
        ('osi_iv', 'In-Vivo Monet OSI (Ding 2025)', True),
        ('gosi_iv', 'In-Vivo Monet gOSI (Ding 2025)', True),
        ('OSI', 'Digital-Twin OSI (v2)', True),
        ('DSI', 'Digital-Twin DSI (v2)', True),
        ('gOSI', 'Digital-Twin gOSI (v2)', True),
        ('gDSI', 'Digital-Twin gDSI (v2)', True),
        ('oracle_emp_30hz', 'Live 2p Oracle Reliability (30 Hz)', False),
        ('cc_max', 'Ceiling Reliability cc_max', False),
    ]

    rows = []
    seed_ctr = 1000
    for pcol, plbl in predictors:
        for ycol, ylbl, inc_rate in outcomes:
            if pcol not in work.columns or ycol not in work.columns:
                continue
            m = work[pcol].notna() & np.isfinite(work[pcol]) & work[ycol].notna() & np.isfinite(work[ycol])
            sub = work[m].copy()
            if len(sub) < 35:
                continue
            r_raw, p_raw = stats.pearsonr(sub[pcol].values, sub[ycol].values)
            rho_raw, _ = stats.spearmanr(sub[pcol].values, sub[ycol].values)
            Z_df = build_single_confounders(sub, include_rate=inc_rate)
            if pcol == 'ptc_frac_w' and 'ptc_frac_w' in Z_df.columns:
                Z_df = Z_df.drop(columns=['ptc_frac_w', 'log_ptc_w', 'ptc_k'])
            strata = (sub['layer'].astype(str) + '_' + sub['use_session'].fillna(0).astype(int).astype(str) + '_' + sub['use_scan_idx'].fillna(0).astype(int).astype(str)).values
            seed_ctr += 1
            fl_lin = run_freedman_lane_perm(sub[pcol].values, sub[ycol].values, Z_df, strata, n_perm=10000, seed=seed_ctr, use_ranks=False)
            fl_rnk = run_freedman_lane_perm(sub[pcol].values, sub[ycol].values, Z_df, strata, n_perm=10000, seed=seed_ctr+50000, use_ranks=True)
            rows.append({
                'cohort': cohort_label,
                'predictor': pcol,
                'predictor_lbl': plbl,
                'outcome': ycol,
                'outcome_lbl': ylbl,
                'n': fl_lin['n'],
                'r_raw': float(r_raw),
                'rho_raw': float(rho_raw),
                'r_part': fl_lin['r_part'],
                'p_perm_lin': fl_lin['p_perm_2s'],
                'p_hc3': fl_lin['p_hc3'],
                'rho_part': fl_rnk['r_part'],
                'p_perm_rnk': fl_rnk['p_perm_2s'],
            })
    res_df = pd.DataFrame(rows)
    if len(res_df) > 0:
        # Apply Benjamini-Hochberg FDR across ALL 3D delay tests (excluding static control row from diluting or separately)
        m_3d = res_df['predictor'] != 'ptc_frac_w'
        res_df['q_fdr_lin'] = np.nan
        res_df['q_fdr_rnk'] = np.nan
        if m_3d.any():
            res_df.loc[m_3d, 'q_fdr_lin'] = multipletests(res_df.loc[m_3d, 'p_perm_lin'].values, method='fdr_bh')[1]
            res_df.loc[m_3d, 'q_fdr_rnk'] = multipletests(res_df.loc[m_3d, 'p_perm_rnk'].values, method='fdr_bh')[1]
        if (~m_3d).any():
            res_df.loc[~m_3d, 'q_fdr_lin'] = multipletests(res_df.loc[~m_3d, 'p_perm_lin'].values, method='fdr_bh')[1]
            res_df.loc[~m_3d, 'q_fdr_rnk'] = multipletests(res_df.loc[~m_3d, 'p_perm_rnk'].values, method='fdr_bh')[1]
    return res_df

def run_pairwise_noise_signal_battery(df_m, edges_df, tri_df, scan_vecs, scope_label):
    t0 = time.time()
    # KeepEXC neurons with valid live 2p scan/unit_id and manual/Ding coregistration
    valid = df_m[df_m['coreg_tier'].isin(['ding_2025', 'manual_v4']) & df_m['use_unit_id'].notna() & df_m['oracle_emp_30hz'].notna()].copy()
    valid['sess_i'] = valid['use_session'].astype(int)
    valid['scan_i'] = valid['use_scan_idx'].astype(int)
    valid['uid_i'] = valid['use_unit_id'].astype(int)

    # Map each node_idx -> (scan_key, local_vec_col_idx) and build dense per-scan correlation matrices for QAP!
    scan_keys = sorted(list({(r.sess_i, r.scan_i) for r in valid.itertuples() if (r.sess_i, r.scan_i) in scan_vecs}))
    node_to_scan_loc = {}
    scan_nodes_list = []
    scan_corr_267 = []
    scan_corr_mod = []
    scan_sig_30 = []
    scan_offsets = []
    scan_sizes = []
    node_layer_strata = []

    layer_map_int = {'1': 0, '2': 1, '3': 1, '2/3': 1, 'L2/3': 1, '4': 2, 'L4': 2, '5': 3, 'L5': 3, '6': 4, 'L6': 4}
    cur_off = 0
    for s_idx, skey in enumerate(scan_keys):
        sv = scan_vecs[skey]
        uid_map = {int(u): idx for idx, u in enumerate(sv['unit_ids'])}
        sub_v = valid[(valid['sess_i'] == skey[0]) & (valid['scan_i'] == skey[1])].copy()
        sub_v = sub_v[sub_v['uid_i'].isin(uid_map)].reset_index(drop=True)
        if len(sub_v) < 10:
            scan_offsets.append(cur_off)
            scan_sizes.append(0)
            continue
        vcols = np.array([uid_map[int(u)] for u in sub_v['uid_i'].values], dtype=np.int32)
        Zsig = sv['Z_sig_30hz'][:, vcols]
        Zn267 = sv['Z_noise_267ms'][:, vcols]
        Znmod = sv['Z_noise_267ms_mod_resid'][:, vcols]
        Csig = (Zsig.T @ Zsig).astype(np.float64)
        Cn267 = (Zn267.T @ Zn267).astype(np.float64)
        Cnmod = (Znmod.T @ Znmod).astype(np.float64)
        # Also compute r_noise_267ms residualized wrt [1, r_sig, r_sig^2] inside this scan for QAP!
        sz = len(sub_v)
        iu, ju = np.triu_indices(sz, k=1)
        xs = Csig[iu, ju]
        yn = Cn267[iu, ju]
        X_s = np.column_stack([np.ones(len(xs)), xs, xs*xs])
        beta_s, _, _, _ = np.linalg.lstsq(X_s, yn, rcond=None)
        Cn_res = Cn267 - (beta_s[0] + beta_s[1]*Csig + beta_s[2]*(Csig*Csig))
        np.fill_diagonal(Cn_res, 0.0)

        for loc_i, r in enumerate(sub_v.itertuples()):
            node_to_scan_loc[int(r.node_idx)] = (s_idx, loc_i, skey, uid_map[int(r.uid_i)])
            node_layer_strata.append(layer_map_int.get(str(r.layer), 5))
        scan_offsets.append(cur_off)
        scan_sizes.append(sz)
        scan_corr_267.append(Cn_res.ravel())
        scan_corr_mod.append(Cnmod.ravel())
        scan_sig_30.append(Csig)
        cur_off += sz * sz

    flat_c267 = np.concatenate(scan_corr_267) if scan_corr_267 else np.zeros(1)
    flat_cmod = np.concatenate(scan_corr_mod) if scan_corr_mod else np.zeros(1)
    scan_offsets_arr = np.array(scan_offsets, dtype=np.int32)
    scan_sizes_arr = np.array(scan_sizes, dtype=np.int32)
    node_strata_arr = np.array(node_layer_strata, dtype=np.int32)

    node_info = valid.set_index('node_idx')[['x', 'y', 'z', 'layer', 'field', 'pref_ori', 'oracle_emp_30hz', 'ptc_sd_tau_all_cal', 'ptc_ms2_sd_cal']].to_dict('index')

    # =========================================================================
    # DESIGN 2A: DIRECT CONNECTED EXC -> EXC PAIRS (u -> v) IN SAME SCAN
    # =========================================================================
    ptc_tri = tri_df[tri_df['w_mtype'] == 'PTC']
    dtc_tri = tri_df[tri_df['w_mtype'] == 'DTC']
    tri_uv_ptc = ptc_tri.groupby(['u', 'v']).agg(
        n_ptc_tri=('dT_cal', 'count'),
        w_disyn_ptc=('sz_wv', lambda s: float(np.sum(s.values))),
        med_dT_ptc_cal=('dT_cal', 'median'),
        med_dT_ptc_myel=('dT_myel', 'median'),
        min_dT_ptc_cal=('dT_cal', 'min'),
        sd_dT_ptc_cal=('dT_cal', lambda s: float(np.std(s.values, ddof=1)) if len(s) >= 2 else np.nan),
        frac_tight_13_20_cal=('dT_cal', lambda s: float(((s.values >= 1.3) & (s.values <= 2.0)).mean())),
        frac_tight_10_20_myel=('dT_myel', lambda s: float(((s.values >= 1.0) & (s.values <= 2.0)).mean())),
    )
    tri_uv_dtc = dtc_tri.groupby(['u', 'v']).agg(
        n_dtc_tri=('dT_cal', 'count'),
        w_disyn_dtc=('sz_wv', 'sum'),
        med_dT_dtc_cal=('dT_cal', 'median'),
    )

    exc_edges = edges_df[(edges_df['u_sclass'] == 'EXC') & (edges_df['v_sclass'] == 'EXC')].copy()
    p2a_rows = []
    for r in exc_edges.itertuples(index=False):
        u, v = int(r.u_idx), int(r.v_idx)
        if u not in node_to_scan_loc or v not in node_to_scan_loc:
            continue
        su, lu, sk_u, col_u = node_to_scan_loc[u]
        sv_i, lv, sk_v, col_v = node_to_scan_loc[v]
        if su != sv_i:
            continue
        nu, nv = node_info[u], node_info[v]
        d_horiz = math.hypot(nu['x'] - nv['x'], nu['z'] - nv['z'])
        if d_horiz < 20.0: # prevent 2p optical crosstalk <20 um
            continue
        d_3d = math.sqrt((nu['x']-nv['x'])**2 + (nu['y']-nv['y'])**2 + (nu['z']-nv['z'])**2)
        svec = scan_vecs[sk_u]
        rsig = float( np.dot(svec['Z_sig_30hz'][:, col_u], svec['Z_sig_30hz'][:, col_v]) )
        rn30 = float( np.dot(svec['Z_noise_30hz'][:, col_u], svec['Z_noise_30hz'][:, col_v]) )
        rn267 = float( np.dot(svec['Z_noise_267ms'][:, col_u], svec['Z_noise_267ms'][:, col_v]) )
        rn1s = float( np.dot(svec['Z_noise_1s'][:, col_u], svec['Z_noise_1s'][:, col_v]) )
        rnmod = float( np.dot(svec['Z_noise_267ms_mod_resid'][:, col_u], svec['Z_noise_267ms_mod_resid'][:, col_v]) )
        dori = abs(nu['pref_ori'] - nv['pref_ori']) if (np.isfinite(nu['pref_ori']) and np.isfinite(nv['pref_ori'])) else np.nan
        if np.isfinite(dori) and dori > 90.0:
            dori = 180.0 - dori # orientation is mod 180 (or radians: check scale!)
        p2a_rows.append({
            'u': u, 'v': v, 'scan_id_int': su, 'lu': lu, 'lv': lv,
            'tot_size_uv': int(r.tot_size), 'k_uv': int(r.k_syn), 'tau_uv_cal': float(r.tau_cal),
            'd_3d': d_3d, 'd_horiz': d_horiz, 'abs_dy': abs(nu['y'] - nv['y']),
            'same_field': float(nu['field'] == nv['field']),
            'layer_pair': f"{nu['layer']}_{nv['layer']}",
            'prod_oracle': float(max(nu['oracle_emp_30hz'], 0.0) * max(nv['oracle_emp_30hz'], 0.0)),
            'r_sig_30hz': rsig, 'r_noise_30hz': rn30, 'r_noise_267ms': rn267, 'r_noise_1s': rn1s, 'r_noise_mod_resid': rnmod,
            'v_ptc_sd_tau': nu.get('ptc_sd_tau_all_cal', np.nan) if False else nv.get('ptc_sd_tau_all_cal', np.nan),
        })
    df_p2a = pd.DataFrame(p2a_rows)
    if len(df_p2a) > 0:
        df_p2a = df_p2a.join(tri_uv_ptc, on=['u', 'v'], how='left').join(tri_uv_dtc, on=['u', 'v'], how='left')
        df_p2a['n_ptc_tri'] = df_p2a['n_ptc_tri'].fillna(0.0)
        df_p2a['w_disyn_ptc'] = df_p2a['w_disyn_ptc'].fillna(0.0)
        df_p2a['n_dtc_tri'] = df_p2a['n_dtc_tri'].fillna(0.0)
        df_p2a['w_disyn_dtc'] = df_p2a['w_disyn_dtc'].fillna(0.0)
        df_p2a['has_ptc_ffi'] = (df_p2a['n_ptc_tri'] > 0).astype(np.float64)
        df_p2a['tight_ptc_13_20_any'] = ((df_p2a['n_ptc_tri'] > 0) & (df_p2a['frac_tight_13_20_cal'].fillna(0.0) > 0)).astype(np.float64)

    # =========================================================================
    # DESIGN 2B: SHARED-INPUT CO-TARGETED PYRAMIDAL PAIRS (v1, v2) IN SAME SCAN
    # Renart et al. (Science 2010) Feedforward Cancellation Quartet:
    # Common EXC driver u -> {v1, v2} AND Common PTC basket w -> {v1, v2} with u -> w!
    # =========================================================================
    # Build incoming EXC and PTC maps restricted to valid 2p EXC targets per scan!
    exc_in_by_u = {}
    for r in edges_df[(edges_df['u_sclass']=='EXC') & (edges_df['v_sclass']=='EXC')].itertuples(index=False):
        if int(r.v_idx) in node_to_scan_loc:
            exc_in_by_u.setdefault(int(r.u_idx), []).append((int(r.v_idx), float(r.tot_size), float(r.tau_cal)))

    ptc_in_by_w = {}
    for r in edges_df[(edges_df['u_mtype']=='PTC') & (edges_df['v_sclass']=='EXC')].itertuples(index=False):
        if int(r.v_idx) in node_to_scan_loc:
            ptc_in_by_w.setdefault(int(r.u_idx), []).append((int(r.v_idx), float(r.tot_size), float(r.tau_cal), float(r.tau_myel)))

    dtc_in_by_w = {}
    for r in edges_df[(edges_df['u_mtype']=='DTC') & (edges_df['v_sclass']=='EXC')].itertuples(index=False):
        if int(r.v_idx) in node_to_scan_loc:
            dtc_in_by_w.setdefault(int(r.u_idx), []).append((int(r.v_idx), float(r.tot_size)))

    # Accumulate shared EXC input pairs (v1 < v2 in SAME SCAN!)
    shared_exc = {} # (v1, v2) -> [count_u, sum_geom_w]
    for u, tlist in exc_in_by_u.items():
        # Group targets of u by scan_id_int so we only pair simultaneous recordings!
        by_s = {}
        for v, sz, tau in tlist:
            by_s.setdefault(node_to_scan_loc[v][0], []).append((v, sz, tau))
        for s_i, slist in by_s.items():
            if len(slist) < 2: continue
            slist.sort(key=lambda x: x[0])
            m_s = len(slist)
            if m_s > 250: # cap hub fanout only if enormous? wait: max 250 in same scan = 31k pairs, super fast!
                pass
            for i in range(m_s):
                v1, sz1, _ = slist[i]
                for j in range(i + 1, m_s):
                    v2, sz2, _ = slist[j]
                    pair = (v1, v2)
                    rec = shared_exc.get(pair)
                    gw = math.sqrt(sz1 * sz2)
                    if rec is None:
                        shared_exc[pair] = [1, gw]
                    else:
                        rec[0] += 1
                        rec[1] += gw

    # Accumulate shared PTC synchrony & FFI quartets on pairs in shared_exc!
    shared_ptc = {} # (v1, v2) -> [count_w, sum_geom_w, sum_abs_dtau_cal, sum_mean_tau_cal]
    for w, tlist in ptc_in_by_w.items():
        by_s = {}
        for v, sz, tc, tm in tlist:
            by_s.setdefault(node_to_scan_loc[v][0], []).append((v, sz, tc, tm))
        for s_i, slist in by_s.items():
            if len(slist) < 2: continue
            slist.sort(key=lambda x: x[0])
            m_s = len(slist)
            for i in range(m_s):
                v1, sz1, tc1, tm1 = slist[i]
                for j in range(i + 1, m_s):
                    v2, sz2, tc2, tm2 = slist[j]
                    pair = (v1, v2)
                    if pair not in shared_exc:
                        continue
                    gw = math.sqrt(sz1 * sz2)
                    dtau = abs(tc1 - tc2)
                    rec = shared_ptc.get(pair)
                    if rec is None:
                        shared_ptc[pair] = [1, gw, dtau, 0.5*(tc1+tc2)]
                    else:
                        rec[0] += 1
                        rec[1] += gw
                        rec[2] += dtau
                        rec[3] += 0.5*(tc1+tc2)

    shared_dtc = {}
    for w, tlist in dtc_in_by_w.items():
        by_s = {}
        for v, sz in tlist:
            by_s.setdefault(node_to_scan_loc[v][0], []).append((v, sz))
        for s_i, slist in by_s.items():
            slist.sort(key=lambda x: x[0])
            for i in range(len(slist)):
                v1, sz1 = slist[i]
                for j in range(i + 1, len(slist)):
                    v2, sz2 = slist[j]
                    pair = (v1, v2)
                    if pair in shared_exc:
                        shared_dtc[pair] = shared_dtc.get(pair, 0.0) + math.sqrt(sz1 * sz2)

    # Exact FFI Quartets: (u, w) in ptc_tri driving BOTH v1 and v2 in same scan!
    quartet_stats = {} # (v1, v2) -> [n_q, sum_dT_cal, sum_both_tight_13_20, sum_abs_ddT]
    for (u, w), grp in ptc_tri.groupby(['u', 'w']):
        by_s = {}
        for r in grp.itertuples(index=False):
            vid = int(r.v)
            if vid in node_to_scan_loc:
                by_s.setdefault(node_to_scan_loc[vid][0], []).append((vid, float(r.dT_cal), float(r.dT_myel)))
        for s_i, slist in by_s.items():
            if len(slist) < 2: continue
            slist.sort(key=lambda x: x[0])
            for i in range(len(slist)):
                v1, dtc1, dtm1 = slist[i]
                t1 = 1.0 if (1.3 <= dtc1 <= 2.0) else 0.0
                tm1 = 1.0 if (0.9 <= dtm1 <= 2.0) else 0.0
                for j in range(i + 1, len(slist)):
                    v2, dtc2, dtm2 = slist[j]
                    pair = (v1, v2)
                    if pair not in shared_exc: continue
                    both_t = 1.0 if (t1 > 0 and (1.3 <= dtc2 <= 2.0)) else 0.0
                    both_tm = 1.0 if (tm1 > 0 and (0.9 <= dtm2 <= 2.0)) else 0.0
                    rec = quartet_stats.get(pair)
                    if rec is None:
                        quartet_stats[pair] = [1, 0.5*(dtc1+dtc2), both_t, both_tm, abs(dtc1 - dtc2)]
                    else:
                        rec[0] += 1
                        rec[1] += 0.5*(dtc1+dtc2)
                        rec[2] += both_t
                        rec[3] += both_tm
                        rec[4] += abs(dtc1 - dtc2)

    direct_ee = {(int(r.u_idx), int(r.v_idx)): float(r.tot_size) for r in exc_edges.itertuples(index=False)}

    p2b_rows = []
    for (v1, v2), (k_se, w_se) in shared_exc.items():
        s1, l1, sk1, c1 = node_to_scan_loc[v1]
        s2, l2, sk2, c2 = node_to_scan_loc[v2]
        n1, n2 = node_info[v1], node_info[v2]
        d_horiz = math.hypot(n1['x'] - n2['x'], n1['z'] - n2['z'])
        if d_horiz < 20.0:
            continue
        d_3d = math.sqrt((n1['x']-n2['x'])**2 + (n1['y']-n2['y'])**2 + (n1['z']-n2['z'])**2)
        svec = scan_vecs[sk1]
        rsig = float(np.dot(svec['Z_sig_30hz'][:, c1], svec['Z_sig_30hz'][:, c2]))
        rn267 = float(np.dot(svec['Z_noise_267ms'][:, c1], svec['Z_noise_267ms'][:, c2]))
        rn1s = float(np.dot(svec['Z_noise_1s'][:, c1], svec['Z_noise_1s'][:, c2]))
        rnmod = float(np.dot(svec['Z_noise_267ms_mod_resid'][:, c1], svec['Z_noise_267ms_mod_resid'][:, c2]))

        sp = shared_ptc.get((v1, v2))
        k_sp = sp[0] if sp else 0
        w_sp = sp[1] if sp else 0.0
        sync_dtau_ptc = (sp[2] / sp[0]) if sp else np.nan
        mean_tau_ptc = (sp[3] / sp[0]) if sp else np.nan

        qs = quartet_stats.get((v1, v2))
        n_q = qs[0] if qs else 0
        q_mean_dT_cal = (qs[1] / qs[0]) if qs else np.nan
        q_frac_tight_13_20 = (qs[2] / qs[0]) if qs else np.nan
        q_frac_tight_myel = (qs[3] / qs[0]) if qs else np.nan
        q_abs_ddT = (qs[4] / qs[0]) if qs else np.nan

        w_sd = shared_dtc.get((v1, v2), 0.0)
        w_dir = direct_ee.get((v1, v2), 0.0) + direct_ee.get((v2, v1), 0.0)
        sd1, sd2 = n1.get('ptc_sd_tau_all_cal', np.nan), n2.get('ptc_sd_tau_all_cal', np.nan)
        pair_sd_tau_ptc = 0.5 * (sd1 + sd2) if (np.isfinite(sd1) and np.isfinite(sd2)) else np.nan

        lpair = '_'.join(sorted([str(n1['layer']), str(n2['layer'])]))
        p2b_rows.append({
            'v1': v1, 'v2': v2, 'scan_id_int': s1, 'l1': l1, 'l2': l2,
            'k_shared_exc': k_se, 'w_shared_exc': w_se,
            'k_shared_ptc': k_sp, 'w_shared_ptc': w_sp, 'w_shared_dtc': w_sd, 'w_direct': w_dir,
            'd_3d': d_3d, 'd_horiz': d_horiz, 'abs_dy': abs(n1['y'] - n2['y']),
            'same_field': float(n1['field'] == n2['field']),
            'layer_pair': lpair,
            'prod_oracle': float(max(n1['oracle_emp_30hz'], 0.0) * max(n2['oracle_emp_30hz'], 0.0)),
            'r_sig_30hz': rsig, 'r_noise_267ms': rn267, 'r_noise_1s': rn1s, 'r_noise_mod_resid': rnmod,
            'sync_dtau_ptc': sync_dtau_ptc, 'mean_tau_ptc': mean_tau_ptc,
            'n_quartet': n_q, 'q_mean_dT_cal': q_mean_dT_cal,
            'q_frac_tight_13_20': q_frac_tight_13_20, 'q_frac_tight_myel': q_frac_tight_myel,
            'q_abs_ddT': q_abs_ddT, 'pair_sd_tau_ptc': pair_sd_tau_ptc,
        })
    df_p2b = pd.DataFrame(p2b_rows)
    print(f'[{scope_label}] Built pairwise tables: P2A_direct={len(df_p2a)} (with_PTC_FFI={(df_p2a["n_ptc_tri"]>0).sum() if len(df_p2a) else 0}), P2B_shared_exc={len(df_p2b)} (with_shared_PTC={(df_p2b["k_shared_ptc"]>0).sum() if len(df_p2b) else 0}, with_FFI_quartet={(df_p2b["n_quartet"]>0).sum() if len(df_p2b) else 0}) in {time.time()-t0:.1f}s', flush=True)

    # Run Freedman-Lane 10,000-perm + QAP 2,000-perm across all pairwise hypotheses!
    pair_results = []
    seed_p = 90000

    def test_pair_df(pdf, design_lbl, pred_col, pred_lbl, y_col, y_lbl, conf_cols, l1_col, l2_col, run_qap=True):
        nonlocal seed_p
        if len(pdf) == 0 or pred_col not in pdf.columns or y_col not in pdf.columns:
            return
        m = pdf[pred_col].notna() & np.isfinite(pdf[pred_col]) & pdf[y_col].notna() & np.isfinite(pdf[y_col])
        sub = pdf[m].copy()
        if len(sub) < 40:
            return
        Z_df = pd.DataFrame({c: sub[c].fillna(0.0).values.astype(np.float64) for c in conf_cols}, index=sub.index)
        strata = (sub['scan_id_int'].astype(str) + '_' + sub['layer_pair'].astype(str)).values
        seed_p += 1
        fl_lin = run_freedman_lane_perm(sub[pred_col].values, sub[y_col].values, Z_df, strata, n_perm=10000, seed=seed_p, use_ranks=False)
        fl_rnk = run_freedman_lane_perm(sub[pred_col].values, sub[y_col].values, Z_df, strata, n_perm=10000, seed=seed_p+10000, use_ranks=True)
        r_raw, _ = stats.pearsonr(sub[pred_col].values, sub[y_col].values)

        p_qap = np.nan
        r_qap = np.nan
        if run_qap:
            # Residualize pred_col wrt conf_cols + strata first, then run 2,000 within-(scan, layer) QAP node permutations!
            uniq_s, s_int = np.unique(strata, return_inverse=True)
            X_c = np.column_stack([np.ones(len(sub)), Z_df.values])
            Qc, Rc = np.linalg.qr(X_c, mode='reduced')
            Qc = Qc[:, np.abs(np.diag(Rc)) > 1e-10]
            xp_res = np.ascontiguousarray(sub[pred_col].values - Qc @ (Qc.T @ sub[pred_col].values), dtype=np.float64)
            ps = np.ascontiguousarray(sub['scan_id_int'].values, dtype=np.int32)
            pi = np.ascontiguousarray(sub[l1_col].values, dtype=np.int32)
            pj = np.ascontiguousarray(sub[l2_col].values, dtype=np.int32)
            out_q = np.zeros(5, dtype=np.float64)
            use_mat = flat_cmod if 'mod' in y_col else flat_c267
            lib.qap_node_perm_pairs(
                ps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                pi.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                pj.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                xp_res.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int32(len(sub)),
                scan_offsets_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                scan_sizes_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                node_strata_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                use_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int32(len(scan_keys)),
                ctypes.c_int32(2000),
                ctypes.c_uint64(seed_p + 77777),
                out_q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            r_qap = float(out_q[0])
            p_qap = float(out_q[3])

        pair_results.append({
            'scope': scope_label,
            'design': design_lbl,
            'predictor': pred_col,
            'predictor_lbl': pred_lbl,
            'outcome': y_col,
            'outcome_lbl': y_lbl,
            'n': fl_lin['n'],
            'r_raw': float(r_raw),
            'r_part': fl_lin['r_part'],
            'p_perm_lin': fl_lin['p_perm_2s'],
            'p_hc3': fl_lin['p_hc3'],
            'rho_part': fl_rnk['r_part'],
            'p_perm_rnk': fl_rnk['p_perm_2s'],
            'r_qap': r_qap,
            'p_qap_2000': p_qap,
        })

    # Add non-linear signal correlation powers & upper-tail excess positive noise indicator
    for pdf in [df_p2a, df_p2b]:
        if len(pdf) > 0:
            pdf['r_sig2'] = pdf['r_sig_30hz'] ** 2
            pdf['r_sig3'] = pdf['r_sig_30hz'] ** 3
            # Excess positive noise correlation above signal-predicted trend!
            Xs = np.column_stack([np.ones(len(pdf)), pdf['r_sig_30hz'].values, pdf['r_sig2'].values])
            bs, _, _, _ = np.linalg.lstsq(Xs, pdf['r_noise_267ms'].values, rcond=None)
            resid_ns = pdf['r_noise_267ms'].values - (Xs @ bs)
            pdf['pos_excess_noise_267ms'] = np.maximum(resid_ns, 0.0)
            p90_thr = np.percentile(resid_ns, 90)
            pdf['top10pct_pos_noise'] = (resid_ns >= p90_thr).astype(np.float64)

    if len(df_p2a) > 0:
        df_p2a['log_sz_uv'] = np.log1p(df_p2a['tot_size_uv'])
        df_p2a['log_w_ptc'] = np.log1p(df_p2a['w_disyn_ptc'])
        df_p2a['log_w_dtc'] = np.log1p(df_p2a['w_disyn_dtc'])
        c2a = ['r_sig_30hz', 'r_sig2', 'r_sig3', 'log_sz_uv', 'k_uv', 'log_w_ptc', 'log_w_dtc', 'n_ptc_tri', 'd_3d', 'd_horiz', 'abs_dy', 'same_field', 'prod_oracle']
        for ycol, ylbl in [('r_noise_267ms', 'Noise Corr (267ms)'), ('r_noise_mod_resid', 'Noise Corr (Pupil/Loco Resid)'), ('pos_excess_noise_267ms', 'Excess Positive Noise (>trend)'), ('r_noise_1s', 'Noise Corr (1s)')]:
            for pcol, plbl in [
                ('med_dT_ptc_cal', 'med dT_cal(u->PTC->v)'),
                ('med_dT_ptc_myel', 'med dT_myel(u->PTC->v)'),
                ('frac_tight_13_20_cal', 'Frac tight PTC dT (1.3-2.0 ms)'),
                ('frac_tight_10_20_myel', 'Frac tight PTC dT_myel (1.0-2.0 ms)'),
                ('sd_dT_ptc_cal', 'SD(dT_cal) across PTC FFI'),
                ('v_ptc_sd_tau', 'Target SD(tau_PTC->v)'),
            ]:
                test_pair_df(df_p2a[df_p2a['n_ptc_tri'] > 0], '2A_Direct_FFI_Pairs', pcol, plbl, ycol, ylbl, c2a, 'lu', 'lv', run_qap=True)
            # Also test all direct pairs: tight_ptc_13_20_any beyond has_ptc_ffi & static weights!
            test_pair_df(df_p2a, '2A_All_Direct_Pairs', 'tight_ptc_13_20_any', 'Has tight 1.3-2.0ms PTC FFI', ycol, ylbl, c2a + ['has_ptc_ffi'], 'lu', 'lv', run_qap=True)

    if len(df_p2b) > 0:
        df_p2b['log_w_se'] = np.log1p(df_p2b['w_shared_exc'])
        df_p2b['log_w_sp'] = np.log1p(df_p2b['w_shared_ptc'])
        df_p2b['log_w_sd'] = np.log1p(df_p2b['w_shared_dtc'])
        df_p2b['log_w_dir'] = np.log1p(df_p2b['w_direct'])
        c2b = ['r_sig_30hz', 'r_sig2', 'r_sig3', 'log_w_se', 'k_shared_exc', 'log_w_sp', 'k_shared_ptc', 'log_w_sd', 'log_w_dir', 'd_3d', 'd_horiz', 'abs_dy', 'same_field', 'prod_oracle']
        for ycol, ylbl in [('r_noise_267ms', 'Noise Corr (267ms)'), ('r_noise_mod_resid', 'Noise Corr (Pupil/Loco Resid)'), ('pos_excess_noise_267ms', 'Excess Positive Noise (>trend)'), ('top10pct_pos_noise', 'Top-10% Excess Positive Noise'), ('r_noise_1s', 'Noise Corr (1s)')]:
            # Quartet tests on pairs with >=1 shared (EXC u, PTC w) FFI quartet
            sub_q = df_p2b[df_p2b['n_quartet'] > 0]
            for pcol, plbl in [
                ('q_frac_tight_13_20', 'Quartet Frac Both Tight dT (1.3-2.0 ms)'),
                ('q_frac_tight_myel', 'Quartet Frac Both Tight dT_myel (0.9-2.0 ms)'),
                ('q_mean_dT_cal', 'Quartet Mean dT_cal (ms)'),
                ('q_abs_ddT', 'Quartet |dT_1 - dT_2| Asynchrony (ms)'),
            ]:
                test_pair_df(sub_q, '2B_Shared_FFI_Quartets', pcol, plbl, ycol, ylbl, c2b + ['n_quartet'], 'l1', 'l2', run_qap=True)
            # Also test high-signal-correlation regime (r_sig_30hz >= 0.15) where excess positive noise correlation lives!
            sub_q_hsig = sub_q[sub_q['r_sig_30hz'] >= 0.15]
            test_pair_df(sub_q_hsig, '2B_Quartets_HighSigCorr(>=0.15)', 'q_frac_tight_13_20', 'Quartet Frac Tight dT (1.3-2.0 ms)', ycol, ylbl, c2b + ['n_quartet'], 'l1', 'l2', run_qap=True)
            # Shared PTC arrival synchrony |tau(w->v1) - tau(w->v2)| & target 106us clamp SD
            sub_sp = df_p2b[df_p2b['k_shared_ptc'] > 0]
            test_pair_df(sub_sp, '2B_Shared_PTC_Pairs', 'sync_dtau_ptc', 'Shared PTC |tau_v1 - tau_v2| (ms)', ycol, ylbl, c2b, 'l1', 'l2', run_qap=True)
            test_pair_df(df_p2b, '2B_All_Shared_EXC_Pairs', 'pair_sd_tau_ptc', 'Mean Target SD(tau_PTC->v)', ycol, ylbl, c2b, 'l1', 'l2', run_qap=True)

    res_p = pd.DataFrame(pair_results)
    if len(res_p) > 0:
        res_p['q_fdr_lin'] = multipletests(res_p['p_perm_lin'].values, method='fdr_bh')[1]
        res_p['q_fdr_rnk'] = multipletests(res_p['p_perm_rnk'].values, method='fdr_bh')[1]
        valid_qap = res_p['p_qap_2000'].notna()
        res_p['q_fdr_qap'] = np.nan
        if valid_qap.any():
            res_p.loc[valid_qap, 'q_fdr_qap'] = multipletests(res_p.loc[valid_qap, 'p_qap_2000'].values, method='fdr_bh')[1]
    return res_p, df_p2a, df_p2b

def main():
    t0 = time.time()
    m1 = pd.read_parquet(os.path.join(DATA_DIR, 'master_single_c1_pr1871.parquet'))
    m2 = pd.read_parquet(os.path.join(DATA_DIR, 'master_single_c2_expanded.parquet'))
    e1 = pd.read_parquet(os.path.join(DATA_DIR, 'edges_agg_c1.parquet'))
    t1 = pd.read_parquet(os.path.join(DATA_DIR, 'tri_ffi_c1.parquet'))
    e2 = pd.read_parquet(os.path.join(DATA_DIR, 'edges_agg_c2.parquet'))
    t2 = pd.read_parquet(os.path.join(DATA_DIR, 'tri_ffi_c2.parquet'))
    with open(os.path.join(DATA_DIR, 'scan_norm_vecs.pkl'), 'rb') as f:
        scan_vecs = pickle.load(f)

    print('=== RUNNING PART 1: SINGLE-NEURON LIVE 2P FALSIFICATION (10,000 PERMS + FDR) ===', flush=True)
    s_c1_man = run_single_neuron_battery(m1[m1['coreg_tier'].isin(['ding_2025', 'manual_v4'])], 'C1_PR1871_ManualDing')
    s_c1_all = run_single_neuron_battery(m1[m1['coreg_tier'].notna()], 'C1_PR1871_AllHQ')
    s_c1_rel = run_single_neuron_battery(m1[m1['coreg_tier'].isin(['ding_2025', 'manual_v4'])], 'C1_PR1871_Reliable_V1', min_oracle=0.15, v1_only=True)
    s_c2_man = run_single_neuron_battery(m2[m2['coreg_tier'].isin(['ding_2025', 'manual_v4'])], 'C2_Expanded_ManualDing')
    s_c2_rel = run_single_neuron_battery(m2[m2['coreg_tier'].isin(['ding_2025', 'manual_v4'])], 'C2_Expanded_Reliable_V1', min_oracle=0.15, v1_only=True)

    df_single_all = pd.concat([s_c1_man, s_c1_all, s_c1_rel, s_c2_man, s_c2_rel], ignore_index=True)
    df_single_all.to_parquet(os.path.join(DATA_DIR, 'results_part1_single_neuron.parquet'), index=False)

    for clbl, sub in df_single_all.groupby('cohort', sort=False):
        sub3d = sub[sub['predictor'] != 'ptc_frac_w']
        n_sig05 = int(((sub3d['q_fdr_lin'] < 0.05) | (sub3d['q_fdr_rnk'] < 0.05)).sum())
        n_sig10 = int(((sub3d['q_fdr_lin'] < 0.10) | (sub3d['q_fdr_rnk'] < 0.10)).sum())
        best = sub3d.sort_values('p_perm_lin').iloc[0]
        print(f'  [{clbl}] tests={len(sub3d)} | q_FDR<0.05: {n_sig05} | q_FDR<0.10: {n_sig10} | min_p={best["p_perm_lin"]:.4f} (q_lin={best["q_fdr_lin"]:.4f}, q_rnk={best["q_fdr_rnk"]:.4f}) on {best["predictor"]} -> {best["outcome"]} (n={best["n"]}, r_part={best["r_part"]:+.4f}, rho_part={best["rho_part"]:+.4f})', flush=True)

    print('\n=== RUNNING PART 2: PAIRWISE NOISE/SIGNAL CORRELATION FALSIFICATION (10,000 PERMS + 2,000 QAP + FDR) ===', flush=True)
    p_c1, p2a_c1, p2b_c1 = run_pairwise_noise_signal_battery(m1, e1, t1, scan_vecs, 'C1_PR1871_Exact3D')
    p_c2, p2a_c2, p2b_c2 = run_pairwise_noise_signal_battery(m2, e2, t2, scan_vecs, 'C2_Expanded_3D')

    df_pair_all = pd.concat([p_c1, p_c2], ignore_index=True)
    df_pair_all.to_parquet(os.path.join(DATA_DIR, 'results_part2_pairwise.parquet'), index=False)

    for slbl, sub in df_pair_all.groupby('scope', sort=False):
        n_sig05 = int(((sub['q_fdr_lin'] < 0.05) & (sub['q_fdr_qap'].fillna(1.0) < 0.05)).sum())
        n_lin05 = int((sub['q_fdr_lin'] < 0.05).sum())
        n_qap05 = int((sub['q_fdr_qap'].fillna(1.0) < 0.05).sum())
        best = sub.sort_values('p_perm_lin').iloc[0]
        print(f'  [{slbl}] tests={len(sub)} | FL_q<0.05: {n_lin05} | QAP_q<0.05: {n_qap05} | BOTH_q<0.05: {n_sig05} | best FL: {best["design"]} {best["predictor"]} -> {best["outcome"]} (n={best["n"]}, r_part={best["r_part"]:+.4f}, p_FL={best["p_perm_lin"]:.4f}, q_FL={best["q_fdr_lin"]:.4f}, p_QAP={best["p_qap_2000"]:.4f}, q_QAP={best["q_fdr_qap"]:.4f})', flush=True)

    print(f'\nALL FALSIFICATION SUITES COMPLETE in {time.time()-t0:.1f}s!', flush=True)

if __name__ == '__main__':
    main()
