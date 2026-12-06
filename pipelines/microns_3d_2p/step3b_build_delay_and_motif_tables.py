import os, time, math, pickle
import numpy as np, pandas as pd
from scipy import stats

DATA_DIR = '/var/tmp/microns_2p_lab/data'

def get_ancestors_map(parent, node_idx):
    anc = {}
    cur = int(node_idx)
    guard = 0
    while cur >= 0 and guard < 200000:
        anc[cur] = guard
        p = int(parent[cur])
        if p == cur:
            break
        cur = p
        guard += 1
    return anc

def compute_pair_branch_divergence(sindices, parent, plen):
    k = len(sindices)
    if k < 2:
        return 0.0, 0.0
    anc_list = [get_ancestors_map(parent, s) for s in sindices]
    max_min_br = 0.0
    max_geo = 0.0
    for i in range(k):
        ai = anc_list[i]
        pi = float(plen[sindices[i]])
        for j in range(i + 1, k):
            cur = int(sindices[j])
            pj = float(plen[cur])
            lca = -1
            guard = 0
            while cur >= 0 and guard < 200000:
                if cur in ai:
                    lca = cur
                    break
                p = int(parent[cur])
                if p == cur:
                    break
                cur = p
                guard += 1
            if lca >= 0:
                plca = float(plen[lca])
                da = max(0.0, pi - plca)
                db = max(0.0, pj - plca)
                min_br = min(da, db)
                geo = da + db
                if min_br > max_min_br: max_min_br = min_br
                if geo > max_geo: max_geo = geo
    return max_min_br, max_geo

def build_scope_features(nodes_df, sub_syn, pr_trees, scope_name, only_pr1871=False):
    t0 = time.time()
    node_meta = nodes_df.set_index('node_idx')[['synapse_class', 'mtype', 'layer', 'strategy_axon', 'is_myelinated_em', 'x', 'y', 'z']]
    sub_syn = sub_syn.join(node_meta.add_prefix('u_'), on='u_idx').join(node_meta.add_prefix('v_'), on='v_idx')

    r0_um = float(np.median(sub_syn['r_path_axon_um']))
    sub_syn['tau_axon_unif_ms'] = sub_syn['L_axon_um'] / 400.0
    sub_syn['tau_dend_unif_ms'] = sub_syn['L_dend_eff_um'] / 250.0
    sub_syn['tau_tot_unif_ms'] = sub_syn['tau_axon_unif_ms'] + sub_syn['tau_dend_unif_ms'] + 1.0

    sub_syn['tau_axon_cal_ms'] = (math.sqrt(r0_um) / 400.0) * sub_syn['I_axon']
    sub_syn['tau_dend_cal_ms'] = (math.sqrt(0.35) / 250.0) * sub_syn['I_dend_eff']
    sub_syn['tau_tot_cal_ms'] = sub_syn['tau_axon_cal_ms'] + sub_syn['tau_dend_cal_ms'] + 1.0

    v_eff_syn = np.where(sub_syn['u_mtype'] == 'PTC', 800.0, np.where(sub_syn['u_is_myelinated_em'], 600.0, 400.0))
    sub_syn['tau_tot_myel_ms'] = sub_syn['L_axon_um'] / v_eff_syn + sub_syn['L_dend_eff_um'] / 250.0 + 1.0

    pair_sz = sub_syn.groupby(['u_idx', 'v_idx']).size()
    ms2_idx = pair_sz[pair_sz >= 2].index
    ms_sub = sub_syn.set_index(['u_idx', 'v_idx']).loc[ms2_idx].reset_index()

    ms_rows = []
    for (uid, vid), grp in ms_sub.groupby(['u_idx', 'v_idx']):
        k = len(grp)
        tc = grp['tau_tot_cal_ms'].values.astype(np.float64) - 1.0
        tu = grp['tau_tot_unif_ms'].values.astype(np.float64) - 1.0
        tm = grp['tau_tot_myel_ms'].values.astype(np.float64) - 1.0
        br_ax = 0.0
        if k >= 3 and int(uid) in pr_trees:
            tr_u = pr_trees[int(uid)]
            br_ax, _ = compute_pair_branch_divergence(grp['u_sidx'].values, tr_u['parent'], tr_u['plen'])
        ms_rows.append({
            'u_idx': int(uid), 'v_idx': int(vid), 'k': k,
            'u_sclass': grp['u_synapse_class'].iloc[0],
            'u_mtype': grp['u_mtype'].iloc[0],
            'v_sclass': grp['v_synapse_class'].iloc[0],
            'tot_size': int(grp['syn_size'].sum()),
            'br_ax_um': br_ax,
            'sd_tau_cal_ms': float(np.std(tc, ddof=1)),
            'sd_tau_unif_ms': float(np.std(tu, ddof=1)),
            'sd_tau_myel_ms': float(np.std(tm, ddof=1)),
        })
    df_ms = pd.DataFrame(ms_rows)
    ptc_mb = df_ms[(df_ms['u_mtype']=='PTC') & (df_ms['v_sclass']=='EXC') & (df_ms['k']>=3) & (df_ms['br_ax_um']>=10.0)]
    dtc_mb = df_ms[(df_ms['u_mtype']=='DTC') & (df_ms['v_sclass']=='EXC') & (df_ms['k']>=3) & (df_ms['br_ax_um']>=10.0)]
    exc_mb = df_ms[(df_ms['u_sclass']=='EXC') & (df_ms['v_sclass']=='EXC') & (df_ms['k']>=3) & (df_ms['br_ax_um']>=10.0)]
    print(f'[{scope_name}] Multi-branch (k>=3, br>=10um) SD(tau_cal_ms): PTC->EXC n={len(ptc_mb)} med={ptc_mb["sd_tau_cal_ms"].median():.4f} ms | DTC->EXC n={len(dtc_mb)} med={dtc_mb["sd_tau_cal_ms"].median():.4f} ms | EXC->EXC n={len(exc_mb)} med={exc_mb["sd_tau_cal_ms"].median():.4f} ms', flush=True)

    sub_syn['w_tc'] = sub_syn['syn_size'] * sub_syn['tau_tot_cal_ms']
    sub_syn['w_tu'] = sub_syn['syn_size'] * sub_syn['tau_tot_unif_ms']
    sub_syn['w_tm'] = sub_syn['syn_size'] * sub_syn['tau_tot_myel_ms']

    edges_agg = sub_syn.groupby(['u_idx', 'v_idx']).agg(
        k_syn=('syn_id', 'count'),
        tot_size=('syn_size', 'sum'),
        sum_wtc=('w_tc', 'sum'),
        sum_wtu=('w_tu', 'sum'),
        sum_wtm=('w_tm', 'sum'),
        min_tc=('tau_tot_cal_ms', 'min'),
        d_soma=('d_soma_um', 'first'),
        u_sclass=('u_synapse_class', 'first'),
        u_mtype=('u_mtype', 'first'),
        v_sclass=('v_synapse_class', 'first'),
    ).reset_index()
    edges_agg['tau_cal'] = edges_agg['sum_wtc'] / edges_agg['tot_size']
    edges_agg['tau_unif'] = edges_agg['sum_wtu'] / edges_agg['tot_size']
    edges_agg['tau_myel'] = edges_agg['sum_wtm'] / edges_agg['tot_size']

    edge_dict, out_adj = {}, {}
    for r in edges_agg.itertuples(index=False):
        edge_dict[(r.u_idx, r.v_idx)] = r
        out_adj.setdefault(r.u_idx, []).append(r.v_idx)

    exc_u = set(nodes_df[(nodes_df['is_pr_1871']) & (nodes_df['synapse_class'] == 'EXC')]['node_idx'].values)
    inh_w = set(nodes_df[(nodes_df['is_pr_1871']) & (nodes_df['synapse_class'] == 'INH')]['node_idx'].values)
    exc_v = set(nodes_df[nodes_df['synapse_class'] == 'EXC']['node_idx'].values)
    mtype_arr = nodes_df['mtype'].values

    tri_rows = []
    for u in exc_u:
        if u not in out_adj: continue
        nu = out_adj[u]
        ws = [w for w in nu if w in inh_w and w in out_adj]
        if not ws: continue
        s_nu = set(nu)
        for w in ws:
            e_uw = edge_dict[(u, w)]
            w_mt = str(mtype_arr[w])
            for v in s_nu.intersection(out_adj[w]):
                if v == u or v == w or v not in exc_v: continue
                e_uv = edge_dict[(u, v)]
                e_wv = edge_dict[(w, v)]
                tri_rows.append((
                    int(u), int(w), int(v), w_mt,
                    int(e_uv.tot_size), int(e_uw.tot_size), int(e_wv.tot_size),
                    float(e_uv.tau_cal), float(e_uw.tau_cal), float(e_wv.tau_cal),
                    float((e_uw.tau_cal + e_wv.tau_cal) - e_uv.tau_cal),
                    float((e_uw.tau_myel + e_wv.tau_myel) - e_uv.tau_myel),
                    float((e_uw.min_tc + e_wv.min_tc) - e_uv.min_tc),
                    float(e_uv.d_soma), float(e_uw.d_soma), float(e_wv.d_soma),
                ))
    df_tri = pd.DataFrame(tri_rows, columns=[
        'u', 'w', 'v', 'w_mtype', 'sz_uv', 'sz_uw', 'sz_wv',
        'T_uv_cal', 'T_uw_cal', 'T_wv_cal', 'dT_cal', 'dT_myel', 'dT_first',
        'd_uv', 'd_uw', 'd_wv'
    ])
    ptc_tri = df_tri[df_tri['w_mtype'] == 'PTC']
    dtc_tri = df_tri[df_tri['w_mtype'] == 'DTC']
    print(f'[{scope_name}] FFI Triangles onto EXC: total={len(df_tri)} | PTC n={len(ptc_tri)} med_dT_cal={ptc_tri["dT_cal"].median():+.4f} ms, med_dT_myel={ptc_tri["dT_myel"].median():+.4f} ms | DTC n={len(dtc_tri)} med_dT_cal={dtc_tri["dT_cal"].median():+.4f} ms, med_dT_myel={dtc_tri["dT_myel"].median():+.4f} ms ({time.time()-t0:.1f}s)', flush=True)

    exc_syn_v = sub_syn[sub_syn['v_synapse_class'] == 'EXC']
    def agg_class(df_s, pfx):
        if len(df_s) == 0:
            return pd.DataFrame(index=pd.Index([], name='v_idx'))
        g = df_s.groupby('v_idx').agg(
            k_syn=('syn_id', 'count'),
            w_syn=('syn_size', 'sum'),
            n_pre=('u_idx', 'nunique'),
            mean_d_soma=('d_soma_um', 'mean'),
            mean_tau_cal=('tau_tot_cal_ms', 'mean'),
            sd_tau_all_cal=('tau_tot_cal_ms', lambda s: float(np.std(s.values, ddof=1)) if len(s) >= 3 else np.nan),
            iqr_tau_all_cal=('tau_tot_cal_ms', lambda s: float(np.percentile(s.values, 75) - np.percentile(s.values, 25)) if len(s) >= 3 else np.nan),
            mean_Ldend=('L_dend_eff_um', 'mean'),
        )
        return g.add_prefix(pfx + '_')

    g_exc = agg_class(exc_syn_v[exc_syn_v['u_synapse_class'] == 'EXC'], 'exc')
    g_ptc = agg_class(exc_syn_v[exc_syn_v['u_mtype'] == 'PTC'], 'ptc')
    g_dtc = agg_class(exc_syn_v[exc_syn_v['u_mtype'] == 'DTC'], 'dtc')

    ms_ptc2 = df_ms[(df_ms['u_mtype']=='PTC') & (df_ms['v_sclass']=='EXC') & (df_ms['k']>=2)].groupby('v_idx').agg(
        ptc_ms2_npairs=('k', 'count'),
        ptc_ms2_sd_cal=('sd_tau_cal_ms', 'mean'),
        ptc_ms2_sd_myel=('sd_tau_myel_ms', 'mean'),
    )
    ms_ptc3 = df_ms[(df_ms['u_mtype']=='PTC') & (df_ms['v_sclass']=='EXC') & (df_ms['k']>=3)].groupby('v_idx').agg(
        ptc_ms3_npairs=('k', 'count'),
        ptc_ms3_sd_cal=('sd_tau_cal_ms', 'mean'),
        ptc_ms3_min_sd_cal=('sd_tau_cal_ms', 'min'),
    )
    ms_dtc2 = df_ms[(df_ms['u_mtype']=='DTC') & (df_ms['v_sclass']=='EXC') & (df_ms['k']>=2)].groupby('v_idx').agg(
        dtc_ms2_sd_cal=('sd_tau_cal_ms', 'mean'),
    )

    tri_ptc_v = ptc_tri.groupby('v').agg(
        n_tri_ptc=('dT_cal', 'count'),
        med_dT_ptc_cal=('dT_cal', 'median'),
        mean_dT_ptc_cal=('dT_cal', 'mean'),
        sd_dT_ptc_cal=('dT_cal', lambda s: float(np.std(s.values, ddof=1)) if len(s) >= 3 else np.nan),
        med_dT_ptc_myel=('dT_myel', 'median'),
        sd_dT_ptc_myel=('dT_myel', lambda s: float(np.std(s.values, ddof=1)) if len(s) >= 3 else np.nan),
        med_dT_ptc_first=('dT_first', 'median'),
        frac_tight_ptc_myel=('dT_myel', lambda s: float(((s.values >= 0.8) & (s.values <= 2.0)).mean())),
        frac_tight_ptc_cal=('dT_cal', lambda s: float(((s.values >= 1.2) & (s.values <= 2.4)).mean())),
    )
    tri_dtc_v = dtc_tri.groupby('v').agg(
        n_tri_dtc=('dT_cal', 'count'),
        med_dT_dtc_cal=('dT_cal', 'median'),
        med_dT_dtc_myel=('dT_myel', 'median'),
    )

    tgt_nodes = nodes_df[(nodes_df['synapse_class'] == 'EXC') & (nodes_df['is_pr_1871'] if only_pr1871 else np.ones(len(nodes_df), dtype=bool))].set_index('node_idx').copy()
    pr_only = nodes_df[nodes_df['is_pr_1871']]
    cx0, cz0 = float(pr_only['x'].median()), float(pr_only['z'].median())
    tgt_nodes['r_col_horiz_um'] = np.sqrt((tgt_nodes['x'] - cx0)**2 + (tgt_nodes['z'] - cz0)**2)

    for part in [g_exc, g_ptc, g_dtc, ms_ptc2, ms_ptc3, ms_dtc2, tri_ptc_v, tri_dtc_v]:
        tgt_nodes = tgt_nodes.join(part, how='left')

    for col_zero in ['exc_k_syn', 'exc_w_syn', 'ptc_k_syn', 'ptc_w_syn', 'dtc_k_syn', 'dtc_w_syn', 'n_tri_ptc', 'n_tri_dtc']:
        if col_zero in tgt_nodes.columns:
            tgt_nodes[col_zero] = tgt_nodes[col_zero].fillna(0.0)
    denom_inh_k = tgt_nodes['ptc_k_syn'] + tgt_nodes['dtc_k_syn']
    denom_inh_w = tgt_nodes['ptc_w_syn'] + tgt_nodes['dtc_w_syn']
    tgt_nodes['ptc_frac_k'] = np.where(denom_inh_k > 0, tgt_nodes['ptc_k_syn'] / denom_inh_k, np.nan)
    tgt_nodes['ptc_frac_w'] = np.where(denom_inh_w > 0, tgt_nodes['ptc_w_syn'] / denom_inh_w, np.nan)
    tgt_nodes['med_dT_dtc_minus_ptc_myel'] = tgt_nodes['med_dT_dtc_myel'] - tgt_nodes['med_dT_ptc_myel']
    tgt_nodes['med_dT_dtc_minus_ptc_cal'] = tgt_nodes['med_dT_dtc_cal'] - tgt_nodes['med_dT_ptc_cal']

    return tgt_nodes.reset_index(), edges_agg, df_tri, df_ms

def main():
    t0 = time.time()
    nodes_df = pd.read_parquet(os.path.join(DATA_DIR, 'nodes_v_all.parquet'))
    syn_df = pd.read_parquet(os.path.join(DATA_DIR, 'synapses_3d_all.parquet'))
    with open(os.path.join(DATA_DIR, 'swc_trees_pr1871.pkl'), 'rb') as f:
        pr_trees = pickle.load(f)

    # Cohort I: exact axon + exact dendrite SWCs inside pr_1871
    m_c1 = syn_df['v_in_pr1871'] & syn_df['has_3d'] & (syn_df['snap_axon_um'] <= 5.0) & (syn_df['snap_dend_um'] <= 5.0) & np.isfinite(syn_df['L_axon_um']) & np.isfinite(syn_df['L_dend_um'])
    syn_c1 = syn_df[m_c1].copy()
    syn_c1['L_dend_eff_um'] = syn_c1['L_dend_um']
    syn_c1['I_dend_eff'] = syn_c1['I_dend']

    # Calibrate dendritic tortuosity alpha_dend on Cohort I exact tree synapses
    valid_tort = syn_c1[(syn_c1['d_euclid_post_um'] >= 3.0) & (syn_c1['L_dend_um'] >= 3.0)]
    alpha_dend = float(np.median(valid_tort['L_dend_um'] / valid_tort['d_euclid_post_um']))
    r_tort, _ = stats.pearsonr(valid_tort['L_dend_um'], alpha_dend * valid_tort['d_euclid_post_um'])
    print(f'Dendritic tortuosity calibration on Cohort I (n={len(valid_tort)}): alpha_dend={alpha_dend:.4f}, Pearson r(L_dend_exact, alpha*d_post)={r_tort:.4f}', flush=True)

    # Cohort II: exact proofread L_axon_um + exact L_dend_um (when SWC exists) else alpha_dend * d_euclid_post_um!
    m_c2 = syn_df['has_3d'] & (syn_df['snap_axon_um'] <= 5.0) & np.isfinite(syn_df['L_axon_um']) & np.isfinite(syn_df['d_euclid_post_um']) & (syn_df['d_euclid_post_um'] <= 350.0)
    syn_c2 = syn_df[m_c2].copy()
    has_exact_de = np.isfinite(syn_c2['L_dend_um']) & (syn_c2['snap_dend_um'] <= 5.0)
    syn_c2['L_dend_eff_um'] = np.where(has_exact_de, syn_c2['L_dend_um'], alpha_dend * syn_c2['d_euclid_post_um']).astype(np.float32)
    syn_c2['I_dend_eff'] = np.where(has_exact_de, syn_c2['I_dend'], syn_c2['L_dend_eff_um'] / math.sqrt(0.35)).astype(np.float32)
    print(f'Clean 3D synapses: Cohort I={len(syn_c1)}, Cohort II={len(syn_c2)}', flush=True)

    tgt_c1, edges_c1, tri_c1, ms_c1 = build_scope_features(nodes_df, syn_c1, pr_trees, 'COHORT_I_PR1871', only_pr1871=True)
    tgt_c2, edges_c2, tri_c2, ms_c2 = build_scope_features(nodes_df, syn_c2, pr_trees, 'COHORT_II_EXPANDED', only_pr1871=False)

    nd = pd.read_pickle(os.path.join(DATA_DIR, 'node_data_v1.pkl'))
    cm = pd.read_parquet(os.path.join(DATA_DIR, 'coregistration_manual_v4_v1412.parquet'))
    ca = pd.read_parquet(os.path.join(DATA_DIR, 'coregistration_auto_phase3_fwd_apl_vess_combined_v2_v1412.parquet'))
    dt_ori = pd.read_csv(os.path.join(DATA_DIR, 'dt_v2_ori_dir_units.csv'))
    dt_perf = pd.read_csv(os.path.join(DATA_DIR, 'dt_v2_perf_units.csv'))
    dt_anat = pd.read_csv(os.path.join(DATA_DIR, 'dt_v2_anat_units.csv'))
    u2p = pd.read_parquet(os.path.join(DATA_DIR, 'live_2p_unit_metrics.parquet'))

    unit_master = dt_perf.merge(dt_ori, on=['session', 'scan_idx', 'unit_id'], how='left')
    unit_master = unit_master.merge(dt_anat[['session', 'scan_idx', 'unit_id', 'brain_area', 'field']], on=['session', 'scan_idx', 'unit_id'], how='left')
    unit_master = unit_master.merge(u2p, on=['session', 'scan_idx', 'unit_id'], how='left')

    nd_sub = nd[['nucleus_id', 'brain_area', 'hva', 'scan_session', 'scan_idx', 'unit_id', 'cc_max_cvt', 'cc_abs_cvt', 'cc_norm_cvt', 'gosi_cvt_monet_full', 'osi_cvt_monet_full', 'pref_ori_cvt_monet_full', 'gosi_iv', 'osi_iv', 'pref_ori_iv']].copy()
    nd_sub['ding_session'] = nd_sub['scan_session'].astype(int)
    nd_sub['ding_scan_idx'] = nd_sub['scan_idx'].astype(int)
    nd_sub['ding_unit_id'] = nd_sub['unit_id'].astype(int)
    nd_sub = nd_sub.drop(columns=['scan_session', 'scan_idx', 'unit_id']).rename(columns={'nucleus_id': 'nuc_id', 'brain_area': 'ding_brain_area'}).drop_duplicates('nuc_id')

    cm_m = cm.merge(unit_master, on=['session', 'scan_idx', 'unit_id'], how='left')
    cm_m['coreg_tier'] = 'manual_v4'
    ca_hq = ca[ca['residual'] <= 8.0].merge(unit_master, on=['session', 'scan_idx', 'unit_id'], how='left')
    ca_hq['coreg_tier'] = 'auto_hq8'
    comb_coreg = pd.concat([cm_m, ca_hq], ignore_index=True)
    # Manual v4 strictly prioritized over auto_hq8, then highest cc_max
    comb_coreg['tier_rank'] = np.where(comb_coreg['coreg_tier'] == 'manual_v4', 1, 0)
    comb_best = comb_coreg.sort_values(['tier_rank', 'cc_max'], ascending=[False, False]).drop_duplicates('target_id').rename(columns={'target_id': 'nuc_id'})

    def attach_func(df_t):
        out = df_t.merge(nd_sub, on='nuc_id', how='left')
        ding_um = unit_master.rename(columns={c: 'ding_' + c for c in unit_master.columns if c not in ['session', 'scan_idx', 'unit_id']})
        out = out.merge(ding_um, left_on=['ding_session', 'ding_scan_idx', 'ding_unit_id'], right_on=['session', 'scan_idx', 'unit_id'], how='left', suffixes=('', '_d'))
        cm_cols = ['nuc_id', 'coreg_tier', 'session', 'scan_idx', 'unit_id', 'field', 'residual', 'cc_abs', 'cc_max', 'cc_norm', 'OSI', 'DSI', 'gOSI', 'gDSI', 'pref_ori', 'pref_dir', 'brain_area', 'oracle_emp_30hz', 'schoppe_cc_max_30hz', 'trial_fano_30hz', 'mean_rate_30hz', 'onset_tsi_clip', 'onset_tsi_fast', 'onset_tsi_scenecut', 'temp_sharpness_hf', 'lifetime_sparseness', 'acf_tau50_ms']
        out = out.merge(comb_best[cm_cols], on='nuc_id', how='left', suffixes=('_drop', ''))
        has_d = out['ding_unit_id'].notna() & out['ding_oracle_emp_30hz'].notna()
        for col in ['OSI', 'DSI', 'gOSI', 'gDSI', 'pref_ori', 'pref_dir', 'cc_abs', 'cc_max', 'cc_norm', 'brain_area', 'field', 'oracle_emp_30hz', 'schoppe_cc_max_30hz', 'trial_fano_30hz', 'mean_rate_30hz', 'onset_tsi_clip', 'onset_tsi_fast', 'onset_tsi_scenecut', 'temp_sharpness_hf', 'lifetime_sparseness', 'acf_tau50_ms']:
            out[col] = np.where(has_d, out['ding_' + col], out[col])
        out['coreg_tier'] = np.where(has_d, 'ding_2025', out['coreg_tier'])
        out['use_session'] = np.where(has_d, out['ding_session'], out['session'])
        out['use_scan_idx'] = np.where(has_d, out['ding_scan_idx'], out['scan_idx'])
        out['use_unit_id'] = np.where(has_d, out['ding_unit_id'], out['unit_id'])
        return out

    df_m1 = attach_func(tgt_c1)
    df_m2 = attach_func(tgt_c2)
    df_m1.to_parquet(os.path.join(DATA_DIR, 'master_single_c1_pr1871.parquet'), index=False)
    df_m2.to_parquet(os.path.join(DATA_DIR, 'master_single_c2_expanded.parquet'), index=False)
    edges_c1.to_parquet(os.path.join(DATA_DIR, 'edges_agg_c1.parquet'), index=False)
    tri_c1.to_parquet(os.path.join(DATA_DIR, 'tri_ffi_c1.parquet'), index=False)
    edges_c2.to_parquet(os.path.join(DATA_DIR, 'edges_agg_c2.parquet'), index=False)
    tri_c2.to_parquet(os.path.join(DATA_DIR, 'tri_ffi_c2.parquet'), index=False)

    print(f'STEP 3B COMPLETE in {time.time()-t0:.1f}s!', flush=True)
    print(f'  C1 (N_exc={len(df_m1)}): Ding={df_m1["osi_iv"].notna().sum()}, Manual+Ding={(df_m1["coreg_tier"].isin(["ding_2025","manual_v4"])).sum()}, Total_2p={df_m1["oracle_emp_30hz"].notna().sum()}', flush=True)
    print(f'  C2 (N_exc={len(df_m2)}): Ding={df_m2["osi_iv"].notna().sum()}, Manual+Ding={(df_m2["coreg_tier"].isin(["ding_2025","manual_v4"])).sum()}, Total_2p={df_m2["oracle_emp_30hz"].notna().sum()}', flush=True)

if __name__ == '__main__':
    main()
