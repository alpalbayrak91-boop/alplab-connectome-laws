import os
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
import json, sys, time
sys.path.insert(0, '/var/tmp/w10_py')
import numpy as np
import pandas as pd
from scipy import sparse
import math
from scipy.special import stdtr as _stdtr

DATA_DIR = '/var/tmp/frontier_pilot_wave10_data'
OUT_DIR = '/home/alp/workspace/alplab-connectome-laws/pipelines/wave11_results'

def ols_cr1_cluster(y_arr, X_mat, cluster_arr):
    y = np.asarray(y_arr, dtype=np.float64)
    X = np.asarray(X_mat, dtype=np.float64)
    cl = np.asarray(cluster_arr, dtype=str)
    N, K = X.shape
    uniq = np.unique(cl)
    G = len(uniq)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    meat = np.zeros((K, K), dtype=np.float64)
    for g in uniq:
        m = (cl == g)
        score_g = X[m].T @ resid[m]
        meat += np.outer(score_g, score_g)
    dof = (G / max(1.0, G - 1.0)) * ((N - 1.0) / max(1.0, N - K))
    cov = dof * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(0.0, np.diag(cov)))
    z = beta / (se + 1e-15)
    p = np.array([float(math.erfc(abs(zv) / math.sqrt(2.0))) for zv in z])
    return beta, se, p, int(N), int(G)

def fast_cluster_boot_diff(df_a, df_b, val_col, cluster_col, n_boot=5000, seed=42):
    da = df_a[[val_col, cluster_col]].dropna().copy()
    db = df_b[[val_col, cluster_col]].dropna().copy()
    da[cluster_col] = da[cluster_col].astype(str)
    db[cluster_col] = db[cluster_col].astype(str)
    if len(da) < 3 or len(db) < 3:
        return {'status': 'insufficient_n', 'n_a': int(len(da)), 'n_b': int(len(db))}
    ga = da.groupby(cluster_col)[val_col]
    gb = db.groupby(cluster_col)[val_col]
    Sa, Na = ga.sum().to_numpy(dtype=np.float64), ga.count().to_numpy(dtype=np.float64)
    Sb, Nb = gb.sum().to_numpy(dtype=np.float64), gb.count().to_numpy(dtype=np.float64)
    Ga, Gb = len(Sa), len(Sb)
    xa, xb = da[val_col].to_numpy(dtype=np.float64), db[val_col].to_numpy(dtype=np.float64)
    obs_diff = float(np.mean(xa) - np.mean(xb))
    rng = np.random.default_rng(seed)
    Ma = rng.multinomial(Ga, np.full(Ga, 1.0 / Ga), size=n_boot).astype(np.float64)
    Mb = rng.multinomial(Gb, np.full(Gb, 1.0 / Gb), size=n_boot).astype(np.float64)
    boot_diffs = (Ma @ Sa) / np.maximum(Ma @ Na, 1.0) - (Mb @ Sb) / np.maximum(Mb @ Nb, 1.0)
    se_boot = float(np.std(boot_diffs, ddof=1))
    df_eff = max(2, Ga + Gb - 2)
    t_stat = obs_diff / (se_boot + 1e-15)
    p_two = float(2.0 * (1.0 - _stdtr(df_eff, abs(t_stat))))
    res = {
        'n_cells_a': int(len(xa)), 'n_clusters_a': int(Ga),
        'n_cells_b': int(len(xb)), 'n_clusters_b': int(Gb),
        'mean_a': float(np.mean(xa)), 'median_a': float(np.median(xa)),
        'cluster_mean_a': float(np.mean(Sa / Na)),
        'mean_b': float(np.mean(xb)), 'median_b': float(np.median(xb)),
        'cluster_mean_b': float(np.mean(Sb / Nb)),
        'diff_cell_mean': obs_diff,
        'cluster_boot_se': se_boot,
        'cluster_boot_ci95': [float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))],
        'p_cluster_two_sided': p_two,
    }
    # Closed-form Liang-Zeger CR1 cluster-robust OLS
    if Ga >= 2 and Gb >= 2:
        # Exact closed-form Liang-Zeger CR1 cluster-robust OLS variance for two-group y ~ grp
        G_tot = float(Ga + Gb)
        N_tot = float(len(xa) + len(xb))
        dof_scale = (G_tot / (G_tot - 1.0)) * ((N_tot - 1.0) / max(1.0, N_tot - 2.0))
        mean_a_val, mean_b_val = float(np.mean(xa)), float(np.mean(xb))
        meat_a = float(np.sum((Sa - Na * mean_a_val) ** 2)) / (float(len(xa)) ** 2)
        meat_b = float(np.sum((Sb - Nb * mean_b_val) ** 2)) / (float(len(xb)) ** 2)
        cr1_se = float(np.sqrt(max(0.0, dof_scale * (meat_a + meat_b))))
        z_cr1 = obs_diff / (cr1_se + 1e-15)
        res['cr1_beta'] = obs_diff
        res['cr1_se'] = cr1_se
        res['cr1_p'] = float(math.erfc(abs(z_cr1) / math.sqrt(2.0)))
    if np.all(xa > 0) and np.all(xb > 0):
        da_l = da.assign(lv=np.log2(xa))
        db_l = db.assign(lv=np.log2(xb))
        Sla = da_l.groupby(cluster_col)['lv'].sum().to_numpy(dtype=np.float64)
        Slb = db_l.groupby(cluster_col)['lv'].sum().to_numpy(dtype=np.float64)
        obs_log2 = float(np.mean(np.log2(xa)) - np.mean(np.log2(xb)))
        lboot = (Ma @ Sla) / np.maximum(Ma @ Na, 1.0) - (Mb @ Slb) / np.maximum(Mb @ Nb, 1.0)
        lse = float(np.std(lboot, ddof=1))
        res['diff_log2_octaves'] = obs_log2
        res['log2_cluster_se'] = lse
        res['log2_ci90'] = [float(np.percentile(lboot, 5.0)), float(np.percentile(lboot, 95.0))]
        for bound in [0.25, 0.35, 0.50]:
            t1 = (obs_log2 - (-bound)) / (lse + 1e-15)
            t2 = (bound - obs_log2) / (lse + 1e-15)
            res[f'p_log2_tost_{int(bound*100):02d}oct'] = float(max(1.0 - _stdtr(df_eff, t1), 1.0 - _stdtr(df_eff, t2)))
    return res

def run_p3():
    import xlrd
    t0 = time.time()
    out = {}
    eh_all = pd.read_csv(os.path.join(DATA_DIR, 'exc2026_human_ephys.csv'))
    mh_all = pd.read_csv(os.path.join(DATA_DIR, 'exc2026_human_meta.csv'))
    ld = pd.read_csv(os.path.join(DATA_DIR, 'LeeDalley_meta_v2.csv'))[['specimen_id_x', 'Donor', 'structure', 'lobe']].drop_duplicates('specimen_id_x')
    ld_map = dict(zip(ld['specimen_id_x'].astype(str), ld['Donor'].astype(str)))
    mh_id_map = dict(zip(mh_all['cell_id'].astype(str), mh_all['donor_name'].astype(str)))
    mh_nm_map = dict(zip(mh_all['cell_specimen_name'].astype(str), mh_all['donor_name'].astype(str)))
    eh_all['donor_name'] = [mh_id_map.get(str(s), ld_map.get(str(s), f'H_{i//5}')) for i, s in enumerate(eh_all['specimen_id'])]
    eh_all['Q_ratio'] = eh_all['combined_peak_impedance_chirp'] / eh_all['combined_input_resistance_SS']
    eh_all['tau_f_prod'] = eh_all['combined_tau'] * eh_all['combined_peak_freq_chirp'] * 1e-3

    sub_summary = {}
    for subc, g in eh_all.groupby('subclass_label_Hierarchical'):
        sub_summary[str(subc)] = {
            'n_cells': int(len(g)), 'n_donors': int(g['donor_name'].nunique()),
            'depth_norm_mean': round(float(g['depth_from_pia_norm'].dropna().mean()), 4),
            'Rin_MOhm_mean': round(float(g['combined_input_resistance_SS'].dropna().mean()), 2),
            'Rin_MOhm_median': round(float(g['combined_input_resistance_SS'].dropna().median()), 2),
            'tau_ms_mean': round(float(g['combined_tau'].dropna().mean()), 2),
            'sag_mean': round(float(g['combined_sag'].dropna().mean()), 4),
            'f_res_Hz_mean': round(float(g['combined_peak_freq_chirp'].dropna().mean()), 3),
            'f_res_Hz_sd': round(float(g['combined_peak_freq_chirp'].dropna().std()), 3),
            'Q_ratio_mean': round(float(g['Q_ratio'].dropna().mean()), 4),
            'tau_f_prod_mean': round(float(g['tau_f_prod'].dropna().mean()), 4),
            'UDR_mean': round(float(g['combined_upstroke_downstroke_ratio'].dropna().mean()), 3),
            'width_ms_mean': round(float(g['combined_width'].dropna().mean()), 4),
        }
    out['Human_1044_9Subclasses'] = sub_summary

    e_h = pd.read_csv(os.path.join(DATA_DIR, 'exc2026_cross_species_ephys.csv'))
    e_mac = pd.read_csv(os.path.join(DATA_DIR, 'exc2026_macaque_ephys.csv'))
    e_m = pd.read_csv(os.path.join(DATA_DIR, 'exc2026_mouse_ephys.csv'))
    mmac_all = pd.read_csv(os.path.join(DATA_DIR, 'exc2026_macaque_meta.csv'))
    mmac_map = dict(zip(mmac_all['cell_name'].astype(str), mmac_all['Donor'].astype(str)))
    e_h['donor_cluster'] = [mh_nm_map.get(str(n), mh_id_map.get(str(i), ld_map.get(str(i), f'H_{idx//4}'))) for idx, (n, i) in enumerate(zip(e_h['cell_specimen_name'], e_h['specimen_id']))]
    e_mac['donor_cluster'] = [mmac_map.get(str(n), '_'.join(str(n).split('_')[:2]) if '_' in str(n) else str(n)[:6]) for n in e_mac['cell_specimen_name']]
    e_m['donor_cluster'] = ['_'.join(str(n).split('_')[:2]) if '_' in str(n) else str(n)[:6] for n in e_m['cell_specimen_name']]
    e_3sp = pd.concat([e_h, e_mac, e_m], ignore_index=True)
    e_3sp['Q_ratio'] = e_3sp['combined_peak_impedance_chirp'] / e_3sp['combined_input_resistance_SS']
    e_3sp['tau_f_prod'] = e_3sp['combined_tau'] * e_3sp['combined_peak_freq_chirp'] * 1e-3

    out['Mouse_Cross_Lobe'] = {'structure': e_m['structure'].value_counts(dropna=False).to_dict() if 'structure' in e_m.columns else {}, 'cross_lobe': e_m['cross_lobe'].value_counts(dropna=False).to_dict() if 'cross_lobe' in e_m.columns else {}}
    blind_simpson = {}
    for feat in ['combined_peak_freq_chirp', 'combined_sag', 'combined_input_resistance_SS', 'Q_ratio', 'combined_updown_ratio', 'tau_f_prod']:
        blind_simpson[feat] = {
            'POOLED_Blind_L5_Human_vs_Macaque': fast_cluster_boot_diff(e_3sp[e_3sp['cross_species']=='human'], e_3sp[e_3sp['cross_species']=='macaque'], feat, 'donor_cluster'),
            'POOLED_Blind_L5_Human_vs_Mouse': fast_cluster_boot_diff(e_3sp[e_3sp['cross_species']=='human'], e_3sp[e_3sp['cross_species']=='mouse'], feat, 'donor_cluster'),
            'STRATIFIED_L5_IT_Human_vs_Macaque': fast_cluster_boot_diff(e_3sp[(e_3sp['cross_species']=='human')&(e_3sp['cross_subclass']=='L5 IT')], e_3sp[(e_3sp['cross_species']=='macaque')&(e_3sp['cross_subclass']=='L5 IT')], feat, 'donor_cluster'),
            'STRATIFIED_L5_IT_Human_vs_Mouse': fast_cluster_boot_diff(e_3sp[(e_3sp['cross_species']=='human')&(e_3sp['cross_subclass']=='L5 IT')], e_3sp[(e_3sp['cross_species']=='mouse')&(e_3sp['cross_subclass']=='L5 IT')], feat, 'donor_cluster'),
            'STRATIFIED_L5_ET_Human_vs_Macaque': fast_cluster_boot_diff(e_3sp[(e_3sp['cross_species']=='human')&(e_3sp['cross_subclass']=='L5 ET')], e_3sp[(e_3sp['cross_species']=='macaque')&(e_3sp['cross_subclass']=='L5 ET')], feat, 'donor_cluster'),
            'STRATIFIED_L5_ET_Human_vs_Mouse': fast_cluster_boot_diff(e_3sp[(e_3sp['cross_species']=='human')&(e_3sp['cross_subclass']=='L5 ET')], e_3sp[(e_3sp['cross_species']=='mouse')&(e_3sp['cross_subclass']=='L5 ET')], feat, 'donor_cluster'),
        }
    out['CrossSpecies_L5_DonorClustered_and_Simpson'] = blind_simpson

    hm = pd.read_csv(os.path.join(DATA_DIR, 'berg2021_human_mouse_ephys.csv'))
    pmh = pd.read_csv(os.path.join(DATA_DIR, 'patchseq_meta_human_berg2021.csv'))[['cell_specimen_id', 'donor_id', 'depth_from_pia_um']]
    pmm = pd.read_csv(os.path.join(DATA_DIR, 'patchseq_meta_mouse_gouwens2020.csv'))
    m_dcol = 'donor_id' if 'donor_id' in pmm.columns else ('donor_name' if 'donor_name' in pmm.columns else pmm.columns[0])
    hm_h = pd.merge(hm, pmh, left_on='specimen_id', right_on='cell_specimen_id', how='inner')
    hm_m = pd.merge(hm, pmm[['cell_specimen_id', m_dcol]].rename(columns={m_dcol: 'donor_id'}), left_on='specimen_id', right_on='cell_specimen_id', how='inner')
    berg_donor = {}
    for feat in ['sag', 'upstroke_downstroke_ratio_long_square', 'input_resistance', 'tau', 'width_long_square', 'rheobase_i']:
        berg_donor[feat] = fast_cluster_boot_diff(hm_h, hm_m, feat, 'donor_id')
    hm_hd = hm_h.dropna(subset=['depth_from_pia_um', 'upstroke_downstroke_ratio_long_square', 'sag', 'donor_id']).copy()
    X_dep = np.column_stack([np.ones(len(hm_hd)), hm_hd['depth_from_pia_um'].to_numpy(dtype=np.float64)])
    bu, _, pu, _, _ = ols_cr1_cluster(hm_hd['upstroke_downstroke_ratio_long_square'].to_numpy(), X_dep, hm_hd['donor_id'].astype(str))
    bs, _, ps, _, _ = ols_cr1_cluster(hm_hd['sag'].to_numpy(), X_dep, hm_hd['donor_id'].astype(str))
    berg_donor['within_human_depth_CR1'] = {
        'n_cells': int(len(hm_hd)), 'n_donors': int(hm_hd['donor_id'].nunique()),
        'udr_slope_per_100um': float(bu[1] * 100.0), 'udr_p': float(pu[1]),
        'sag_slope_per_100um': float(bs[1] * 100.0), 'sag_p': float(ps[1]),
    }
    out['Berg2021_DonorClustered'] = berg_donor

    wb = xlrd.open_workbook(os.path.join(DATA_DIR, 'kalmbach2021_human_l5_ephys.xls'))
    sh = wb.sheet_by_name('Ephys.csv')
    ke = pd.DataFrame([sh.row_values(r) for r in range(1, sh.nrows)], columns=sh.row_values(0))
    for c in ['SSRn', 'Sag_ratio', 'Fr', 'Q', 'AP_HW', 'max_dvdt', 'min_dvdt']:
        ke[c] = pd.to_numeric(ke[c], errors='coerce')
    ke['donor_cluster'] = [str(x).split('_')[0] if '_' in str(x) else str(x)[:7] for x in ke['cell_name']]
    ke['is_ET'] = ke['topLeaf_label'].astype(str).str.contains('FEZF2|ET', case=False, na=False) & (~ke['topLeaf_label'].astype(str).str.contains('RORB|THEMIS|FREM', case=False, na=False))
    out['Kalmbach2021_34C_ET_vs_IT'] = {
        'n_total': int(len(ke)), 'n_ET': int(ke['is_ET'].sum()), 'n_IT': int((~ke['is_ET']).sum()),
        'Fr_ET_vs_IT': fast_cluster_boot_diff(ke[ke['is_ET']], ke[~ke['is_ET']], 'Fr', 'donor_cluster'),
        'Sag_ET_vs_IT': fast_cluster_boot_diff(ke[ke['is_ET']], ke[~ke['is_ET']], 'Sag_ratio', 'donor_cluster'),
        'SSRn_ET_vs_IT': fast_cluster_boot_diff(ke[ke['is_ET']], ke[~ke['is_ET']], 'SSRn', 'donor_cluster'),
    }
    prim = e_3sp[e_3sp['cross_species'].isin(['human', 'macaque']) & e_3sp['cross_subclass'].isin(['L5 IT', 'L5 ET'])].copy()
    pr_rin = prim.dropna(subset=['combined_input_resistance_SS', 'donor_cluster']).copy()
    h_r = (pr_rin['cross_species'] == 'human').astype(np.float64).to_numpy()
    it_r = (pr_rin['cross_subclass'] == 'L5 IT').astype(np.float64).to_numpy()
    yr = pr_rin['combined_input_resistance_SS'].to_numpy(dtype=np.float64)
    clr = pr_rin['donor_cluster'].astype(str).to_numpy()
    b_ru, _, p_ru, n_ru, g_ru = ols_cr1_cluster(yr, np.column_stack([np.ones(len(yr)), h_r]), clr)
    b_ra, _, p_ra, _, _ = ols_cr1_cluster(yr, np.column_stack([np.ones(len(yr)), h_r, it_r]), clr)
    b_ri, _, p_ri, _, _ = ols_cr1_cluster(np.log2(yr), np.column_stack([np.ones(len(yr)), h_r, it_r, h_r * it_r]), clr)
    pr_fr = prim.dropna(subset=['combined_peak_freq_chirp', 'donor_cluster']).copy()
    h_f = (pr_fr['cross_species'] == 'human').astype(np.float64).to_numpy()
    it_f = (pr_fr['cross_subclass'] == 'L5 IT').astype(np.float64).to_numpy()
    yf = pr_fr['combined_peak_freq_chirp'].to_numpy(dtype=np.float64)
    clf = pr_fr['donor_cluster'].astype(str).to_numpy()
    b_fu, _, p_fu, _, _ = ols_cr1_cluster(yf, np.column_stack([np.ones(len(yf)), h_f]), clf)
    b_fa, _, p_fa, _, _ = ols_cr1_cluster(yf, np.column_stack([np.ones(len(yf)), h_f, it_f]), clf)
    out['Multivariable_DonorClustered_CR1_Deconfounding'] = {
        'n_primate_L5_cells_rin': n_ru,
        'n_primate_donors_rin': g_ru,
        'rin_unadjusted_human_beta_mohm': round(float(b_ru[1]), 3),
        'rin_unadjusted_cr1_p': float(p_ru[1]),
        'rin_adjusted_human_beta_mohm': round(float(b_ra[1]), 3),
        'rin_adjusted_human_cr1_p': float(p_ra[1]),
        'rin_adjusted_IT_vs_ET_beta_mohm': round(float(b_ra[2]), 3),
        'rin_adjusted_IT_vs_ET_cr1_p': float(p_ra[2]),
        'rin_pct_blind_gap_explained_by_IT_mixture': round(float((1.0 - b_ra[1] / b_ru[1]) * 100.0), 2),
        'log2_rin_ET_human_vs_macaque_oct': round(float(b_ri[1]), 4),
        'log2_rin_species_x_IT_interaction_oct': round(float(b_ri[3]), 4),
        'log2_rin_species_x_IT_interaction_cr1_p': float(p_ri[3]),
        'fres_unadjusted_human_beta_hz': round(float(b_fu[1]), 4),
        'fres_unadjusted_cr1_p': float(p_fu[1]),
        'fres_adjusted_human_beta_hz': round(float(b_fa[1]), 4),
        'fres_adjusted_human_cr1_p': float(p_fa[1]),
        'fres_adjusted_IT_vs_ET_beta_hz': round(float(b_fa[2]), 4),
        'fres_adjusted_IT_vs_ET_cr1_p': float(p_fa[2]),
    }
    out['elapsed_sec'] = round(time.time() - t0, 2)
    p_out = os.path.join(OUT_DIR, 'kural9_paper3_hardened.json')
    json.dump(out, open(p_out, 'w'), indent=2)
    print('SAVED_P3', p_out, out['elapsed_sec'], 's', flush=True)

def eff_rank_and_curve(A):
    gram = (A @ A.T) if (A.shape[0] <= A.shape[1]) else (A.T @ A)
    s2 = np.maximum(0.0, np.linalg.eigvalsh(gram)[::-1])
    tot = float(np.sum(s2))
    if tot <= 0:
        return 0.0, 0.0, {}
    p = s2 / tot
    p_pos = p[p > 1e-15]
    er = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    pr = float(1.0 / np.sum(p_pos ** 2))
    cum = np.cumsum(p)
    curve = {str(k): round(float(cum[min(k - 1, len(cum) - 1)]), 5) for k in [1, 2, 5, 10, 20, 50, 100, 200, 400, 800]}
    return er, pr, curve

def eval_connectome_fast(name, role, nt, pre_idx, post_idx, weights):
    t0 = time.time()
    N = len(role)
    d_in_all = np.bincount(post_idx, weights=weights, minlength=N).astype(np.float64)
    d_in_safe = np.where(d_in_all > 0, d_in_all, 1.0)
    idx_dn = np.where(role == 'DN')[0]
    idx_an = np.where(role == 'AN')[0]
    idx_vnc = np.where(role == 'VNC_INT')[0]
    idx_mot = np.where(role == 'MOTOR')[0]
    idx_dn_ach = idx_dn[nt[idx_dn] == 'acetylcholine']
    vnc_known = np.isin(nt[idx_vnc], ['acetylcholine', 'gaba', 'glutamate'])
    idx_vnc_known = idx_vnc[vnc_known]
    vnc_known_gaba = (nt[idx_vnc_known] == 'gaba').astype(np.float64)
    out_ds = {'dataset': name, 'n_DN': int(len(idx_dn)), 'n_AN_pure': int(len(idx_an)), 'n_MOTOR': int(len(idx_mot)), 'n_VNC_INT': int(len(idx_vnc)), 'thresholds': {}}
    for w_min in [3, 5, 10]:
        m = (weights >= w_min) & (pre_idx != post_idx)
        u, v, w = pre_idx[m], post_idx[m], weights[m].astype(np.float64)
        wf = w / d_in_safe[v]
        Wf = sparse.csr_matrix((wf, (v, u)), shape=(N, N)).tocsc()
        Wr = sparse.csr_matrix((w, (v, u)), shape=(N, N)).tocsc()
        def sub(M, r, c):
            return M[:, c].tocsr()[r, :]
        J_an = (sub(Wf, idx_an, idx_dn) + sub(Wf, idx_an, idx_vnc) @ sub(Wf, idx_vnc, idx_dn)).toarray()
        J_mot = (sub(Wf, idx_mot, idx_dn) + sub(Wf, idx_mot, idx_vnc) @ sub(Wf, idx_vnc, idx_dn)).toarray()
        er_an_full, pr_an_full, curve_an = eff_rank_and_curve(J_an)
        er_mot_full, pr_mot_full, curve_mot = eff_rank_and_curve(J_mot)
        k_sub = min(800, len(idx_an), len(idx_mot))
        rng = np.random.default_rng(42 + w_min)
        er_an_sub, er_mot_sub = np.empty(12), np.empty(12)
        for b in range(12):
            ia = rng.choice(len(idx_an), size=k_sub, replace=False)
            im = rng.choice(len(idx_mot), size=k_sub, replace=False)
            er_an_sub[b], _, _ = eff_rank_and_curve(J_an[ia, :])
            er_mot_sub[b], _, _ = eff_rank_and_curve(J_mot[im, :])
        T_vnc_dn = np.asarray(sub(Wr, idx_vnc_known, idx_dn_ach).sum(axis=1)).ravel()
        T_an_vnc = np.asarray(sub(Wr, idx_an, idx_vnc_known).sum(axis=0)).ravel()
        T_mot_vnc = np.asarray(sub(Wr, idx_mot, idx_vnc_known).sum(axis=0)).ravel()
        flux_an = T_vnc_dn * T_an_vnc
        flux_mot = T_vnc_dn * T_mot_vnc
        gaba_frac_an = float(np.sum(flux_an * vnc_known_gaba) / (np.sum(flux_an) + 1e-15))
        gaba_frac_mot = float(np.sum(flux_mot * vnc_known_gaba) / (np.sum(flux_mot) + 1e-15))
        obs_gdiff = gaba_frac_an - gaba_frac_mot
        P_mat = np.array([rng.permutation(vnc_known_gaba) for _ in range(1000)])
        d_perms = (P_mat @ flux_an) / (np.sum(flux_an) + 1e-15) - (P_mat @ flux_mot) / (np.sum(flux_mot) + 1e-15)
        cnt_p = int(np.sum(d_perms >= obs_gdiff))
        out_ds['thresholds'][f'w_ge_{w_min}'] = {
            'full_R_eff_AN': round(er_an_full, 3),
            'full_R_eff_MOTOR': round(er_mot_full, 3),
            'full_ratio_AN_over_MOTOR': round(float(er_an_full / max(er_mot_full, 1e-9)), 3),
            'equal_k': int(k_sub),
            'equal_k_R_eff_AN_mean': round(float(np.mean(er_an_sub)), 3),
            'equal_k_R_eff_AN_sd': round(float(np.std(er_an_sub)), 3),
            'equal_k_R_eff_MOTOR_mean': round(float(np.mean(er_mot_sub)), 3),
            'equal_k_R_eff_MOTOR_sd': round(float(np.std(er_mot_sub)), 3),
            'equal_k_ratio_mean': round(float(np.mean(er_an_sub / np.maximum(er_mot_sub, 1e-9))), 3),
            'cum_var_AN': curve_an,
            'cum_var_MOTOR': curve_mot,
            'twohop_DN_ACh_via_VNC_GABA_frac_to_AN': round(gaba_frac_an, 5),
            'twohop_DN_ACh_via_VNC_GABA_frac_to_MOTOR': round(gaba_frac_mot, 5),
            'twohop_GABA_diff_AN_minus_MOTOR': round(float(obs_gdiff), 5),
            'twohop_GABA_perm_p': round(float((1 + cnt_p) / 1001.0), 6),
        }
    out_ds['elapsed_sec'] = round(time.time() - t0, 2)
    return out_ds

def run_p4():
    import pyarrow.feather as feather
    t0 = time.time()
    out = {}
    ann_m = pd.read_feather(os.path.join(DATA_DIR, 'mcns_v09_annot.feather'), columns=['bodyId', 'superclass'])
    nt_m = pd.read_feather(os.path.join(DATA_DIR, 'mcns_v09_nt.feather'), columns=['body', 'consensus_nt']).drop_duplicates('body')
    merged_nt = pd.merge(ann_m[['bodyId']], nt_m[['body', 'consensus_nt']], left_on='bodyId', right_on='body', how='left')
    nt_clean_m = merged_nt['consensus_nt'].fillna('unclear').astype(str).str.lower().to_numpy()
    sc_m = ann_m['superclass'].fillna('None').to_numpy()
    role_m = np.full(len(ann_m), 'OTHER', dtype=object)
    role_m[sc_m == 'descending_neuron'] = 'DN'
    role_m[sc_m == 'ascending_neuron'] = 'AN'
    role_m[sc_m == 'sensory_ascending'] = 'SA'
    role_m[sc_m == 'vnc_intrinsic'] = 'VNC_INT'
    role_m[np.isin(sc_m, ['vnc_motor', 'vnc_efferent'])] = 'MOTOR'
    b_ids_m = ann_m['bodyId'].to_numpy().astype(np.int64)
    order_m = np.argsort(b_ids_m)
    b_sorted_m = b_ids_m[order_m]
    wt_tbl = feather.read_table(os.path.join(DATA_DIR, 'mcns_v09_weights.feather'), memory_map=True)
    pre_raw = wt_tbl['body_pre'].to_numpy().astype(np.int64)
    post_raw = wt_tbl['body_post'].to_numpy().astype(np.int64)
    w_raw = wt_tbl['weight'].to_numpy().astype(np.int32)
    del wt_tbl
    ipre = np.searchsorted(b_sorted_m, pre_raw)
    ipost = np.searchsorted(b_sorted_m, post_raw)
    NM = len(b_ids_m)
    valid_m = (ipre < NM) & (ipost < NM) & (b_sorted_m[np.minimum(ipre, NM - 1)] == pre_raw) & (b_sorted_m[np.minimum(ipost, NM - 1)] == post_raw)
    out['MaleCNS_v0.9'] = eval_connectome_fast('MaleCNS_v0.9', role_m, nt_clean_m, order_m[ipre[valid_m]].astype(np.int32), order_m[ipost[valid_m]].astype(np.int32), w_raw[valid_m])

    bm = pd.read_feather(os.path.join(DATA_DIR, 'banc_888_meta.feather'))
    be = pd.read_feather(os.path.join(DATA_DIR, 'banc_888_edgelist.feather'))
    id_col = 'root_id' if 'root_id' in bm.columns else bm.columns[0]
    sc_col = 'super_class' if 'super_class' in bm.columns else ('superclass' if 'superclass' in bm.columns else 'cell_class')
    nt_col = [c for c in bm.columns if 'nt' in c.lower() or 'neurotransmitter' in c.lower()][0]
    sc_b = bm[sc_col].fillna('None').astype(str).str.lower().to_numpy()
    role_b = np.full(len(bm), 'OTHER', dtype=object)
    role_b[np.char.find(sc_b.astype(str), 'descending') >= 0] = 'DN'
    role_b[(np.char.find(sc_b.astype(str), 'ascending') >= 0) & (np.char.find(sc_b.astype(str), 'sensory') < 0)] = 'AN'
    role_b[(np.char.find(sc_b.astype(str), 'sensory_ascending') >= 0) | ((np.char.find(sc_b.astype(str), 'sensory') >= 0) & (np.char.find(sc_b.astype(str), 'ascending') >= 0))] = 'SA'
    role_b[np.isin(sc_b, ['vnc_intrinsic', 'ventral_nerve_cord_intrinsic'])] = 'VNC_INT'
    role_b[(np.char.find(sc_b.astype(str), 'motor') >= 0) | (np.char.find(sc_b.astype(str), 'vnc_efferent') >= 0) | (sc_b == 'effector')] = 'MOTOR'
    nt_b = bm[nt_col].fillna('unclear').astype(str).str.lower().to_numpy()
    nt_b = np.where(np.char.find(nt_b.astype(str), 'ach') >= 0, 'acetylcholine', nt_b)
    b_ids_b = bm[id_col].to_numpy().astype(np.int64)
    order_b = np.argsort(b_ids_b)
    b_sorted_b = b_ids_b[order_b]
    pcol = 'pre_pt_root_id' if 'pre_pt_root_id' in be.columns else be.columns[0]
    qcol = 'post_pt_root_id' if 'post_pt_root_id' in be.columns else be.columns[1]
    wcol = [c for c in be.columns if c not in (pcol, qcol)][0]
    pre_b, post_b, wb_arr = be[pcol].to_numpy().astype(np.int64), be[qcol].to_numpy().astype(np.int64), be[wcol].to_numpy().astype(np.int32)
    ipb, iqb = np.searchsorted(b_sorted_b, pre_b), np.searchsorted(b_sorted_b, post_b)
    NB = len(b_ids_b)
    vb = (ipb < NB) & (iqb < NB) & (b_sorted_b[np.minimum(ipb, NB - 1)] == pre_b) & (b_sorted_b[np.minimum(iqb, NB - 1)] == post_b)
    out['BANC_v888'] = eval_connectome_fast('BANC_v888', role_b, nt_b, order_b[ipb[vb]].astype(np.int32), order_b[iqb[vb]].astype(np.int32), wb_arr[vb])
    out['elapsed_sec'] = round(time.time() - t0, 2)
    p_out = os.path.join(OUT_DIR, 'kural9_paper4_hardened.json')
    json.dump(out, open(p_out, 'w'), indent=2)
    print('SAVED_P4', p_out, out['elapsed_sec'], 's', flush=True)

def run_p3_subsample(csv_path: str, n_boot: int = 2000, seed: int = 20261207) -> dict:
    e_3sp = pd.read_csv(csv_path)
    out_sub = {}
    for feat in ['combined_input_resistance_SS', 'combined_sag', 'combined_peak_freq_chirp', 'combined_updown_ratio']:
        out_sub[feat] = {
            'POOLED_Blind_L5_Human_vs_Macaque': fast_cluster_boot_diff(
                e_3sp[e_3sp['cross_species'] == 'human'],
                e_3sp[e_3sp['cross_species'] == 'macaque'],
                feat, 'donor_cluster', n_boot=n_boot, seed=seed
            ),
            'STRATIFIED_L5_ET_Human_vs_Macaque': fast_cluster_boot_diff(
                e_3sp[(e_3sp['cross_species'] == 'human') & (e_3sp['cross_subclass'] == 'L5 ET')],
                e_3sp[(e_3sp['cross_species'] == 'macaque') & (e_3sp['cross_subclass'] == 'L5 ET')],
                feat, 'donor_cluster', n_boot=n_boot, seed=seed
            ),
            'STRATIFIED_L5_ET_Human_vs_Mouse': fast_cluster_boot_diff(
                e_3sp[(e_3sp['cross_species'] == 'human') & (e_3sp['cross_subclass'] == 'L5 ET')],
                e_3sp[(e_3sp['cross_species'] == 'mouse') & (e_3sp['cross_subclass'] == 'L5 ET')],
                feat, 'donor_cluster', n_boot=n_boot, seed=seed
            ),
        }
    return out_sub


if __name__ == '__main__':
    if '--subsample-input' in sys.argv:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument('--subsample-input', required=True)
        ap.add_argument('--output', default='')
        ap.add_argument('--n-boot', type=int, default=2000)
        ap.add_argument('--seed', type=int, default=20261207)
        args = ap.parse_args()
        res_sub = run_p3_subsample(args.subsample_input, n_boot=args.n_boot, seed=args.seed)
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as fp:
                json.dump(res_sub, fp, indent=2)
        print(json.dumps(res_sub, indent=2))
        sys.exit(0)
    mode = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if mode in ('p3', 'both'):
        run_p3()
    if mode in ('p4', 'both'):
        run_p4()
