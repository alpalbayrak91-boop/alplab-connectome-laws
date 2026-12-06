import json
import os
import sys
import time
sys.path.insert(0, '/var/tmp/w10_py')
import numpy as np
import pandas as pd
import xlrd
from scipy.stats import mannwhitneyu, spearmanr, pearsonr, kruskal, t as student_t

DATA_DIR = '/var/tmp/frontier_pilot_wave10_data'
OUT_DIR = '/home/alp/workspace/work/frontier_pilot_wave10'
os.makedirs(OUT_DIR, exist_ok=True)

def cohens_d(x, y):
    nx, ny = len(x), len(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    pooled = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    return float((np.mean(x) - np.mean(y)) / pooled) if pooled > 0 else 0.0

def perm_diff_means(x, y, n_perm=5000, seed=42):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) < 3 or len(y) < 3:
        return {'n_human': int(len(x)), 'n_mouse': int(len(y)), 'p_perm_5k': 1.0}
    rng = np.random.default_rng(seed)
    obs = float(np.mean(x) - np.mean(y))
    comb = np.concatenate([x, y])
    tot_sum = float(np.sum(comb))
    nx = len(x)
    n_tot = len(comb)
    ny = n_tot - nx
    diffs = np.empty(n_perm, dtype=np.float64)
    buf = comb.copy()
    for i in range(n_perm):
        rng.shuffle(buf)
        sx = float(np.sum(buf[:nx]))
        diffs[i] = (sx / nx) - ((tot_sum - sx) / ny)
    p_perm = float((1 + np.sum(np.abs(diffs) >= abs(obs))) / (n_perm + 1))
    d = cohens_d(x, y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    pooled = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    se = np.sqrt(vx / nx + vy / ny)
    bound = 0.30 * pooled
    df_welch = (vx / nx + vy / ny) ** 2 / ((vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1) + 1e-15)
    t1 = (obs - (-bound)) / (se + 1e-15)
    t2 = (bound - obs) / (se + 1e-15)
    p_tost = float(max(1.0 - student_t.cdf(t1, df_welch), 1.0 - student_t.cdf(t2, df_welch)))
    mwu_p = float(mannwhitneyu(x, y, alternative='two-sided').pvalue)
    return {
        'n_human': int(nx),
        'n_mouse': int(ny),
        'mean_human': float(np.mean(x)),
        'median_human': float(np.median(x)),
        'sd_human': float(np.std(x, ddof=1)),
        'mean_mouse': float(np.mean(y)),
        'median_mouse': float(np.median(y)),
        'sd_mouse': float(np.std(y, ddof=1)),
        'fold_human_over_mouse': float(np.mean(x) / np.mean(y)) if np.mean(y) != 0 else np.nan,
        'cohens_d': d,
        'p_perm_5k': p_perm,
        'p_mannwhitney': mwu_p,
        'p_tost_equiv_03sd': p_tost,
    }

def perm_spearman(x, y, n_perm=5000, seed=42):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 6 or np.std(x) == 0 or np.std(y) == 0:
        return {'n': int(len(x)), 'spearman_rho': np.nan, 'p_perm_5k': 1.0}
    rho, p_asymp = spearmanr(x, y)
    r_lin, _ = pearsonr(x, y)
    slope = float(np.polyfit(x, y, 1)[0])
    rng = np.random.default_rng(seed)
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    rx = (rx - np.mean(rx)) / np.std(rx)
    ry = (ry - np.mean(ry)) / np.std(ry)
    n = len(rx)
    cnt = 0
    buf = ry.copy()
    for _ in range(n_perm):
        rng.shuffle(buf)
        if abs(float(np.dot(rx, buf)) / n) >= abs(rho):
            cnt += 1
    return {
        'n': int(n),
        'spearman_rho': float(rho),
        'pearson_r': float(r_lin),
        'ols_slope': slope,
        'p_perm_5k': float((1 + cnt) / (n_perm + 1)),
        'p_asymp': float(p_asymp),
    }

def main():
    t0 = time.time()
    out = {}

    # 1. BERG ET AL. NATURE 2021: Human (n=316) vs Mouse (n=131) L2/3 Pyramidal
    hm = pd.read_csv(os.path.join(DATA_DIR, 'berg2021_human_mouse_ephys.csv'))
    pmh = pd.read_csv(os.path.join(DATA_DIR, 'patchseq_meta_human_berg2021.csv'))
    pmm = pd.read_csv(os.path.join(DATA_DIR, 'patchseq_meta_mouse_gouwens2020.csv'))
    h_ids = set(pmh['cell_specimen_id'])
    m_ids = set(pmm['cell_specimen_id'])
    hm['species'] = np.where(hm['specimen_id'].isin(h_ids), 'human', np.where(hm['specimen_id'].isin(m_ids), 'mouse', 'other'))
    hm['delta_v_thresh_mv'] = hm['threshold_v_long_square'] - hm['v_baseline']
    hm['ohm_rheo_drive_mv'] = hm['rheobase_i'] * hm['input_resistance'] * 1e-3
    hm['rectification_gain_ratio'] = hm['ohm_rheo_drive_mv'] / hm['delta_v_thresh_mv']
    hm['tau_over_ap_width'] = hm['tau'] / hm['width_long_square']

    berg_features = [
        'sag', 'upstroke_downstroke_ratio_long_square', 'upstroke_long_square', 'downstroke_long_square',
        'width_long_square', 'input_resistance', 'rheobase_i', 'tau', 'v_baseline', 'threshold_v_long_square',
        'delta_v_thresh_mv', 'peak_v_long_square_rel', 'fast_trough_v_long_square_rel', 'fi_fit_slope',
        'adapt_mean', 'latency_rheo', 'ohm_rheo_drive_mv', 'rectification_gain_ratio', 'tau_over_ap_width'
    ]
    berg_res = {}
    h_sub = hm[hm['species'] == 'human']
    m_sub = hm[hm['species'] == 'mouse']
    for col in berg_features:
        berg_res[col] = perm_diff_means(h_sub[col], m_sub[col], n_perm=5000, seed=101)

    hr = pd.read_csv(os.path.join(DATA_DIR, 'berg2021_human_L23_raw.csv'))
    mr = pd.read_csv(os.path.join(DATA_DIR, 'berg2021_mouse_L23_raw.csv'))
    hr['species'] = 'human'
    mr['species'] = 'mouse'
    morph_both = pd.concat([hr, mr], ignore_index=True)
    morph_both['total_dend_surface'] = morph_both['apical_dendrite_total_surface_none'].fillna(0) + morph_both['basal_dendrite_total_surface_none'].fillna(0)
    morph_both['total_dend_length'] = morph_both['apical_dendrite_total_length_none'].fillna(0) + morph_both['basal_dendrite_total_length_none'].fillna(0)
    hm_morph = pd.merge(hm, morph_both, on=['specimen_id', 'species'], how='inner')
    hm_morph['specific_Rm_proxy'] = hm_morph['input_resistance'] * hm_morph['total_dend_surface']

    morph_res = {}
    for mcol in ['apical_dendrite_max_path_distance_none', 'total_dend_length', 'total_dend_surface', 'apical_dendrite_average_diameter_none', 'specific_Rm_proxy']:
        morph_res[mcol] = perm_diff_means(hm_morph[hm_morph['species'] == 'human'][mcol], hm_morph[hm_morph['species'] == 'mouse'][mcol], n_perm=5000, seed=102)

    morph_couplings = {
        'pooled_L_apical_vs_updown_ratio': perm_spearman(hm_morph['apical_dendrite_max_path_distance_none'], hm_morph['upstroke_downstroke_ratio_long_square']),
        'pooled_L_apical_vs_sag': perm_spearman(hm_morph['apical_dendrite_max_path_distance_none'], hm_morph['sag']),
        'pooled_L_apical_vs_Rin': perm_spearman(hm_morph['apical_dendrite_max_path_distance_none'], hm_morph['input_resistance']),
        'pooled_L_apical_vs_tau': perm_spearman(hm_morph['apical_dendrite_max_path_distance_none'], hm_morph['tau']),
        'human_within_L_apical_vs_updown_ratio': perm_spearman(hm_morph[hm_morph['species']=='human']['apical_dendrite_max_path_distance_none'], hm_morph[hm_morph['species']=='human']['upstroke_downstroke_ratio_long_square']),
        'human_within_L_apical_vs_sag': perm_spearman(hm_morph[hm_morph['species']=='human']['apical_dendrite_max_path_distance_none'], hm_morph[hm_morph['species']=='human']['sag']),
        'human_within_L_apical_vs_Rin': perm_spearman(hm_morph[hm_morph['species']=='human']['apical_dendrite_max_path_distance_none'], hm_morph[hm_morph['species']=='human']['input_resistance']),
    }
    out['Berg2021_L23_Pyramidal'] = {'ephys_comparisons': berg_res, 'morpho_comparisons': morph_res, 'morpho_ephys_couplings': morph_couplings}

    # 2. ALLEN 2026 THREE-SPECIES (Human, Macaque, Mouse) L5 IT & L5 ET + Chirp!
    e_h = pd.read_csv(os.path.join(DATA_DIR, 'exc2026_cross_species_ephys.csv'))
    e_mac = pd.read_csv(os.path.join(DATA_DIR, 'exc2026_macaque_ephys.csv'))
    e_m = pd.read_csv(os.path.join(DATA_DIR, 'exc2026_mouse_ephys.csv'))
    e_3sp = pd.concat([e_h, e_mac, e_m], ignore_index=True)
    e_3sp['Q_impedance_ratio'] = e_3sp['combined_peak_impedance_chirp'] / e_3sp['combined_input_resistance_SS']
    e_3sp['inductive_phase_tau_f'] = e_3sp['combined_tau'] * e_3sp['combined_peak_freq_chirp'] * 1e-3
    e_3sp['delta_v_thresh'] = e_3sp['combined_ap_threshold'] - e_3sp['combined_baseline']

    res_3sp = {}
    for subc in ['L5 IT', 'L5 ET']:
        sub_df = e_3sp[e_3sp['cross_subclass'] == subc]
        res_3sp[subc] = {}
        for col in ['combined_sag', 'combined_peak_freq_chirp', 'Q_impedance_ratio', 'inductive_phase_tau_f',
                    'combined_updown_ratio', 'combined_upstroke', 'combined_downstroke', 'combined_width',
                    'combined_input_resistance_SS', 'combined_tau', 'combined_ap_threshold', 'combined_baseline', 'combined_ap_height', 'delta_v_thresh']:
            vh = sub_df[sub_df['cross_species'] == 'human'][col].dropna().to_numpy()
            vmac = sub_df[sub_df['cross_species'] == 'macaque'][col].dropna().to_numpy()
            vm = sub_df[sub_df['cross_species'] == 'mouse'][col].dropna().to_numpy()
            hm_stat = perm_diff_means(vh, vm, n_perm=5000, seed=202)
            hm_stat['n_macaque'] = int(len(vmac))
            hm_stat['mean_macaque'] = float(np.mean(vmac)) if len(vmac) else np.nan
            hm_stat['median_macaque'] = float(np.median(vmac)) if len(vmac) else np.nan
            if len(vh) >= 3 and len(vmac) >= 3 and len(vm) >= 3:
                hm_stat['kruskal_3species_p'] = float(kruskal(vh, vmac, vm).pvalue)
            res_3sp[subc][col] = hm_stat

    d_h = pd.read_csv(os.path.join(DATA_DIR, 'exc2026_human_dendrite.csv'))
    d_mac = pd.read_csv(os.path.join(DATA_DIR, 'exc2026_macaque_dendrite.csv'))
    d_m = pd.read_csv(os.path.join(DATA_DIR, 'exc2026_mouse_dendrite.csv'))
    res_3sp['apical_dendrite_max_path_distance_3species'] = {
        'human_mean_um': float(d_h['apical_dendrite_max_path_distance'].dropna().mean()),
        'human_n': int(d_h['apical_dendrite_max_path_distance'].dropna().shape[0]),
        'macaque_mean_um': float(d_mac['apical_dendrite_max_path_distance'].dropna().mean()),
        'macaque_n': int(d_mac['apical_dendrite_max_path_distance'].dropna().shape[0]),
        'mouse_mean_um': float(d_m['apical_dendrite_max_path_distance'].dropna().mean()),
        'mouse_n': int(d_m['apical_dendrite_max_path_distance'].dropna().shape[0]),
        'human_vs_mouse': perm_diff_means(d_h['apical_dendrite_max_path_distance'], d_m['apical_dendrite_max_path_distance'], n_perm=5000, seed=203),
    }
    eh_all = pd.read_csv(os.path.join(DATA_DIR, 'exc2026_human_ephys.csv'))
    res_3sp['human_1044_depth_couplings'] = {
        'n_total': int(len(eh_all)),
        'depth_vs_sag': perm_spearman(eh_all['depth_from_pia_norm'], eh_all['combined_sag']),
        'depth_vs_chirp_freq': perm_spearman(eh_all['depth_from_pia_norm'], eh_all['combined_peak_freq_chirp']),
        'depth_vs_updown_ratio': perm_spearman(eh_all['depth_from_pia_norm'], eh_all['combined_upstroke_downstroke_ratio']),
        'depth_vs_tau': perm_spearman(eh_all['depth_from_pia_norm'], eh_all['combined_tau']),
    }
    out['Allen2026_3Species_Excitatory'] = res_3sp

    # 3. ALLEN CELL TYPES DATABASE (N = 2,333): Spiny vs Aspiny 2x2 Specificity Control!
    ct = pd.read_csv(os.path.join(DATA_DIR, 'cell_types_specimen_details.csv'), low_memory=False)
    ct['ohm_drive_mv'] = ct['ef__threshold_i_long_square'] * ct['ef__ri'] * 1e-3
    ct_spiny_h = ct[(ct['donor__species'] == 'Homo Sapiens') & (ct['tag__dendrite_type'] == 'spiny')]
    ct_spiny_m = ct[(ct['donor__species'] == 'Mus musculus') & (ct['tag__dendrite_type'] == 'spiny')]
    ct_aspiny_h = ct[(ct['donor__species'] == 'Homo Sapiens') & (ct['tag__dendrite_type'] == 'aspiny')]
    ct_aspiny_m = ct[(ct['donor__species'] == 'Mus musculus') & (ct['tag__dendrite_type'] == 'aspiny')]

    ct_res = {'spiny_pyramidal': {}, 'aspiny_interneuron': {}}
    for col in ['nr__max_euclidean_distance', 'ef__upstroke_downstroke_ratio_long_square', 'ef__ri', 'ef__tau', 'ef__vrest', 'ef__fast_trough_v_long_square', 'ef__f_i_curve_slope', 'ohm_drive_mv']:
        ct_res['spiny_pyramidal'][col] = perm_diff_means(ct_spiny_h[col], ct_spiny_m[col], n_perm=5000, seed=301)
        ct_res['aspiny_interneuron'][col] = perm_diff_means(ct_aspiny_h[col], ct_aspiny_m[col], n_perm=5000, seed=302)

    u_hs = ct_spiny_h['ef__upstroke_downstroke_ratio_long_square'].dropna().to_numpy()
    u_ms = ct_spiny_m['ef__upstroke_downstroke_ratio_long_square'].dropna().to_numpy()
    u_ha = ct_aspiny_h['ef__upstroke_downstroke_ratio_long_square'].dropna().to_numpy()
    u_ma = ct_aspiny_m['ef__upstroke_downstroke_ratio_long_square'].dropna().to_numpy()
    obs_inter = float((np.mean(u_hs) - np.mean(u_ms)) - (np.mean(u_ha) - np.mean(u_ma)))
    rng = np.random.default_rng(303)
    sp_pool = np.concatenate([u_hs, u_ms])
    as_pool = np.concatenate([u_ha, u_ma])
    sp_sum = float(np.sum(sp_pool))
    as_sum = float(np.sum(as_pool))
    inter_null = np.empty(5000, dtype=np.float64)
    b1, b2 = sp_pool.copy(), as_pool.copy()
    for i in range(5000):
        rng.shuffle(b1)
        rng.shuffle(b2)
        s1 = float(np.sum(b1[:len(u_hs)]))
        s2 = float(np.sum(b2[:len(u_ha)]))
        inter_null[i] = ((s1 / len(u_hs)) - ((sp_sum - s1) / len(u_ms))) - ((s2 / len(u_ha)) - ((as_sum - s2) / len(u_ma)))
    ct_res['interaction_2x2_updown_ratio_spiny_vs_aspiny'] = {
        'obs_interaction_did': obs_inter,
        'spiny_diff': float(np.mean(u_hs) - np.mean(u_ms)),
        'aspiny_diff': float(np.mean(u_ha) - np.mean(u_ma)),
        'p_perm_5k': float((1 + np.sum(np.abs(inter_null) >= abs(obs_inter))) / 5001.0),
    }
    out['Allen_CellTypes_2333_Spiny_vs_Aspiny'] = ct_res

    # 4. SINGLE-CELL mRNA -> BIOPHYSICS COUPLING (Human Kalmbach L5 vs Mouse Scala MOp 34C & 25C)
    wb = xlrd.open_workbook(os.path.join(DATA_DIR, 'kalmbach2021_human_l5_ephys.xls'))
    sh = wb.sheet_by_name('Ephys.csv')
    k_cols = sh.row_values(0)
    k_rows = [sh.row_values(r) for r in range(1, sh.nrows)]
    ke = pd.DataFrame(k_rows, columns=k_cols)
    for c in ['MaxRn', 'SSRn', 'Sag_ratio', 'Rebound', 'RMP', 'Fr', 'Q', 'Cutoff', 'AP_threshold', 'AP_peak', 'max_dvdt', 'min_dvdt', 'AP_HW', 'FI_slope_initial', 'percentAPsBurst_5']:
        ke[c] = pd.to_numeric(ke[c], errors='coerce')
    ke['updown_ratio'] = ke['max_dvdt'] / ke['min_dvdt'].abs()

    target_genes_human = ['HCN1', 'HCN2', 'KCNC1', 'KCNC2', 'KCNA1', 'KCNA2', 'KCND2', 'KCNMA1', 'KCNN2', 'KCNQ2', 'SCN1A', 'SCN2A', 'SCN8A', 'SCN1B', 'CACNA1E', 'CACNA1G', 'CACNA1H']
    kg_raw = pd.read_csv(os.path.join(DATA_DIR, 'kalmbach2021_human_l5_genes.csv'), index_col=0, low_memory=False)
    kg_sub = kg_raw.loc[kg_raw.index.isin(target_genes_human)].copy()
    kg_sub = kg_sub[~kg_sub.index.duplicated(keep='first')].apply(pd.to_numeric, errors='coerce').fillna(0.0)
    kg_logcpm = np.log2(kg_sub + 1.0)  # Kalmbach matrix is already CPM normalized!

    common_samples_k = [s for s in ke['patchseq_sample_id'] if s in kg_logcpm.columns]
    ke_matched = ke[ke['patchseq_sample_id'].isin(common_samples_k)].copy().reset_index(drop=True)
    for g in target_genes_human:
        if g in kg_logcpm.index:
            ke_matched[g] = [kg_logcpm.loc[g, s] for s in ke_matched['patchseq_sample_id']]

    def load_scala_ion17(meta_fn, ephys_fn, ion17_fn):
        sm = pd.read_csv(os.path.join(DATA_DIR, meta_fn), sep='\t')
        se = pd.read_csv(os.path.join(DATA_DIR, ephys_fn))
        if 'RNA family' in sm.columns:
            sm = sm[sm['RNA family'] != 'low quality'].copy()
        m_df = pd.merge(sm, se, left_on='Cell', right_on='cell id', how='inner')
        sx = pd.read_csv(os.path.join(DATA_DIR, ion17_fn), index_col=0)
        valid_s = [s for s in m_df['Cell'] if s in sx.columns]
        m_df = m_df[m_df['Cell'].isin(valid_s)].copy().reset_index(drop=True)
        sx_sub = sx[m_df['Cell'].tolist()]
        tot_reads = pd.to_numeric(m_df['Exon reads'].astype(str).str.replace(',', '', regex=False), errors='coerce').to_numpy(dtype=np.float64)
        tot_reads = np.where(tot_reads > 0, tot_reads, 1.0)
        for g in sx_sub.index:
            vals = sx_sub.loc[g].to_numpy(dtype=np.float64)
            m_df[str(g).upper()] = np.log2((vals / tot_reads) * 1e6 + 1.0)
        return m_df

    scala_phys = load_scala_ion17('scala_m1_phys_temp_meta.csv', 'scala_m1_phys_temp_ephys.csv', 'scala_m1_phys_ion17.csv')
    scala_main = load_scala_ion17('scala_m1_meta.csv', 'scala_m1_ephys.csv', 'scala_m1_ion17.csv')
    scala_phys_exc = scala_phys[scala_phys['RNA family'].isin(['IT', 'ET', 'CT', 'NP'])].copy()
    scala_main_exc = scala_main[scala_main['RNA family'].isin(['IT', 'ET', 'CT', 'NP'])].copy()
    scala_main_l5 = scala_main[(scala_main['RNA family'].isin(['IT', 'ET'])) & (scala_main['Targeted layer'].astype(str).str.contains('5'))].copy()

    sag_cols_m = [c for c in scala_main.columns if 'Sag' in c]
    sag_col_m = 'Sag ratio' if 'Sag ratio' in sag_cols_m else sag_cols_m[0]

    gene_ephys_pairs = [
        ('HCN1_to_Sag', 'HCN1', 'Sag_ratio', sag_col_m),
        ('HCN1_to_Rebound', 'HCN1', 'Rebound', 'Rebound (mV)'),
        ('HCN1_to_InputResistance', 'HCN1', 'SSRn', 'Input resistance (MOhm)'),
        ('HCN1_to_ResonantFreq_Human', 'HCN1', 'Fr', None),
        ('HCN1_to_Qfactor_Human', 'HCN1', 'Q', None),
        ('KCNC1_to_AP_Width', 'KCNC1', 'AP_HW', 'AP width (ms)'),
        ('KCNA1_to_AP_Width', 'KCNA1', 'AP_HW', 'AP width (ms)'),
        ('KCNMA1_to_AP_Width', 'KCNMA1', 'AP_HW', 'AP width (ms)'),
        ('SCN8A_to_AP_Width', 'SCN8A', 'AP_HW', 'AP width (ms)'),
        ('SCN1A_to_AP_Width', 'SCN1A', 'AP_HW', 'AP width (ms)'),
        ('SCN1B_to_AP_Width', 'SCN1B', 'AP_HW', 'AP width (ms)'),
        ('SCN8A_to_Upstroke_Human', 'SCN8A', 'max_dvdt', None),
        ('SCN8A_to_UpDownRatio_Human', 'SCN8A', 'updown_ratio', None),
        ('KCNC1_to_Downstroke_Human', 'KCNC1', 'min_dvdt', None),
        ('HCN1_to_RMP', 'HCN1', 'RMP', 'Resting membrane potential (mV)'),
        ('CACNA1E_to_Burstiness', 'CACNA1E', 'percentAPsBurst_5', 'Burstiness'),
    ]

    mrna_couplings = {
        'n_human_kalmbach_L5_matched_rna_ephys': int(len(ke_matched)),
        'n_human_kalmbach_ephys_total': int(len(ke)),
        'n_mouse_scala_phys_all': int(len(scala_phys)),
        'n_mouse_scala_phys_exc': int(len(scala_phys_exc)),
        'n_mouse_scala_main_all': int(len(scala_main)),
        'n_mouse_scala_main_exc': int(len(scala_main_exc)),
        'n_mouse_scala_main_L5_IT_ET': int(len(scala_main_l5)),
        'mouse_sag_cols_available': sag_cols_m,
        'mouse_sag_col_used': sag_col_m,
        'pairs': {},
    }
    for pname, g, hcol, mcol in gene_ephys_pairs:
        entry = {}
        if g in ke_matched.columns and hcol in ke_matched.columns:
            entry['human_L5_pyr'] = perm_spearman(ke_matched[g], ke_matched[hcol], n_perm=5000, seed=401)
        if mcol is not None and g in scala_main.columns and mcol in scala_main.columns:
            entry['mouse_MOp_L5_IT_ET_25C'] = perm_spearman(scala_main_l5[g], scala_main_l5[mcol], n_perm=5000, seed=402)
            entry['mouse_MOp_Exc_25C'] = perm_spearman(scala_main_exc[g], scala_main_exc[mcol], n_perm=5000, seed=406)
            entry['mouse_MOp_Exc_34C_phys'] = perm_spearman(scala_phys_exc[g], scala_phys_exc[mcol], n_perm=5000, seed=403)
            entry['mouse_MOp_All_34C_phys'] = perm_spearman(scala_phys[g], scala_phys[mcol], n_perm=5000, seed=404)
            entry['mouse_MOp_All_25C'] = perm_spearman(scala_main[g], scala_main[mcol], n_perm=5000, seed=405)
        mrna_couplings['pairs'][pname] = entry

    # Also test full Kalmbach Human L5 ET vs IT (all 113 cells!)
    ke_it = ke[ke['Norm_Marker_Sum.0.4_label'].astype(str).str.contains('IT|FREM|RORB|THEMIS', case=False, na=False)]
    ke_et = ke[ke['Norm_Marker_Sum.0.4_label'].astype(str).str.contains('ET|FEZF2|PT', case=False, na=False)]
    mrna_couplings['kalmbach_labels'] = ke['topLeaf_label'].value_counts().head(10).to_dict()

    frem = pd.read_csv(os.path.join(DATA_DIR, 'berg2021_frem_genes_depth.csv'))
    frem_ion = frem[frem['gene'].isin(target_genes_human)].sort_values('p_corr')
    mrna_couplings['human_L23_depth_ion_gradients_Berg2021'] = frem_ion[['gene', 'r_corr', 'rsquared_corr', 'p_corr']].to_dict(orient='records')

    out['SingleCell_mRNA_to_Biophysics'] = mrna_couplings
    out['elapsed_sec'] = round(time.time() - t0, 2)

    out_path = os.path.join(OUT_DIR, 'results_candidate_b.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print('SAVED:', out_path, 'in', out['elapsed_sec'], 's', flush=True)

if __name__ == '__main__':
    main()
