import json, time
import numpy as np
import pandas as pd
import pyarrow.feather as feather
from scipy.stats import pearsonr, spearmanr

t0 = time.time()
cd = '/var/tmp/dimorphic_aday2/'

# ---------------------------------------------------------------------------
# 1. Load Female FlyWire v783 (exact linearized P_ij = w_ij / d_in(j), zero sparse sort)
# ---------------------------------------------------------------------------
ann_f = pd.read_csv(cd + 'annotations_783.tsv', sep='\t', low_memory=False)
NF = len(ann_f)
rids_f = ann_f['root_id'].to_numpy().astype(np.int64)
order_f = np.argsort(rids_f)
rids_f_sorted = rids_f[order_f]

tbl_f = feather.read_table(cd + 'proofread_connections_783.feather', columns=['pre_pt_root_id', 'post_pt_root_id', 'syn_count'], memory_map=True)
pre_f = tbl_f['pre_pt_root_id'].to_numpy().astype(np.int64)
post_f = tbl_f['post_pt_root_id'].to_numpy().astype(np.int64)
syn_f = tbl_f['syn_count'].to_numpy().astype(np.float64)
del tbl_f

idx_pre_s = np.searchsorted(rids_f_sorted, pre_f)
idx_post_s = np.searchsorted(rids_f_sorted, post_f)
valid_f = (
    (idx_pre_s < NF) & (idx_post_s < NF)
    & (rids_f_sorted[np.minimum(idx_pre_s, NF - 1)] == pre_f)
    & (rids_f_sorted[np.minimum(idx_post_s, NF - 1)] == post_f)
)
u_f1 = order_f[idx_pre_s[valid_f]].astype(np.int32)
v_f1 = order_f[idx_post_s[valid_f]].astype(np.int32)
w_f1 = syn_f[valid_f]
noself_f = u_f1 != v_f1
u_f1, v_f1, w_f1 = u_f1[noself_f], v_f1[noself_f], w_f1[noself_f]
din_f1 = np.bincount(v_f1, weights=w_f1, minlength=NF)
p_f1 = w_f1 / np.maximum(din_f1[v_f1], 1.0)
print(f'[{time.time()-t0:.1f}s] Loaded FlyWire v783: NF={NF:,}, rows={len(w_f1):,}, syns={int(w_f1.sum()):,}', flush=True)

# ---------------------------------------------------------------------------
# 2. Load Male MaleCNS v0.9 (exact linearized P_ij = w_ij / d_in(j), zero sparse sort)
# ---------------------------------------------------------------------------
ann_m = feather.read_table(
    cd + 'body-annotations-male-cns-v0.9-minconf-0.5.feather',
    columns=['bodyId', 'type', 'flywireType', 'hemibrainType', 'superclass', 'class', 'fruDsx', 'dimorphism', 'somaSide', 'rootSide', 'statusLabel', 'status']
).to_pandas()
NM = len(ann_m)
bids_m = ann_m['bodyId'].to_numpy().astype(np.int64)
order_m = np.argsort(bids_m)
bids_m_sorted = bids_m[order_m]

tbl_m = feather.read_table(cd + 'connectome-weights-male-cns-v0.9-minconf-0.5.feather', columns=['body_pre', 'body_post', 'weight'], memory_map=True)
pre_m = tbl_m['body_pre'].to_numpy().astype(np.int64)
post_m = tbl_m['body_post'].to_numpy().astype(np.int64)
syn_m = tbl_m['weight'].to_numpy().astype(np.float64)
del tbl_m

idx_pre_m = np.searchsorted(bids_m_sorted, pre_m)
idx_post_m = np.searchsorted(bids_m_sorted, post_m)
valid_m = (
    (idx_pre_m < NM) & (idx_post_m < NM)
    & (bids_m_sorted[np.minimum(idx_pre_m, NM - 1)] == pre_m)
    & (bids_m_sorted[np.minimum(idx_post_m, NM - 1)] == post_m)
)
u_m1 = order_m[idx_pre_m[valid_m]].astype(np.int32)
v_m1 = order_m[idx_post_m[valid_m]].astype(np.int32)
w_m1 = syn_m[valid_m]
noself_m = u_m1 != v_m1
u_m1, v_m1, w_m1 = u_m1[noself_m], v_m1[noself_m], w_m1[noself_m]
din_m1 = np.bincount(v_m1, weights=w_m1, minlength=NM)
p_m1 = w_m1 / np.maximum(din_m1[v_m1], 1.0)
print(f'[{time.time()-t0:.1f}s] Loaded MaleCNS v0.9: NM={NM:,}, rows={len(w_m1):,}, syns={int(w_m1.sum()):,}', flush=True)

ct_f = ann_f['cell_type'].fillna(ann_f['hemibrain_type']).fillna('').astype(str)
side_f = ann_f['side'].fillna('').astype(str).str.lower()

t_m_raw = ann_m['type'].fillna('').astype(str)
fw_m_raw = ann_m['flywireType'].fillna('').astype(str)
hb_m_raw = ann_m['hemibrainType'].fillna('').astype(str)
f_type_set = set(ct_f.unique()) - {'', 'UNK'}
ct_m = []
for tm, fwm, hbm in zip(t_m_raw, fw_m_raw, hb_m_raw):
    if tm in f_type_set: ct_m.append(tm)
    elif fwm in f_type_set: ct_m.append(fwm)
    elif hbm in f_type_set: ct_m.append(hbm)
    elif tm != '': ct_m.append(tm)
    elif fwm != '': ct_m.append(fwm)
    else: ct_m.append('UNK')
ct_m = pd.Series(ct_m)
side_m_raw = ann_m['somaSide'].fillna(ann_m['rootSide']).fillna('').astype(str).str.upper()
side_m = side_m_raw.map(lambda s: 'left' if s.startswith('L') else ('right' if s.startswith('R') else 'center'))

sc_m = ann_m['superclass'].fillna('').astype(str).str.lower()
print('MaleCNS superclass top:', ann_m['superclass'].value_counts(dropna=False).head(12).to_dict(), flush=True)
non_vnc_mask_m = ~sc_m.str.contains('vnc|motor_vnc|sensory_vnc|ventral')
b_sel1 = non_vnc_mask_m.values[u_m1]
din_m1_brain = np.bincount(v_m1[b_sel1], weights=w_m1[b_sel1], minlength=NM)
p_m1_brain = w_m1 / np.maximum(din_m1_brain[v_m1], 1.0)

def type_pair_metrics(ct_series, u_arr, v_arr, w_arr, p_arr, din_arr, pre_types, post_types):
    out = {}
    for p_lbl, p_set in post_types.items():
        post_mask = ct_series.isin(p_set).values & (din_arr > 0)
        n_post = int(post_mask.sum())
        if n_post == 0:
            for a_lbl in pre_types:
                out[(a_lbl, p_lbl)] = {'n_pre': 0, 'n_post': 0, 'W_total': 0.0, 'W_per_post': 0.0, 'P_frac': 0.0, 'mean_din_post': 0.0}
            continue
        mean_din = float(din_arr[post_mask].mean())
        v_in_post = post_mask[v_arr]
        u_sub = u_arr[v_in_post]
        w_sub = w_arr[v_in_post]
        p_sub = p_arr[v_in_post]
        for a_lbl, a_set in pre_types.items():
            pre_mask = ct_series.isin(a_set).values
            n_pre = int(pre_mask.sum())
            hit = pre_mask[u_sub]
            wtot = float(w_sub[hit].sum()) if hit.any() else 0.0
            ptot = float(p_sub[hit].sum()) if hit.any() else 0.0
            out[(a_lbl, p_lbl)] = {
                'n_pre': n_pre, 'n_post': n_post, 'W_total': wtot,
                'W_per_post': wtot / n_post, 'P_frac': ptot / n_post, 'mean_din_post': mean_din,
            }
    return out

pursuit_groups = {
    'LC10a': {'LC10a'}, 'LC10b': {'LC10b'}, 'LC10c': {'LC10c'}, 'LC10d': {'LC10d'}, 'LC16': {'LC16'},
    'AOTU019': {'AOTU019'}, 'AOTU025': {'AOTU025'}, 'AOTU042': {'AOTU042'},
    'AOTU008': {'AOTU008', 'AOTU008a', 'AOTU008b', 'AOTU008c', 'AOTU008d'},
    'AOTU015': {'AOTU015', 'AOTU015a', 'AOTU015b'}, 'AOTU023': {'AOTU023'},
    'TuTuAa': {'TuTuAa'}, 'TuTuAb': {'TuTuAb'}, 'cL14': {'cL14', 'IB112'}, 'SMP054': {'SMP054'},
    'LoVP92': {'LoVP92'}, 'VES200m': {'VES200m'},
    'DNa02': {'DNa02'}, 'DNa03': {'DNa03'}, 'DNg13': {'DNg13'}, 'DNa08_aSP22': {'aSP22', 'DNa08'},
    'vpoEN': {'vpoEN'}, 'DNp37_vpoDN': {'DNp37', 'vpoDN'},
    'P1_pC1': set(ct_m[t_m_raw.str.startswith('P1_')].unique()) | {'pC1a', 'pC1b', 'pC1c', 'pC1d', 'pC1e'},
    'aIPg': {'CB2131', 'CB1127', 'CB2204', 'CB2258', 'CB1877'} | set(ct_m[t_m_raw.str.startswith('aIPg')].unique()),
}
cx_groups = {
    'EPG': {'EPG'}, 'PEN_a': {'PEN_a(PEN1)', 'PEN_a', 'PEN1'}, 'PEN_b': {'PEN_b(PEN2)', 'PEN_b', 'PEN2'},
    'PEG': {'PEG'}, 'Delta7': {'Delta7'}, 'EL_OCT': {'EL'}, 'ExR2_DA': {'ExR2'}, 'ExR3_SER': {'ExR3'},
    'FC2': {'FC2A', 'FC2B', 'FC2C'}, 'PFL2_TYR': {'PFL2'}, 'PFL3_ACh': {'PFL3'}, 'PFGs_TYR': {'PFGs'},
    'LAL010': {'LAL010'}, 'LAL121': {'LAL121'}, 'LAL126': {'LAL126'}, 'DNa02': {'DNa02'}, 'DNa03': {'DNa03'},
}

# Pre-filter edge arrays to union of relevant postsynaptic groups for instant speed!
all_rel_f = set().union(*pursuit_groups.values(), *cx_groups.values())
sel_vf = ct_f.isin(all_rel_f).values[v_f1]
sel_vm = ct_m.isin(all_rel_f).values[v_m1]
sel_vm_br = sel_vm & b_sel1

f_pursuit = type_pair_metrics(ct_f, u_f1[sel_vf], v_f1[sel_vf], w_f1[sel_vf], p_f1[sel_vf], din_f1, pursuit_groups, pursuit_groups)
m_pursuit = type_pair_metrics(ct_m, u_m1[sel_vm], v_m1[sel_vm], w_m1[sel_vm], p_m1[sel_vm], din_m1, pursuit_groups, pursuit_groups)
m_pursuit_br = type_pair_metrics(ct_m, u_m1[sel_vm_br], v_m1[sel_vm_br], w_m1[sel_vm_br], p_m1_brain[sel_vm_br], din_m1_brain, pursuit_groups, pursuit_groups)

f_cx = type_pair_metrics(ct_f, u_f1[sel_vf], v_f1[sel_vf], w_f1[sel_vf], p_f1[sel_vf], din_f1, cx_groups, cx_groups)
m_cx = type_pair_metrics(ct_m, u_m1[sel_vm], v_m1[sel_vm], w_m1[sel_vm], p_m1[sel_vm], din_m1, cx_groups, cx_groups)
m_cx_br = type_pair_metrics(ct_m, u_m1[sel_vm_br], v_m1[sel_vm_br], w_m1[sel_vm_br], p_m1_brain[sel_vm_br], din_m1_brain, cx_groups, cx_groups)

def conservation_summary(f_dict, m_dict, exclude_keys=()):
    wf, wm, pf, pm = [], [], [], []
    for k in f_dict:
        if k[0] in exclude_keys or k[1] in exclude_keys: continue
        if f_dict[k]['n_pre'] > 0 and f_dict[k]['n_post'] > 0 and m_dict[k]['n_pre'] > 0 and m_dict[k]['n_post'] > 0:
            if f_dict[k]['W_total'] >= 5 or m_dict[k]['W_total'] >= 5:
                wf.append(f_dict[k]['W_per_post']); wm.append(m_dict[k]['W_per_post'])
                pf.append(f_dict[k]['P_frac']); pm.append(m_dict[k]['P_frac'])
    wf, wm, pf, pm = map(np.array, (wf, wm, pf, pm))
    rel_l1_W = float(np.abs(wm - wf).sum() / max((wm + wf).sum(), 1e-12))
    rel_l1_P = float(np.abs(pm - pf).sum() / max((pm + pf).sum(), 1e-12))
    cos_W = float(np.dot(wm, wf) / max(np.linalg.norm(wm) * np.linalg.norm(wf), 1e-12))
    cos_P = float(np.dot(pm, pf) / max(np.linalg.norm(pm) * np.linalg.norm(pf), 1e-12))
    return {
        'n_active_homologous_edges': int(len(wf)),
        'global_W_ratio_M_over_F': round(float(wm.sum() / max(wf.sum(), 1e-12)), 4),
        'global_P_ratio_M_over_F': round(float(pm.sum() / max(pf.sum(), 1e-12)), 4),
        'rel_L1_distortion_raw_W': round(rel_l1_W, 4),
        'rel_L1_distortion_frac_P': round(rel_l1_P, 4),
        'distortion_reduction_factor': round(rel_l1_W / max(rel_l1_P, 1e-12), 3),
        'pearson_r_P': round(float(pearsonr(pf, pm)[0]), 4),
        'spearman_rho_P': round(float(spearmanr(pf, pm)[0]), 4),
        'cosine_P': round(cos_P, 4),
        'cosine_raw_W': round(cos_W, 4),
    }

sex_spec_keys = {'LoVP92', 'VES200m', 'DNp37_vpoDN', 'P1_pC1', 'aIPg', 'AOTU008', 'DNg13', 'DNa08_aSP22'}
isomorphic_pursuit_cons = conservation_summary(f_pursuit, m_pursuit, exclude_keys=sex_spec_keys)
isomorphic_pursuit_cons_br = conservation_summary(f_pursuit, m_pursuit_br, exclude_keys=sex_spec_keys)
all_pursuit_cons = conservation_summary(f_pursuit, m_pursuit, exclude_keys=set())
cx_cons = conservation_summary(f_cx, m_cx, exclude_keys=set())
cx_cons_br = conservation_summary(f_cx, m_cx_br, exclude_keys=set())

ed_comp = feather.read_table(cd + 'mcns_fw_edge_comp.feather', memory_map=True).to_pandas()
ed_valid = ed_comp[ed_comp['verdict_corr'] != 'noise'].copy()
din_comp_m = ed_comp.groupby('post')['weight_m'].sum()
din_comp_f = ed_comp.groupby('post')['weight_f'].sum()
ed_valid['P_m'] = ed_valid['weight_m'] / ed_valid['post'].map(din_comp_m).replace(0, np.nan)
ed_valid['P_f'] = ed_valid['weight_f'] / ed_valid['post'].map(din_comp_f).replace(0, np.nan)
ed_both = ed_valid.dropna(subset=['P_m', 'P_f'])
ed_iso = ed_both[ed_both['verdict_corr'] == 'isomorphic']
w_unscaled_m = ed_iso['weight_m'].values / 0.581
w_raw_f = ed_iso['weight_f'].values
p_iso_m = ed_iso['P_m'].values
p_iso_f = ed_iso['P_f'].values
cb_whole_stats = {
    'n_non_noise_edges': int(len(ed_both)),
    'verdict_counts': {str(k): int(v) for k, v in ed_comp['verdict_corr'].value_counts().items()},
    'all_central_pearson_P': round(float(pearsonr(ed_both['P_f'], ed_both['P_m'])[0]), 4),
    'all_central_cosine_P': round(float(np.dot(ed_both['P_f'], ed_both['P_m']) / (np.linalg.norm(ed_both['P_f']) * np.linalg.norm(ed_both['P_m']))), 4),
    'isomorphic_central_pearson_P': round(float(pearsonr(p_iso_f, p_iso_m)[0]), 4),
    'isomorphic_central_cosine_P': round(float(np.dot(p_iso_f, p_iso_m) / (np.linalg.norm(p_iso_f) * np.linalg.norm(p_iso_m))), 4),
    'unscaled_raw_W_rel_L1': round(float(np.abs(w_unscaled_m - w_raw_f).sum() / (w_unscaled_m + w_raw_f).sum()), 4),
    'fractional_P_rel_L1': round(float(np.abs(p_iso_m - p_iso_f).sum() / (p_iso_m + p_iso_f).sum()), 4),
}

def ipsi_contra_split(ct_s, side_s, u_arr, v_arr, p_arr, din_arr, pre_set, post_set):
    post_lr = ct_s.isin(post_set).values & side_s.isin(['left', 'right']).values & (din_arr > 0)
    n_post = int(post_lr.sum())
    if n_post == 0: return {'n_post': 0, 'P_ipsi': 0.0, 'P_contra': 0.0, 'asymmetry_index': 0.0}
    sel = post_lr[v_arr] & ct_s.isin(pre_set).values[u_arr] & side_s.isin(['left', 'right']).values[u_arr]
    u_h, v_h, p_h = u_arr[sel], v_arr[sel], p_arr[sel]
    same = side_s.values[u_h] == side_s.values[v_h]
    ipsi_p = float(p_h[same].sum()) / n_post
    contra_p = float(p_h[~same].sum()) / n_post
    asym = abs(ipsi_p - contra_p) / max(ipsi_p + contra_p, 1e-12)
    return {'n_post': n_post, 'P_ipsi': round(ipsi_p, 6), 'P_contra': round(contra_p, 6), 'asymmetry_index': round(asym, 4)}

lat_pairs = [
    ('LC10a->AOTU019', {'LC10a'}, {'AOTU019'}), ('LC10a->AOTU025', {'LC10a'}, {'AOTU025'}),
    ('AOTU019->DNa02', {'AOTU019'}, {'DNa02'}), ('AOTU025->DNa02', {'AOTU025'}, {'DNa02'}),
    ('PFL3->DNa02', {'PFL3'}, {'DNa02'}), ('PFL3->DNa03', {'PFL3'}, {'DNa03'}),
    ('PFL3->LAL126', {'PFL3'}, {'LAL126'}), ('LAL126->DNa02', {'LAL126'}, {'DNa02'}),
    ('DNa03->DNa02', {'DNa03'}, {'DNa02'}), ('PFL2->DNa03', {'PFL2'}, {'DNa03'}),
    ('PFL2->LAL010', {'PFL2'}, {'LAL010'}), ('PFL2->DNa02', {'PFL2'}, {'DNa02'}),
]
laterality = {
    lbl: {
        'Female_FlyWire': ipsi_contra_split(ct_f, side_f, u_f1[sel_vf], v_f1[sel_vf], p_f1[sel_vf], din_f1, aset, bset),
        'Male_MaleCNS': ipsi_contra_split(ct_m, side_m, u_m1[sel_vm], v_m1[sel_vm], p_m1[sel_vm], din_m1, aset, bset),
    } for lbl, aset, bset in lat_pairs
}

def top_targets_of(ct_s, u_arr, v_arr, w_arr, p_arr, pre_name, topk=10):
    sel = (ct_s == pre_name).values[u_arr]
    df_t = pd.DataFrame({'post': ct_s.values[v_arr[sel]], 'w': w_arr[sel], 'p': p_arr[sel]})
    post_counts = ct_s.value_counts()
    grp = df_t.groupby('post').agg(W_tot=('w', 'sum'), P_sum=('p', 'sum'))
    grp['n_post'] = grp.index.map(post_counts).fillna(1)
    grp['P_mean_post'] = grp['P_sum'] / grp['n_post']
    grp = grp.sort_values('W_tot', ascending=False).head(topk)
    return grp.reset_index().round(6).to_dict(orient='records')

top_tgts = {
    'LC16_F': top_targets_of(ct_f, u_f1, v_f1, w_f1, p_f1, 'LC16', 10),
    'LC16_M': top_targets_of(ct_m, u_m1, v_m1, w_m1, p_m1, 'LC16', 10),
    'LC10a_F': top_targets_of(ct_f, u_f1, v_f1, w_f1, p_f1, 'LC10a', 10),
    'LC10a_M': top_targets_of(ct_m, u_m1, v_m1, w_m1, p_m1, 'LC10a', 10),
    'LoVP92_M': top_targets_of(ct_m, u_m1, v_m1, w_m1, p_m1, 'LoVP92', 10),
    'VES200m_M': top_targets_of(ct_m, u_m1, v_m1, w_m1, p_m1, 'VES200m', 10),
    'TuTuAb_F': top_targets_of(ct_f, u_f1, v_f1, w_f1, p_f1, 'TuTuAb', 10),
    'TuTuAb_M': top_targets_of(ct_m, u_m1, v_m1, w_m1, p_m1, 'TuTuAb', 10),
    'PFL2_F': top_targets_of(ct_f, u_f1, v_f1, w_f1, p_f1, 'PFL2', 10),
    'PFL2_M': top_targets_of(ct_m, u_m1, v_m1, w_m1, p_m1, 'PFL2', 10),
}

def pursuit_gain_from_connectome(lat_key, pair_dict):
    p_lc10_025 = pair_dict[('LC10a', 'AOTU025')]['P_frac']
    p_025_dna02_ipsi = laterality['AOTU025->DNa02'][lat_key]['P_ipsi']
    p_025_dna02_contra = laterality['AOTU025->DNa02'][lat_key]['P_contra']
    p_lc10_019 = pair_dict[('LC10a', 'AOTU019')]['P_frac']
    p_019_dna02_contra = laterality['AOTU019->DNa02'][lat_key]['P_contra']
    p_019_dna02_ipsi = laterality['AOTU019->DNa02'][lat_key]['P_ipsi']
    k_025 = p_lc10_025 * (p_025_dna02_ipsi - p_025_dna02_contra)
    k_019 = p_lc10_019 * (p_019_dna02_contra - p_019_dna02_ipsi)
    return {'k_AOTU025_ipsi_exc': round(k_025, 6), 'k_AOTU019_contra_inh': round(k_019, 6), 'k_total_unmodulated': round(k_025 + k_019, 6)}

pursuit_F = pursuit_gain_from_connectome('Female_FlyWire', f_pursuit)
pursuit_M = pursuit_gain_from_connectome('Male_MaleCNS', m_pursuit)

def gate_gain(u_oa, u_ser, u_gabab, oa_pos, oa_neg, ser_pos, ser_neg, gabab_neg, scale=500.0):
    num = 1.0 + (oa_pos / scale) * u_oa + (ser_pos / scale) * u_ser
    den = 1.0 + (oa_neg / scale) * u_oa + (ser_neg / scale) * u_ser + (gabab_neg / scale) * u_gabab
    return num / den

Pi_retreat = 0.012
regimes = []
for rname, u_oa, u_ser, u_gb, boost_019 in [
    ('R0_Unaroused_TuTuA_Shunt', 0.0, 0.0, 2.0, 1.0),
    ('R1_Running_OA_Only', 1.5, 0.0, 1.0, 1.4),
    ('R2_Courtship_or_Aggression_OA_plus_P1_aIPg', 2.0, 0.0, 0.0, 2.5),
    ('R3_Defensive_5HT_plus_TuTuA_Shunt', 0.0, 2.0, 2.5, 0.8),
]:
    g_lc10a = gate_gain(u_oa, u_ser, u_gb, 837.58, 125.38, 34.01, 266.15, 1989.27)
    g_lc16 = gate_gain(u_oa, u_ser, u_gb, 290.10, 378.16, 40.34, 650.97, 253.27)
    omega_single_F = g_lc10a * (pursuit_F['k_AOTU025_ipsi_exc'] + boost_019 * pursuit_F['k_AOTU019_contra_inh'])
    omega_single_M = g_lc10a * (pursuit_M['k_AOTU025_ipsi_exc'] + boost_019 * pursuit_M['k_AOTU019_contra_inh'])
    omega_opp_F = omega_single_F - g_lc16 * Pi_retreat
    omega_opp_M = omega_single_M - g_lc16 * Pi_retreat
    regimes.append({
        'regime': rname, 'g_LC10a': round(g_lc10a, 4), 'g_LC16': round(g_lc16, 4),
        'ratio_gLC10a_over_gLC16': round(g_lc10a / max(g_lc16, 1e-9), 4),
        'single_channel_Omega_F': round(omega_single_F, 6), 'single_channel_Omega_M': round(omega_single_M, 6),
        'opponent_net_Omega_F': round(omega_opp_F, 6), 'opponent_net_Omega_M': round(omega_opp_M, 6),
    })

def sim_cx_ring_and_steering(p_epg_pen, p_pen_epg, p_epg_d7, p_d7_epg, p_pfl3_asym, p_pfl2_sym,
                             scale_factor=1.0, additive_drive=0.0, g_ring=1.0, g_pfl2=1.0, g_pfl3=1.0):
    K = 16
    th = np.linspace(-np.pi, np.pi, K, endpoint=False)
    C_local = np.eye(K) + 0.35 * (np.roll(np.eye(K), 1, axis=1) + np.roll(np.eye(K), -1, axis=1))
    C_shift_L = np.roll(np.eye(K), 1, axis=1)
    C_shift_R = np.roll(np.eye(K), -1, axis=1)
    dth = th[:, None] - th[None, :]
    K_d7 = (1.0 - np.cos(dth)) / (K / 2.0)
    r_epg = np.zeros(K)
    cue = 0.25 * np.maximum(0.0, np.cos(th - np.pi / 4.0))
    dt, steps, gain0 = 0.02, 500, 18.0 * scale_factor
    for step in range(steps):
        inp_cue = cue if step < 80 else np.zeros(K)
        r_pen = np.clip(g_ring * gain0 * p_epg_pen * (C_local @ r_epg) + additive_drive * 150.0, 0.0, 350.0)
        r_d7 = np.clip(gain0 * p_epg_d7 * (K_d7 @ r_epg), 0.0, 350.0)
        drive_epg = g_ring * gain0 * p_pen_epg * (0.5 * (C_shift_L + C_shift_R) @ r_pen) - gain0 * p_d7_epg * r_d7 + inp_cue * 20.0 + additive_drive * 150.0
        r_epg = r_epg + (dt / 0.05) * (-r_epg + np.clip(np.maximum(0.0, drive_epg), 0.0, 350.0))
    z_vec = np.sum(r_epg * np.exp(1j * th))
    total_r = float(np.sum(r_epg))
    pva = float(np.abs(z_vec) / max(total_r, 1e-9))
    decoded_deg = float(np.degrees(np.angle(z_vec)))
    ang_err_deg = float(abs(((decoded_deg - 45.0 + 180.0) % 360.0) - 180.0)) if total_r > 0.5 else 180.0
    def steering_at_heading(head_rad):
        bump = np.maximum(0.0, np.cos(th - head_rad))
        goal = np.cos(th)
        pfl3_L = float(np.mean(np.maximum(0.0, bump + np.cos(th - np.pi / 2.0) + 0.5 * goal)))
        pfl3_R = float(np.mean(np.maximum(0.0, bump + np.cos(th + np.pi / 2.0) + 0.5 * goal)))
        pfl2_bi = float(np.mean(np.maximum(0.0, bump + np.cos(th - np.pi) + 0.5 * goal)))
        return round(g_pfl3 * p_pfl3_asym * (pfl3_R - pfl3_L), 6), round(g_pfl2 * p_pfl2_sym * pfl2_bi, 6)
    t45, a45 = steering_at_heading(np.pi / 4.0)
    t175, a175 = steering_at_heading(np.radians(175.0))
    return {'peak_Hz': round(float(r_epg.max()), 2), 'mean_Hz': round(float(r_epg.mean()), 2),
            'PVA_coherence': round(pva, 4), 'angle_err_deg': round(ang_err_deg, 2),
            'turn_LR_at_45deg': t45, 'anti_goal_PFL2_at_45deg': a45,
            'turn_LR_at_175deg': t175, 'anti_goal_PFL2_at_175deg': a175}

p_f_epg_pen, p_f_pen_epg = f_cx[('EPG', 'PEN_a')]['P_frac'], f_cx[('PEN_a', 'EPG')]['P_frac']
p_f_epg_d7, p_f_d7_epg = f_cx[('EPG', 'Delta7')]['P_frac'], f_cx[('Delta7', 'EPG')]['P_frac']
p_f_pfl3 = laterality['PFL3->DNa02']['Female_FlyWire']['P_ipsi'] + laterality['PFL3->DNa03']['Female_FlyWire']['P_ipsi']
p_f_pfl2 = f_cx[('PFL2_TYR', 'DNa03')]['P_frac'] + f_cx[('PFL2_TYR', 'LAL010')]['P_frac']
p_m_epg_pen, p_m_pen_epg = m_cx[('EPG', 'PEN_a')]['P_frac'], m_cx[('PEN_a', 'EPG')]['P_frac']
p_m_epg_d7, p_m_d7_epg = m_cx[('EPG', 'Delta7')]['P_frac'], m_cx[('Delta7', 'EPG')]['P_frac']
p_m_pfl3 = laterality['PFL3->DNa02']['Male_MaleCNS']['P_ipsi'] + laterality['PFL3->DNa03']['Male_MaleCNS']['P_ipsi']
p_m_pfl2 = m_cx[('PFL2_TYR', 'DNa03')]['P_frac'] + m_cx[('PFL2_TYR', 'LAL010')]['P_frac']
w_ratio_cx = cx_cons['global_W_ratio_M_over_F']
cx_sims = {
    'Female_P_fast_baseline': sim_cx_ring_and_steering(p_f_epg_pen, p_f_pen_epg, p_f_epg_d7, p_f_d7_epg, p_f_pfl3, p_f_pfl2),
    'Male_P_fast_zeroshot': sim_cx_ring_and_steering(p_m_epg_pen, p_m_pen_epg, p_m_epg_d7, p_m_d7_epg, p_m_pfl3, p_m_pfl2),
    'Male_RawW_unnormalized_zeroshot': sim_cx_ring_and_steering(p_m_epg_pen, p_m_pen_epg, p_m_epg_d7, p_m_d7_epg, p_m_pfl3, p_m_pfl2, scale_factor=w_ratio_cx),
    'Additive_Monoamine_0.20_Blowup': sim_cx_ring_and_steering(p_f_epg_pen, p_f_pen_epg, p_f_epg_d7, p_f_d7_epg, p_f_pfl3, p_f_pfl2, additive_drive=0.20),
    'Bilinear_OA_RingGain_1.18_TYR_PFL2_2.5': sim_cx_ring_and_steering(p_f_epg_pen, p_f_pen_epg, p_f_epg_d7, p_f_d7_epg, p_f_pfl3, p_f_pfl2, g_ring=1.18, g_pfl2=2.5, g_pfl3=1.2),
}

def serialize_pair_dict(f_d, m_d, m_br_d):
    rows = []
    for k in f_d:
        if f_d[k]['W_total'] >= 3 or m_d[k]['W_total'] >= 3:
            rows.append({
                'pre': k[0], 'post': k[1],
                'n_pre_F': f_d[k]['n_pre'], 'n_post_F': f_d[k]['n_post'],
                'n_pre_M': m_d[k]['n_pre'], 'n_post_M': m_d[k]['n_post'],
                'W_per_post_F': round(f_d[k]['W_per_post'], 2), 'W_per_post_M': round(m_d[k]['W_per_post'], 2),
                'P_frac_F': round(f_d[k]['P_frac'], 6), 'P_frac_M': round(m_d[k]['P_frac'], 6),
                'P_frac_M_brainOnly': round(m_br_d[k]['P_frac'], 6),
                'ratio_P_M_over_F': round(m_d[k]['P_frac'] / f_d[k]['P_frac'], 3) if f_d[k]['P_frac'] > 1e-6 else None,
                'ratio_W_M_over_F': round(m_d[k]['W_per_post'] / f_d[k]['W_per_post'], 3) if f_d[k]['W_per_post'] > 1e-6 else None,
            })
    return rows

out_json = {
    'conservation_pursuit_isomorphic': isomorphic_pursuit_cons,
    'conservation_pursuit_isomorphic_brainOnly': isomorphic_pursuit_cons_br,
    'conservation_pursuit_all_incl_dimorphic': all_pursuit_cons,
    'conservation_cx': cx_cons, 'conservation_cx_brainOnly': cx_cons_br,
    'whole_central_brain_mcns_fw_comp': cb_whole_stats,
    'laterality_ipsi_vs_contra': laterality,
    'pursuit_2hop_gains': {'Female_FlyWire': pursuit_F, 'Male_MaleCNS': pursuit_M},
    'bilinear_gate_regimes': regimes, 'cx_closed_loop_simulations': cx_sims,
    'pursuit_edges_M_vs_F': serialize_pair_dict(f_pursuit, m_pursuit, m_pursuit_br),
    'cx_edges_M_vs_F': serialize_pair_dict(f_cx, m_cx, m_cx_br),
    'top_targets': top_tgts,
}
with open(cd + 'exp2_results.json', 'w') as f:
    json.dump(out_json, f, indent=2)
print(f'[{time.time()-t0:.1f}s] EXP2_FAST_DONE! Wrote exp2_results.json', flush=True)
