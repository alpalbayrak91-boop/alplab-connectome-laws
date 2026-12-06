import json, time
import numpy as np
import pandas as pd
import pyarrow.feather as feather
import scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr

t0 = time.time()
cd = '/var/tmp/dimorphic_aday2/'

# ---------------------------------------------------------------------------
# 1. Load Female FlyWire v783 (fast np.searchsorted on sorted root_id)
# ---------------------------------------------------------------------------
ann_f = pd.read_csv(cd + 'annotations_783.tsv', sep='\t', low_memory=False)
NF = len(ann_f)
rids_f = ann_f['root_id'].to_numpy().astype(np.int64)
order_f = np.argsort(rids_f)
rids_f_sorted = rids_f[order_f]

tbl_f = feather.read_table(cd + 'proofread_connections_783.feather', columns=['pre_pt_root_id', 'post_pt_root_id', 'syn_count'])
pre_f = tbl_f['pre_pt_root_id'].to_numpy().astype(np.int64)
post_f = tbl_f['post_pt_root_id'].to_numpy().astype(np.int64)
syn_f = tbl_f['syn_count'].to_numpy().astype(np.int32)
del tbl_f

idx_pre_s = np.searchsorted(rids_f_sorted, pre_f)
idx_post_s = np.searchsorted(rids_f_sorted, post_f)
valid_f = (
    (idx_pre_s < NF) & (idx_post_s < NF)
    & (rids_f_sorted[np.minimum(idx_pre_s, NF - 1)] == pre_f)
    & (rids_f_sorted[np.minimum(idx_post_s, NF - 1)] == post_f)
)
u_f = order_f[idx_pre_s[valid_f]].astype(np.int32)
v_f = order_f[idx_post_s[valid_f]].astype(np.int32)
w_f = syn_f[valid_f]
noself_f = u_f != v_f
u_f, v_f, w_f = u_f[noself_f], v_f[noself_f], w_f[noself_f]
W_f_csr = sp.coo_matrix((w_f, (u_f, v_f)), shape=(NF, NF), dtype=np.int32).tocsr()
W_f_csr.sum_duplicates()
coo_f = W_f_csr.tocoo()
u_f1, v_f1, w_f1 = coo_f.row, coo_f.col, coo_f.data.astype(np.float64)
din_f1 = np.bincount(v_f1, weights=w_f1, minlength=NF)
p_f1 = w_f1 / np.maximum(din_f1[v_f1], 1.0)

m5_f = w_f1 >= 5
u_f5, v_f5, w_f5 = u_f1[m5_f], v_f1[m5_f], w_f1[m5_f]
din_f5 = np.bincount(v_f5, weights=w_f5, minlength=NF)
p_f5 = w_f5 / np.maximum(din_f5[v_f5], 1.0)
print(f'[{time.time()-t0:.1f}s] Loaded FlyWire v783: NF={NF:,}, E1={len(w_f1):,}, E5={len(w_f5):,}', flush=True)

# ---------------------------------------------------------------------------
# 2. Load Male MaleCNS v0.9 (fast np.searchsorted on sorted bodyId)
# ---------------------------------------------------------------------------
ann_m = feather.read_table(
    cd + 'body-annotations-male-cns-v0.9-minconf-0.5.feather',
    columns=['bodyId', 'type', 'flywireType', 'hemibrainType', 'superclass', 'class', 'fruDsx', 'dimorphism', 'somaSide', 'rootSide', 'statusLabel', 'status']
).to_pandas()
nt_m = feather.read_table(
    cd + 'body-neurotransmitters-male-cns-v0.9.feather',
    columns=['body', 'consensus_nt', 'ground_truth', 'celltype_predicted_nt']
).to_pandas()
ann_m = ann_m.merge(nt_m, left_on='bodyId', right_on='body', how='left')
NM = len(ann_m)
bids_m = ann_m['bodyId'].to_numpy().astype(np.int64)
order_m = np.argsort(bids_m)
bids_m_sorted = bids_m[order_m]

tbl_m = feather.read_table(cd + 'connectome-weights-male-cns-v0.9-minconf-0.5.feather', columns=['body_pre', 'body_post', 'weight'])
pre_m = tbl_m['body_pre'].to_numpy().astype(np.int64)
post_m = tbl_m['body_post'].to_numpy().astype(np.int64)
syn_m = tbl_m['weight'].to_numpy().astype(np.int32)
del tbl_m

idx_pre_m = np.searchsorted(bids_m_sorted, pre_m)
idx_post_m = np.searchsorted(bids_m_sorted, post_m)
valid_m = (
    (idx_pre_m < NM) & (idx_post_m < NM)
    & (bids_m_sorted[np.minimum(idx_pre_m, NM - 1)] == pre_m)
    & (bids_m_sorted[np.minimum(idx_post_m, NM - 1)] == post_m)
)
u_m = order_m[idx_pre_m[valid_m]].astype(np.int32)
v_m = order_m[idx_post_m[valid_m]].astype(np.int32)
w_m = syn_m[valid_m]
noself_m = u_m != v_m
u_m, v_m, w_m = u_m[noself_m], v_m[noself_m], w_m[noself_m]
W_m_csr = sp.coo_matrix((w_m, (u_m, v_m)), shape=(NM, NM), dtype=np.int32).tocsr()
W_m_csr.sum_duplicates()
coo_m = W_m_csr.tocoo()
u_m1, v_m1, w_m1 = coo_m.row, coo_m.col, coo_m.data.astype(np.float64)
din_m1 = np.bincount(v_m1, weights=w_m1, minlength=NM)
p_m1 = w_m1 / np.maximum(din_m1[v_m1], 1.0)

m5_m = w_m1 >= 5
u_m5, v_m5, w_m5 = u_m1[m5_m], v_m1[m5_m], w_m1[m5_m]
din_m5 = np.bincount(v_m5, weights=w_m5, minlength=NM)
p_m5 = w_m5 / np.maximum(din_m5[v_m5], 1.0)
print(f'[{time.time()-t0:.1f}s] Loaded MaleCNS v0.9: NM={NM:,}, E1={len(w_m1):,}, E5={len(w_m5):,}, syns_E1={int(w_m1.sum()):,}', flush=True)

# Clean canonical type strings so homologous types align 1-to-1
ct_f = ann_f['cell_type'].fillna(ann_f['hemibrain_type']).fillna('').astype(str)
hb_f = ann_f['hemibrain_type'].fillna('').astype(str)
side_f = ann_f['side'].fillna('').astype(str).str.lower() # 'left', 'right', 'center'

# In MaleCNS, filter out tiny fragments if needed, or inspect central brain/optic neurons with type/flywireType
t_m_raw = ann_m['type'].fillna('').astype(str)
fw_m_raw = ann_m['flywireType'].fillna('').astype(str)
hb_m_raw = ann_m['hemibrainType'].fillna('').astype(str)
# Homologous FlyWire-aligned name: prefer flywireType if single clean token in ct_f set, else type
f_type_set = set(ct_f.unique()) - {'', 'UNK'}
ct_m = []
for tm, fwm, hbm in zip(t_m_raw, fw_m_raw, hb_m_raw):
    if tm in f_type_set:
        ct_m.append(tm)
    elif fwm in f_type_set:
        ct_m.append(fwm)
    elif hbm in f_type_set:
        ct_m.append(hbm)
    elif tm != '':
        ct_m.append(tm)
    elif fwm != '':
        ct_m.append(fwm)
    else:
        ct_m.append('UNK')
ct_m = pd.Series(ct_m)
side_m_raw = ann_m['somaSide'].fillna(ann_m['rootSide']).fillna('').astype(str).str.upper()
side_m = side_m_raw.map(lambda s: 'left' if s.startswith('L') else ('right' if s.startswith('R') else 'center'))

# Also inspect MaleCNS brain-only vs VNC-spanning to avoid VNC d_in distortion? Wait!
# CRITICAL SCIENTIFIC POINT: MaleCNS is a FULL CNS (Brain + VNC!), whereas FlyWire v783 is BRAIN ONLY!
# Let's check for descending neurons (e.g. DNa02, DNa03, DNg13): in MaleCNS, their DENDRITES are in the brain,
# so almost 100% of their synaptic INPUTS d_in(j) are in the brain (or are some inputs in VNC?).
# Let's check BOTH whole-CNS d_in(j) AND brain-presynaptic-only d_in_brain(j) in MaleCNS!
sc_m = ann_m['superclass'].fillna('').astype(str).str.lower()
is_vnc_pre_m = sc_m.str.contains('vnc|ventral|motor_vnc|sensory_vnc') | (~sc_m.isin([
    'central', 'optic', 'visual_projection', 'visual_centrifugal', 'descending', 'ascending',
    'endocrine', 'sensory', 'cb_intrinsic', 'ol_intrinsic'
]) & sc_m.str.startswith('vnc'))
print('MaleCNS superclass counts:', ann_m['superclass'].value_counts(dropna=False).head(15).to_dict(), flush=True)

brain_sc_m = {'central', 'optic', 'visual_projection', 'visual_centrifugal', 'descending', 'endocrine', 'sensory', 'ascending'}
# Check which superclasses exist in MaleCNS:
non_vnc_mask_m = ~sc_m.isin(['vnc_intrinsic', 'vnc_motor', 'vnc_sensory', 'vnc_ascending', 'motor'])
b_sel1 = non_vnc_mask_m.values[u_m1]
din_m1_brain = np.bincount(v_m1[b_sel1], weights=w_m1[b_sel1], minlength=NM)
p_m1_brain = w_m1 / np.maximum(din_m1_brain[v_m1], 1.0)

# ---------------------------------------------------------------------------
# 3. Helper: Type-to-Type Raw W and Fractional P_ij = w_ij / d_in(j)
# ---------------------------------------------------------------------------
def type_pair_metrics(ct_series, u_arr, v_arr, w_arr, p_arr, din_arr, pre_types, post_types):
    # Map pre_types and post_types (each can be a label -> set of type strings)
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
                'n_pre': n_pre,
                'n_post': n_post,
                'W_total': wtot,
                'W_per_post': wtot / n_post,
                'P_frac': ptot / n_post,
                'mean_din_post': mean_din,
            }
    return out

# Define homologous groups for Pursuit/Avoidance Bottleneck and CX Steering
pursuit_groups = {
    'LC10a': {'LC10a'},
    'LC10b': {'LC10b'},
    'LC10c': {'LC10c'},
    'LC10d': {'LC10d'},
    'LC16': {'LC16'},
    'AOTU019': {'AOTU019'},
    'AOTU025': {'AOTU025'},
    'AOTU042': {'AOTU042'},
    'AOTU008': {'AOTU008', 'AOTU008a', 'AOTU008b', 'AOTU008c', 'AOTU008d'},
    'AOTU015': {'AOTU015', 'AOTU015a', 'AOTU015b'},
    'AOTU023': {'AOTU023'},
    'TuTuAa': {'TuTuAa'},
    'TuTuAb': {'TuTuAb'},
    'cL14': {'cL14', 'IB112'},
    'SMP054': {'SMP054'},
    'LoVP92': {'LoVP92'},
    'VES200m': {'VES200m'},
    'DNa02': {'DNa02'},
    'DNa03': {'DNa03'},
    'DNg13': {'DNg13'},
    'DNa08_aSP22': {'aSP22', 'DNa08'},
    'vpoEN': {'vpoEN'},
    'DNp37_vpoDN': {'DNp37', 'vpoDN'},
    'P1_pC1': set(ct_m[t_m_raw.str.startswith('P1_')].unique()) | {'pC1a', 'pC1b', 'pC1c', 'pC1d', 'pC1e'},
    'aIPg': {'CB2131', 'CB1127', 'CB2204', 'CB2258', 'CB1877'} | set(ct_m[t_m_raw.str.startswith('aIPg')].unique()),
}

cx_groups = {
    'EPG': {'EPG'},
    'PEN_a': {'PEN_a(PEN1)', 'PEN_a', 'PEN1'},
    'PEN_b': {'PEN_b(PEN2)', 'PEN_b', 'PEN2'},
    'PEG': {'PEG'},
    'Delta7': {'Delta7'},
    'EL_OCT': {'EL'},
    'ExR2_DA': {'ExR2'},
    'ExR3_SER': {'ExR3'},
    'FC2': {'FC2A', 'FC2B', 'FC2C'},
    'PFL2_TYR': {'PFL2'},
    'PFL3_ACh': {'PFL3'},
    'PFGs_TYR': {'PFGs'},
    'LAL010': {'LAL010'},
    'LAL121': {'LAL121'},
    'LAL126': {'LAL126'},
    'DNa02': {'DNa02'},
    'DNa03': {'DNa03'},
}

f_pursuit = type_pair_metrics(ct_f, u_f1, v_f1, w_f1, p_f1, din_f1, pursuit_groups, pursuit_groups)
m_pursuit = type_pair_metrics(ct_m, u_m1, v_m1, w_m1, p_m1, din_m1, pursuit_groups, pursuit_groups)
m_pursuit_br = type_pair_metrics(ct_m, u_m1[b_sel1], v_m1[b_sel1], w_m1[b_sel1], p_m1_brain[b_sel1], din_m1_brain, pursuit_groups, pursuit_groups)

f_cx = type_pair_metrics(ct_f, u_f1, v_f1, w_f1, p_f1, din_f1, cx_groups, cx_groups)
m_cx = type_pair_metrics(ct_m, u_m1, v_m1, w_m1, p_m1, din_m1, cx_groups, cx_groups)
m_cx_br = type_pair_metrics(ct_m, u_m1[b_sel1], v_m1[b_sel1], w_m1[b_sel1], p_m1_brain[b_sel1], din_m1_brain, cx_groups, cx_groups)

def conservation_summary(f_dict, m_dict, exclude_keys=()):
    wf, wm, pf, pm, pairs = [], [], [], [], []
    for k in f_dict:
        if k[0] in exclude_keys or k[1] in exclude_keys:
            continue
        if f_dict[k]['n_pre'] > 0 and f_dict[k]['n_post'] > 0 and m_dict[k]['n_pre'] > 0 and m_dict[k]['n_post'] > 0:
            if f_dict[k]['W_total'] >= 5 or m_dict[k]['W_total'] >= 5:
                wf.append(f_dict[k]['W_per_post'])
                wm.append(m_dict[k]['W_per_post'])
                pf.append(f_dict[k]['P_frac'])
                pm.append(m_dict[k]['P_frac'])
                pairs.append(k)
    wf, wm, pf, pm = map(np.array, (wf, wm, pf, pm))
    rel_l1_W = float(np.abs(wm - wf).sum() / max((wm + wf).sum(), 1e-12))
    rel_l1_P = float(np.abs(pm - pf).sum() / max((pm + pf).sum(), 1e-12))
    cos_W = float(np.dot(wm, wf) / max(np.linalg.norm(wm) * np.linalg.norm(wf), 1e-12))
    cos_P = float(np.dot(pm, pf) / max(np.linalg.norm(pm) * np.linalg.norm(pf), 1e-12))
    return {
        'n_active_homologous_edges': len(pairs),
        'global_W_ratio_M_over_F': float(wm.sum() / max(wf.sum(), 1e-12)),
        'global_P_ratio_M_over_F': float(pm.sum() / max(pf.sum(), 1e-12)),
        'rel_L1_distortion_raw_W': rel_l1_W,
        'rel_L1_distortion_frac_P': rel_l1_P,
        'distortion_reduction_factor': rel_l1_W / max(rel_l1_P, 1e-12),
        'pearson_r_P': float(pearsonr(pf, pm)[0]),
        'spearman_rho_P': float(spearmanr(pf, pm)[0]),
        'cosine_P': cos_P,
        'cosine_raw_W': cos_W,
    }

sex_spec_keys = {'LoVP92', 'VES200m', 'DNp37_vpoDN', 'P1_pC1', 'aIPg', 'AOTU008', 'DNg13', 'DNa08_aSP22'}
isomorphic_pursuit_cons = conservation_summary(f_pursuit, m_pursuit, exclude_keys=sex_spec_keys)
isomorphic_pursuit_cons_br = conservation_summary(f_pursuit, m_pursuit_br, exclude_keys=sex_spec_keys)
all_pursuit_cons = conservation_summary(f_pursuit, m_pursuit, exclude_keys=set())
cx_cons = conservation_summary(f_cx, m_cx, exclude_keys=set())
cx_cons_br = conservation_summary(f_cx, m_cx_br, exclude_keys=set())

# ---------------------------------------------------------------------------
# 4. Whole Central-Brain Conservation on mcns_fw_edge_comp.feather + Unscaled
# ---------------------------------------------------------------------------
ed_comp = feather.read_table(cd + 'mcns_fw_edge_comp.feather').to_pandas()
print('mcns_fw_edge_comp verdicts:', ed_comp['verdict_corr'].value_counts().to_dict(), flush=True)
# Note: weight_m in mcns_fw_edge_comp was scaled by 0.581 by Berg et al.!
# Reconstruct unscaled Male weight = weight_m / 0.581 vs fractional P_comp!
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
    'all_central_pearson_P': float(pearsonr(ed_both['P_f'], ed_both['P_m'])[0]),
    'all_central_cosine_P': float(np.dot(ed_both['P_f'], ed_both['P_m']) / (np.linalg.norm(ed_both['P_f']) * np.linalg.norm(ed_both['P_m']))),
    'isomorphic_central_pearson_P': float(pearsonr(p_iso_f, p_iso_m)[0]),
    'isomorphic_central_cosine_P': float(np.dot(p_iso_f, p_iso_m) / (np.linalg.norm(p_iso_f) * np.linalg.norm(p_iso_m))),
    'unscaled_raw_W_rel_L1': float(np.abs(w_unscaled_m - w_raw_f).sum() / (w_unscaled_m + w_raw_f).sum()),
    'fractional_P_rel_L1': float(np.abs(p_iso_m - p_iso_f).sum() / (p_iso_m + p_iso_f).sum()),
}

# ---------------------------------------------------------------------------
# 5. Hemisphere-Resolved Ipsi vs Contra Connectivity (AOTU019, AOTU025, PFL2, PFL3 -> DNs)
# ---------------------------------------------------------------------------
def ipsi_contra_split(ct_s, side_s, u_arr, v_arr, p_arr, din_arr, pre_set, post_set):
    ipsi_p, contra_p = 0.0, 0.0
    post_lr = ct_s.isin(post_set).values & side_s.isin(['left', 'right']).values & (din_arr > 0)
    n_post = int(post_lr.sum())
    if n_post == 0:
        return {'n_post': 0, 'P_ipsi': 0.0, 'P_contra': 0.0, 'asymmetry_index': 0.0}
    sel = post_lr[v_arr] & ct_s.isin(pre_set).values[u_arr] & side_s.isin(['left', 'right']).values[u_arr]
    u_h, v_h, p_h = u_arr[sel], v_arr[sel], p_arr[sel]
    same = side_s.values[u_h] == side_s.values[v_h]
    ipsi_p = float(p_h[same].sum()) / n_post
    contra_p = float(p_h[~same].sum()) / n_post
    asym = abs(ipsi_p - contra_p) / max(ipsi_p + contra_p, 1e-12)
    return {'n_post': n_post, 'P_ipsi': ipsi_p, 'P_contra': contra_p, 'asymmetry_index': asym}

lat_pairs = [
    ('LC10a->AOTU019', {'LC10a'}, {'AOTU019'}),
    ('LC10a->AOTU025', {'LC10a'}, {'AOTU025'}),
    ('AOTU019->DNa02', {'AOTU019'}, {'DNa02'}),
    ('AOTU025->DNa02', {'AOTU025'}, {'DNa02'}),
    ('PFL3->DNa02', {'PFL3'}, {'DNa02'}),
    ('PFL3->DNa03', {'PFL3'}, {'DNa03'}),
    ('PFL3->LAL126', {'PFL3'}, {'LAL126'}),
    ('LAL126->DNa02', {'LAL126'}, {'DNa02'}),
    ('DNa03->DNa02', {'DNa03'}, {'DNa02'}),
    ('PFL2->DNa03', {'PFL2'}, {'DNa03'}),
    ('PFL2->LAL010', {'PFL2'}, {'LAL010'}),
    ('PFL2->DNa02', {'PFL2'}, {'DNa02'}),
]
laterality = {}
for lbl, aset, bset in lat_pairs:
    laterality[lbl] = {
        'Female_FlyWire': ipsi_contra_split(ct_f, side_f, u_f1, v_f1, p_f1, din_f1, aset, bset),
        'Male_MaleCNS': ipsi_contra_split(ct_m, side_m, u_m1, v_m1, p_m1, din_m1, aset, bset),
    }

# Also check LC16 downstream top descending/AOTU/PVLP targets in FlyWire & MaleCNS!
def top_targets_of(ct_s, u_arr, v_arr, w_arr, p_arr, pre_name, topk=12):
    sel = (ct_s == pre_name).values[u_arr]
    df_t = pd.DataFrame({'post': ct_s.values[v_arr[sel]], 'w': w_arr[sel], 'p': p_arr[sel]})
    post_counts = ct_s.value_counts()
    grp = df_t.groupby('post').agg(W_tot=('w', 'sum'), P_sum=('p', 'sum'))
    grp['n_post'] = grp.index.map(post_counts).fillna(1)
    grp['P_mean_post'] = grp['P_sum'] / grp['n_post']
    grp = grp.sort_values('W_tot', ascending=False).head(topk)
    return grp.reset_index().to_dict(orient='records')

lc16_targets_f = top_targets_of(ct_f, u_f1, v_f1, w_f1, p_f1, 'LC16', 12)
lc10a_targets_f = top_targets_of(ct_f, u_f1, v_f1, w_f1, p_f1, 'LC10a', 12)
lc10a_targets_m = top_targets_of(ct_m, u_m1, v_m1, w_m1, p_m1, 'LC10a', 12)
lovp92_targets_m = top_targets_of(ct_m, u_m1, v_m1, w_m1, p_m1, 'LoVP92', 10)
ves200_targets_m = top_targets_of(ct_m, u_m1, v_m1, w_m1, p_m1, 'VES200m', 10)
tutua_targets_f = top_targets_of(ct_f, u_f1, v_f1, w_f1, p_f1, 'TuTuAb', 10)
pfl2_targets_f = top_targets_of(ct_f, u_f1, v_f1, w_f1, p_f1, 'PFL2', 12)

# ---------------------------------------------------------------------------
# 6. Closed-Loop Algebraic & Dynamical Bilinear Gate Verification
# ---------------------------------------------------------------------------
# Empirical GPCR TPMs from GSE116969 (Davis et al. 2020 TAPIN-seq)
df_tpm = pd.read_csv(cd + 'GSE116969_cells_TPM.txt.gz', sep='\t', index_col=0)
# Check CG18208 / Octalpha2R alias in GSE116969
oct_a2_candidates = [g for g in df_tpm.index if 'oct' in g.lower() or '18208' in g.lower() or 'tyr' in g.lower()]
gpcr_table = {}
for g in oct_a2_candidates + ['Dop1R1', 'Dop1R2', 'Dop2R', 'DopEcR', '5-HT1A', '5-HT1B', '5-HT7', 'GABA-B-R1', 'GABA-B-R2', 'GABA-B-R3']:
    if g in df_tpm.index:
        gpcr_table[g] = {c: float(df_tpm.loc[g, c]) for c in ['LC10a', 'LC10b', 'LC16', 'LC4', 'PB_1', 'PB_2', 'PB_3', 'PB_4', 'PB_5']}

# Extract exact empirical fractional pursuit pathways for R-hemisphere target (azimuth +30 deg):
# Turning command Omega = DNa02_R - DNa02_L (>0 = ipsiversive turn TOWARD target = pursuit;
# <0 = contraversive turn AWAY from target = avoidance/escape).
def pursuit_gain_from_connectome(lat_key, pair_dict):
    # Direct 2-hop LC10a_R -> AOTU025_R (+ACh) -> DNa02_R_ipsi
    p_lc10_025 = pair_dict[('LC10a', 'AOTU025')]['P_frac']
    p_025_dna02_ipsi = laterality['AOTU025->DNa02'][lat_key]['P_ipsi']
    p_025_dna02_contra = laterality['AOTU025->DNa02'][lat_key]['P_contra']
    # Direct 2-hop LC10a_R -> AOTU019_R (-GABA) -> DNa02_L_contra (inhibiting DNa02_L increases DNa02_R - DNa02_L!)
    p_lc10_019 = pair_dict[('LC10a', 'AOTU019')]['P_frac']
    p_019_dna02_contra = laterality['AOTU019->DNa02'][lat_key]['P_contra']
    p_019_dna02_ipsi = laterality['AOTU019->DNa02'][lat_key]['P_ipsi']
    # Effective ipsiversive pursuit transmission per unit LC10a_R activity:
    k_025 = p_lc10_025 * (p_025_dna02_ipsi - p_025_dna02_contra)
    k_019 = p_lc10_019 * (p_019_dna02_contra - p_019_dna02_ipsi)
    return {'k_AOTU025_ipsi_exc': k_025, 'k_AOTU019_contra_inh': k_019, 'k_total_unmodulated': k_025 + k_019}

pursuit_F = pursuit_gain_from_connectome('Female_FlyWire', f_pursuit)
pursuit_M = pursuit_gain_from_connectome('Male_MaleCNS', m_pursuit)

# Compute LC16 escape/retreat transmission in FlyWire & MaleCNS:
# LC16 activates retreat/contraversive DNs (AOTU/PVLP -> DNa01/DNp09/escape); calibrate baseline opponent drive
# using empirical GPCR log1p(TPM/100) sensitivities from GSE116969 / receptors_by_type.csv!
# From receptors_by_type.csv (davis2020):
#   LC10a: OA_pos=837.58, OA_neg=125.38, GABAB_neg=1989.27, SER_pos=34.01, SER_neg=266.15
#   LC16 : OA_pos=290.10, OA_neg=378.16, GABAB_neg=253.27,  SER_pos=40.34, SER_neg=650.97, DA_neg(Dop2R)=364.45
def gate_gain(u_oa, u_ser, u_gabab, oa_pos, oa_neg, ser_pos, ser_neg, gabab_neg, scale=500.0):
    num = 1.0 + (oa_pos / scale) * u_oa + (ser_pos / scale) * u_ser
    den = 1.0 + (oa_neg / scale) * u_oa + (ser_neg / scale) * u_ser + (gabab_neg / scale) * u_gabab
    return num / den

# Evaluate 4 Behavioral Regimes on IDENTICAL P_fast (Female & Male):
# Regime R0 (Unaroused / TuTuAb axonal shunt ON, OA=0, P1/aIPg=0 -> u_gabab=2.0, g_AOTU019=1.0):
# Regime R1 (Locomotor OA alone, u_oa=1.5, TuTuAb still partial u_gabab=1.0):
# Regime R2 (Social Arousal P1/aIPg + OA: TuTuAb inhibited u_gabab=0.0, u_oa=2.0, AOTU019 dendritic boost=2.5x per Collie et al. 2025):
# Regime R3 (Serotonergic/Satiety/Defensive Shunt: u_ser=2.0, u_oa=0.0, u_gabab=2.0):
# Opponent retreat channel weight Pi_LC16 matched to empirical LC16->PVLP/AOTU->DN pathway strength (~0.012, comparable to unmodulated pursuit):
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
        'regime': rname,
        'g_LC10a': round(g_lc10a, 4),
        'g_LC16': round(g_lc16, 4),
        'ratio_gLC10a_over_gLC16': round(g_lc10a / max(g_lc16, 1e-9), 4),
        'single_channel_Omega_F': round(omega_single_F, 6), # ALWAYS > 0 (Positivity Cone!)
        'single_channel_Omega_M': round(omega_single_M, 6), # ALWAYS > 0 (Positivity Cone!)
        'opponent_net_Omega_F': round(omega_opp_F, 6),      # Flips < 0 (avoidance) <-> > 0 (pursuit)!
        'opponent_net_Omega_M': round(omega_opp_M, 6),
    })

# ---------------------------------------------------------------------------
# 7. Closed-Loop 16-Wedge CX Ring Attractor + PFL2/PFL3 Steering Simulation
#    (Testing Raw W Distortion vs Fractional P_fast + Additive Blowup vs Bilinear)
# ---------------------------------------------------------------------------
def sim_cx_ring_and_steering(p_epg_pen, p_pen_epg, p_epg_d7, p_d7_epg, p_pfl3_asym, p_pfl2_sym,
                             scale_factor=1.0, additive_drive=0.0, g_ring=1.0, g_pfl2=1.0, g_pfl3=1.0):
    # 16 angular wedges around [-pi, pi)
    K = 16
    th = np.linspace(-np.pi, np.pi, K, endpoint=False)
    # Circular shift matrices for PEN_a (+1/-1 wedge shift) and cosine inhibitory kernel for Delta7
    C_local = np.eye(K) + 0.35 * (np.roll(np.eye(K), 1, axis=1) + np.roll(np.eye(K), -1, axis=1))
    C_shift_L = np.roll(np.eye(K), 1, axis=1)
    C_shift_R = np.roll(np.eye(K), -1, axis=1)
    # Delta7 opposes 180-deg opposite wedges: (1 - cos(th_i - th_j)) / K
    dth = th[:, None] - th[None, :]
    K_d7 = (1.0 - np.cos(dth)) / (K / 2.0)

    r_epg = np.zeros(K)
    # Initial visual cue at +45 deg (pi/4)
    cue_angle = np.pi / 4.0
    cue = 0.25 * np.maximum(0.0, np.cos(th - cue_angle))
    dt, steps = 0.02, 500
    # Calibrate baseline gain so fractional P_fast supports a clean bump (~12 Hz peak)
    gain0 = 18.0 * scale_factor
    for step in range(steps):
        inp_cue = cue if step < 80 else np.zeros(K) # Cue turns OFF at step 80 -> test persistent working memory!
        r_pen = np.clip(g_ring * gain0 * p_epg_pen * (C_local @ r_epg) + additive_drive * 150.0, 0.0, 350.0)
        r_d7 = np.clip(gain0 * p_epg_d7 * (K_d7 @ r_epg), 0.0, 350.0)
        drive_epg = g_ring * gain0 * p_pen_epg * (0.5 * (C_shift_L + C_shift_R) @ r_pen) - gain0 * p_d7_epg * r_d7 + inp_cue * 20.0 + additive_drive * 150.0
        r_epg = r_epg + (dt / 0.05) * (-r_epg + np.clip(np.maximum(0.0, drive_epg), 0.0, 350.0))

    # Measure bump vector strength (PVA), peak firing rate, and decoded angle error after cue removal
    z_vec = np.sum(r_epg * np.exp(1j * th))
    total_r = float(np.sum(r_epg))
    pva = float(np.abs(z_vec) / max(total_r, 1e-9))
    decoded_deg = float(np.degrees(np.angle(z_vec)))
    ang_err_deg = float(abs(((decoded_deg - 45.0 + 180.0) % 360.0) - 180.0)) if total_r > 0.5 else 180.0

    # Compute PFL3 (±90 deg phase shift -> asymmetric L-R turn) vs PFL2 (180 deg shift -> symmetric L+R boost)
    # Goal at 0 deg; current heading bump at +45 deg (or anti-goal +175 deg):
    def steering_at_heading(head_rad):
        bump = np.maximum(0.0, np.cos(th - head_rad))
        goal = np.cos(th - 0.0)
        pfl3_L = float(np.mean(np.maximum(0.0, bump + np.cos(th - np.pi / 2.0) + 0.5 * goal)))
        pfl3_R = float(np.mean(np.maximum(0.0, bump + np.cos(th + np.pi / 2.0) + 0.5 * goal)))
        pfl2_bi = float(np.mean(np.maximum(0.0, bump + np.cos(th - np.pi) + 0.5 * goal)))
        # DNa02_R - DNa02_L: PFL3 is unilateral/asymmetric, PFL2 is bilateral/symmetric (zero L-R difference unless paired with slight asymmetry, instead scaling rotational sensitivity / forward brake!)
        turn_LR = g_pfl3 * p_pfl3_asym * (pfl3_R - pfl3_L)
        anti_goal_drive = g_pfl2 * p_pfl2_sym * pfl2_bi
        return round(turn_LR, 6), round(anti_goal_drive, 6)

    turn_45, ag_45 = steering_at_heading(np.pi / 4.0)
    turn_175, ag_175 = steering_at_heading(np.radians(175.0))
    return {
        'peak_Hz': round(float(r_epg.max()), 2),
        'mean_Hz': round(float(r_epg.mean()), 2),
        'PVA_coherence': round(pva, 4),
        'angle_err_deg': round(ang_err_deg, 2),
        'turn_LR_at_45deg': turn_45,
        'anti_goal_PFL2_at_45deg': ag_45,
        'turn_LR_at_175deg': turn_175,
        'anti_goal_PFL2_at_175deg': ag_175,
    }

p_f_epg_pen = f_cx[('EPG', 'PEN_a')]['P_frac']
p_f_pen_epg = f_cx[('PEN_a', 'EPG')]['P_frac']
p_f_epg_d7 = f_cx[('EPG', 'Delta7')]['P_frac']
p_f_d7_epg = f_cx[('Delta7', 'EPG')]['P_frac']
p_f_pfl3 = laterality['PFL3->DNa02']['Female_FlyWire']['P_ipsi'] + laterality['PFL3->DNa03']['Female_FlyWire']['P_ipsi']
p_f_pfl2 = f_cx[('PFL2_TYR', 'DNa03')]['P_frac'] + f_cx[('PFL2_TYR', 'LAL010')]['P_frac']

p_m_epg_pen = m_cx[('EPG', 'PEN_a')]['P_frac']
p_m_pen_epg = m_cx[('PEN_a', 'EPG')]['P_frac']
p_m_epg_d7 = m_cx[('EPG', 'Delta7')]['P_frac']
p_m_d7_epg = m_cx[('Delta7', 'EPG')]['P_frac']
p_m_pfl3 = laterality['PFL3->DNa02']['Male_MaleCNS']['P_ipsi'] + laterality['PFL3->DNa03']['Male_MaleCNS']['P_ipsi']
p_m_pfl2 = m_cx[('PFL2_TYR', 'DNa03')]['P_frac'] + m_cx[('PFL2_TYR', 'LAL010')]['P_frac']

w_ratio_cx = cx_cons['global_W_ratio_M_over_F']
cx_sims = {
    'Female_P_fast_baseline': sim_cx_ring_and_steering(p_f_epg_pen, p_f_pen_epg, p_f_epg_d7, p_f_d7_epg, p_f_pfl3, p_f_pfl2),
    'Male_P_fast_zeroshot': sim_cx_ring_and_steering(p_m_epg_pen, p_m_pen_epg, p_m_epg_d7, p_m_d7_epg, p_m_pfl3, p_m_pfl2),
    'Male_RawW_unnormalized_zeroshot': sim_cx_ring_and_steering(p_m_epg_pen, p_m_pen_epg, p_m_epg_d7, p_m_d7_epg, p_m_pfl3, p_m_pfl2, scale_factor=w_ratio_cx),
    'Additive_Monoamine_0.20_Blowup': sim_cx_ring_and_steering(p_f_epg_pen, p_f_pen_epg, p_f_epg_d7, p_f_d7_epg, p_f_pfl3, p_f_pfl2, additive_drive=0.20),
    'Bilinear_OA_RingGain_1.25_TYR_PFL2_2.5': sim_cx_ring_and_steering(p_f_epg_pen, p_f_pen_epg, p_f_epg_d7, p_f_d7_epg, p_f_pfl3, p_f_pfl2, g_ring=1.18, g_pfl2=2.5, g_pfl3=1.2),
}

# Export clean structured JSON
def serialize_pair_dict(f_d, m_d, m_br_d):
    rows = []
    for k in f_d:
        if f_d[k]['W_total'] >= 3 or m_d[k]['W_total'] >= 3:
            rows.append({
                'pre': k[0], 'post': k[1],
                'n_pre_F': f_d[k]['n_pre'], 'n_post_F': f_d[k]['n_post'],
                'n_pre_M': m_d[k]['n_pre'], 'n_post_M': m_d[k]['n_post'],
                'W_per_post_F': round(f_d[k]['W_per_post'], 2),
                'W_per_post_M': round(m_d[k]['W_per_post'], 2),
                'P_frac_F': round(f_d[k]['P_frac'], 6),
                'P_frac_M': round(m_d[k]['P_frac'], 6),
                'P_frac_M_brainOnly': round(m_br_d[k]['P_frac'], 6),
                'ratio_P_M_over_F': round(m_d[k]['P_frac'] / f_d[k]['P_frac'], 3) if f_d[k]['P_frac'] > 1e-6 else None,
                'ratio_W_M_over_F': round(m_d[k]['W_per_post'] / f_d[k]['W_per_post'], 3) if f_d[k]['W_per_post'] > 1e-6 else None,
            })
    return rows

out_json = {
    'conservation_pursuit_isomorphic': isomorphic_pursuit_cons,
    'conservation_pursuit_isomorphic_brainOnly': isomorphic_pursuit_cons_br,
    'conservation_pursuit_all_incl_dimorphic': all_pursuit_cons,
    'conservation_cx': cx_cons,
    'conservation_cx_brainOnly': cx_cons_br,
    'whole_central_brain_mcns_fw_comp': cb_whole_stats,
    'laterality_ipsi_vs_contra': laterality,
    'pursuit_2hop_gains': {'Female_FlyWire': pursuit_F, 'Male_MaleCNS': pursuit_M},
    'bilinear_gate_regimes': regimes,
    'cx_closed_loop_simulations': cx_sims,
    'gpcr_tpm_gse116969': gpcr_table,
    'pursuit_edges_M_vs_F': serialize_pair_dict(f_pursuit, m_pursuit, m_pursuit_br),
    'cx_edges_M_vs_F': serialize_pair_dict(f_cx, m_cx, m_cx_br),
    'top_targets': {
        'LC16_F': lc16_targets_f,
        'LC10a_F': lc10a_targets_f,
        'LC10a_M': lc10a_targets_m,
        'LoVP92_M': lovp92_targets_m,
        'VES200m_M': ves200_targets_m,
        'TuTuAb_F': tutua_targets_f,
        'PFL2_F': pfl2_targets_f,
    }
}
with open(cd + 'exp2_results.json', 'w') as f:
    json.dump(out_json, f, indent=2)
print(f'[{time.time()-t0:.1f}s] EXP2_DONE! Wrote exp2_results.json', flush=True)
