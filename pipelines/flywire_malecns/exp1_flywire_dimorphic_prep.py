import json, time
import numpy as np
import pandas as pd
import pyarrow.feather as feather
import scipy.sparse as sp

t0 = time.time()
ann = pd.read_csv('annotations_783.tsv', sep='\t', low_memory=False)
N = len(ann)
print(f'Loaded annotations_783.tsv: N={N:,} ({time.time()-t0:.1f}s)', flush=True)

rid_to_idx = pd.Series(np.arange(N, dtype=np.int32), index=ann['root_id'].values)
tbl = feather.read_table('proofread_connections_783.feather', columns=['pre_pt_root_id', 'post_pt_root_id', 'syn_count'])
pre_rids = tbl['pre_pt_root_id'].to_numpy()
post_rids = tbl['post_pt_root_id'].to_numpy()
syns = tbl['syn_count'].to_numpy().astype(np.int32)

u_idx = rid_to_idx.reindex(pre_rids).fillna(-1).values.astype(np.int32)
v_idx = rid_to_idx.reindex(post_rids).fillna(-1).values.astype(np.int32)
valid = (u_idx >= 0) & (v_idx >= 0) & (u_idx != v_idx)
u_idx, v_idx, syns = u_idx[valid], v_idx[valid], syns[valid]

W_all = sp.coo_matrix((syns, (u_idx, v_idx)), shape=(N, N), dtype=np.int32).tocsr()
W_all.sum_duplicates()
coo1 = W_all.tocoo()
print(f'[{time.time()-t0:.1f}s] syn>=1 collapsed directed edges (no self): {coo1.nnz:,}, synapses: {int(coo1.data.sum()):,}', flush=True)

m5 = coo1.data >= 5
u5 = coo1.row[m5].astype(np.int32)
v5 = coo1.col[m5].astype(np.int32)
w5 = coo1.data[m5].astype(np.float64)
print(f'[{time.time()-t0:.1f}s] syn>=5 collapsed directed edges: {len(u5):,}, synapses: {int(w5.sum()):,}', flush=True)

ctype = ann['cell_type'].fillna(ann['hemibrain_type']).fillna('UNK').astype(str)
hbtype = ann['hemibrain_type'].fillna('').astype(str)
sclass = ann['super_class'].fillna('UNK').astype(str)
cclass = ann['cell_class'].fillna('UNK').astype(str)
knt = ann['known_nt'].fillna('').astype(str).str.lower()
tnt = ann['top_nt'].fillna('').astype(str).str.lower()
dim = ann['dimorphism'].fillna('isomorphic').astype(str)
frudsx = ann['fru_dsx'].fillna('').astype(str)

px = ann['pos_x'].fillna(ann['soma_x']).fillna(0).values.astype(np.float64)
py = ann['pos_y'].fillna(ann['soma_y']).fillna(0).values.astype(np.float64)
pz = ann['pos_z'].fillna(ann['soma_z']).fillna(0).values.astype(np.float64)
x_um = (px * 0.004).astype(np.float32)
y_um = (py * 0.004).astype(np.float32)
z_um = (pz * 0.040).astype(np.float32)

gt = pd.read_csv('gt_data.csv')
gt_dros = gt[gt['species'].astype(str).str.contains('Drosophila', case=False, na=True)]
def gt_types_for(col):
    if col not in gt_dros.columns:
        return set()
    s = gt_dros.loc[gt_dros[col] == 1, 'cell_type'].dropna().astype(str).unique()
    return set(s)

gt_oct = gt_types_for('octopamine')
gt_tyr = gt_types_for('tyramine')
gt_da = gt_types_for('dopamine')
gt_ser = gt_types_for('serotonin')
print('GT types counts:', {'oct': len(gt_oct), 'tyr': len(gt_tyr), 'da': len(gt_da), 'ser': len(gt_ser)}, flush=True)

is_kc = cclass.str.contains('kenyon', case=False) | ctype.str.startswith('KC')
is_photo = ctype.str.match(r'^R[1-8]')
is_orn = cclass.str.contains('olfactory', case=False) | ctype.str.startswith('ORN')

m_oct = (
    ctype.str.startswith('OA-')
    | (ctype == 'EL')
    | ctype.isin(gt_oct) | hbtype.isin(gt_oct)
    | (knt.str.contains('octopamine') & ~knt.str.contains('octopamine-negative'))
).values

m_tyr = (
    ctype.isin(['PFL2', 'PFGs', 'FB2B', 'FB2B_b'])
    | ctype.isin(gt_tyr) | hbtype.isin(gt_tyr)
    | (knt.str.contains('tyramine') & ~knt.str.contains('tyramine-negative'))
).values & (~m_oct)

m_da = (
    (
        ctype.str.match(r'^(PAM|PPL1|PPL2|PPM|ExR2)')
        | ctype.isin(gt_da) | hbtype.isin(gt_da)
        | (knt.str.contains('dopamine') & ~knt.str.contains('dopamine-negative'))
    )
    & (~is_kc) & (~m_oct) & (~m_tyr) & (ctype != 'ExR3')
).values

m_ser = (
    (
        ctype.str.match(r'^(CSD|DPM|ExR3|SER|5-HT)')
        | ctype.isin(gt_ser) | hbtype.isin(gt_ser)
        | (knt.str.contains('serotonin') & ~knt.str.contains('serotonin-negative'))
    )
    & (~is_photo) & (~is_orn) & (~m_oct) & (~m_tyr) & (~m_da)
).values

conf = ann['top_nt_conf'].fillna(0).values
is_sens = sclass.isin(['sensory', 'sensory_ascending'])
m_oct_ext = m_oct | ((tnt == 'octopamine') & (conf >= 0.6) & (~is_sens) & (~is_kc)).values
m_da_ext = m_da | ((tnt == 'dopamine') & (conf >= 0.6) & (~is_kc) & (~is_sens) & (~m_oct_ext) & (~m_tyr)).values
m_ser_ext = m_ser | ((tnt == 'serotonin') & (conf >= 0.6) & (~is_kc) & (~is_sens) & (~is_photo) & (~is_orn) & (~m_oct_ext) & (~m_tyr) & (~m_da_ext)).values

any_mod = m_oct | m_tyr | m_da | m_ser
m_fast = (~any_mod) & (
    tnt.isin(['acetylcholine', 'gaba', 'glutamate'])
    | knt.str.contains('acetylcholine|gaba|glutamate')
).values

print('Presynaptic neuron class sizes:', {
    'OCT_canon': int(m_oct.sum()),
    'TYR_canon': int(m_tyr.sum()),
    'DA_canon': int(m_da.sum()),
    'SER_canon': int(m_ser.sum()),
    'MOD_ALL_canon': int(any_mod.sum()),
    'OCT_ext': int(m_oct_ext.sum()),
    'DA_ext': int(m_da_ext.sum()),
    'SER_ext': int(m_ser_ext.sum()),
    'FAST_wired': int(m_fast.sum()),
}, flush=True)

t_fru_dsx = (frudsx != '').values
t_dsx_any = frudsx.isin(['dsx', 'coexpress']).values
t_dim_any = (dim != 'isomorphic').values
t_fru_and_dim = t_fru_dsx & t_dim_any
t_fru_iso = t_fru_dsx & (~t_dim_any)

pursuit_types = {
    'LC10a', 'LC10b', 'LC10c', 'LC10d',
    'AOTU019', 'AOTU025', 'AOTU042', 'AOTU008a', 'AOTU008b', 'AOTU008c', 'AOTU008d',
    'AOTU015a', 'AOTU015b', 'AOTU023',
    'TuTuAa', 'TuTuAb', 'TuTuB_a', 'TuTuB_b', 'cL14', 'SMP054',
    'DNa02', 'DNa03', 'DNg13', 'aSP22'
}
t_pursuit = ctype.isin(pursuit_types).values
pursuit_central_types = pursuit_types - {'LC10a', 'LC10b', 'LC10c', 'LC10d'}
t_pursuit_central = ctype.isin(pursuit_central_types).values

social_types = {
    'pC1a', 'pC1b', 'pC1c', 'pC1d', 'pC1e',
    'CB2131', 'CB1127', 'CB2204', 'CB2258', 'CB1877',
    'vpoEN', 'DNp37', 'oviDNa_a', 'oviDNa_b', 'oviDNb'
}
t_social = (ctype.isin(social_types) | hbtype.str.startswith(('aIPg', 'pC1', 'pC2', 'vpo', 'oviDN'))).values

cx_mask = (
    cclass.isin(['CX', 'ellipsoid_body', 'protocerebral_bridge', 'fan_shaped_body', 'noduli'])
    | ctype.str.match(r'^(EPG|PEG|PEN|Delta7|ER\d|EL$|ExR\d|PFL\d|PFN|FC\d|hDelta|vDelta|PFGs|LAL010|LAL121|LAL126)')
).values

cx_steer_mask = ctype.isin([
    'EPG', 'PEN_a(PEN1)', 'PEN_b(PEN2)', 'PEG', 'Delta7', 'EL',
    'FC2A', 'FC2B', 'FC2C', 'PFL2', 'PFL3', 'PFGs',
    'LAL010', 'LAL121', 'LAL126', 'DNa02', 'DNa03'
]).values

target_sets = [
    ('T1_fru_dsx_all', t_fru_dsx),
    ('T2_dsx_positive', t_dsx_any),
    ('T3_dimorphic_or_femspec', t_dim_any),
    ('T4_fru_dsx_AND_dimorphic', t_fru_and_dim),
    ('T5_fru_dsx_isomorphic', t_fru_iso),
    ('T6_LC10_AOTU_DNa02_all', t_pursuit),
    ('T7_AOTU_TuTu_DNa02_core', t_pursuit_central),
    ('T8_pC1_aIPg_vpoDN_social', t_social),
    ('T9_CX_all', cx_mask),
    ('T10_CX_PFL2_PFL3_steer', cx_steer_mask),
]
for nm, msk in target_sets:
    print(f'  Target {nm:26s}: n={int(msk.sum()):5d}', flush=True)

fine_block = np.zeros(N, dtype=np.int32)
sc_list = sorted(sclass.unique())
sc_map = {s: i for i, s in enumerate(sc_list)}
super_block = np.array([sc_map[s] for s in sclass], dtype=np.int32)
for i in range(N):
    sc = sclass.iat[i]
    ct = ctype.iat[i]
    if is_kc.iat[i]: fine_block[i] = 1
    elif ct.startswith('MBON') or ct == 'APL': fine_block[i] = 2
    elif cx_mask[i]: fine_block[i] = 3
    elif sc == 'optic': fine_block[i] = 4
    elif sc == 'visual_projection': fine_block[i] = 5
    elif sc == 'visual_centrifugal': fine_block[i] = 6
    elif sc == 'descending': fine_block[i] = 7
    elif sc == 'ascending': fine_block[i] = 8
    elif sc in ('sensory', 'sensory_ascending'): fine_block[i] = 9
    elif sc in ('motor', 'endocrine'): fine_block[i] = 10
    else: fine_block[i] = 0

def analyze_threshold(tag, u_arr, v_arr, w_arr):
    din = np.bincount(v_arr, weights=w_arr, minlength=N).astype(np.float64)
    has_in = din > 0
    p_edge = w_arr / np.maximum(din[v_arr], 1.0)
    mod_dict = {
        'OCT': m_oct, 'DA': m_da, 'SER': m_ser, 'TYR': m_tyr, 'MOD_ALL': any_mod,
        'OCT_ext': m_oct_ext, 'DA_ext': m_da_ext, 'SER_ext': m_ser_ext, 'FAST': m_fast,
    }
    P_in = {}
    for k, msk in mod_dict.items():
        sel = msk[u_arr]
        P_in[k] = np.bincount(v_arr[sel], weights=p_edge[sel], minlength=N)

    cb_ref = has_in & (~sclass.isin(['optic', 'sensory', 'sensory_ascending']).values)
    wb_ref = has_in
    summary = {}
    for tname, tmask in target_sets:
        tm = tmask & has_in
        wb_bg = wb_ref & (~tm)
        cb_bg = cb_ref & (~tm)
        row = {'n_target': int(tm.sum()), 'mean_din': float(din[tm].mean()) if tm.any() else 0.0}
        f_t = float(P_in['FAST'][tm].mean())
        f_wb = float(P_in['FAST'][wb_bg].mean())
        f_cb = float(P_in['FAST'][cb_bg].mean())
        row['P_FAST_target'] = f_t
        row['P_FAST_wb_bg'] = f_wb
        row['P_FAST_cb_bg'] = f_cb
        for mk in ['OCT', 'DA', 'SER', 'TYR', 'MOD_ALL', 'OCT_ext', 'DA_ext', 'SER_ext']:
            m_t = float(P_in[mk][tm].mean())
            m_wb = float(P_in[mk][wb_bg].mean())
            m_cb = float(P_in[mk][cb_bg].mean())
            fe_wb = ((m_t / max(f_t, 1e-12)) / max(m_wb / max(f_wb, 1e-12), 1e-12)) if m_wb > 0 else 0.0
            fe_cb = ((m_t / max(f_t, 1e-12)) / max(m_cb / max(f_cb, 1e-12), 1e-12)) if m_cb > 0 else 0.0
            row[mk] = {
                'mean_P_target': m_t, 'mean_P_wb_bg': m_wb, 'mean_P_cb_bg': m_cb,
                'FE_vs_WB': fe_wb, 'FE_vs_CB': fe_cb,
            }
        summary[tname] = row

    key_cts = [
        'LC10a', 'LC10b', 'LC10c', 'LC10d',
        'AOTU019', 'AOTU025', 'AOTU042', 'AOTU008a', 'AOTU008b', 'AOTU008c', 'AOTU008d',
        'AOTU015a', 'AOTU015b', 'AOTU023', 'TuTuAa', 'TuTuAb', 'cL14', 'SMP054',
        'DNa02', 'DNa03', 'DNg13', 'aSP22',
        'pC1a', 'pC1b', 'pC1c', 'pC1d', 'pC1e',
        'CB2131', 'CB1127', 'CB2204', 'CB2258', 'CB1877',
        'vpoEN', 'DNp37', 'oviDNa_a', 'oviDNb',
        'EPG', 'PEN_a(PEN1)', 'PEN_b(PEN2)', 'Delta7', 'EL',
        'FC2A', 'FC2B', 'FC2C', 'PFL2', 'PFL3', 'PFGs', 'LAL010', 'LAL121', 'LAL126'
    ]
    ct_rows = {}
    for ct in key_cts:
        cm = (ctype == ct).values & has_in
        if not cm.any():
            continue
        # Also find top modulator presynaptic cell_types onto this ct
        v_in_ct = cm[v_arr] & any_mod[u_arr]
        top_partners = []
        if v_in_ct.any():
            df_p = pd.DataFrame({'pre_ct': ctype.values[u_arr[v_in_ct]], 'p': p_edge[v_in_ct]})
            grp = df_p.groupby('pre_ct')['p'].sum() / int(cm.sum())
            grp = grp.sort_values(ascending=False).head(6)
            top_partners = [(str(k), round(float(val), 6)) for k, val in grp.items()]
        ct_rows[ct] = {
            'n': int(cm.sum()),
            'mean_din': float(din[cm].mean()),
            'fru_dsx': str(frudsx[cm].mode().iat[0]) if len(frudsx[cm].mode()) else '',
            'dimorphism': str(dim[cm].mode().iat[0]),
            'P_FAST': float(P_in['FAST'][cm].mean()),
            'P_OCT': float(P_in['OCT'][cm].mean()),
            'P_DA': float(P_in['DA'][cm].mean()),
            'P_SER': float(P_in['SER'][cm].mean()),
            'P_TYR': float(P_in['TYR'][cm].mean()),
            'P_MOD_ALL': float(P_in['MOD_ALL'][cm].mean()),
            'P_OCT_ext': float(P_in['OCT_ext'][cm].mean()),
            'P_DA_ext': float(P_in['DA_ext'][cm].mean()),
            'P_SER_ext': float(P_in['SER_ext'][cm].mean()),
            'top_mod_partners': top_partners,
        }
    return din, P_in, summary, ct_rows

din1, Pin1, sum1, ct1 = analyze_threshold('syn1', coo1.row, coo1.col, coo1.data.astype(np.float64))
din5, Pin5, sum5, ct5 = analyze_threshold('syn5', u5, v5, w5)

with open('exp1_descriptive_summary.json', 'w') as f:
    json.dump({
        'counts': {
            'N': N,
            'syn1_edges': int(coo1.nnz), 'syn1_syns': int(coo1.data.sum()),
            'syn5_edges': int(len(u5)), 'syn5_syns': int(w5.sum()),
            'OCT_canon': int(m_oct.sum()), 'DA_canon': int(m_da.sum()),
            'SER_canon': int(m_ser.sum()), 'TYR_canon': int(m_tyr.sum()),
            'MOD_ALL_canon': int(any_mod.sum()), 'FAST_wired': int(m_fast.sum()),
            'OCT_ext': int(m_oct_ext.sum()), 'DA_ext': int(m_da_ext.sum()), 'SER_ext': int(m_ser_ext.sum()),
        },
        'syn1': sum1, 'syn5': sum5, 'celltypes_syn1': ct1, 'celltypes_syn5': ct5
    }, f, indent=2)

# Class code per neuron: 0=OTHER, 1=OCT, 2=DA, 3=SER, 4=TYR, 5=FAST
pre_class = np.zeros(N, dtype=np.int32)
pre_class[m_fast] = 5
pre_class[m_oct] = 1
pre_class[m_da] = 2
pre_class[m_ser] = 3
pre_class[m_tyr] = 4

is_pure_bg = (~t_fru_dsx) & (~t_dim_any)

with open('exp1_cpp_input.bin', 'wb') as f:
    np.array([N, len(u5)], dtype=np.int32).tofile(f)
    x_um.tofile(f)
    y_um.tofile(f)
    z_um.tofile(f)
    super_block.tofile(f)
    fine_block.tofile(f)
    pre_class.tofile(f)
    is_pure_bg.astype(np.int32).tofile(f)
    din1.astype(np.float64).tofile(f)
    din5.astype(np.float64).tofile(f)
    for mk in ['OCT', 'DA', 'SER', 'TYR', 'MOD_ALL', 'FAST']:
        Pin1[mk].astype(np.float64).tofile(f)
    for mk in ['OCT', 'DA', 'SER', 'TYR', 'MOD_ALL', 'FAST']:
        Pin5[mk].astype(np.float64).tofile(f)
    # Full syn>=5 edge table for Null-1 (whole-brain 30um + block + exact degree edge swaps) and Null-3
    u5.astype(np.int32).tofile(f)
    v5.astype(np.int32).tofile(f)
    w5.astype(np.float64).tofile(f)
    # 10 target masks
    np.array([len(target_sets)], dtype=np.int32).tofile(f)
    for tname, tmask in target_sets:
        nb = tname.encode('utf-8')
        idx = np.where(tmask)[0].astype(np.int32)
        np.array([len(nb), len(idx)], dtype=np.int32).tofile(f)
        f.write(nb)
        idx.tofile(f)

print(f'[{time.time()-t0:.1f}s] Wrote exp1_descriptive_summary.json and exp1_cpp_input.bin!', flush=True)
