import json, time
import numpy as np
import pandas as pd
import pyarrow.feather as feather
import scipy.sparse as sp

t0 = time.time()
cd = '/var/tmp/dimorphic_aday2/'
ann = pd.read_csv(cd + 'annotations_783.tsv', sep='\t', low_memory=False)
N = len(ann)
rids = ann['root_id'].to_numpy().astype(np.int64)
ord_f = np.argsort(rids)
rids_s = rids[ord_f]

tbl = feather.read_table(cd + 'proofread_connections_783.feather', columns=['pre_pt_root_id', 'post_pt_root_id', 'syn_count'])
pre = tbl['pre_pt_root_id'].to_numpy().astype(np.int64)
post = tbl['post_pt_root_id'].to_numpy().astype(np.int64)
syn = tbl['syn_count'].to_numpy().astype(np.int32)
del tbl

ip = np.searchsorted(rids_s, pre)
iq = np.searchsorted(rids_s, post)
val = (ip < N) & (iq < N) & (rids_s[np.minimum(ip, N-1)] == pre) & (rids_s[np.minimum(iq, N-1)] == post)
u = ord_f[ip[val]].astype(np.int32)
v = ord_f[iq[val]].astype(np.int32)
w = syn[val]
ns = u != v
u, v, w = u[ns], v[ns], w[ns]
W = sp.coo_matrix((w, (u, v)), shape=(N, N), dtype=np.int32).tocsr()
W.sum_duplicates()
coo = W.tocoo()
u1, v1, w1 = coo.row, coo.col, coo.data.astype(np.float64)
din1 = np.bincount(v1, weights=w1, minlength=N)
p1 = w1 / np.maximum(din1[v1], 1.0)

ctype = ann['cell_type'].fillna(ann['hemibrain_type']).fillna('UNK').astype(str)
hbtype = ann['hemibrain_type'].fillna('').astype(str)
sclass = ann['super_class'].fillna('UNK').astype(str)
cclass = ann['cell_class'].fillna('UNK').astype(str)
knt = ann['known_nt'].fillna('').astype(str).str.lower()
tnt = ann['top_nt'].fillna('').astype(str).str.lower()
dim = ann['dimorphism'].fillna('isomorphic').astype(str)
frudsx = ann['fru_dsx'].fillna('').astype(str)

gt = pd.read_csv(cd + 'gt_data.csv')
gt_dros = gt[gt['species'].astype(str).str.contains('Drosophila', case=False, na=True)]
def gt_only_mod(col):
    if col not in gt_dros.columns: return set()
    sub = gt_dros[gt_dros[col] == 1]
    # Exclude rows that ALSO report acetylcholine==1, gaba==1, or glutamate==1 in gt_dros
    fast_cts = set()
    for fc in ['acetylcholine', 'gaba', 'glutamate']:
        if fc in gt_dros.columns:
            fast_cts |= set(gt_dros.loc[gt_dros[fc] == 1, 'cell_type'].dropna().astype(str))
    return set(sub['cell_type'].dropna().astype(str)) - fast_cts

has_fast_knt = (
    (knt.str.contains('acetylcholine') & ~knt.str.contains('acetylcholine-negative'))
    | (knt.str.contains('gaba') & ~knt.str.contains('gaba-negative'))
    | (knt.str.contains('glutamate') & ~knt.str.contains('glutamate-negative'))
)
is_kc = cclass.str.contains('kenyon', case=False) | ctype.str.startswith('KC')
is_photo = ctype.str.match(r'^R[1-8]')
is_orn = cclass.str.contains('olfactory', case=False) | ctype.str.startswith('ORN')

pure_oct = (
    (ctype.str.startswith('OA-') | (ctype == 'EL') | ctype.isin(gt_only_mod('octopamine')) | (knt.str.contains('octopamine') & ~knt.str.contains('octopamine-negative')))
    & (~knt.str.contains('octopamine-negative')) & (~has_fast_knt)
).values

pure_tyr = (
    (ctype.isin(['PFL2', 'PFGs', 'PFR', 'SMP143,SMP149']) | ctype.isin(gt_only_mod('tyramine')) | (knt.str.contains('tyramine') & ~knt.str.contains('tyramine-negative')))
    & (~knt.str.contains('tyramine-negative')) & (~has_fast_knt) & (~pure_oct)
).values

pure_da = (
    (ctype.str.match(r'^(PAM|PPL1|PPL2|PPM|ExR2|PAL01|PAL02|PAL03|cLLP02)') | ctype.isin(gt_only_mod('dopamine')) | (knt.str.contains('dopamine') & ~knt.str.contains('dopamine-negative')))
    & (~knt.str.contains('dopamine-negative')) & (~has_fast_knt) & (~is_kc) & (~pure_oct) & (~pure_tyr) & (ctype != 'ExR3')
).values

pure_ser = (
    (ctype.str.match(r'^(CSD|DPM|ExR3|SER|5-HT)') | ctype.isin(gt_only_mod('serotonin')) | (knt.str.contains('serotonin') & ~knt.str.contains('serotonin-negative')))
    & (~knt.str.contains('serotonin-negative')) & (~has_fast_knt) & (~is_photo) & (~is_orn) & (~pure_oct) & (~pure_tyr) & (~pure_da)
).values

pure_mod_all = pure_oct | pure_tyr | pure_da | pure_ser
cotrans_mod = (~pure_mod_all) & has_fast_knt.values & (
    (knt.str.contains('octopamine') & ~knt.str.contains('octopamine-negative'))
    | (knt.str.contains('tyramine') & ~knt.str.contains('tyramine-negative'))
    | (knt.str.contains('dopamine') & ~knt.str.contains('dopamine-negative'))
    | (knt.str.contains('serotonin') & ~knt.str.contains('serotonin-negative'))
)
pure_fast = (~pure_mod_all) & (~cotrans_mod) & (
    tnt.isin(['acetylcholine', 'gaba', 'glutamate']) | has_fast_knt
).values

print('Strict pure counts:', {
    'OCT_pure': int(pure_oct.sum()), 'TYR_pure': int(pure_tyr.sum()),
    'DA_pure': int(pure_da.sum()), 'SER_pure': int(pure_ser.sum()),
    'PURE_MOD_ALL': int(pure_mod_all.sum()), 'COTRANS_FAST_MOD': int(cotrans_mod.sum()),
    'PURE_FAST': int(pure_fast.sum())
}, flush=True)

Pin = {}
for k, msk in [('OCT_pure', pure_oct), ('DA_pure', pure_da), ('SER_pure', pure_ser), ('TYR_pure', pure_tyr), ('PURE_MOD_ALL', pure_mod_all), ('COTRANS_MOD', cotrans_mod), ('FAST', pure_fast)]:
    sel = msk[u1]
    Pin[k] = np.bincount(v1[sel], weights=p1[sel], minlength=N)

t_fru_dsx = (frudsx != '').values
t_dsx_any = frudsx.isin(['dsx', 'coexpress']).values
t_dim_any = (dim != 'isomorphic').values
t_fru_and_dim = t_fru_dsx & t_dim_any
t_fru_iso = t_fru_dsx & (~t_dim_any)
pursuit_types = {'LC10a','LC10b','LC10c','LC10d','AOTU019','AOTU025','AOTU042','AOTU008a','AOTU008b','AOTU008c','AOTU008d','AOTU015a','AOTU015b','AOTU023','TuTuAa','TuTuAb','TuTuB_a','TuTuB_b','cL14','SMP054','DNa02','DNa03','DNg13','aSP22'}
t_pursuit = ctype.isin(pursuit_types).values
t_pursuit_central = ctype.isin(pursuit_types - {'LC10a','LC10b','LC10c','LC10d'}).values
social_types = {'pC1a','pC1b','pC1c','pC1d','pC1e','CB2131','CB1127','CB2204','CB2258','CB1877','vpoEN','DNp37','oviDNa_a','oviDNa_b','oviDNb'}
t_social = (ctype.isin(social_types) | hbtype.str.startswith(('aIPg','pC1','pC2','vpo','oviDN'))).values
cx_mask = (cclass.isin(['CX','ellipsoid_body','protocerebral_bridge','fan_shaped_body','noduli']) | ctype.str.match(r'^(EPG|PEG|PEN|Delta7|ER\d|EL$|ExR\d|PFL\d|PFN|FC\d|hDelta|vDelta|PFGs|LAL010|LAL121|LAL126)')).values
cx_steer_mask = ctype.isin(['EPG','PEN_a(PEN1)','PEN_b(PEN2)','PEG','Delta7','EL','FC2A','FC2B','FC2C','PFL2','PFL3','PFGs','LAL010','LAL121','LAL126','DNa02','DNa03']).values

has_in = din1 > 0
cb_ref = has_in & (~sclass.isin(['optic', 'sensory', 'sensory_ascending']).values)
target_sets = [
    ('T1_fru_dsx_all', t_fru_dsx), ('T2_dsx_positive', t_dsx_any),
    ('T3_dimorphic_or_femspec', t_dim_any), ('T4_fru_dsx_AND_dimorphic', t_fru_and_dim),
    ('T5_fru_dsx_isomorphic', t_fru_iso), ('T6_LC10_AOTU_DNa02_all', t_pursuit),
    ('T7_AOTU_TuTu_DNa02_core', t_pursuit_central), ('T8_pC1_aIPg_vpoDN_social', t_social),
    ('T9_CX_all', cx_mask), ('T10_CX_PFL2_PFL3_steer', cx_steer_mask),
]
out = {}
for tn, tm_raw in target_sets:
    tm = tm_raw & has_in
    cb = cb_ref & (~tm)
    ft = float(Pin['FAST'][tm].mean())
    fc = float(Pin['FAST'][cb].mean())
    row = {'n': int(tm.sum()), 'FAST_pct': round(ft*100, 3)}
    for mk in ['OCT_pure', 'DA_pure', 'SER_pure', 'TYR_pure', 'PURE_MOD_ALL', 'COTRANS_MOD']:
        mt = float(Pin[mk][tm].mean())
        mc = float(Pin[mk][cb].mean())
        fe_cb = (mt / max(ft, 1e-12)) / max(mc / max(fc, 1e-12), 1e-12)
        row[mk] = {'mean_pct': round(mt*100, 4), 'cb_bg_pct': round(mc*100, 4), 'FE_vs_CB': round(fe_cb, 3)}
    out[tn] = row

with open(cd + 'exp1b_strict_pure.json', 'w') as f:
    json.dump({'counts': {'OCT_pure': int(pure_oct.sum()), 'TYR_pure': int(pure_tyr.sum()), 'DA_pure': int(pure_da.sum()), 'SER_pure': int(pure_ser.sum()), 'PURE_MOD_ALL': int(pure_mod_all.sum()), 'COTRANS_MOD': int(cotrans_mod.sum())}, 'targets': out}, f, indent=2)
print(f'[{time.time()-t0:.1f}s] EXP1B_DONE!', flush=True)
