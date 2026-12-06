import json, time
import numpy as np
import pandas as pd
import pyarrow.feather as feather
from scipy.spatial import cKDTree

t0 = time.time()
cd = '/var/tmp/dimorphic_aday2/'
ann = pd.read_csv(cd + 'annotations_783.tsv', sep='\t', low_memory=False)
N = len(ann)
rids = ann['root_id'].to_numpy().astype(np.int64)
ord_f = np.argsort(rids)
rids_s = rids[ord_f]

tbl = feather.read_table(cd + 'proofread_connections_783.feather', columns=['pre_pt_root_id', 'post_pt_root_id', 'syn_count'], memory_map=True)
pre = tbl['pre_pt_root_id'].to_numpy().astype(np.int64)
post = tbl['post_pt_root_id'].to_numpy().astype(np.int64)
syn = tbl['syn_count'].to_numpy().astype(np.float64)
del tbl

ip = np.searchsorted(rids_s, pre)
iq = np.searchsorted(rids_s, post)
val = (ip < N) & (iq < N) & (rids_s[np.minimum(ip, N-1)] == pre) & (rids_s[np.minimum(iq, N-1)] == post)
u = ord_f[ip[val]].astype(np.int32)
v = ord_f[iq[val]].astype(np.int32)
w = syn[val]
ns = u != v
u, v, w = u[ns], v[ns], w[ns]
din1 = np.bincount(v, weights=w, minlength=N)
p1 = w / np.maximum(din1[v], 1.0)

ctype = ann['cell_type'].fillna(ann['hemibrain_type']).fillna('UNK').astype(str)
hbtype = ann['hemibrain_type'].fillna('').astype(str)
sclass = ann['super_class'].fillna('UNK').astype(str)
cclass = ann['cell_class'].fillna('UNK').astype(str)
knt = ann['known_nt'].fillna('').astype(str).str.lower()
tnt = ann['top_nt'].fillna('').astype(str).str.lower()
dim = ann['dimorphism'].fillna('isomorphic').astype(str)
frudsx = ann['fru_dsx'].fillna('').astype(str)

px = ann['pos_x'].fillna(ann['soma_x']).fillna(0).values * 0.004
py = ann['pos_y'].fillna(ann['soma_y']).fillna(0).values * 0.004
pz = ann['pos_z'].fillna(ann['soma_z']).fillna(0).values * 0.040
coords = np.column_stack([px, py, pz])

gt = pd.read_csv(cd + 'gt_data.csv')
gt_dros = gt[gt['species'].astype(str).str.contains('Drosophila', case=False, na=True)]
def gt_only_mod(col):
    if col not in gt_dros.columns: return set()
    sub = gt_dros[gt_dros[col] == 1]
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

pure_oct = ((ctype.str.startswith('OA-') | (ctype == 'EL') | ctype.isin(gt_only_mod('octopamine')) | (knt.str.contains('octopamine') & ~knt.str.contains('octopamine-negative'))) & (~knt.str.contains('octopamine-negative')) & (~has_fast_knt)).values
pure_tyr = ((ctype.isin(['PFL2', 'PFGs', 'PFR', 'SMP143,SMP149']) | ctype.isin(gt_only_mod('tyramine')) | (knt.str.contains('tyramine') & ~knt.str.contains('tyramine-negative'))) & (~knt.str.contains('tyramine-negative')) & (~has_fast_knt) & (~pure_oct)).values
pure_da = ((ctype.str.match(r'^(PAM|PPL1|PPL2|PPM|ExR2|PAL01|PAL02|PAL03|cLLP02)') | ctype.isin(gt_only_mod('dopamine')) | (knt.str.contains('dopamine') & ~knt.str.contains('dopamine-negative'))) & (~knt.str.contains('dopamine-negative')) & (~has_fast_knt) & (~is_kc) & (~pure_oct) & (~pure_tyr) & (ctype != 'ExR3')).values
pure_ser = ((ctype.str.match(r'^(CSD|DPM|ExR3|SER|5-HT)') | ctype.isin(gt_only_mod('serotonin')) | (knt.str.contains('serotonin') & ~knt.str.contains('serotonin-negative'))) & (~knt.str.contains('serotonin-negative')) & (~has_fast_knt) & (~is_photo) & (~is_orn) & (~pure_oct) & (~pure_tyr) & (~pure_da)).values
pure_mod_all = pure_oct | pure_tyr | pure_da | pure_ser
cotrans_mod = (~pure_mod_all) & has_fast_knt.values & (
    (knt.str.contains('octopamine') & ~knt.str.contains('octopamine-negative'))
    | (knt.str.contains('tyramine') & ~knt.str.contains('tyramine-negative'))
    | (knt.str.contains('dopamine') & ~knt.str.contains('dopamine-negative'))
    | (knt.str.contains('serotonin') & ~knt.str.contains('serotonin-negative'))
)
pure_fast = (~pure_mod_all) & (~cotrans_mod) & (tnt.isin(['acetylcholine', 'gaba', 'glutamate']) | has_fast_knt).values

mods = ['OCT_pure', 'DA_pure', 'SER_pure', 'TYR_pure', 'PURE_MOD_ALL', 'COTRANS_MOD']
Pin = {k: np.bincount(v[msk[u]], weights=p1[msk[u]], minlength=N) for k, msk in zip(mods + ['FAST'], [pure_oct, pure_da, pure_ser, pure_tyr, pure_mod_all, cotrans_mod, pure_fast])}

cx_mask = (cclass.isin(['CX','ellipsoid_body','protocerebral_bridge','fan_shaped_body','noduli']) | ctype.str.match(r'^(EPG|PEG|PEN|Delta7|ER\d|EL$|ExR\d|PFL\d|PFN|FC\d|hDelta|vDelta|PFGs|LAL010|LAL121|LAL126)')).values
fine_block = np.zeros(N, dtype=np.int32)
for i in range(N):
    sc, ct = sclass.iat[i], ctype.iat[i]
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
cx_steer_mask = ctype.isin(['EPG','PEN_a(PEN1)','PEN_b(PEN2)','PEG','Delta7','EL','FC2A','FC2B','FC2C','PFL2','PFL3','PFGs','LAL010','LAL121','LAL126','DNa02','DNa03']).values
is_pure_bg = (~t_fru_dsx) & (~t_dim_any)
log_din = np.where(din1 > 0, np.log(np.maximum(din1, 1.0)), -1e9)

# Note: For T9_CX_all (where fine_block==3 IS cx_mask), compare against central non-CX 30um/degree-matched neurons too!
trees_by_fb = {}
idx_by_fb = {}
for fb in range(11):
    m_fb = np.where((fine_block == fb) & (din1 > 0))[0]
    idx_by_fb[fb] = m_fb
    if len(m_fb) > 0:
        trees_by_fb[fb] = cKDTree(coords[m_fb])
# Also build central-brain tree (non-optic, non-sensory) for whole-CX comparison
cb_nodes = np.where((din1 > 0) & (~sclass.isin(['optic', 'sensory', 'sensory_ascending']).values))[0]
tree_cb = cKDTree(coords[cb_nodes])

target_sets = [
    ('T1_fru_dsx_all', t_fru_dsx, True, False),
    ('T2_dsx_positive', t_dsx_any, True, False),
    ('T3_dimorphic_or_femspec', t_dim_any, True, False),
    ('T4_fru_dsx_AND_dimorphic', t_fru_and_dim, True, False),
    ('T5_fru_dsx_isomorphic', t_fru_iso, True, False),
    ('T6_LC10_AOTU_DNa02_all', t_pursuit, False, False),
    ('T7_AOTU_TuTu_DNa02_core', t_pursuit_central, False, False),
    ('T8_pC1_aIPg_vpoDN_social', t_social, False, False),
    ('T9_CX_vs_30um_CentralBg', cx_mask, False, True),
    ('T10_CX_Steer_vs_CX_Bg', cx_steer_mask, False, False),
    ('T10b_CX_Steer_vs_30um_CentralBg', cx_steer_mask, False, True),
]

rng = np.random.default_rng(20261205)
NPERM = 1000
res_out = {}
for tname, tmsk, req_pure, use_cb_pool in target_sets:
    act = np.where(tmsk & (din1 > 0))[0]
    nt = len(act)
    draws = np.empty((nt, NPERM), dtype=np.int32)
    for qi, j in enumerate(act):
        if use_cb_pool:
            loc = tree_cb.query_ball_point(coords[j], r=30.0)
            cand = cb_nodes[loc]
            cand = cand[(~tmsk[cand]) & (np.abs(log_din[cand] - log_din[j]) <= 0.35)]
            if len(cand) < 5:
                loc = tree_cb.query_ball_point(coords[j], r=60.0)
                cand = cb_nodes[loc]
                cand = cand[(~tmsk[cand]) & (np.abs(log_din[cand] - log_din[j]) <= 0.60)]
            if len(cand) == 0:
                cand = cb_nodes[(~tmsk[cb_nodes]) & (np.abs(log_din[cb_nodes] - log_din[j]) <= 0.75)]
        else:
            fb = fine_block[j]
            m_fb = idx_by_fb[fb]
            loc = trees_by_fb[fb].query_ball_point(coords[j], r=30.0)
            cand = m_fb[loc]
            ok = (~tmsk[cand]) & (np.abs(log_din[cand] - log_din[j]) <= 0.35)
            if req_pure: ok &= is_pure_bg[cand]
            cand = cand[ok]
            if len(cand) < 5:
                loc = trees_by_fb[fb].query_ball_point(coords[j], r=60.0)
                cand = m_fb[loc]
                ok = (~tmsk[cand]) & (np.abs(log_din[cand] - log_din[j]) <= 0.60)
                if req_pure: ok &= is_pure_bg[cand]
                cand = cand[ok]
            if len(cand) == 0:
                ok = (~tmsk[m_fb]) & (np.abs(log_din[m_fb] - log_din[j]) <= 0.75)
                if req_pure: ok &= is_pure_bg[m_fb]
                cand = m_fb[ok]
        if len(cand) == 0: cand = np.array([j], dtype=np.int32)
        draws[qi] = cand[rng.integers(0, len(cand), size=NPERM)]

    obs_f = float(Pin['FAST'][act].sum())
    null_f = Pin['FAST'][draws].sum(axis=0)
    t_res = {'n_target': nt}
    for mk in mods:
        obs_r = float(Pin[mk][act].sum()) / max(obs_f, 1e-12)
        null_r = Pin[mk][draws].sum(axis=0) / np.maximum(null_f, 1e-12)
        mu = float(null_r.mean())
        sd = float(null_r.std(ddof=1))
        nge = int(np.sum(null_r >= obs_r - 1e-15))
        nle = int(np.sum(null_r <= obs_r + 1e-15))
        t_res[mk] = {
            'obs_ratio': round(obs_r, 6), 'null_mean': round(mu, 6), 'null_sd': round(sd, 6),
            'fold_enrichment': round(obs_r / max(mu, 1e-15), 4),
            'z_score': round((obs_r - mu) / max(sd, 1e-15), 3),
            'p_enrich': round((nge + 1.0) / (NPERM + 1.0), 5),
            'p_deplete': round((nle + 1.0) / (NPERM + 1.0), 5),
        }
    res_out[tname] = t_res

with open(cd + 'exp1b_1000perm_pure.json', 'w') as f:
    json.dump({'n_perm': NPERM, 'results': res_out}, f, indent=2)
print(f'[{time.time()-t0:.1f}s] EXP1B_PERM1000_DONE!', flush=True)
