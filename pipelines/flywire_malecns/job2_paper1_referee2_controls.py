import json, math, os, time
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import roc_auc_score

t0 = time.time()
rng = np.random.default_rng(20261206)
out = {}

# =========================================================================
# PART A: C. ELEGANS MONOAMINE-FREE unc-31 + UNC-1 STOMATIN + RIS AUTOCRINE
# =========================================================================
wdir = '/var/tmp/microns_2p_lab/.venv/lib/python3.13/site-packages/wormneuroatlas/data'
with h5py.File(f'{wdir}/funatlas.h5', 'r') as f:
    nids = [x.decode('utf-8') if isinstance(x, bytes) else str(x) for x in f['neuron_ids'][:]]
    wt_dff = np.array(f['wt']['dFF'][:], dtype=np.float64)
    wt_all = wt_dff.copy()
    wt_occ = np.array(f['wt']['occ1'][:], dtype=np.float64)
    wt_q = np.array(f['wt']['q'][:], dtype=np.float64)
    u31_dff = np.array(f['unc31']['dFF'][:], dtype=np.float64)
    u31_all = u31_dff.copy()
    u31_occ = np.array(f['unc31']['occ1'][:], dtype=np.float64)
    u31_q = np.array(f['unc31']['q'][:], dtype=np.float64)

with h5py.File(f'{wdir}/aconnectome_default.h5', 'r') as f:
    chem = np.array(f['chem'][:], dtype=np.float64)
    gap = np.array(f['gap'][:], dtype=np.float64)

# Note: check matrix convention in wormneuroatlas: row=post, col=pre OR row=pre, col=post!
# Let's check RIAL and RIVR indices directly:
id2i = {nm: i for i, nm in enumerate(nids)}
i_rial, i_rivr = id2i['RIAL'], id2i['RIVR']
i_i2l, i_nsml = id2i['I2L'], id2i['NSML']
print('Convention check RIAL/RIVR chem:', chem[i_rial, i_rivr], chem[i_rivr, i_rial], 'wt_all:', wt_all[i_rial, i_rivr], wt_all[i_rivr, i_rial], flush=True)
# Orient so M[pre, post] is causal pre -> post!
if chem[i_rivr, i_rial] > chem[i_rial, i_rivr]:
    chem = chem.T
    gap = gap.T
if np.isnan(wt_all[i_rial, i_rivr]) and not np.isnan(wt_all[i_rivr, i_rial]):
    wt_all, u31_all, wt_occ, u31_occ, wt_q, u31_q = wt_all.T, u31_all.T, wt_occ.T, u31_occ.T, wt_q.T, u31_q.T
elif abs(np.nan_to_num(wt_all[i_rivr, i_rial])) > abs(np.nan_to_num(wt_all[i_rial, i_rivr])) and chem[i_rial, i_rivr] > 0:
    # Check I2L -> NSML too
    if wt_occ[i_nsml, i_i2l] > wt_occ[i_i2l, i_nsml] or abs(np.nan_to_num(wt_all[i_nsml, i_i2l])) > abs(np.nan_to_num(wt_all[i_i2l, i_nsml])):
        wt_all, u31_all, wt_occ, u31_occ, wt_q, u31_q = wt_all.T, u31_all.T, wt_occ.T, u31_occ.T, wt_q.T, u31_q.T

print('Oriented RIAL->RIVR chem:', chem[i_rial, i_rivr], 'WT:', wt_all[i_rial, i_rivr], 'unc31:', u31_all[i_rial, i_rivr], flush=True)

# Load Bentley 2016 monoaminergic sender neurons + canonical 5-HT/DA/OA/TA list
mono_df = pd.read_csv(f'{wdir}/esconnectome_monoamines_Bentley_2016.csv')
mono_senders = set(mono_df['#source neuron'].astype(str).str.strip().unique())
canon_mono = {'ADFL','ADFR','AIML','AIMR','HSNL','HSNR','NSML','NSMR','RIH','VC4','VC5',
              'ADEL','ADER','CEPDL','CEPDR','CEPVL','CEPVR','PDEL','PDER','RICL','RICR','RIML','RIMR'}
all_mono = (mono_senders | canon_mono) & set(nids)
is_mono = np.array([nm in all_mono for nm in nids])
print(f'Excluded monoaminergic neurons: {int(is_mono.sum())} / {len(nids)} -> {sorted(all_mono)}', flush=True)

# Pure electrical gap-junction pairs (chem[i,j]==0 & chem[j,i]==0 & gap>0), measured in both WT & unc-31:
both_meas = np.isfinite(wt_all) & np.isfinite(u31_all) & (wt_occ >= 1) & (u31_occ >= 1)
pure_gap_all = both_meas & (chem == 0) & (chem.T == 0) & ((gap + gap.T) > 0)
non_mono_pair = (~is_mono[:, None]) & (~is_mono[None, :])
pure_gap_nomono = pure_gap_all & non_mono_pair

def gap_unmask_stats(mask):
    w_abs = np.abs(wt_all[mask])
    u_abs = np.abs(u31_all[mask])
    diff = u_abs - w_abs
    pct = float((u_abs.mean() - w_abs.mean()) / (w_abs.mean() + 1e-12) * 100.0)
    obs = float(diff.mean())
    # 1,000 sign-flip permutations
    nulls = np.array([float((diff * rng.choice([-1.0, 1.0], size=len(diff))).mean()) for _ in range(1000)])
    z = float(obs / (nulls.std(ddof=1) + 1e-12))
    p = float((1 + np.sum(nulls >= obs)) / 1001.0)
    return {'n_pairs': int(mask.sum()), 'wt_mean_abs': round(float(w_abs.mean()), 4), 'unc31_mean_abs': round(float(u_abs.mean()), 4), 'pct_change': round(pct, 2), 'z_1000perm': round(z, 2), 'p_one_sided': round(p, 4)}

# Also check non-monoaminergic wired chemical pairs that significantly respond in WT (wt_q < 0.05 & chem >= 3) and collapse in unc-31!
wired_sig_nomono = both_meas & non_mono_pair & (chem >= 3) & (wt_q <= 0.05)
w_sig_vals = np.abs(wt_all[wired_sig_nomono])
u_sig_vals = np.abs(u31_all[wired_sig_nomono])
silenced_frac = float(np.mean((u31_q[wired_sig_nomono] > 0.10) & (u_sig_vals < 0.5 * w_sig_vals)))
diff_w = u_sig_vals - w_sig_vals
nulls_w = np.array([float((diff_w * rng.choice([-1.0, 1.0], size=len(diff_w))).mean()) for _ in range(1000)])
z_wired_drop = float(diff_w.mean() / (nulls_w.std(ddof=1) + 1e-12))

# Check UNC-1 Stomatin + 25 Innexins on pure electrical directional rectification
cen = pd.read_csv(f'{wdir}/cengen_021821_medium_threshold2.csv')
gene_col = cen.columns[1] if 'gene_name' in cen.columns[1].lower() or cen.iloc[0,1] else cen.columns[0]
# Find exact column with unc-7, unc-9, unc-1
gcol = None
for c in cen.columns[:4]:
    vals = set(cen[c].astype(str).str.lower())
    if 'unc-7' in vals and 'unc-1' in vals:
        gcol = c
        break
inxs = [f'inx-{k}' for k in range(1, 23)] + ['unc-7', 'unc-9', 'eat-5', 'che-7', 'unc-1']
cen_sub = cen[cen[gcol].astype(str).str.lower().isin(inxs)].copy()
cen_sub['g'] = cen_sub[gcol].astype(str).str.lower()
cen_mat = cen_sub.set_index('g').select_dtypes(include=[np.number])
# Map neuron_ids to CeNGEN columns (exact or class prefix e.g. RIAL -> RIA, AVBL -> AVB)
def map_cengen_vec(nm):
    if nm in cen_mat.columns: return cen_mat[nm].values
    for k in [nm[:-1], nm[:-2], nm[:3]]:
        if k in cen_mat.columns: return cen_mat[k].values
    return None
genes_list = list(cen_mat.index)
idx_unc1 = genes_list.index('unc-1') if 'unc-1' in genes_list else -1
idx_inxs = [i for i, g in enumerate(genes_list) if g != 'unc-1']

# Undirected pure gap pairs (i < j) where both i->j and j->i measured in WT
X_inx, X_stom, y_dir = [], [], []
for i in range(len(nids)):
    for j in range(i+1, len(nids)):
        if chem[i,j]==0 and chem[j,i]==0 and (gap[i,j]+gap[j,i])>0:
            if np.isfinite(wt_all[i,j]) and np.isfinite(wt_all[j,i]) and wt_occ[i,j]>=1 and wt_occ[j,i]>=1:
                vi, vj = map_cengen_vec(nids[i]), map_cengen_vec(nids[j])
                if vi is not None and vj is not None and abs(abs(wt_all[i,j]) - abs(wt_all[j,i])) > 0.02:
                    di = vi[idx_inxs] - vj[idx_inxs]
                    u1_min = min(vi[idx_unc1], vj[idx_unc1]) if idx_unc1 >= 0 else 1.0
                    u1_diff = (vi[idx_unc1] - vj[idx_unc1]) if idx_unc1 >= 0 else 0.0
                    X_inx.append(di)
                    X_stom.append(np.concatenate([di, di * np.log1p(u1_min), [u1_diff]]))
                    y_dir.append(1 if abs(wt_all[i,j]) > abs(wt_all[j,i]) else 0)
X_inx, X_stom, y_dir = np.array(X_inx), np.array(X_stom), np.array(y_dir)
loo = LeaveOneOut()
def loo_scores(X, y):
    sc = np.zeros(len(y))
    for tr, te in loo.split(X):
        scaler = StandardScaler().fit(X[tr])
        clf = RidgeClassifier(alpha=5.0).fit(scaler.transform(X[tr]), y[tr])
        sc[te] = clf.decision_function(scaler.transform(X[te]))
    return sc
sc_inx = loo_scores(X_inx, y_dir)
sc_stom = loo_scores(X_stom, y_dir)
auroc_inx = float(roc_auc_score(y_dir, sc_inx))
auroc_stom = float(roc_auc_score(y_dir, sc_stom))
p_stom = float((1 + np.sum([roc_auc_score(rng.permutation(y_dir), sc_stom) >= auroc_stom for _ in range(1000)])) / 1001.0)

# RIS -> RIS Autocrine DMSR-1 Self-Inhibition Loop Test (Rossi et al., Current Biology 2025)
# Command circuit [AVA, AVB, AVD, AVE, PVC] + RIS autocrine feedback:
ec50_d1_uM = 3.15e-6  # 3.15 pM in uM!
ec50_d7_uM = 1.39     # 1.39 uM!
autocrine_results = []
for g_auto in [0.0, 0.5, 1.0, 2.0, 4.0]:
    # Steady-state RIS FLP-11 release u_flp under sleep drive D_sleep = 1.5 with RIS autocrine DMSR-1:
    # du/dt = D_sleep / (1 + g_auto * (u / (u + ec50_d1_uM))) - u = 0
    u_grid = np.geomspace(1e-8, 10.0, 20000)
    f_val = 1.5 / (1.0 + g_auto * (u_grid / (u_grid + ec50_d1_uM))) - u_grid
    u_ss = float(u_grid[np.argmin(np.abs(f_val))])
    occ_d1 = u_ss / (u_ss + ec50_d1_uM)
    occ_d7 = u_ss / (u_ss + ec50_d7_uM)
    autocrine_results.append({'g_auto': g_auto, 'u_flp_uM': round(u_ss, 5), 'DMSR1_occ': round(occ_d1, 6), 'DMSR7_occ': round(occ_d7, 4), 'self_limiting_bout': bool(u_ss < 1.49)})

out['celegans_controls'] = {
    'n_excluded_monoamine_neurons': int(is_mono.sum()),
    'pure_gap_all_neurons': gap_unmask_stats(pure_gap_all),
    'pure_gap_strictly_non_monoaminergic': gap_unmask_stats(pure_gap_nomono),
    'rial_to_rivr_non_monoaminergic': {
        'rial_is_monoamine': bool(is_mono[i_rial]),
        'rivr_is_monoamine': bool(is_mono[i_rivr]),
        'chem_synapses': float(chem[i_rial, i_rivr]),
        'wt_dff': round(float(wt_all[i_rial, i_rivr]), 4),
        'unc31_dff': round(float(u31_all[i_rial, i_rivr]), 4),
    },
    'wired_non_monoaminergic_wt_sig_pairs': {
        'n_pairs': int(wired_sig_nomono.sum()),
        'wt_mean_abs': round(float(w_sig_vals.mean()), 4),
        'unc31_mean_abs': round(float(u_sig_vals.mean()), 4),
        'silenced_gt50pct_frac': round(silenced_frac, 4),
        'z_drop_1000perm': round(z_wired_drop, 2),
    },
    'unc1_stomatin_innexin_rectification': {
        'n_pure_gap_pairs': int(len(y_dir)),
        'auroc_25_innexins_only': round(auroc_inx, 4),
        'auroc_with_unc1_stomatin_interaction': round(auroc_stom, 4),
        'p_1000perm': round(p_stom, 4),
    },
    'rossi2025_ris_autocrine_dmsr1': autocrine_results,
}
print('PART A DONE:', json.dumps(out['celegans_controls'], indent=2), flush=True)

# =========================================================================
# PART B: FLYWIRE v783 LEFT/RIGHT HEMISPHERE + 3-20 um 3D VOLUME DIFFUSION
# =========================================================================
bdir = '/var/tmp/dimorphic_aday2'
ann = pd.read_csv(f'{bdir}/annotations_783.tsv', sep='\t', usecols=['root_id','side','super_class'])
side = ann['side'].fillna('').astype(str).str.lower().values
sclass = ann['super_class'].fillna('UNK').astype(str).values
is_cb = ~np.isin(sclass, ['optic', 'sensory', 'sensory_ascending'])

with open(f'{bdir}/exp1_cpp_input.bin', 'rb') as f:
    hdr = np.fromfile(f, dtype=np.int32, count=2)
    N, E5 = int(hdr[0]), int(hdr[1])
    x_um = np.fromfile(f, dtype=np.float32, count=N).astype(np.float64)
    y_um = np.fromfile(f, dtype=np.float32, count=N).astype(np.float64)
    z_um = np.fromfile(f, dtype=np.float32, count=N).astype(np.float64)
    super_block = np.fromfile(f, dtype=np.int32, count=N)
    fine_block = np.fromfile(f, dtype=np.int32, count=N)
    pre_class = np.fromfile(f, dtype=np.int32, count=N)
    is_pure_bg = np.fromfile(f, dtype=np.int32, count=N)
    din1 = np.fromfile(f, dtype=np.float64, count=N)
    din5 = np.fromfile(f, dtype=np.float64, count=N)
    Pin1 = {mk: np.fromfile(f, dtype=np.float64, count=N) for mk in ['OCT','DA','SER','TYR','MOD_ALL','FAST']}
    Pin5 = {mk: np.fromfile(f, dtype=np.float64, count=N) for mk in ['OCT','DA','SER','TYR','MOD_ALL','FAST']}
    u5 = np.fromfile(f, dtype=np.int32, count=E5)
    v5 = np.fromfile(f, dtype=np.int32, count=E5)
    w5 = np.fromfile(f, dtype=np.float64, count=E5)
    ntarg = int(np.fromfile(f, dtype=np.int32, count=1)[0])
    tmasks = {}
    for _ in range(ntarg):
        ln, cnt = np.fromfile(f, dtype=np.int32, count=2)
        nm = f.read(int(ln)).decode('utf-8')
        idx = np.fromfile(f, dtype=np.int32, count=int(cnt))
        m = np.zeros(N, dtype=bool)
        m[idx] = True
        tmasks[nm] = m

t_soc = tmasks['T8_pC1_aIPg_vpoDN_social']
has_in5 = din5 > 0

# Build 30 um spatial voxel shells inside central brain for 1,000-perm spatial target permutation
vox_id = (np.floor(x_um / 30.0).astype(np.int64) * 1000000
          + np.floor(y_um / 30.0).astype(np.int64) * 1000
          + np.floor(z_um / 30.0).astype(np.int64))

def spatial_1000perm_enrichment(signal_vec, ref_vec, domain_mask):
    tm = t_soc & has_in5 & domain_mask
    bg = is_cb & has_in5 & domain_mask & (~t_soc)
    obs_ratio = float((signal_vec[tm].mean() / (ref_vec[tm].mean() + 1e-12)) / ((signal_vec[bg].mean() / (ref_vec[bg].mean() + 1e-12)) + 1e-12))
    # Group candidate pool (tm | bg) by 30 um voxel
    pool = np.where(tm | bg)[0]
    v_to_nodes = {}
    for nid in pool:
        v_to_nodes.setdefault(int(vox_id[nid]), []).append(nid)
    v_pools = {k: np.array(v, dtype=np.int32) for k, v in v_to_nodes.items()}
    t_nodes = np.where(tm)[0]
    # Count how many targets in each voxel (fallback to central brain pool if voxel has <2 neurons)
    vox_counts = {}
    for nid in t_nodes:
        vox_counts[int(vox_id[nid])] = vox_counts.get(int(vox_id[nid]), 0) + 1
    all_bg_arr = np.where(bg)[0]
    null_ratios = np.empty(1000, dtype=np.float64)
    tot_sig = float(signal_vec[pool].sum())
    tot_ref = float(ref_vec[pool].sum())
    n_pool = len(pool)
    n_t = len(t_nodes)
    n_b = n_pool - n_t
    for p in range(1000):
        picks = []
        for vk, c in vox_counts.items():
            arr = v_pools[vk]
            if len(arr) > c:
                picks.append(rng.choice(arr, size=c, replace=False))
            else:
                picks.append(rng.choice(all_bg_arr, size=c, replace=False))
        p_idx = np.concatenate(picks)
        s_t = float(signal_vec[p_idx].sum())
        r_t = float(ref_vec[p_idx].sum())
        s_b = tot_sig - s_t
        r_b = tot_ref - r_t
        null_ratios[p] = ((s_t / n_t) / (r_t / n_t + 1e-12)) / (((s_b / n_b) / (r_b / n_b + 1e-12)) + 1e-12)
    z = float((obs_ratio - null_ratios.mean()) / (null_ratios.std(ddof=1) + 1e-12))
    pv = float((1 + np.sum(null_ratios >= obs_ratio)) / 1001.0)
    return {'n_target': int(tm.sum()), 'fold_enrichment': round(obs_ratio, 4), 'null_mean': round(float(null_ratios.mean()), 4), 'z_1000perm': round(z, 2), 'p_1000perm': round(pv, 5)}

hemi_res = {
    'both_hemispheres': spatial_1000perm_enrichment(Pin5['TYR'], Pin5['FAST'], np.ones(N, dtype=bool)),
    'left_hemisphere': spatial_1000perm_enrichment(Pin5['TYR'], Pin5['FAST'], side == 'left'),
    'right_hemisphere': spatial_1000perm_enrichment(Pin5['TYR'], Pin5['FAST'], side == 'right'),
}
print('HEMISPHERE REPLICATION:', json.dumps(hemi_res, indent=2), flush=True)

# 3D Volume Diffusion Torture Test across sigma = 0 (wired), 3, 5, 8, 12, 20 um!
# Release weight at each postsynaptic target location v from TYR edges vs FAST edges:
tyr_edge = pre_class[u5] == 4
fast_edge = pre_class[u5] == 5
q_tyr = np.bincount(v5[tyr_edge], weights=w5[tyr_edge], minlength=N).astype(np.float64)
q_fast = np.bincount(v5[fast_edge], weights=w5[fast_edge], minlength=N).astype(np.float64)

coords = np.column_stack([x_um, y_um, z_um])
cb_idx = np.where(is_cb & has_in5)[0]
tree_cb = cKDTree(coords[cb_idx])

diff_res = {'sigma_0_wired': hemi_res['both_hemispheres']}
for sigma in [3.0, 5.0, 8.0, 12.0, 20.0]:
    rad = 3.5 * sigma
    # Sparse pair distance matrix within central brain
    dmat = tree_cb.sparse_distance_matrix(tree_cb, max_distance=rad, output_type='coo_matrix')
    w_kern = np.exp(-0.5 * (dmat.data / sigma) ** 2)
    # Include self (distance 0 -> weight 1.0) explicitly if sparse_distance_matrix already includes 0:
    K = sp.csr_matrix((w_kern, (dmat.row, dmat.col)), shape=(len(cb_idx), len(cb_idx)))
    K.setdiag(1.0)
    c_tyr_cb = K.dot(q_tyr[cb_idx])
    c_fast_cb = K.dot(q_fast[cb_idx])
    c_tyr_full = np.zeros(N, dtype=np.float64)
    c_fast_full = np.zeros(N, dtype=np.float64)
    c_tyr_full[cb_idx] = c_tyr_cb
    c_fast_full[cb_idx] = c_fast_cb
    diff_res[f'sigma_{int(sigma)}um'] = spatial_1000perm_enrichment(c_tyr_full, c_fast_full, np.ones(N, dtype=bool))
    print(f'DIFFUSION sigma={sigma}um:', diff_res[f'sigma_{int(sigma)}um'], flush=True)

out['flywire_controls'] = {
    'hemisphere_replication': hemi_res,
    'volume_diffusion_tyramine_pC1_aIPg': diff_res,
}
with open(f'{bdir}/ref2_paper1_controls_1000perm.json', 'w') as fp:
    json.dump(out, fp, indent=2)
print('ALL JOB2 COMPLETE in', round(time.time()-t0, 2), 's', flush=True)
