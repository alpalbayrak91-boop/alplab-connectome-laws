"""Sibling-synapse axonal path-length dispersion in MICrONS: perisomatic- vs distal-targeting interneurons.

Independent control analysis. Input: the two intermediate tables written by
pipelines/microns_3d_2p/step2_build_3d_cable_connectome.py (synapses_3d_all.parquet, nodes_v_all.parquet).
Output: controls.json (all numbers quoted in the paper) and arrays.npz (per-cell / per-connection arrays for figures).

Primary quantity (a morphological measurement, in micrometres):
  D_L(u,v) = mean over sibling pairs (i,j) of |L_i - L_j|, L = soma-to-bouton path length along the presynaptic skeleton,
             for the k >= 2 synapses that presynaptic cell u makes onto postsynaptic cell v.
Spatial spread of the same siblings:
  D_E(u,v) = mean over sibling pairs of the Euclidean distance between the two synapse positions.
Cell value = median of D_L over the cell's multi-synapse connections (>= MIN_CONN connections).

Run:  python controls.py [data_dir]
"""
import json, os, sys, time
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm

DATA = sys.argv[1] if len(sys.argv) > 1 else '/var/tmp/microns_2p_lab/data'
OUT = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(20261210)
SNAP_MAX = 5.0      # um, maximal distance between synapse and nearest axon skeleton node
MIN_CONN = 3        # minimal number of multi-synapse connections for a cell-level value
NBOOT = 5000
E_BINS = [0, 5, 10, 20, 40, 80, np.inf]                     # um, strata of sibling spatial spread D_E
NULL_BINS = np.array([0, 2, 4, 6, 8, 10, 13, 16, 20, 25, 32, 40, 50, 64, 80, 100, 130, 160, 200, 260, 330, 420, 1e9])
COMP_BINS = [0, 15, 50, np.inf]; COMP_NAMES = ['perisomatic (<15 um)', 'proximal (15-50 um)', 'distal (>50 um)']
VELOCITIES = [0.25, 0.5, 1.5]                                # m/s, assumed; see paper for sources
t0 = time.time()
R = {}

def med(x): return float(np.median(x)) if len(x) else None

def boot_ratio(a, b, f=np.median, n=NBOOT):
    """Percentile bootstrap (resampling cells) of f(b)/f(a)."""
    a, b = np.asarray(a), np.asarray(b)
    ia = RNG.integers(0, len(a), (n, len(a))); ib = RNG.integers(0, len(b), (n, len(b)))
    r = f(b[ib], axis=1) / f(a[ia], axis=1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]

def boot_stat(a, f=np.median, n=NBOOT):
    a = np.asarray(a); i = RNG.integers(0, len(a), (n, len(a))); r = f(a[i], axis=1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]

def compare(a, b):
    """a, b: per-cell values of two groups. Reports medians, ratio b/a with bootstrap CI, Mann-Whitney, AUC = P(b > a)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    o = {'n_a': int(len(a)), 'n_b': int(len(b)), 'median_a': med(a), 'median_b': med(b)}
    if len(a) >= 5 and len(b) >= 5:
        U, p = stats.mannwhitneyu(b, a, alternative='two-sided')
        o.update(ratio_b_over_a=float(np.median(b) / np.median(a)), ratio_ci95=boot_ratio(a, b),
                 mwu_p=float(p), auc_b_gt_a=float(U / (len(a) * len(b))),
                 median_a_ci95=boot_stat(a), median_b_ci95=boot_stat(b))
    return o

# ---------------------------------------------------------------- load
S = pd.read_parquet(os.path.join(DATA, 'synapses_3d_all.parquet'))
N = pd.read_parquet(os.path.join(DATA, 'nodes_v_all.parquet')).set_index('node_idx')
mt = N['mtype'].astype(str); sc = N['synapse_class'].astype(str)
INH_TYPES = ['PTC', 'DTC', 'STC', 'ITC']
N['cls'] = np.where(mt.isin(INH_TYPES), mt, np.where(sc == 'EXC', 'EXC', 'other'))
R['input'] = {'n_synapses_table': int(len(S)), 'n_cells_table': int(len(N)),
              'n_cells_axon_and_dendrite_proofread': int(N['is_pr_1871'].sum()),
              'n_duplicate_syn_id': int(S['syn_id'].duplicated().sum())}
has_pos = S['has_3d'].values
has_L = has_pos & np.isfinite(S['L_axon_um'].values)
good = has_L & (S['snap_axon_um'].values <= SNAP_MAX)
R['input'].update(n_with_position=int(has_pos.sum()), n_with_path_length=int(has_L.sum()), n_snap_le_5um=int(good.sum()),
                  n_snap_le_2um=int((has_L & (S['snap_axon_um'].values <= 2)).sum()))
S = S[good].copy()
S['ucls'] = N['cls'].reindex(S['u_idx']).values
S['vcls'] = sc.reindex(S['v_idx']).values
# sanity checks on the intermediate table
ratio = S['L_axon_um'] / S['d_euclid_pre_um']
R['sanity'] = {
    'frac_path_shorter_than_euclid_minus_5um': float((S['L_axon_um'] < S['d_euclid_pre_um'] - 5).mean()),
    'path_over_euclid_quantiles_1_50_99': [float(q) for q in np.percentile(ratio, [1, 50, 99])],
    'min_path_over_euclid': float(ratio.min()),
    'snap_axon_um_median': med(S['snap_axon_um']), 'snap_axon_um_p99': float(np.percentile(S['snap_axon_um'], 99)),
    'n_exact_duplicate_positions_same_pre': int(S.duplicated(['u_idx', 'cx_um', 'cy_um', 'cz_um']).sum()),
    'n_presyn_cells_with_synapses': int(S['u_idx'].nunique()),
    'synapses_by_presyn_class': {k: int(v) for k, v in S.groupby('ucls').size().items()},
    'cells_by_presyn_class': {k: int(v) for k, v in S.groupby('ucls')['u_idx'].nunique().items()},
}

# interneuron soma layer: the table has no layer label for inhibitory cells; assign by the 15 nearest excitatory somata
from scipy.spatial import cKDTree
exc = N[(N['cls'] == 'EXC') & N['layer'].astype(str).isin(list('23456'))]
tr = cKDTree(exc[['x_nm', 'y_nm', 'z_nm']].values / 1000.0)
_, nn = tr.query(N[['x_nm', 'y_nm', 'z_nm']].values / 1000.0, k=15)
lay = exc['layer'].astype(str).astype(int).values[nn]
N['layer_knn'] = [int(np.bincount(r).argmax()) for r in lay]
N['layer_group'] = N['layer_knn'].map({2: 'L2/3', 3: 'L2/3', 4: 'L4', 5: 'L5/6', 6: 'L5/6'})

# ---------------------------------------------------------------- connection table
S = S.sort_values(['u_idx', 'v_idx']).reset_index(drop=True)
key = S['u_idx'].values.astype(np.int64) * 100000 + S['v_idx'].values
_, start, cnt = np.unique(key, return_index=True, return_counts=True)
Lv = S['L_axon_um'].values.astype(np.float64); P = S[['cx_um', 'cy_um', 'cz_um']].values.astype(np.float64)
dpost = S['d_euclid_post_um'].values.astype(np.float64); ssz = S['syn_size'].values
rows = []; pair_rows = []
for s0, k in zip(start, cnt):
    if k < 2: continue
    sl = slice(s0, s0 + k); L = Lv[sl]; X = P[sl]
    iu = np.triu_indices(k, 1)
    dl = np.abs(L[:, None] - L[None, :])[iu]
    de = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)[iu]
    rows.append((S['u_idx'].values[s0], S['v_idx'].values[s0], k, dl.mean(), de.mean(), L.std(ddof=1), L.max() - L.min(),
                 L.mean(), dpost[sl].mean(), dpost[sl].min(), dpost[sl].max(), np.median(dl / np.maximum(de, 1.0)),
                 de.max(), np.sort(de)[0]))
C = pd.DataFrame(rows, columns=['u', 'v', 'k', 'D_L', 'D_E', 'SD_L', 'range_L', 'L_mean', 'dpost_mean', 'dpost_min', 'dpost_max',
                                'ratio_med', 'E_max', 'E_min'])
C['ucls'] = N['cls'].reindex(C['u']).values; C['vcls'] = sc.reindex(C['v']).values
C['comp'] = pd.cut(C['dpost_mean'], COMP_BINS, labels=COMP_NAMES, right=False).astype(str)
C['ebin'] = pd.cut(C['D_E'], E_BINS, right=False).astype(str)
C['T'] = C['D_L'] / np.maximum(C['D_E'], 1.0)      # path-length difference per unit of spatial separation
R['connections'] = {'n_multisynapse_connections': int(len(C)),
                    'by_presyn_class_and_target': {f'{a}->{b}': int(v) for (a, b), v in C.groupby(['ucls', 'vcls']).size().items()},
                    'k_median_by_class_exc_targets': {a: med(g['k']) for a, g in C[C.vcls == 'EXC'].groupby('ucls')}}
CE = C[C.vcls == 'EXC']

def cell_table(df, cols=('D_L', 'D_E', 'SD_L', 'T', 'L_mean', 'dpost_mean', 'k'), min_conn=MIN_CONN):
    g = df.groupby('u'); n = g.size()
    t = g[list(cols)].median(); t['n_conn'] = n; t = t[t['n_conn'] >= min_conn]
    t['cls'] = N['cls'].reindex(t.index).values
    return t

# ---------------------------------------------------------------- 1. main effect (cell level, micrometres)
T0 = cell_table(CE)
def cls_vals(t, c, col='D_L'): return t.loc[t['cls'] == c, col].values
R['main'] = {'per_class': {}, 'tests': {}}
for c in INH_TYPES + ['EXC']:
    x = cls_vals(T0, c)
    if len(x) == 0: continue
    R['main']['per_class'][c] = {'n_cells': int(len(x)), 'n_connections': int(CE[(CE.ucls == c) & CE.u.isin(T0.index)].shape[0]),
        'D_L_median': med(x), 'D_L_ci95': boot_stat(x) if len(x) >= 5 else None, 'D_L_iqr': [float(q) for q in np.percentile(x, [25, 75])],
        'D_E_median': med(cls_vals(T0, c, 'D_E')), 'SD_L_median': med(cls_vals(T0, c, 'SD_L')), 'T_median': med(cls_vals(T0, c, 'T')),
        'L_mean_median': med(cls_vals(T0, c, 'L_mean')), 'dpost_median': med(cls_vals(T0, c, 'dpost_mean')), 'k_median': med(cls_vals(T0, c, 'k'))}
for col in ['D_L', 'SD_L', 'D_E', 'T', 'L_mean']:
    R['main']['tests'][f'PTC_vs_DTC_{col}'] = compare(cls_vals(T0, 'PTC', col), cls_vals(T0, 'DTC', col))
    R['main']['tests'][f'PTC_vs_EXC_{col}'] = compare(cls_vals(T0, 'PTC', col), cls_vals(T0, 'EXC', col))
    R['main']['tests'][f'DTC_vs_EXC_{col}'] = compare(cls_vals(T0, 'DTC', col), cls_vals(T0, 'EXC', col))
kw = [cls_vals(T0, c) for c in INH_TYPES if (T0['cls'] == c).sum() >= 5]
R['main']['kruskal_inh_types_p'] = float(stats.kruskal(*kw).pvalue)
R['main']['spearman_cell_DL_vs_DE_ptc_dtc'] = [float(v) for v in stats.spearmanr(T0.loc[T0.cls.isin(['PTC', 'DTC']), 'D_L'], T0.loc[T0.cls.isin(['PTC', 'DTC']), 'D_E'])]
cpd = CE[CE.ucls.isin(['PTC', 'DTC'])]
R['main']['spearman_connection_DL_vs_DE_ptc_dtc'] = float(stats.spearmanr(cpd['D_L'], cpd['D_E'])[0])
R['main']['pooled_connection_medians'] = {c: {'n': int((CE.ucls == c).sum()), 'D_L': med(CE.loc[CE.ucls == c, 'D_L']), 'D_E': med(CE.loc[CE.ucls == c, 'D_E'])} for c in INH_TYPES + ['EXC']}
# time conversion under assumed uniform velocities (um / (m/s) = microseconds)
R['time_conversion'] = {f'{v}': {c: R['main']['per_class'][c]['D_L_median'] / v for c in ['PTC', 'DTC']} for v in VELOCITIES}

# ---------------------------------------------------------------- 2. spatial-spread controls
# 2a. strata of D_E: cell medians within stratum
R['strata_DE'] = {}
for b in sorted(CE['ebin'].unique(), key=lambda s: float(s.split(',')[0][1:])):
    t = cell_table(CE[CE.ebin == b], min_conn=2)
    o = compare(cls_vals(t, 'PTC'), cls_vals(t, 'DTC'))
    o['n_conn_PTC'] = int(((CE.ebin == b) & (CE.ucls == 'PTC')).sum()); o['n_conn_DTC'] = int(((CE.ebin == b) & (CE.ucls == 'DTC')).sum())
    o['EXC'] = {'n_cells': int((t.cls == 'EXC').sum()), 'median': med(cls_vals(t, 'EXC')), 'n_conn': int(((CE.ebin == b) & (CE.ucls == 'EXC')).sum())}
    o['PTC_vs_EXC'] = compare(cls_vals(t, 'PTC'), cls_vals(t, 'EXC'))
    R['strata_DE'][b] = o
R['strata_DE_share'] = {c: {b: float(((CE.ucls == c) & (CE.ebin == b)).sum() / (CE.ucls == c).sum()) for b in R['strata_DE']} for c in ['PTC', 'DTC', 'EXC']}

# 2b. cell-clustered regression on connections (PTC and DTC onto excitatory targets)
def cr1(df, cols, y='y'):
    X = sm.add_constant(df[cols].astype(float)); m = sm.OLS(df[y], X).fit(cov_type='cluster', cov_kwds={'groups': df['u'].values, 'use_correction': True, 'df_correction': True}, use_t=True)
    return {c: {'coef': float(m.params[c]), 'se': float(m.bse[c]), 'p': float(m.pvalues[c]), 'ci95': [float(v) for v in m.conf_int().loc[c]]} for c in cols} | {'n': int(m.nobs), 'n_clusters': int(df['u'].nunique()), 'r2': float(m.rsquared)}
D = CE[CE.ucls.isin(['PTC', 'DTC']) & CE.u.isin(T0.index)].copy()
D['y'] = np.log2(D['D_L'] + 1); D['DTC'] = (D.ucls == 'DTC').astype(float)
D['lE'] = np.log2(D['D_E'] + 1); D['lE2'] = D['lE'] ** 2; D['lk'] = np.log2(D['k']); D['lL'] = np.log2(D['L_mean']); D['lpost'] = np.log2(D['dpost_mean'])
R['regression'] = {'unadjusted': cr1(D, ['DTC']), 'plus_k_L': cr1(D, ['DTC', 'lk', 'lL']),
                   'plus_spread': cr1(D, ['DTC', 'lE']), 'plus_spread_quadratic_k_L': cr1(D, ['DTC', 'lE', 'lE2', 'lk', 'lL']),
                   'plus_spread_quadratic_k_L_post': cr1(D, ['DTC', 'lE', 'lE2', 'lk', 'lL', 'lpost']),
                   'target_distance_only': cr1(D, ['DTC', 'lpost'])}
for k_ in R['regression']: R['regression'][k_]['fold_DTC_over_PTC'] = float(2 ** R['regression'][k_]['DTC']['coef'])
# the same with excitatory presynaptic cells as a third group (reference PTC)
D3 = CE[CE.ucls.isin(['PTC', 'DTC', 'EXC']) & CE.u.isin(T0.index)].copy()
D3['y'] = np.log2(D3['D_L'] + 1); D3['DTC'] = (D3.ucls == 'DTC').astype(float); D3['EXCpre'] = (D3.ucls == 'EXC').astype(float)
D3['lE'] = np.log2(D3['D_E'] + 1); D3['lE2'] = D3['lE'] ** 2; D3['lk'] = np.log2(D3['k']); D3['lL'] = np.log2(D3['L_mean'])
R['regression_with_exc'] = {'unadjusted': cr1(D3, ['DTC', 'EXCpre']), 'plus_spread_quadratic_k_L': cr1(D3, ['DTC', 'EXCpre', 'lE', 'lE2', 'lk', 'lL'])}

# 2c. target compartment irrespective of presynaptic class
R['compartment'] = {}
for cn in COMP_NAMES:
    sub = CE[CE.comp == cn]; t = cell_table(sub, min_conn=2); o = {'all_presyn': {'n_conn': int(len(sub)), 'D_L_conn_median': med(sub['D_L']), 'D_E_conn_median': med(sub['D_E'])}}
    for c in ['PTC', 'DTC', 'ITC', 'STC', 'EXC']:
        o[c] = {'n_cells': int((t.cls == c).sum()), 'n_conn': int((sub.ucls == c).sum()), 'D_L_median': med(cls_vals(t, c)), 'D_E_median': med(cls_vals(t, c, 'D_E')), 'T_median': med(cls_vals(t, c, 'T'))}
    o['PTC_vs_DTC'] = compare(cls_vals(t, 'PTC'), cls_vals(t, 'DTC')); o['PTC_vs_EXC'] = compare(cls_vals(t, 'PTC'), cls_vals(t, 'EXC'))
    o['PTC_vs_DTC_D_E'] = compare(cls_vals(t, 'PTC', 'D_E'), cls_vals(t, 'DTC', 'D_E'))
    R['compartment'][cn] = o
R['compartment_share'] = {c: {cn: float(((CE.ucls == c) & (CE.comp == cn)).sum() / max((CE.ucls == c).sum(), 1)) for cn in COMP_NAMES} for c in ['PTC', 'DTC', 'ITC', 'STC', 'EXC']}

# 2d. within-cell null: sibling pairs vs pairs of the same axon's synapses onto DIFFERENT excitatory targets at matched Euclidean separation
SE = S[S['vcls'] == 'EXC']
null_rows = []; curve = {c: [] for c in INH_TYPES + ['EXC']}
nb = len(NULL_BINS) - 1
for u, g in SE.groupby('u_idx'):
    cls = N['cls'].get(u)
    if cls not in curve or len(g) < 10: continue
    L = g['L_axon_um'].values.astype(np.float32); X = g[['cx_um', 'cy_um', 'cz_um']].values.astype(np.float32); v = g['v_idx'].values
    if len(g) > 3500:                      # cap pair count for memory; random subsample of synapses, siblings kept by construction of pairs below
        sel = np.sort(RNG.choice(len(g), 3500, replace=False)); L, X, v = L[sel], X[sel], v[sel]
    iu = np.triu_indices(len(L), 1)
    dl = np.abs(L[iu[0]] - L[iu[1]]); de = np.sqrt(((X[iu[0]] - X[iu[1]]) ** 2).sum(1)); sib = v[iu[0]] == v[iu[1]]
    b = np.digitize(de, NULL_BINS) - 1
    if sib.sum() < 5: continue
    # exp_med collects one randomly drawn non-sibling pair from the same separation bin for every sibling pair
    pct = []; exp_med = []; obs = []; nullmed = np.full(nb, np.nan); sibmed = np.full(nb, np.nan)
    for bi in range(nb):
        m = b == bi; nl = np.sort(dl[m & ~sib]); sb = dl[m & sib]
        if len(nl) >= 20: nullmed[bi] = np.median(nl)
        if len(sb) >= 3: sibmed[bi] = np.median(sb)
        if len(nl) >= 20 and len(sb) > 0:
            lo = np.searchsorted(nl, sb, 'left'); hi = np.searchsorted(nl, sb, 'right')
            pct.append((lo + hi) / (2.0 * len(nl))); exp_med.append(RNG.choice(nl, len(sb))); obs.append(sb)
    if not pct: continue
    pct = np.concatenate(pct); exp_med = np.concatenate(exp_med); obs = np.concatenate(obs)
    if len(pct) < 5: continue
    null_rows.append((u, cls, len(pct), pct.mean(), np.median(obs), np.median(exp_med), np.median(dl[~sib]), np.median(de[~sib]), int(sib.sum())))
    curve[cls].append(np.stack([nullmed, sibmed]))
NU = pd.DataFrame(null_rows, columns=['u', 'cls', 'n_sib_pairs', 'pct_mean', 'obs_median', 'null_matched_median', 'null_all_median_dL', 'null_all_median_dE', 'n_sib_total'])
NU = NU[NU['n_sib_pairs'] >= 20]
NU['obs_over_null'] = NU['obs_median'] / NU['null_matched_median']
R['within_cell_null'] = {'bins_um': [float(x) for x in NULL_BINS[:-1]], 'per_class': {}}
for c in INH_TYPES + ['EXC']:
    x = NU[NU.cls == c]
    if len(x) < 5: continue
    R['within_cell_null']['per_class'][c] = {'n_cells': int(len(x)), 'pct_mean_median': med(x['pct_mean']), 'pct_ci95': boot_stat(x['pct_mean'].values),
        'wilcoxon_p_vs_0.5': float(stats.wilcoxon(x['pct_mean'] - 0.5).pvalue), 'frac_cells_below_0.5': float((x['pct_mean'] < 0.5).mean()),
        'obs_median_um': med(x['obs_median']), 'null_matched_median_um': med(x['null_matched_median']),
        'obs_over_null_median': med(x['obs_over_null']), 'obs_over_null_ci95': boot_stat(x['obs_over_null'].values),
        'null_curve_median_um': [None if not np.isfinite(q) else float(q) for q in np.nanmedian(np.stack(curve[c])[:, 0, :], axis=0)],
        'sib_curve_median_um': [None if not np.isfinite(q) else float(q) for q in np.nanmedian(np.stack(curve[c])[:, 1, :], axis=0)],
        'curve_n_cells_null': [int(q) for q in np.isfinite(np.stack(curve[c])[:, 0, :]).sum(0)],
        'curve_n_cells_sib': [int(q) for q in np.isfinite(np.stack(curve[c])[:, 1, :]).sum(0)]}
def nv(c, col): return NU.loc[NU.cls == c, col].values
R['within_cell_null']['PTC_vs_DTC_pct'] = compare(nv('PTC', 'pct_mean'), nv('DTC', 'pct_mean'))
R['within_cell_null']['PTC_vs_DTC_obs_over_null'] = compare(nv('PTC', 'obs_over_null'), nv('DTC', 'obs_over_null'))
R['within_cell_null']['PTC_vs_DTC_matched_null_median'] = compare(nv('PTC', 'null_matched_median'), nv('DTC', 'null_matched_median'))
R['within_cell_null']['PTC_vs_EXC_pct'] = compare(nv('PTC', 'pct_mean'), nv('EXC', 'pct_mean'))
# per-bin class comparison of the NON-sibling curve (generic axon geometry) and of the sibling curve
R['within_cell_null']['per_bin_PTC_vs_DTC'] = []
for bi in range(nb):
    o = {'bin_lo_um': float(NULL_BINS[bi]), 'bin_hi_um': float(NULL_BINS[bi + 1])}
    for nm, j in [('nonsibling', 0), ('sibling', 1)]:
        a = np.stack(curve['PTC'])[:, j, bi]; b_ = np.stack(curve['DTC'])[:, j, bi]; a = a[np.isfinite(a)]; b_ = b_[np.isfinite(b_)]
        o[nm] = compare(a, b_)
    R['within_cell_null']['per_bin_PTC_vs_DTC'].append(o)

# ---------------------------------------------------------------- 3. replication within the volume
def ptc_dtc(df, min_conn=MIN_CONN, col='D_L'):
    t = cell_table(df, min_conn=min_conn); return compare(cls_vals(t, 'PTC', col), cls_vals(t, 'DTC', col))
def both(df, min_conn=MIN_CONN):
    return {'D_L': ptc_dtc(df, min_conn), 'D_E': ptc_dtc(df, min_conn, 'D_E'), 'T': ptc_dtc(df, min_conn, 'T')}
rep = {}
rep['all (k>=2, excitatory targets)'] = both(CE)
rep['k = 2 only'] = both(CE[CE.k == 2]); rep['k >= 3'] = both(CE[CE.k >= 3])
rep['inhibitory targets'] = both(C[C.vcls == 'INH'], 2)
lg = N['layer_group'].reindex(CE['u']).values
for l in ['L2/3', 'L4', 'L5/6']: rep[f'presynaptic soma in {l}'] = both(CE[lg == l])
tl = N['layer'].astype(str).reindex(CE['v']).values
for nm, ls in [('targets in L2/3', ['2', '3']), ('targets in L4', ['4']), ('targets in L5/6', ['5', '6'])]: rep[nm] = both(CE[np.isin(tl, ls)])
sa = N['strategy_axon'].reindex(CE['u']).values
rep['axon fully extended'] = both(CE[sa == 'axon_fully_extended']); rep['axon partially extended'] = both(CE[sa == 'axon_partially_extended'])
pd_cells = N[N['cls'].isin(['PTC', 'DTC'])]
for ax in ['x_nm', 'z_nm']:
    m_ = np.median(pd_cells[ax]); val = N[ax].reindex(CE['u']).values
    rep[f'presynaptic soma {ax[0]} below median'] = both(CE[val < m_]); rep[f'presynaptic soma {ax[0]} above median'] = both(CE[val >= m_])
# stricter snapping
S2 = S[S['snap_axon_um'] <= 1.0]; k2 = S2.groupby(['u_idx', 'v_idx'])['L_axon_um'].transform('size')
ok_pairs = set(map(tuple, S2.loc[k2 >= 2, ['u_idx', 'v_idx']].drop_duplicates().values))
kfull = S.groupby(['u_idx', 'v_idx'])['snap_axon_um'].max()
strict = kfull[kfull <= 1.0].index
rep['all sibling synapses within 1 um of the skeleton'] = both(CE[pd.MultiIndex.from_frame(CE[['u', 'v']]).isin(strict)])
dd = N['is_pr_1871'].reindex(CE['v']).fillna(False).values
rep['targets with proofread dendrite and axon'] = both(CE[dd])
rep['mean path length 150-300 um'] = both(CE[(CE.L_mean >= 150) & (CE.L_mean < 300)])
R['replication'] = rep
R['replication_n_layer'] = {c: {l: int(((N['cls'] == c) & (N['layer_group'] == l) & N.index.isin(T0.index)).sum()) for l in ['L2/3', 'L4', 'L5/6']} for c in ['PTC', 'DTC']}
# sensitivity of the cell-level definition
R['sensitivity'] = {'min_conn_10': both(CE, 10), 'cell_mean_instead_of_median': None}
g = CE.groupby('u'); tm = g[['D_L']].mean(); tm['n'] = g.size(); tm = tm[tm.n >= MIN_CONN]; tm['cls'] = N['cls'].reindex(tm.index).values
R['sensitivity']['cell_mean_instead_of_median'] = compare(tm.loc[tm.cls == 'PTC', 'D_L'].values, tm.loc[tm.cls == 'DTC', 'D_L'].values)
# the earlier pipeline's quantity, for comparison: SD of path length times 1/(0.4 m/s) is NOT what it used (it used a calibre integral); we only report SD_L in um
R['sensitivity']['SD_L'] = R['main']['tests']['PTC_vs_DTC_SD_L']

# ---------------------------------------------------------------- save
json.dump(R, open(os.path.join(OUT, 'controls.json'), 'w'), indent=1)
arr = {}
for c in INH_TYPES + ['EXC']:
    t = T0[T0.cls == c]
    for col in ['D_L', 'D_E', 'T', 'n_conn']: arr[f'cell_{c}_{col}'] = t[col].values
    arr[f'null_{c}_pct'] = nv(c, 'pct_mean'); arr[f'null_{c}_obs_over_null'] = nv(c, 'obs_over_null')
    if curve[c]: arr[f'curve_{c}'] = np.stack(curve[c])
for c in ['PTC', 'DTC', 'EXC']:
    sub = CE[(CE.ucls == c) & CE.u.isin(T0.index)]
    if len(sub) > 20000: sub = sub.sample(20000, random_state=1)
    arr[f'conn_{c}_D_L'] = sub['D_L'].values; arr[f'conn_{c}_D_E'] = sub['D_E'].values
for b in R['strata_DE']:
    t = cell_table(CE[CE.ebin == b], min_conn=2)
    for c in ['PTC', 'DTC', 'EXC']: arr[f'strat_{b}_{c}'] = cls_vals(t, c)
for cn in COMP_NAMES:
    t = cell_table(CE[CE.comp == cn], min_conn=2)
    for c in ['PTC', 'DTC', 'EXC']: arr[f'comp_{cn}_{c}'] = cls_vals(t, c)
arr['null_bins'] = NULL_BINS
np.savez_compressed(os.path.join(OUT, 'arrays.npz'), **arr)
print(f'done in {time.time() - t0:.0f}s; connections={len(C)}; cells with value={len(T0)}')
m = R['main']['tests']['PTC_vs_DTC_D_L']; print('main', m['median_a'], m['median_b'], m['ratio_b_over_a'], m['ratio_ci95'], m['mwu_p'])
