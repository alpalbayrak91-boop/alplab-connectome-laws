"""Independent recomputation from the public column data of Schneider-Mizell et al. 2025 (Zenodo doi:10.5281/zenodo.16905603).

Same EM volume, but: the authors' own skeletons (SWC, resampled to 1 um), synapse table, cell-type labels and materialisation,
and path lengths computed here directly from the SWC files. No credentials are needed.

Download into one directory (not redistributed here):
  https://zenodo.org/api/records/16905603/files/{cell_types.csv,inhibitory_synapses_onto_column.csv,skeletons_swc.zip}/content
Run:  python -I column_replication.py <download_dir> [main_table_dir]
Output: column_replication.json, column_arrays.npz
"""
import io, json, os, sys, zipfile
import numpy as np, pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import statsmodels.api as sm

SRC = sys.argv[1] if len(sys.argv) > 1 else '/var/tmp/paper2_v3_ext/zen'
MAIN = sys.argv[2] if len(sys.argv) > 2 else '/var/tmp/microns_2p_lab/data'
OUT = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(20261211)
SNAP_MAX, MIN_CONN, NBOOT = 5.0, 3, 5000
INH = ['PTC', 'DTC', 'STC', 'ITC']
R = {}

def med(x): return float(np.median(x)) if len(x) else None
def compare(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    o = {'n_a': int(len(a)), 'n_b': int(len(b)), 'median_a': med(a), 'median_b': med(b)}
    if len(a) >= 5 and len(b) >= 5:
        U, p = stats.mannwhitneyu(b, a, alternative='two-sided')
        ia = RNG.integers(0, len(a), (NBOOT, len(a))); ib = RNG.integers(0, len(b), (NBOOT, len(b)))
        r = np.median(b[ib], axis=1) / np.median(a[ia], axis=1)
        o.update(ratio_b_over_a=float(np.median(b) / np.median(a)), ratio_ci95=[float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
                 mwu_p=float(p), auc_b_gt_a=float(U / (len(a) * len(b))))
    return o

def swc_path_lengths(text):
    """Returns positions (um), type codes and path length from the root for every node of an SWC tree."""
    a = np.loadtxt(io.StringIO(text), comments='#', ndmin=2)
    ids = a[:, 0].astype(np.int64); typ = a[:, 1].astype(int); pos = a[:, 2:5]; par = a[:, 6].astype(np.int64)
    idx = {i: n for n, i in enumerate(ids)}
    pidx = np.array([idx.get(p, -1) for p in par])
    seg = np.where(pidx >= 0, np.linalg.norm(pos - pos[np.maximum(pidx, 0)], axis=1), 0.0)
    plen = np.full(len(ids), np.nan)
    order = np.argsort(ids)                      # not assumed topological: resolve iteratively
    plen[pidx < 0] = 0.0
    pending = [n for n in order if pidx[n] >= 0]
    while pending:
        rest = []
        for n in pending:
            if np.isfinite(plen[pidx[n]]): plen[n] = plen[pidx[n]] + seg[n]
            else: rest.append(n)
        if len(rest) == len(pending): break
        pending = rest
    return pos, typ, plen, int((pidx < 0).sum())

ct = pd.read_csv(os.path.join(SRC, 'cell_types.csv'), index_col=0)
sy = pd.read_csv(os.path.join(SRC, 'inhibitory_synapses_onto_column.csv'), index_col=0)
R['input'] = {'n_synapses': int(len(sy)), 'n_presyn_cells': int(sy['pre_pt_root_id'].nunique()),
              'presyn_cells_by_type': {k: int(v) for k, v in sy.groupby('m_type_pre')['pre_pt_root_id'].nunique().items()}}
# authors' own clumping feature (synapses of a connection within 15 um along the axon): share of multisynaptic-connection synapses that are clumped
ms = sy[sy['is_multisyn']]
cl = ms.groupby(['m_type_pre', 'pre_pt_root_id'])['is_clumped'].mean().reset_index()
R['authors_clumped_fraction_per_cell_median'] = {t: med(cl.loc[cl.m_type_pre == t, 'is_clumped']) for t in INH}
R['authors_clumped_PTC_vs_DTC'] = compare(cl.loc[cl.m_type_pre == 'PTC', 'is_clumped'], cl.loc[cl.m_type_pre == 'DTC', 'is_clumped'])

zf = zipfile.ZipFile(os.path.join(SRC, 'skeletons_swc.zip'))
names = {os.path.basename(n)[:-4]: n for n in zf.namelist() if n.endswith('.swc') and not n.startswith('__MACOSX')}
# SWC files and the *_um columns are in the authors' pia-aligned frame; presynaptic points are given in voxels only.
# Fit the affine map voxel -> aligned um on the cleft positions (given in both frames) and apply it to the presynaptic points.
vox = sy[['ctr_pt_position_x', 'ctr_pt_position_y', 'ctr_pt_position_z']].values * np.array([0.004, 0.004, 0.04])
ctr_xyz = sy[['ctr_pt_position_um_x', 'ctr_pt_position_um_y', 'ctr_pt_position_um_z']].values
A, *_ = np.linalg.lstsq(np.c_[vox, np.ones(len(vox))], ctr_xyz, rcond=None)
R['frame_fit_residual_um_max'] = float(np.abs(np.c_[vox, np.ones(len(vox))] @ A - ctr_xyz).max())
pre_xyz = np.c_[sy[['pre_pt_position_x', 'pre_pt_position_y', 'pre_pt_position_z']].values * np.array([0.004, 0.004, 0.04]), np.ones(len(sy))] @ A
L = np.full(len(sy), np.nan); snap = np.full(len(sy), np.nan); n_noaxon = 0; n_multiroot = 0; n_missing = 0
for rid, ix in sy.groupby('pre_pt_root_id').indices.items():
    if str(rid) not in names: n_missing += 1; continue
    pos, typ, plen, nroot = swc_path_lengths(zf.read(names[str(rid)]).decode())
    n_multiroot += nroot > 1
    ax = np.where((typ == 2) & np.isfinite(plen))[0]
    if len(ax) == 0: n_noaxon += 1; continue
    d, j = cKDTree(pos[ax]).query(pre_xyz[ix]); L[ix] = plen[ax[j]]; snap[ix] = d
sy['L'] = L; sy['snap'] = snap; sy['cx'], sy['cy'], sy['cz'] = ctr_xyz.T
R['skeletons'] = {'n_swc_files': len(names), 'presyn_without_swc': n_missing, 'presyn_without_axon_nodes': n_noaxon, 'presyn_multiroot': int(n_multiroot),
                  'snap_um_median': float(np.nanmedian(snap)), 'snap_um_p99': float(np.nanpercentile(snap, 99)),
                  'n_synapses_snap_le_5um': int((snap <= SNAP_MAX).sum())}
exc_types = set(ct.loc[~ct['m_type'].isin(INH), 'm_type'].dropna().unique())
g = sy[(sy['snap'] <= SNAP_MAX) & sy['m_type_post'].isin(exc_types)].copy()
rows = []
for (u, v), d in g.groupby(['pre_pt_root_id', 'post_pt_root_id']):
    k = len(d)
    if k < 2: continue
    l = d['L'].values; X = d[['cx', 'cy', 'cz']].values; iu = np.triu_indices(k, 1)
    dl = np.abs(l[:, None] - l[None, :])[iu]; de = np.linalg.norm(X[:, None] - X[None], axis=2)[iu]
    rows.append((u, v, d['m_type_pre'].iloc[0], k, dl.mean(), de.mean(), l.mean(), d['dist_to_root'].mean(), d['is_clumped'].mean()))
C = pd.DataFrame(rows, columns=['u', 'v', 'cls', 'k', 'D_L', 'D_E', 'L_mean', 'dend_dist', 'clumped'])
gb = C.groupby('u'); T = gb[['D_L', 'D_E', 'L_mean', 'dend_dist', 'clumped']].median(); T['n'] = gb.size(); T['cls'] = gb['cls'].first(); T = T[T.n >= MIN_CONN]
R['connections'] = {'n_multisynapse_connections_exc_targets': int(len(C)), 'by_class': {k: int(v) for k, v in C.groupby('cls').size().items()}}
R['per_class'] = {c: {'n_cells': int((T.cls == c).sum()), 'D_L_median': med(T.loc[T.cls == c, 'D_L']), 'D_E_median': med(T.loc[T.cls == c, 'D_E']),
                      'L_mean_median': med(T.loc[T.cls == c, 'L_mean']), 'dend_dist_median': med(T.loc[T.cls == c, 'dend_dist'])} for c in INH}
R['PTC_vs_DTC_D_L'] = compare(T.loc[T.cls == 'PTC', 'D_L'], T.loc[T.cls == 'DTC', 'D_L'])
R['PTC_vs_DTC_D_E'] = compare(T.loc[T.cls == 'PTC', 'D_E'], T.loc[T.cls == 'DTC', 'D_E'])
D = C[C.cls.isin(['PTC', 'DTC']) & C.u.isin(T.index)].copy()
D['y'] = np.log2(D.D_L + 1); D['DTC'] = (D.cls == 'DTC').astype(float); D['lE'] = np.log2(D.D_E + 1); D['lE2'] = D.lE ** 2; D['lk'] = np.log2(D.k); D['lL'] = np.log2(D.L_mean)
def cr1(cols):
    m = sm.OLS(D['y'], sm.add_constant(D[cols])).fit(cov_type='cluster', cov_kwds={'groups': D['u'].values}, use_t=True)
    return {'coef_DTC': float(m.params['DTC']), 'se': float(m.bse['DTC']), 'p': float(m.pvalues['DTC']), 'ci95': [float(v) for v in m.conf_int().loc['DTC']],
            'fold': float(2 ** m.params['DTC']), 'n': int(m.nobs), 'n_clusters': int(D.u.nunique())}
R['regression'] = {'unadjusted': cr1(['DTC']), 'plus_spread': cr1(['DTC', 'lE']), 'plus_spread_quadratic_k_L': cr1(['DTC', 'lE', 'lE2', 'lk', 'lL'])}
R['spearman_connection_D_L_vs_clumped_fraction'] = float(stats.spearmanr(D['D_L'], D['clumped'])[0])

# cross-check against the main table: match presynaptic cells by soma position, compare per-cell D_L
try:
    N = pd.read_parquet(os.path.join(MAIN, 'nodes_v_all.parquet')); S = pd.read_parquet(os.path.join(MAIN, 'synapses_3d_all.parquet'))
    S = S[S.has_3d & np.isfinite(S.L_axon_um) & (S.snap_axon_um <= SNAP_MAX)]
    S = S[S.v_idx.map(N.set_index('node_idx')['synapse_class'].astype(str)) == 'EXC']
    def dl(d):
        l = d.values; iu = np.triu_indices(len(l), 1); return np.abs(l[:, None] - l[None, :])[iu].mean()
    k = S.groupby(['u_idx', 'v_idx'])['L_axon_um'].transform('size'); cm = S[k >= 2].groupby(['u_idx', 'v_idx'])['L_axon_um'].apply(dl).reset_index()
    tm = cm.groupby('u_idx')['L_axon_um'].agg(['median', 'size']); tm = tm[tm['size'] >= MIN_CONN]
    # match presynaptic cells through shared synapse ids (the two tables use different root ids and coordinate frames)
    lk = sy[['synapse_id', 'pre_pt_root_id', 'm_type_pre']].merge(S[['syn_id', 'u_idx']], left_on='synapse_id', right_on='syn_id')
    u_of = lk.groupby('pre_pt_root_id')['u_idx'].agg(lambda x: x.value_counts().index[0])
    both = [r for r in T.index if r in u_of.index and u_of[r] in tm.index]
    a = T.loc[both, 'D_L'].values; b = tm.loc[u_of[both].values, 'median'].values
    lab_main = N.set_index('node_idx')['mtype'].astype(str).reindex(u_of.values).values
    lab_col = sy.drop_duplicates('pre_pt_root_id').set_index('pre_pt_root_id')['m_type_pre'].reindex(u_of.index).values
    R['cross_check_main_table'] = {'n_cells_matched_by_shared_synapses': int(len(both)), 'n_column_cells': int(len(T)), 'spearman': float(stats.spearmanr(a, b)[0]),
        'median_ratio_column_over_main': float(np.median(a / b)), 'n_synapse_ids_shared': int(len(set(sy['synapse_id']) & set(S['syn_id']))),
        'n_presyn_cells_in_both': int(len(u_of)), 'label_agreement': float((lab_main == lab_col).mean()),
        'n_column_presyn_cells_not_in_main': int(sy['pre_pt_root_id'].nunique() - len(u_of))}
    sh = sy[['synapse_id', 'L', 'snap']].merge(S[['syn_id', 'L_axon_um']], left_on='synapse_id', right_on='syn_id')
    sh = sh[sh.snap <= SNAP_MAX]
    if len(sh):
        dd = sh['L'] - sh['L_axon_um']
        R['cross_check_main_table'].update(n_shared_synapses_compared=int(len(sh)), path_length_diff_um_median=float(dd.median()),
            abs_diff_um_quantiles_50_90_99=[float(q) for q in np.percentile(np.abs(dd), [50, 90, 99])], frac_abs_diff_gt_10um=float((np.abs(dd) > 10).mean()),
            pearson_r=float(np.corrcoef(sh['L'], sh['L_axon_um'])[0, 1]))
except Exception as e:                                   # the cross-check is optional
    R['cross_check_main_table'] = {'error': repr(e)}
json.dump(R, open(os.path.join(OUT, 'column_replication.json'), 'w'), indent=1)
np.savez_compressed(os.path.join(OUT, 'column_arrays.npz'), **{f'cell_{c}_{q}': T.loc[T.cls == c, q].values for c in INH for q in ['D_L', 'D_E']})
print(json.dumps(R, indent=0)[:6000])
