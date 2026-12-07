"""Independent control analyses for the neck-bottleneck paper (Claude, 2026-12-07).
Usage: controls.py banc|mcns [threshold]
(1) GABA share of two-hop flux S->VNC_INT->T for several source classes S, targets T in {AN, MN}
(2) target baseline (one-hop INT input GABA share) and source-specific excess over that baseline
(3) cell-type-level tests (avoid pseudoreplication)
(4) effective rank of DN->T operators vs a column-shuffle null, at equal target dimension
"""
import json, sys, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.compute as pc, pyarrow.ipc as ipc
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, wilcoxon
D = '/var/tmp/frontier_pilot_wave10_data/'
DS = sys.argv[1]; TH = int(sys.argv[2]) if len(sys.argv) > 2 else 5
T0 = time.time(); RNG = np.random.default_rng(20261207)

if DS == 'banc':
    m = pd.read_feather(D + 'banc_888_meta.feather', columns=['banc_888_id', 'super_class', 'region', 'neurotransmitter_predicted', 'cell_type'])
    ids = m['banc_888_id'].astype(np.int64).to_numpy(); sc = m['super_class'].fillna('').to_numpy(); reg = m['region'].fillna('').to_numpy()
    nt = m['neurotransmitter_predicted'].fillna('unclear').to_numpy(); ctype = m['cell_type'].fillna('').astype(str).to_numpy()
    N = len(ids); cls = np.full(N, 'OTHER', dtype=object)
    cls[sc == 'descending'] = 'DN'; cls[sc == 'ascending'] = 'AN'; cls[sc == 'motor'] = 'MN'; cls[sc == 'sensory_ascending'] = 'SA'
    cls[sc == 'ventral_nerve_cord_intrinsic'] = 'INT'; cls[(sc == 'sensory') & (reg == 'ventral_nerve_cord')] = 'VSENS'
    fn, cp, cq, cw = 'banc_888_edgelist.feather', 'pre', 'post', 'count'
else:
    a = pd.read_feather(D + 'mcns_v09_annot.feather', columns=['bodyId', 'superclass', 'type'])
    n = pd.read_feather(D + 'mcns_v09_nt.feather', columns=['body', 'consensus_nt']).drop_duplicates('body')
    a = a.merge(n, left_on='bodyId', right_on='body', how='left')
    ids = a['bodyId'].astype(np.int64).to_numpy(); sc = a['superclass'].fillna('').to_numpy()
    nt = a['consensus_nt'].fillna('unclear').to_numpy(); ctype = a['type'].fillna('').astype(str).to_numpy()
    N = len(ids); cls = np.full(N, 'OTHER', dtype=object)
    cls[sc == 'descending_neuron'] = 'DN'; cls[sc == 'ascending_neuron'] = 'AN'; cls[sc == 'vnc_motor'] = 'MN'; cls[sc == 'sensory_ascending'] = 'SA'
    cls[sc == 'vnc_intrinsic'] = 'INT'; cls[sc == 'vnc_sensory'] = 'VSENS'
    fn, cp, cq, cw = 'mcns_v09_weights.feather', 'body_pre', 'body_post', 'weight'

order = np.argsort(ids); s_ids = ids[order]
rel_src = np.isin(cls, ['DN', 'SA', 'VSENS', 'INT']); rel_tgt = np.isin(cls, ['INT', 'AN', 'MN'])
instr = np.zeros(N); U, V, W = [], [], []
with pa.memory_map(D + fn) as src:
    rdr = ipc.open_file(src)
    for b in range(rdr.num_record_batches):
        bt = rdr.get_batch(b)
        pre = pc.cast(bt.column(cp), pa.int64()).to_numpy(); post = pc.cast(bt.column(cq), pa.int64()).to_numpy(); w = pc.cast(bt.column(cw), pa.int64()).to_numpy()
        ip = np.searchsorted(s_ids, pre); iq = np.searchsorted(s_ids, post)
        ok = (ip < N) & (iq < N) & (s_ids[np.minimum(ip, N-1)] == pre) & (s_ids[np.minimum(iq, N-1)] == post) & (pre != post)
        u = order[ip[ok]]; v = order[iq[ok]]; w = w[ok].astype(np.float64)
        instr += np.bincount(v, weights=w, minlength=N)
        k = (w >= TH) & rel_src[u] & rel_tgt[v]
        U.append(u[k].astype(np.int32)); V.append(v[k].astype(np.int32)); W.append(w[k])
u = np.concatenate(U); v = np.concatenate(V); w = np.concatenate(W)
A = sp.csr_matrix((w / np.maximum(instr[v], 1), (u, v)), shape=(N, N))
idx = {k: np.where(cls == k)[0] for k in ['DN', 'AN', 'MN', 'SA', 'INT', 'VSENS']}
GLU = len(sys.argv) > 3 and sys.argv[3] == 'glu'
inh_set = ['gaba', 'glutamate'] if GLU else ['gaba']
gaba_int = idx['INT'][np.isin(nt[idx['INT']], inh_set)]; ach_int = idx['INT'][nt[idx['INT']] == 'acetylcholine']
res = {'dataset': DS, 'glu_as_inhibitory': GLU, 'threshold': TH, 'n': {k: int(len(x)) for k, x in idx.items()}, 'n_int_gaba': int(len(gaba_int)), 'n_int_ach': int(len(ach_int)), 'n_edges_kept': int(len(w))}
AG = A[gaba_int].tocsc(); AA = A[ach_int].tocsc()

def two_hop(src, tgt):
    sg = np.asarray(A[src][:, gaba_int].sum(axis=0)).ravel(); sa = np.asarray(A[src][:, ach_int].sum(axis=0)).ravel()
    fg = np.asarray(sg @ AG[:, tgt]).ravel(); fa = np.asarray(sa @ AA[:, tgt]).ravel()
    return fg, fa

def one_hop(tgt):
    return np.asarray(AG[:, tgt].sum(axis=0)).ravel(), np.asarray(AA[:, tgt].sum(axis=0)).ravel()

def tlevel(vals, tg):
    df = pd.DataFrame({'s': vals, 't': ctype[tg]}); df = df[df.t != '']
    return df.groupby('t')['s'].mean().to_numpy()

dn_ach = idx['DN'][nt[idx['DN']] == 'acetylcholine']
sources = {'DN_ACh': dn_ach, 'DN_all': idx['DN'], 'VNC_sensory': idx['VSENS'], 'SA': idx['SA']}
base = {}
for tn in ['AN', 'MN']:
    g1, a1 = one_hop(idx[tn]); base[tn] = (g1, a1)
    ok = (g1 + a1) > 0
    res.setdefault('baseline_one_hop_INT_gaba_share', {})[tn] = {'pooled': round(float(g1.sum() / (g1 + a1).sum()), 4), 'median': round(float(np.median(g1[ok] / (g1 + a1)[ok])), 4)}
out = {}; ARR = {}
for sn, src in sources.items():
    row = {}; ex = {}
    for tn in ['AN', 'MN']:
        fg, fa = two_hop(src, idx[tn]); g1, a1 = base[tn]
        ok = ((fg + fa) > 0) & ((g1 + a1) > 0)
        s2 = fg[ok] / (fg + fa)[ok]; s1 = g1[ok] / (g1 + a1)[ok]; e = s2 - s1; ex[tn] = (e, idx[tn][ok], s2)
        row[tn] = {'pooled': round(float(fg.sum() / (fg + fa).sum()), 4), 'median': round(float(np.median(s2)), 4), 'n': int(ok.sum()),
                   'excess_mean': round(float(e.mean()), 4), 'excess_median': round(float(np.median(e)), 4),
                   'excess_wilcoxon_p_vs0': float(wilcoxon(e[e != 0]).pvalue) if (e != 0).sum() > 10 else None}
    ta, tm = tlevel(ex['AN'][2], ex['AN'][1]), tlevel(ex['MN'][2], ex['MN'][1])
    ea, em = tlevel(ex['AN'][0], ex['AN'][1]), tlevel(ex['MN'][0], ex['MN'][1])
    row['type_level_share'] = {'AN': round(float(ta.mean()), 4), 'MN': round(float(tm.mean()), 4), 'nAN': int(len(ta)), 'nMN': int(len(tm)), 'p_AN_gt_MN': float(mannwhitneyu(ta, tm, alternative='greater').pvalue)}
    row['type_level_excess'] = {'AN': round(float(ea.mean()), 4), 'MN': round(float(em.mean()), 4), 'p_AN_gt_MN': float(mannwhitneyu(ea, em, alternative='greater').pvalue)}
    out[sn] = row
    ARR[sn] = {'AN_share': ta, 'MN_share': tm, 'AN_excess': ea, 'MN_excess': em}
res['two_hop'] = out

def eff_rank(M):
    s = np.linalg.svd(M, compute_uv=False); p = s**2 / (s**2).sum(); p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))

def colshuffle(M):
    Z = M.copy()
    for j in range(Z.shape[1]): Z[:, j] = Z[RNG.permutation(Z.shape[0]), j]
    return Z

DNi = idx['DN']; ADN_INT = A[DNi][:, idx['INT']]
er = {}
for tn in ['AN', 'MN']:
    J = (A[DNi][:, idx[tn]] + ADN_INT @ A[idx['INT']][:, idx[tn]]).toarray()
    J = J[:, J.sum(axis=0) > 0]
    k = min(700, J.shape[1]); obs, nul = [], []
    for rep in range(10):
        cols = RNG.choice(J.shape[1], k, replace=False); Js = J[:, cols]; Js = Js[Js.sum(axis=1) > 0]
        obs.append(eff_rank(Js)); nul.append(eff_rank(colshuffle(Js)))
    er[tn] = {'k_targets': int(k), 'eff_rank_obs_mean': round(float(np.mean(obs)), 2), 'eff_rank_obs_sd': round(float(np.std(obs)), 2),
              'eff_rank_colshuffle_null_mean': round(float(np.mean(nul)), 2), 'obs_over_null': round(float(np.mean(obs) / np.mean(nul)), 3)}
res['effective_rank_equal_k'] = er
for tn in er: ARR.setdefault('effrank', {})[tn] = np.array([er[tn]['eff_rank_obs_mean'], er[tn]['eff_rank_colshuffle_null_mean']])
res['elapsed_s'] = round(time.time() - T0, 1)
tag = f"{DS}_syn{TH}" + ('_glu' if GLU else '')
json.dump(res, open(f'controls_{tag}.json', 'w'), indent=1)
np.savez(f'arrays_{tag}.npz', **{f'{a}__{b}': v for a, d in ARR.items() for b, v in d.items()})
print(json.dumps(res, indent=1))
