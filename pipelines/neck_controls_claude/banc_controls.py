"""Independent control analyses for Paper 4 on BANC v888 (Claude, 2026-12-07).

Question: is the higher GABAergic share of DN->VNC_INT->AN two-hop flux (vs DN->VNC_INT->MN)
specific to descending commands, or a general property of the inputs ascending neurons receive?
"""
import json, sys, time
import numpy as np, pandas as pd, pyarrow.feather as feather, pyarrow as pa, pyarrow.compute as pc
import scipy.sparse as sp
from scipy.stats import mannwhitneyu
D = '/var/tmp/frontier_pilot_wave10_data/'
T0 = time.time(); RNG = np.random.default_rng(20261207)
m = pd.read_feather(D + 'banc_888_meta.feather', columns=['banc_888_id', 'super_class', 'region', 'neurotransmitter_predicted', 'cell_type'])
ids = m['banc_888_id'].astype(np.int64).to_numpy(); N = len(ids)
sc = m['super_class'].fillna('').to_numpy(); reg = m['region'].fillna('').to_numpy()
nt = m['neurotransmitter_predicted'].fillna('unclear').to_numpy(); ctype = m['cell_type'].fillna('').astype(str).to_numpy()
cls = np.full(N, 'OTHER', dtype=object)
cls[sc == 'descending'] = 'DN'; cls[sc == 'ascending'] = 'AN'; cls[sc == 'motor'] = 'MN'
cls[sc == 'sensory_ascending'] = 'SA'; cls[sc == 'ventral_nerve_cord_intrinsic'] = 'INT'
cls[(sc == 'sensory') & (reg == 'ventral_nerve_cord')] = 'VSENS'
order = np.argsort(ids); s_ids = ids[order]
t = feather.read_table(D + 'banc_888_edgelist.feather', columns=['pre', 'post', 'count'], memory_map=True)
pre = pc.cast(t['pre'], pa.int64()).to_numpy(); post = pc.cast(t['post'], pa.int64()).to_numpy(); w = pc.cast(t['count'], pa.int32()).to_numpy()
ip = np.searchsorted(s_ids, pre); iq = np.searchsorted(s_ids, post)
ok = (ip < N) & (iq < N) & (s_ids[np.minimum(ip, N-1)] == pre) & (s_ids[np.minimum(iq, N-1)] == post) & (pre != post)
u = order[ip[ok]]; v = order[iq[ok]]; w = w[ok].astype(np.float64)
TH = int(sys.argv[1]) if len(sys.argv) > 1 else 5
instr = np.bincount(v, weights=w, minlength=N)          # total input (all synapses, unthresholded) per neuron
keep = w >= TH; u, v, w = u[keep], v[keep], w[keep]
A = sp.csr_matrix((w / np.maximum(instr[v], 1), (u, v)), shape=(N, N))   # A[i,j] = fraction of j's input from i
idx = {k: np.where(cls == k)[0] for k in ['DN', 'AN', 'MN', 'SA', 'INT', 'VSENS']}
gaba_int = idx['INT'][nt[idx['INT']] == 'gaba']; ach_int = idx['INT'][nt[idx['INT']] == 'acetylcholine']
res = {'threshold': TH, 'n': {k: int(len(x)) for k, x in idx.items()}, 'n_int_gaba': int(len(gaba_int)), 'n_int_ach': int(len(ach_int))}

def two_hop_share(src, tgt):
    """Per-target GABA share of two-hop flux src->INT->tgt, GABA/(GABA+ACh) INT relays, input-fraction weights."""
    S2G = np.asarray(A[src][:, gaba_int].sum(axis=0)).ravel(); S2A = np.asarray(A[src][:, ach_int].sum(axis=0)).ravel()
    fg = S2G @ A[gaba_int][:, tgt]; fa = S2A @ A[ach_int][:, tgt]
    fg = np.asarray(fg).ravel(); fa = np.asarray(fa).ravel(); tot = fg + fa
    good = tot > 0
    return fg[good] / tot[good], tgt[good], float(fg.sum() / max(tot.sum(), 1e-300))

def one_hop_share(tgt):
    g = np.asarray(A[gaba_int][:, tgt].sum(axis=0)).ravel(); a = np.asarray(A[ach_int][:, tgt].sum(axis=0)).ravel()
    good = (g + a) > 0
    return g[good] / (g + a)[good], tgt[good], float(g.sum() / max((g + a).sum(), 1e-300))

def type_level(shares, tg):
    df = pd.DataFrame({'s': shares, 't': ctype[tg]}); df = df[df.t != '']
    return df.groupby('t')['s'].mean().to_numpy()

dn_ach = idx['DN'][nt[idx['DN']] == 'acetylcholine']
sources = {'DN_ACh': dn_ach, 'DN_all': idx['DN'], 'VNC_sensory': idx['VSENS'], 'SA': idx['SA']}
out = {}
for sname, src in sources.items():
    row = {}
    per = {}
    for tname in ['AN', 'MN']:
        sh, tg, pooled = two_hop_share(src, idx[tname]); per[tname] = (sh, tg)
        row[tname] = {'pooled_gaba_share': round(pooled, 4), 'median_per_neuron': round(float(np.median(sh)), 4), 'n_targets': int(len(sh))}
    ta, tm = type_level(*per['AN']), type_level(*per['MN'])
    row['type_level'] = {'AN_mean_of_types': round(float(ta.mean()), 4), 'MN_mean_of_types': round(float(tm.mean()), 4),
                         'n_types_AN': int(len(ta)), 'n_types_MN': int(len(tm)), 'mannwhitney_p': float(mannwhitneyu(ta, tm, alternative='greater').pvalue)}
    out[sname] = row
res['two_hop_gaba_share_by_source'] = out
oh = {}
for tname in ['AN', 'MN']:
    sh, tg, pooled = one_hop_share(idx[tname]); oh[tname] = {'pooled': round(pooled, 4), 'median': round(float(np.median(sh)), 4)}
res['one_hop_INT_gaba_share_of_targets'] = oh
# DN-specific excess: per target, DN_ACh-routed share minus its overall INT-input share
for tname in ['AN', 'MN']:
    sh2, tg2, _ = two_hop_share(dn_ach, idx[tname]); sh1, tg1, _ = one_hop_share(idx[tname])
    base = dict(zip(tg1, sh1)); ex = np.array([s - base[t] for s, t in zip(sh2, tg2) if t in base])
    res.setdefault('dn_excess_over_target_baseline', {})[tname] = {'median': round(float(np.median(ex)), 4), 'mean': round(float(ex.mean()), 4), 'n': int(len(ex))}
res['elapsed_s'] = round(time.time() - T0, 1)
print(json.dumps(res, indent=1))
json.dump(res, open(f'banc_controls_syn{TH}.json', 'w'), indent=1)
