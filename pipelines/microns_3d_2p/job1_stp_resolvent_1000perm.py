import json, math, time
import numpy as np
import pandas as pd

t0 = time.time()
DATA = '/var/tmp/microns_2p_lab/data'
nodes = pd.read_parquet(f'{DATA}/nodes_v_all.parquet', columns=['node_idx','synapse_class','mtype','is_pr_1871'])
edges = pd.read_parquet(f'{DATA}/edges_agg_c1.parquet')
u_sclass = nodes.set_index('node_idx')['synapse_class'].to_dict()
u_mtype = nodes.set_index('node_idx')['mtype'].to_dict()

pr_nodes = nodes[nodes['is_pr_1871'] == True].copy()
pr_ids = set(pr_nodes['node_idx'].values)
edges_pr = edges[edges['u_idx'].isin(pr_ids) & edges['v_idx'].isin(pr_ids)].copy()
inh_ids = pr_nodes[pr_nodes['synapse_class'] == 'INH']['node_idx'].values
deg = edges_pr.groupby('u_idx')['tot_size'].sum().add(edges_pr.groupby('v_idx')['tot_size'].sum(), fill_value=0)
top_exc = [nid for nid in deg.sort_values(ascending=False).index if nid not in set(inh_ids)][:110]
sub_ids = np.concatenate([inh_ids, top_exc])
sub_map = {nid: i for i, nid in enumerate(sub_ids)}
e_sub = edges_pr[edges_pr['u_idx'].isin(sub_map) & edges_pr['v_idx'].isin(sub_map)].copy()
N = len(sub_ids)

W_base = np.zeros((N, N), dtype=np.float64)
TAU_true = np.zeros((N, N), dtype=np.float64)
for r in e_sub.itertuples(index=False):
    ui, vi = sub_map[r.u_idx], sub_map[r.v_idx]
    W_base[vi, ui] = float(r.tot_size) * (1.0 if r.u_sclass == 'EXC' else -1.8)
    TAU_true[vi, ui] = float(r.tau_myel)
row_norm = np.sum(np.abs(W_base), axis=1, keepdims=True) + 1e-9
W_base = 0.82 * (W_base / row_norm)

def stp_gain(f_hz, U, tau_rec_s, tau_fac_s):
    def ur(r):
        u_ss = U * (1.0 + r * tau_fac_s) / (1.0 + U * r * tau_fac_s)
        r_ss = 1.0 / (1.0 + u_ss * r * tau_rec_s)
        return u_ss * r_ss
    return ur(f_hz) / ur(2.0)

sub_mtypes = np.array([u_mtype[nid] for nid in sub_ids])
sub_sclass = np.array([u_sclass[nid] for nid in sub_ids])
tau_mem = np.where(sub_mtypes == 'PTC', 8.0, np.where(sub_sclass == 'INH', 15.0, 20.0))
tau_syn = np.where(sub_sclass == 'EXC', 2.0, np.where(sub_mtypes == 'PTC', 3.5, 8.0))
nz_mask = W_base != 0
nz_vals = TAU_true[nz_mask]
rng = np.random.default_rng(20261206)

def eval_band(f_hz, use_stp):
    W_f = W_base.copy()
    if use_stp:
        g_ptc = stp_gain(f_hz, 0.52, 0.18, 0.015)
        g_dtc = stp_gain(f_hz, 0.10, 0.06, 0.450)
        g_exc = stp_gain(f_hz, 0.30, 0.12, 0.030)
        col_mult = np.where(sub_mtypes == 'PTC', g_ptc, np.where(sub_mtypes == 'DTC', g_dtc, np.where(sub_sclass == 'EXC', g_exc, 1.0)))
        W_f = W_f * col_mult[None, :]
        # Renormalize spectral scale slightly if needed to stay strictly subcritical
        rn2 = np.max(np.sum(np.abs(W_f), axis=1))
        if rn2 > 0.92:
            W_f = W_f * (0.85 / rn2)
    w = 2.0 * math.pi * f_hz * 1e-3
    h_m = 1.0 / (1.0 + 1j * w * tau_mem)
    h_s = 1.0 / (1.0 + 1j * w * tau_syn)
    WH = h_m[:, None] * (W_f * h_s[None, :])
    eyeN = np.eye(N, dtype=np.complex128)
    def gain_for(T):
        _, lad = np.linalg.slogdet(eyeN - WH * np.exp(-1j * w * T))
        return float(-lad)
    g_true = gain_for(TAU_true)
    g_zero = gain_for(np.zeros_like(TAU_true))
    nulls = np.empty(1000, dtype=np.float64)
    T_sh = np.zeros_like(TAU_true)
    for p in range(1000):
        T_sh[nz_mask] = rng.permutation(nz_vals)
        nulls[p] = gain_for(T_sh)
    z = float((g_true - nulls.mean()) / (nulls.std(ddof=1) + 1e-12))
    p_two = float((1 + np.sum(np.abs(nulls - nulls.mean()) >= abs(g_true - nulls.mean()))) / 1001.0)
    return {'f_hz': f_hz, 'use_stp': use_stp, 'R_true': round(g_true, 5), 'R_tau0': round(g_zero, 5), 'null_mean': round(float(nulls.mean()), 5), 'z_1000perm': round(z, 2), 'p_1000perm': round(p_two, 5)}

res = []
for f_hz in [18.0, 20.0, 40.0, 52.0]:
    for stp_flag in [False, True]:
        r = eval_band(f_hz, stp_flag)
        res.append(r)
        print(r, flush=True)
with open(f'{DATA}/ref2_stp_resolvent_1000perm.json', 'w') as fp:
    json.dump({'N': N, 'n_inh': int(len(inh_ids)), 'elapsed_s': round(time.time()-t0, 2), 'results': res}, fp, indent=2)
print('DONE JOB1 in', round(time.time()-t0, 2), 's', flush=True)
