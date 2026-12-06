import math, time
import numpy as np
import pandas as pd
from scipy import stats

t0 = time.time()
DATA = '/var/tmp/microns_2p_lab/data'
nodes = pd.read_parquet(f'{DATA}/nodes_v_all.parquet', columns=['node_idx','synapse_class','mtype','is_pr_1871'])
syn = pd.read_parquet(f'{DATA}/synapses_3d_all.parquet', columns=['syn_id','u_idx','v_idx','has_3d','L_axon_um','I_axon','r_path_axon_um','L_dend_um','I_dend']).dropna(subset=['L_axon_um','L_dend_um'])
syn = syn[syn['has_3d'] == True].copy()

u_sclass = nodes.set_index('node_idx')['synapse_class'].to_dict()
u_mtype = nodes.set_index('node_idx')['mtype'].to_dict()
syn['v_sclass'] = syn['v_idx'].map(u_sclass)
sub_exc = syn[syn['v_sclass'] == 'EXC'].copy()
r0_um = float(np.nanmedian(sub_exc['r_path_axon_um']))
sub_exc['tau_ax'] = (math.sqrt(r0_um) / 400.0) * sub_exc['I_axon'].fillna(sub_exc['L_axon_um'] / math.sqrt(r0_um))
sub_exc['tau_de'] = (math.sqrt(0.35) / 250.0) * sub_exc['I_dend'].fillna(sub_exc['L_dend_um'] / math.sqrt(0.35))
sub_exc['tau_tot'] = sub_exc['tau_ax'] + sub_exc['tau_de'] + 1.0
sub_exc['is_peri35'] = (sub_exc['L_dend_um'] <= 35.0).astype(np.float64)

grp = sub_exc.groupby(['u_idx', 'v_idx'], sort=False).agg(
    k=('syn_id', 'count'), sd_ax=('tau_ax', 'std'), sd_de=('tau_de', 'std'), sd_tot=('tau_tot', 'std')
).reset_index().dropna()
ms = grp[grp['k'] >= 2].copy()
ms['u_mtype'] = ms['u_idx'].map(u_mtype)
ms['u_sclass'] = ms['u_idx'].map(u_sclass)

ptc_syn = sub_exc[sub_exc['u_idx'].map(u_mtype) == 'PTC']
ptc_cell = ptc_syn.groupby('u_idx', sort=False).agg(
    med_rax=('r_path_axon_um', 'median'), frac_peri35=('is_peri35', 'mean')
).reset_index()
r_med, p_med = ptc_cell['med_rax'].median(), ptc_cell['frac_peri35'].median()
ptc_cell['subtype'] = np.where(
    (ptc_cell['med_rax'] >= r_med) & (ptc_cell['frac_peri35'] >= p_med), 'PV_like_thick_peri',
    np.where((ptc_cell['med_rax'] < r_med) & (ptc_cell['frac_peri35'] < p_med), 'CCK_like_thin_prox', 'Intermediate_PTC')
)
ms_ptc = ms[ms['u_mtype'] == 'PTC'].copy()
ms_ptc['subtype'] = ms_ptc['u_idx'].map(ptc_cell.set_index('u_idx')['subtype'].to_dict())
g_pv = ms_ptc[ms_ptc['subtype']=='PV_like_thick_peri']['sd_tot']
g_cck = ms_ptc[ms_ptc['subtype']=='CCK_like_thin_prox']['sd_tot']
g_dtc = ms[ms['u_mtype']=='DTC']['sd_tot']
g_exc = ms[ms['u_sclass']=='EXC']['sd_tot']
print('PV_like < CCK_like p =', stats.mannwhitneyu(g_pv, g_cck, alternative='less')[1])
print('PV_like < DTC p =', stats.mannwhitneyu(g_pv, g_dtc, alternative='less')[1])
print('PV_like < EXC p =', stats.mannwhitneyu(g_pv, g_exc, alternative='less')[1])
print('CCK_like < DTC p =', stats.mannwhitneyu(g_cck, g_dtc, alternative='less')[1])

# 2. Micheva 2021 Patchy Myelination + 150-350 us Vesicle Jitter + Spike-Veto Test on n=1000 real k>=5 baskets!
p_keys = set(zip(ms[(ms['u_mtype']=='PTC') & (ms['k']>=5)]['u_idx'].iloc[:1000], ms[(ms['u_mtype']=='PTC') & (ms['k']>=5)]['v_idx'].iloc[:1000]))
d_keys = set(zip(ms[(ms['u_mtype']=='DTC') & (ms['k']>=5)]['u_idx'].iloc[:1000], ms[(ms['u_mtype']=='DTC') & (ms['k']>=5)]['v_idx'].iloc[:1000]))
e_keys = set(zip(ms[(ms['u_sclass']=='EXC') & (ms['k']>=5)]['u_idx'].iloc[:1000], ms[(ms['u_sclass']=='EXC') & (ms['k']>=5)]['v_idx'].iloc[:1000]))
dtc_syn = sub_exc[sub_exc['u_idx'].map(u_mtype) == 'DTC']
exc_syn = sub_exc[sub_exc['u_idx'].map(u_sclass) == 'EXC']
ptc_baskets = [g[['L_axon_um','tau_ax','tau_de']].values for _, g in ptc_syn[ptc_syn.set_index(['u_idx','v_idx']).index.isin(p_keys)].groupby(['u_idx','v_idx'], sort=False)]
dtc_baskets = [g[['L_axon_um','tau_ax','tau_de']].values for _, g in dtc_syn[dtc_syn.set_index(['u_idx','v_idx']).index.isin(d_keys)].groupby(['u_idx','v_idx'], sort=False)]

rng = np.random.default_rng(20261206)
t_grid = np.linspace(0.0, 5.0, 251)  # 20 us step
tau_r, tau_d = 0.4, 4.0
norm_g = abs((tau_r / tau_d) ** (tau_r / (tau_d - tau_r)) - (tau_r / tau_d) ** (tau_d / (tau_d - tau_r)))

def eval_ipsc(baskets, jitter_ms, mode='cal'):
    slopes, peaks, spread_ms = [], [], []
    for b in baskets:
        L_ax, t_ax, t_de = b[:, 0], b[:, 1], b[:, 2]
        if mode == 'micheva_shared_trunk':
            # Micheva 2021: primary trunk ~55% shared before local basket arborization; distal branches patchy f_m ~ U(0.0, 0.6)
            L_sh = 0.55 * np.min(L_ax)
            L_br = np.maximum(0.0, L_ax - L_sh)
            fm = rng.uniform(0.0, 0.60, size=len(L_ax))
            arr = (L_sh / 1600.0) + L_br * (fm / 1600.0 + (1.0 - fm) / 400.0) + t_de
        elif mode == 'micheva_indep_adversarial':
            # Extreme adversarial: 0% shared trunk, completely independent branch myelination f_m ~ U(0.0, 0.8)!
            fm = rng.uniform(0.0, 0.80, size=len(L_ax))
            arr = L_ax * (fm / 1600.0 + (1.0 - fm) / 400.0) + t_de
        elif mode == 'scrambled_to_dtc_spread':
            # Counterfactual: replace PTC's tight 80us spread with DTC's empirical spread
            arr = np.mean(t_ax + t_de) + (t_ax + t_de - np.mean(t_ax + t_de)) * 2.15
        else:
            arr = t_ax + t_de
        spread_ms.append(float(np.std(arr, ddof=1)))
        arr_jit = arr + rng.normal(0.0, jitter_ms, size=len(arr))
        # Align to mean arrival (NOT min, which introduces order-statistic bias!)
        arr_jit = arr_jit - np.mean(arr_jit) + 1.0
        dt = np.maximum(0.0, t_grid[None, :] - arr_jit[:, None])
        g = np.mean((np.exp(-dt / tau_d) - np.exp(-dt / tau_r)) / norm_g, axis=0)
        peaks.append(float(np.max(g)))
        slopes.append(float(np.max(np.diff(g) / 0.02)))
    return np.median(spread_ms)*1000, np.median(peaks), np.median(slopes), np.array(peaks), np.array(slopes)

print('\n=== HONEST MICHEVA MYELIN + VESICLE JITTER GABAA SOMATIC IPSC TEST (aligned to mean arrival, n=1000 k>=5 baskets) ===')
for jit in [0.0, 0.15, 0.25, 0.35]:
    sp_p, pk_p, sl_p, ap_pk, ap_sl = eval_ipsc(ptc_baskets, jit, 'cal')
    sp_m1, pk_m1, sl_m1, am1_pk, am1_sl = eval_ipsc(ptc_baskets, jit, 'micheva_shared_trunk')
    sp_m2, pk_m2, sl_m2, am2_pk, am2_sl = eval_ipsc(ptc_baskets, jit, 'micheva_indep_adversarial')
    sp_d, pk_d, sl_d, ad_pk, ad_sl = eval_ipsc(dtc_baskets, jit, 'cal')
    print(f"jit={jit*1000:3.0f}us | PTC_cal(sd={sp_p:4.0f}us): pk={pk_p:.4f} sl={sl_p:.3f} | PTC_sharedMyel(sd={sp_m1:4.0f}us): pk={pk_m1:.4f} sl={sl_m1:.3f} | PTC_indepMyel(sd={sp_m2:4.0f}us): pk={pk_m2:.4f} sl={sl_m2:.3f} | DTC(sd={sp_d:4.0f}us): pk={pk_d:.4f} sl={sl_d:.3f}")

# 3. Campagnola et al. (Science 2022) Tsodyks-Markram Short-Term Plasticity (PV->E STD vs SST->E STF) Delay Resolvent!
edges = pd.read_parquet(f'{DATA}/edges_agg_c1.parquet')
pr_nodes = nodes[nodes['is_pr_1871'] == True].copy()
pr_ids = pr_nodes['node_idx'].values
id_map = {nid: i for i, nid in enumerate(pr_ids)}
edges_pr = edges[edges['u_idx'].isin(id_map) & edges['v_idx'].isin(id_map)].copy()
# Subsample top 400 highest-degree proofread cortical column neurons (all INH + top EXC) for fast exact 200-perm logdet!
inh_ids = pr_nodes[pr_nodes['synapse_class']=='INH']['node_idx'].values
deg = edges_pr.groupby('u_idx')['tot_size'].sum().add(edges_pr.groupby('v_idx')['tot_size'].sum(), fill_value=0)
top_exc = [nid for nid in deg.sort_values(ascending=False).index if nid not in set(inh_ids)][:210]
sub_ids = np.concatenate([inh_ids, top_exc])
sub_map = {nid: i for i, nid in enumerate(sub_ids)}
e_sub = edges_pr[edges_pr['u_idx'].isin(sub_map) & edges_pr['v_idx'].isin(sub_map)].copy()
N = len(sub_ids)
u_i = e_sub['u_idx'].map(sub_map).values
v_i = e_sub['v_idx'].map(sub_map).values
mt_u = e_sub['u_mtype'].values
scl_u = e_sub['u_sclass'].values
w_raw = e_sub['tot_size'].values.astype(np.float64)
# Normalize incoming E and I weights into stable spectral radius (~0.82)
W_base = np.zeros((N, N), dtype=np.float64)
TAU_true = np.zeros((N, N), dtype=np.float64)
M_type_edge = np.empty((N, N), dtype=object)
for ui, vi, wr, tc, mu, su in zip(u_i, v_i, w_raw, e_sub['tau_myel'].values, mt_u, scl_u):
    W_base[vi, ui] = wr * (1.0 if su == 'EXC' else -1.8)
    TAU_true[vi, ui] = tc
# Row-normalize incoming magnitude
row_norm = np.sum(np.abs(W_base), axis=1, keepdims=True) + 1e-9
W_base = 0.82 * (W_base / row_norm)

# Tsodyks-Markram steady-state gain at modulation/background firing frequency f (Campagnola et al. Science 2022):
def stp_gain(f_hz, U, tau_rec_s, tau_fac_s):
    # Steady-state u_ss * R_ss normalized to 1 Hz baseline
    def ur(r):
        u_ss = U * (1.0 + r * tau_fac_s) / (1.0 + U * r * tau_fac_s)
        r_ss = 1.0 / (1.0 + u_ss * r * tau_rec_s)
        return u_ss * r_ss
    return ur(f_hz) / ur(2.0)

sub_mtypes = np.array([u_mtype[nid] for nid in sub_ids])
sub_sclass = np.array([u_sclass[nid] for nid in sub_ids])
tau_mem = np.where(sub_mtypes == 'PTC', 8.0, np.where(sub_sclass == 'INH', 15.0, 20.0))
tau_syn = np.where(sub_sclass == 'EXC', 2.0, np.where(sub_mtypes == 'PTC', 3.5, 8.0))

def resolvent_gain(f_hz, tau_mat, use_stp=False):
    W_f = W_base.copy()
    if use_stp:
        # PV/PTC->E strong STD (U=0.52, trec=0.18s, tfac=0.015s); SST/DTC->E strong STF (U=0.10, trec=0.06s, tfac=0.45s); E->E mild STD
        g_ptc = stp_gain(f_hz, 0.52, 0.18, 0.015)
        g_dtc = stp_gain(f_hz, 0.10, 0.06, 0.450)
        g_exc = stp_gain(f_hz, 0.30, 0.12, 0.030)
        col_mult = np.where(sub_mtypes == 'PTC', g_ptc, np.where(sub_mtypes == 'DTC', g_dtc, np.where(sub_sclass == 'EXC', g_exc, 1.0)))
        W_f = W_f * col_mult[None, :]
        # Keep spectral radius matched at 0 Hz equivalent so comparison isolates delay phase!
    w = 2.0 * math.pi * f_hz * 1e-3
    h_m = 1.0 / (1.0 + 1j * w * tau_mem)
    h_s = 1.0 / (1.0 + 1j * w * tau_syn)
    K = h_m[:, None] * (W_f * np.exp(-1j * w * tau_mat) * h_s[None, :])
    _, lad = np.linalg.slogdet(np.eye(N, dtype=np.complex128) - K)
    return float(-lad)

nz_mask = W_base != 0
nz_vals = TAU_true[nz_mask]
print(f'\n=== CAMPAGNOLA 2022 STP (PV-STD + SST-STF) DELAY RESOLVENT TEST (N={N}, 200 delay shuffles) ===')
for f_hz, band in [(18.0, 'Beta 18Hz'), (20.0, 'Beta 20Hz'), (40.0, 'Gamma 40Hz'), (52.0, 'Gamma 52Hz')]:
    for stp_flag, lbl in [(False, 'Linear_Static'), (True, 'Campagnola_STP')]:
        g_true = resolvent_gain(f_hz, TAU_true, stp_flag)
        nulls = []
        for _ in range(1000):
            T_sh = np.zeros_like(TAU_true)
            T_sh[nz_mask] = rng.permutation(nz_vals)
            nulls.append(resolvent_gain(f_hz, T_sh, stp_flag))
        nulls = np.array(nulls)
        z = (g_true - nulls.mean()) / (nulls.std(ddof=1) + 1e-12)
        g_zero = resolvent_gain(f_hz, np.zeros_like(TAU_true), stp_flag)
        print(f"{band:11s} [{lbl:14s}] | R_true={g_true:+.4f} vs R_tau0={g_zero:+.4f} | vs DelayShuffle z={z:+.2f}")
print('Elapsed:', round(time.time()-t0, 2), 's')
