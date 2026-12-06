import math, time
import numpy as np
import pandas as pd
from scipy import stats

t0 = time.time()
DATA = '/var/tmp/microns_2p_lab/data'
nodes = pd.read_parquet(f'{DATA}/nodes_v_all.parquet', columns=['node_idx','synapse_class','mtype','strategy_axon','is_pr_1871'])
syn = pd.read_parquet(f'{DATA}/synapses_3d_all.parquet', columns=['syn_id','u_idx','v_idx','has_3d','d_soma_um','L_axon_um','I_axon','r_path_axon_um','L_dend_um','I_dend'])
syn = syn[syn['has_3d'] == True].copy()

u_sclass = nodes.set_index('node_idx')['synapse_class'].to_dict()
u_mtype = nodes.set_index('node_idx')['mtype'].to_dict()
u_strat = nodes.set_index('node_idx')['strategy_axon'].to_dict()
v_pr = nodes.set_index('node_idx')['is_pr_1871'].to_dict()

syn['v_sclass'] = syn['v_idx'].map(u_sclass)
sub_exc = syn[syn['v_sclass'] == 'EXC'].copy()
r0_um = float(np.nanmedian(sub_exc['r_path_axon_um']))
i_ax = sub_exc['I_axon'].fillna(sub_exc['L_axon_um'] / math.sqrt(r0_um))
i_de = sub_exc['I_dend'].fillna(sub_exc['L_dend_um'] / math.sqrt(0.35))
sub_exc['tau_ax'] = (math.sqrt(r0_um) / 400.0) * i_ax
sub_exc['tau_de'] = (math.sqrt(0.35) / 250.0) * i_de
sub_exc['tau_tot'] = sub_exc['tau_ax'] + sub_exc['tau_de'] + 1.0
sub_exc['ax_de'] = sub_exc['tau_ax'] * sub_exc['tau_de']
sub_exc['is_peri35'] = (sub_exc['L_dend_um'] <= 35.0).astype(np.float64)

grp = sub_exc.groupby(['u_idx', 'v_idx'], sort=False).agg(
    k=('syn_id', 'count'),
    d_soma=('d_soma_um', 'first'),
    mean_ax=('tau_ax', 'mean'),
    sd_ax=('tau_ax', 'std'),
    mean_de=('tau_de', 'mean'),
    sd_de=('tau_de', 'std'),
    sd_tot=('tau_tot', 'std'),
    mean_axde=('ax_de', 'mean'),
    mean_rax=('r_path_axon_um', 'mean'),
).reset_index()
ms = grp[grp['k'] >= 2].copy()
ms['u_mtype'] = ms['u_idx'].map(u_mtype)
ms['u_sclass'] = ms['u_idx'].map(u_sclass)
ms['u_strat'] = ms['u_idx'].map(u_strat)
ms['v_pr'] = ms['v_idx'].map(v_pr)

for label, df_in in [
    ('ALL COHORT II (k>=2)', ms),
    ('PROXIMAL <=75um', ms[ms['d_soma'] <= 75.0]),
    ('PROXIMAL <=100um', ms[ms['d_soma'] <= 100.0]),
    ('EXACT k==2', ms[ms['k'] == 2]),
    ('EXACT k>=4', ms[ms['k'] >= 4]),
    ('FULLY EXTENDED AXONS', ms[ms['u_strat'] == 'axon_fully_extended']),
]:
    print(f'--- {label} ---')
    for cls in ['PTC', 'DTC', 'EXC_ALL']:
        g = df_in[df_in['u_sclass']=='EXC'] if cls=='EXC_ALL' else df_in[df_in['u_mtype']==cls]
        print(f"{cls:8s} n={len(g):5d} | sd_ax={g['sd_ax'].median()*1000:6.1f}us | sd_de={g['sd_de'].median()*1000:6.1f}us | sd_tot={g['sd_tot'].median()*1000:6.1f}us")

ms4 = ms[(ms['k'] >= 4) & (ms['sd_ax'] > 1e-6) & (ms['sd_de'] > 1e-6)].copy()
cov = (ms4['mean_axde'] - ms4['mean_ax']*ms4['mean_de']) * (ms4['k'] / (ms4['k'] - 1.0))
ms4['r_ax_de'] = cov / (ms4['sd_ax'] * ms4['sd_de'])
ms4['ax_var_share'] = (ms4['sd_ax']**2) / (ms4['sd_ax']**2 + ms4['sd_de']**2)
print('\n=== AXON-DENDRITE CORRELATION & SHARE (k>=4) ===')
for cls in ['PTC', 'DTC', 'EXC_ALL']:
    g = ms4[ms4['u_sclass']=='EXC'] if cls=='EXC_ALL' else ms4[ms4['u_mtype']==cls]
    _, p_val = stats.wilcoxon(g['r_ax_de'].dropna())
    print(f"{cls:8s} n={len(g):5d} | med_r={g['r_ax_de'].median():+.4f} mean_r={g['r_ax_de'].mean():+.4f} (p={p_val:.3e}) | ax_share={g['ax_var_share'].median()*100:5.1f}%")

# Fast PV-like vs CCK-like PTC cell stratification
ptc_syn = sub_exc[sub_exc['u_idx'].map(u_mtype) == 'PTC']
ptc_cell = ptc_syn.groupby('u_idx', sort=False).agg(
    n_syn=('syn_id', 'count'),
    n_targets=('v_idx', 'nunique'),
    med_rax=('r_path_axon_um', 'median'),
    frac_peri35=('is_peri35', 'mean'),
).reset_index()
r_med = ptc_cell['med_rax'].median()
p_med = ptc_cell['frac_peri35'].median()
ptc_cell['subtype'] = np.where(
    (ptc_cell['med_rax'] >= r_med) & (ptc_cell['frac_peri35'] >= p_med),
    'PV_like_thick_peri',
    np.where((ptc_cell['med_rax'] < r_med) & (ptc_cell['frac_peri35'] < p_med), 'CCK_like_thin_prox', 'Intermediate_PTC')
)
sub_map = ptc_cell.set_index('u_idx')['subtype'].to_dict()
ms_ptc = ms[ms['u_mtype'] == 'PTC'].copy()
ms_ptc['subtype'] = ms_ptc['u_idx'].map(sub_map)
print('\n=== PTC SUBTYPE STRATIFICATION ===')
for st, g in ms_ptc.groupby('subtype'):
    nc = int((ptc_cell['subtype']==st).sum())
    print(f"{st:22s} cells={nc:2d} pairs={len(g):5d} | med_k={g['k'].median():.1f} | sd_ax={g['sd_ax'].median()*1000:5.1f}us | sd_de={g['sd_de'].median()*1000:5.1f}us | sd_tot={g['sd_tot'].median()*1000:5.1f}us")
g_pv = ms_ptc[ms_ptc['subtype']=='PV_like_thick_peri']['sd_tot']
g_cck = ms_ptc[ms_ptc['subtype']=='CCK_like_thin_prox']['sd_tot']
_, p_pv_cck = stats.mannwhitneyu(g_pv, g_cck, alternative='less')
_, p_cck_dtc = stats.mannwhitneyu(g_cck, ms[ms['u_mtype']=='DTC']['sd_tot'], alternative='less')
print(f"Mann-Whitney sd_tot: PV_like < CCK_like p={p_pv_cck:.3e}; CCK_like < DTC p={p_cck_dtc:.3e}")

# Fast pre-indexed Micheva patchy myelin + 250us jitter test on 800 real k>=5 pairs!
p_keys = set(zip(ms[(ms['u_mtype']=='PTC') & (ms['k']>=5)]['u_idx'].iloc[:800], ms[(ms['u_mtype']=='PTC') & (ms['k']>=5)]['v_idx'].iloc[:800]))
d_keys = set(zip(ms[(ms['u_mtype']=='DTC') & (ms['k']>=5)]['u_idx'].iloc[:800], ms[(ms['u_mtype']=='DTC') & (ms['k']>=5)]['v_idx'].iloc[:800]))
sub_p5 = ptc_syn[ptc_syn.set_index(['u_idx','v_idx']).index.isin(p_keys)]
dtc_syn = sub_exc[sub_exc['u_idx'].map(u_mtype) == 'DTC']
sub_d5 = dtc_syn[dtc_syn.set_index(['u_idx','v_idx']).index.isin(d_keys)]
ptc_baskets = [g[['L_axon_um','tau_ax','tau_de']].values for _, g in sub_p5.groupby(['u_idx','v_idx'], sort=False)]
dtc_baskets = [g[['L_axon_um','tau_ax','tau_de']].values for _, g in sub_d5.groupby(['u_idx','v_idx'], sort=False)]

rng = np.random.default_rng(20261206)
t_grid = np.linspace(0.0, 5.0, 251)  # 20 us resolution
tau_r, tau_d = 0.4, 4.0
norm_g = abs((tau_r / tau_d) ** (tau_r / (tau_d - tau_r)) - (tau_r / tau_d) ** (tau_d / (tau_d - tau_r)))

def eval_ipsc(baskets, jitter_ms, mode='cal'):
    slopes, peaks = [], []
    for b in baskets:
        L_ax, t_ax, t_de = b[:, 0], b[:, 1], b[:, 2]
        if mode == 'micheva_shared_trunk':
            # Micheva 2021: proximal trunk myelinated (55% shared min L_ax), distal collaterals patchy f_m ~ U(0.0, 0.6)
            L_sh = 0.55 * np.min(L_ax)
            L_br = np.maximum(0.0, L_ax - L_sh)
            fm = rng.uniform(0.0, 0.60, size=len(L_ax))
            arr = (L_sh / 1600.0) + L_br * (fm / 1600.0 + (1.0 - fm) / 400.0) + t_de
        elif mode == 'micheva_indep_branch':
            # Extreme adversarial: ZERO shared trunk, entire L_ax independently myelinated f_m ~ U(0.1, 0.8)!
            fm = rng.uniform(0.10, 0.80, size=len(L_ax))
            arr = L_ax * (fm / 1600.0 + (1.0 - fm) / 400.0) + t_de
        else:
            arr = t_ax + t_de
        arr_jit = arr + rng.normal(0.0, jitter_ms, size=len(arr))
        arr_jit = arr_jit - np.min(arr_jit) + 0.1
        dt = np.maximum(0.0, t_grid[None, :] - arr_jit[:, None])
        g = np.mean((np.exp(-dt / tau_d) - np.exp(-dt / tau_r)) / norm_g, axis=0)
        peaks.append(float(np.max(g)))
        slopes.append(float(np.max(np.diff(g) / 0.02)))
    return np.median(peaks), np.median(slopes), np.array(slopes)

print('\n=== MICHEVA PATCHY MYELIN + VESICLE JITTER GABAA SOMATIC dG/dt TEST (n=800 real k>=5 baskets) ===')
for jit in [0.0, 0.15, 0.25, 0.35]:
    _, sl_p, ap = eval_ipsc(ptc_baskets, jit, 'cal')
    _, sl_pm1, apm1 = eval_ipsc(ptc_baskets, jit, 'micheva_shared_trunk')
    _, sl_pm2, apm2 = eval_ipsc(ptc_baskets, jit, 'micheva_indep_branch')
    _, sl_d, ad = eval_ipsc(dtc_baskets, jit, 'cal')
    _, p1 = stats.mannwhitneyu(apm1, ad, alternative='greater')
    _, p2 = stats.mannwhitneyu(apm2, ad, alternative='greater')
    print(f"jit={jit*1000:3.0f}us | PTC_cal={sl_p:.3f} | PTC_shared_myel={sl_pm1:.3f} (vs DTC {(sl_pm1/sl_d-1)*100:+.1f}%, p={p1:.1e}) | PTC_indep_myel={sl_pm2:.3f} (vs DTC {(sl_pm2/sl_d-1)*100:+.1f}%, p={p2:.1e}) | DTC={sl_d:.3f}")
print('Elapsed:', round(time.time()-t0, 2), 's')
