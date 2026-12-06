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
r0_um = float(np.median(syn['r_path_axon_um']))
sub_exc['tau_ax'] = (math.sqrt(r0_um) / 400.0) * sub_exc['I_axon']
sub_exc['tau_de'] = (math.sqrt(0.35) / 250.0) * sub_exc['I_dend']
sub_exc['tau_tot'] = sub_exc['tau_ax'] + sub_exc['tau_de'] + 1.0
sub_exc['ax_de'] = sub_exc['tau_ax'] * sub_exc['tau_de']

grp = sub_exc.groupby(['u_idx', 'v_idx'], sort=False).agg(
    k=('syn_id', 'count'),
    d_soma=('d_soma_um', 'first'),
    mean_Lax=('L_axon_um', 'mean'),
    sd_Lax=('L_axon_um', 'std'),
    mean_Lde=('L_dend_um', 'mean'),
    sd_Lde=('L_dend_um', 'std'),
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

def summarize_group(df_in, label):
    print(f'\n=== {label} (pairs k>=2: {len(df_in)}) ===')
    for cls in ['PTC', 'DTC', 'ITC', 'STC', 'EXC_ALL']:
        g = df_in[df_in['u_sclass'] == 'EXC'] if cls == 'EXC_ALL' else df_in[df_in['u_mtype'] == cls]
        if len(g) == 0: continue
        print(f"{cls:8s} n={len(g):6d} | med_k={g['k'].median():.1f} | med_Lax={g['mean_Lax'].median():6.1f} sd_Lax={g['sd_Lax'].median():5.2f}um | med_Lde={g['mean_Lde'].median():5.1f} sd_Lde={g['sd_Lde'].median():5.2f}um | sd_ax={g['sd_ax'].median()*1000:6.1f}us | sd_de={g['sd_de'].median()*1000:6.1f}us | sd_tot={g['sd_tot'].median()*1000:6.1f}us | r_ax={g['mean_rax'].median():.3f}um")

summarize_group(ms, 'ALL COHORT II -> EXC (k>=2)')
summarize_group(ms[ms['v_pr'] == True], 'COHORT I pr1871 -> EXC (k>=2)')
summarize_group(ms[ms['d_soma'] <= 75.0], 'PROXIMAL RIGHT-CENSORING CONTROL (d_soma <= 75 um)')
summarize_group(ms[ms['d_soma'] <= 100.0], 'PROXIMAL RIGHT-CENSORING CONTROL (d_soma <= 100 um)')
summarize_group(ms[ms['k'] == 2], 'EXACT MULTIPLICITY CONTROL (k == 2 only)')
summarize_group(ms[ms['u_strat'] == 'axon_fully_extended'], 'FULLY EXTENDED AXONS ONLY (axon_fully_extended)')

# Vectorized covariance & Mann-Whitney on pure axonal vs dendritic vs total!
ms4 = ms[(ms['k'] >= 4) & (ms['sd_ax'] > 1e-6) & (ms['sd_de'] > 1e-6)].copy()
cov = (ms4['mean_axde'] - ms4['mean_ax']*ms4['mean_de']) * (ms4['k'] / (ms4['k'] - 1.0))
ms4['r_ax_de'] = cov / (ms4['sd_ax'] * ms4['sd_de'])
ms4['ax_var_share'] = (ms4['sd_ax']**2) / (ms4['sd_ax']**2 + ms4['sd_de']**2)
print('\n=== VARIANCE DECOMPOSITION & AXON-DENDRITE CORRELATION (k>=4) ===')
for cls in ['PTC', 'DTC', 'ITC', 'EXC_ALL']:
    g = ms4[ms4['u_sclass']=='EXC'] if cls=='EXC_ALL' else ms4[ms4['u_mtype']==cls]
    if len(g):
        print(f"{cls:8s} n={len(g):5d} | med r(tau_ax,tau_de)={g['r_ax_de'].median():+.4f} | mean r={g['r_ax_de'].mean():+.4f} | axon_var_share={g['ax_var_share'].median()*100:5.1f}%")

ptc = ms[ms['u_mtype']=='PTC']
dtc = ms[ms['u_mtype']=='DTC']
exc = ms[ms['u_sclass']=='EXC']
print('\n=== MANN-WHITNEY U TESTS (PTC vs DTC & EXC) ===')
for col in ['sd_ax', 'sd_de', 'sd_tot', 'sd_Lax', 'sd_Lde']:
    u_pd, p_pd = stats.mannwhitneyu(ptc[col].dropna(), dtc[col].dropna(), alternative='less')
    u_pe, p_pe = stats.mannwhitneyu(ptc[col].dropna(), exc[col].dropna(), alternative='less')
    print(f"{col:8s}: PTC={ptc[col].median():.4f} vs DTC={dtc[col].median():.4f} (p={p_pd:.3e}) vs EXC={exc[col].median():.4f} (p={p_pe:.3e})")
print('Elapsed:', round(time.time()-t0, 2), 's')
