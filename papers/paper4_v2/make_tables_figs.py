"""Build tables and figures for Paper 4 v2 directly from the control-analysis outputs (no hand-copied numbers)."""
import json, os, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
C = '../../pipelines/neck_controls_claude/'
def J(tag):
    p = C + f'controls_{tag}.json'
    return json.load(open(p)) if os.path.exists(p) else None
DS = [('mcns', 'MaleCNS v0.9 (male)'), ('banc', 'BANC v888 (female)')]
SRC = [('DN_ACh', 'Cholinergic DNs'), ('DN_all', 'All DNs'), ('VNC_sensory', 'VNC sensory neurons'), ('SA', 'Sensory ascending neurons')]
def f3(x): return f'{x:.3f}'
def fp(p):
    if p is None: return '--'
    if p < 1e-3:
        e = int(np.floor(np.log10(p))); return f'$10^{{{e}}}$' if p >= 1e-300 else '$<10^{-300}$'
    return f'{p:.3f}'
def fpe(p):
    if p is None: return '--'
    if p < 1e-3:
        m, e = f'{p:.0e}'.split('e'); return f'${m}\\times10^{{{int(e)}}}$'
    return f'{p:.3f}'
# Table 1: counts
r5 = {d: J(f'{d}_syn5') for d, _ in DS}
L = ['\\begin{tabular}{lrr}', '\\toprule', 'Class & MaleCNS v0.9 & BANC v888\\\\', '\\midrule']
names = {'DN': 'Descending neurons (DN)', 'AN': 'Ascending neurons (AN)', 'MN': 'VNC motor neurons (MN)', 'SA': 'Sensory ascending neurons (SA)', 'VSENS': 'VNC sensory neurons', 'INT': 'VNC intrinsic interneurons'}
for k in ['DN', 'AN', 'MN', 'SA', 'VSENS', 'INT']:
    L.append(f"{names[k]} & {r5['mcns']['n'][k]:,} & {r5['banc']['n'][k]:,}\\\\")
L.append(f"\\quad of which predicted GABAergic & {r5['mcns']['n_int_gaba']:,} & {r5['banc']['n_int_gaba']:,}\\\\")
L.append(f"\\quad of which predicted cholinergic & {r5['mcns']['n_int_ach']:,} & {r5['banc']['n_int_ach']:,}\\\\")
L.append(f"Edges kept ($\\geq 5$ synapses, relevant classes) & {r5['mcns']['n_edges_kept']:,} & {r5['banc']['n_edges_kept']:,}\\\\")
L += ['\\bottomrule', '\\end{tabular}']
open('tab_counts.tex', 'w').write('\n'.join(L).replace(',', '{,}'))
# Table 2: main results
L = ['\\begin{tabular}{llcccccc}', '\\toprule',
     '& & \\multicolumn{2}{c}{Two-hop GABA share} & \\multicolumn{2}{c}{Excess over baseline} & \\multicolumn{2}{c}{Cell-type test, AN$>$MN}\\\\',
     '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}',
     'Dataset & Source & AN & MN & AN & MN & share $p$ & excess $p$\\\\', '\\midrule']
for d, dn in DS:
    r = r5[d]; b = r['baseline_one_hop_INT_gaba_share']
    L.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{dn}}}: baseline one-hop GABA share of INT input, AN {f3(b['AN']['pooled'])}, MN {f3(b['MN']['pooled'])}}}\\\\")
    for s, sn in SRC:
        v = r['two_hop'][s]
        L.append(f"& {sn} & {f3(v['AN']['pooled'])} & {f3(v['MN']['pooled'])} & {v['AN']['excess_mean']:+.3f} & {v['MN']['excess_mean']:+.3f} & {fpe(v['type_level_share']['p_AN_gt_MN'])} & {fpe(v['type_level_excess']['p_AN_gt_MN'])}\\\\")
    L.append('\\midrule' if d == 'mcns' else '\\bottomrule')
L.append('\\end{tabular}')
open('tab_main.tex', 'w').write('\n'.join(L))
# Table 3: robustness (DN_ACh only)
L = ['\\begin{tabular}{llcccccc}', '\\toprule', 'Dataset & Variant & Share AN & Share MN & Excess AN & Excess MN & excess $p$ & Eff.\\ rank obs/null AN, MN\\\\', '\\midrule']
for d, dn in DS:
    for tag, lab in [(f'{d}_syn5', 'synapses $\\geq 5$'), (f'{d}_syn10', 'synapses $\\geq 10$'), (f'{d}_syn5_glu', 'Glu counted as inhibitory')]:
        r = J(tag)
        if r is None: L.append(f"{dn.split(' ')[0]} & {lab} & \\multicolumn{{6}}{{c}}{{not run}}\\\\"); continue
        v = r['two_hop']['DN_ACh']; er = r['effective_rank_equal_k']
        L.append(f"{dn.split(' ')[0]} & {lab} & {f3(v['AN']['pooled'])} & {f3(v['MN']['pooled'])} & {v['AN']['excess_mean']:+.3f} & {v['MN']['excess_mean']:+.3f} & {fpe(v['type_level_excess']['p_AN_gt_MN'])} & {er['AN']['obs_over_null']:.2f}, {er['MN']['obs_over_null']:.2f}\\\\")
L += ['\\bottomrule', '\\end{tabular}']
open('tab_robust.tex', 'w').write('\n'.join(L))
# Figures
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, (d, dn) in zip(axes, DS):
    r = r5[d]; xs = np.arange(len(SRC) + 1); wdt = 0.38
    an = [r['baseline_one_hop_INT_gaba_share']['AN']['pooled']] + [r['two_hop'][s]['AN']['pooled'] for s, _ in SRC]
    mn = [r['baseline_one_hop_INT_gaba_share']['MN']['pooled']] + [r['two_hop'][s]['MN']['pooled'] for s, _ in SRC]
    ax.bar(xs - wdt/2, an, wdt, label='onto ANs', color='#3b6ea5'); ax.bar(xs + wdt/2, mn, wdt, label='onto MNs', color='#c8873a')
    ax.set_xticks(xs); ax.set_xticklabels(['baseline\n(direct)', 'chol.\nDNs', 'all\nDNs', 'VNC\nsensory', 'sensory\nasc.'], fontsize=7)
    ax.set_title(dn, fontsize=8); ax.set_ylim(0, 1); ax.axvline(0.5, color='0.8', lw=0.6)
axes[0].set_ylabel('GABAergic share of\ninterneuron-relayed input'); axes[0].legend(frameon=False, fontsize=7, loc='upper left')
fig.tight_layout(); fig.savefig('fig1_shares.pdf'); plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
for ax, (d, dn) in zip(axes, DS):
    p = C + f'arrays_{d}_syn5.npz'
    if not os.path.exists(p): continue
    z = np.load(p); data, labs, cols = [], [], []
    for s, sn in [('DN_ACh', 'chol. DNs'), ('VNC_sensory', 'VNC sensory'), ('SA', 'sens. ascending')]:
        data += [z[f'{s}__AN_excess'], z[f'{s}__MN_excess']]; labs += ['AN', 'MN']; cols += ['#3b6ea5', '#c8873a']
    bp = ax.boxplot(data, widths=0.6, showfliers=False, patch_artist=True)
    for patch, c in zip(bp['boxes'], cols): patch.set_facecolor(c); patch.set_alpha(0.7)
    ax.axhline(0, color='k', lw=0.6); ax.set_xticks(range(1, len(labs) + 1)); ax.set_xticklabels(labs, fontsize=7); ax.set_title(dn, fontsize=8)
    for q, sn in enumerate(['chol. DNs', 'VNC sensory', 'sens. ascending']): ax.text(1.5 + 2*q, -0.16, sn, transform=ax.get_xaxis_transform(), ha='center', fontsize=7)
axes[0].set_ylabel('Excess GABA share over\nthe target cell type\'s baseline')
fig.tight_layout(); fig.subplots_adjust(bottom=0.2); fig.savefig('fig2_excess.pdf'); plt.close(fig)
fig, ax = plt.subplots(figsize=(3.3, 2.5))
for i, (d, dn) in enumerate(DS):
    er = r5[d]['effective_rank_equal_k']
    for j, (tn, c) in enumerate([('AN', '#3b6ea5'), ('MN', '#c8873a')]):
        x = i * 2.6 + j
        ax.bar(x, er[tn]['eff_rank_colshuffle_null_mean'], 0.8, color='0.85', edgecolor='0.5')
        ax.bar(x, er[tn]['eff_rank_obs_mean'], 0.5, color=c, yerr=er[tn]['eff_rank_obs_sd'], capsize=2)
ax.set_xticks([0, 1, 2.6, 3.6]); ax.set_xticklabels(['DN$\\to$AN', 'DN$\\to$MN', 'DN$\\to$AN', 'DN$\\to$MN'], fontsize=7)
ax.text(0.5, -0.22, 'MaleCNS', transform=ax.get_xaxis_transform(), ha='center', fontsize=7); ax.text(3.1, -0.22, 'BANC', transform=ax.get_xaxis_transform(), ha='center', fontsize=7)
ax.set_ylabel('Effective rank (700 targets)'); fig.tight_layout(); fig.savefig('fig3_effrank.pdf'); plt.close(fig)
print('ok')
