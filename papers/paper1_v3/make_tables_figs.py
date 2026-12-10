"""Build every table, figure and in-text number of the paper from the pipeline output.

Reads ../../pipelines/paper1_controls_v3/{results.json,arrays.npz}; writes tab_*.tex, fig*.pdf and
numbers.tex (one macro per number quoted in the text, used as \\num{key}). No number is typed by hand.
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(HERE, '..', '..', 'pipelines', 'paper1_controls_v3')
R = json.load(open(os.path.join(C, 'results.json')))
Z = np.load(os.path.join(C, 'arrays.npz'))
D = R['datasets']
DS = [('hemibrain', 'hb', 'Hemibrain v1.2', 'F'), ('flywire', 'fw', 'FlyWire v783', 'F'), ('malecns', 'mc', 'MaleCNS v0.9', 'M'), ('banc', 'ba', 'BANC v888', 'F')]
COL_EL, COL_EPG = '#0072B2', '#E69F00'      # Okabe-Ito blue / orange
ER = ['ER1', 'ER2', 'ER3a', 'ER3d', 'ER3m', 'ER3p', 'ER3w', 'ER4d', 'ER4m', 'ER5', 'ER6']
EXR = ['ExR1', 'ExR2', 'ExR3', 'ExR4', 'ExR5', 'ExR6', 'ExR7', 'ExR8']
COLUMNAR = ['EL', 'EPG', 'EPGt', 'PEG', 'PEN_a', 'PEN_b']


def w(name, lines):
    open(os.path.join(HERE, name), 'w').write('\n'.join(lines) + '\n')


def f1(x): return '--' if x is None else f'{x:.1f}'
def f2(x): return '--' if x is None else f'{x:.2f}'
def pct(x, d=1): return f'{100 * x:.{d}f}'
def ci(b, d=1): return f"{b['ratio']:.{d}f} [{b['ci95'][0]:.{d}f}, {b['ci95'][1]:.{d}f}]" if b['ratio'] is not None else '--'
def sci(p):
    if p is None: return '--'
    m, e = f'{p:.1e}'.split('e'); return f'${m}\\times10^{{{int(e)}}}$'
def tex(s): return s.replace('_', '\\_')


# ---------------------------------------------------------------- tables
L = ['\\begin{tabular}{llrrrrrrr}', '\\toprule',
     ' & & \\multicolumn{3}{c}{Cells} & \\multicolumn{2}{c}{ER5 synapses onto} & \\multicolumn{2}{c}{Mean total input per cell}\\\\',
     '\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}',
     'Connectome & Sex & ER5 & EL & EPG & EL & EPG & EL & EPG\\\\', '\\midrule']
for d, a, name, sex in DS:
    m = D[d]['main']['thr1']; lab = D[d]['labels']
    L.append(f"{name} & {sex} & {m['n_src']} & {m['n_EL']} & {m['n_EPG']} & {m['syn_to_EL_total']:,} & {m['syn_to_EPG_total']:,} & "
             f"{lab['EL']['total_input_synapses_mean']:,.0f} & {lab['EPG']['total_input_synapses_mean']:,.0f}\\\\".replace(',', '{,}'))
L += ['\\bottomrule', '\\end{tabular}']
w('tab_cells.tex', L)

L = ['\\begin{tabular}{lrrlrrlcc}', '\\toprule',
     ' & \\multicolumn{3}{c}{ER5 synapses per target cell} & \\multicolumn{3}{c}{ER5 share of target\'s total input (\\%)} & & ER5 cells\\\\',
     '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
     'Connectome & EL & EPG & ratio [95\\% CI] & EL & EPG & ratio [95\\% CI] & AUC & preferring EL\\\\', '\\midrule']
for d, a, name, sex in DS:
    m = D[d]['main']['thr1']; s = m['per_source_cell']
    L.append(f"{name} & {m['syn_per_EL_cell_mean']:.0f} & {m['syn_per_EPG_cell_mean']:.1f} & {ci(m['per_target_synapse_ratio'])} & "
             f"{pct(m['share_EL_mean'])} & {pct(m['share_EPG_mean'], 2)} & {ci(m['share_ratio_of_means'])} & {m['share_mwu_EL_gt_EPG']['auc']:.2f} & {s['n_prefer_EL']}/{s['n']}\\\\")
L += ['\\bottomrule', '\\end{tabular}']
w('tab_main.tex', L)

L = ['\\begin{tabular}{llrrrr}', '\\toprule', 'Connectome & Threshold & ER5$\\to$EL & ER5$\\to$EPG & EPG cells with & Share ratio\\\\', ' & (synapses) & synapses & synapses & ER5 input & EL/EPG\\\\', '\\midrule']
for d, a, name, sex in DS:
    for thr in R['settings']['thresholds']:
        m = D[d]['main'][f'thr{thr}']; r = m['share_ratio_of_means']['ratio']
        L.append(f"{name if thr == 1 else ''} & $\\geq{thr}$ & {m['syn_to_EL_total']:,} & {m['syn_to_EPG_total']:,} & {m['n_EPG_cells_with_input']}/{m['n_EPG']} & {f1(r) if r is not None else 'undefined'}\\\\".replace(',', '{,}'))
    L.append('\\addlinespace' if d != 'banc' else '\\bottomrule')
L.append('\\end{tabular}')
w('tab_threshold.tex', L)

L = ['\\begin{tabular}{l' + 'r' * 4 + '}', '\\toprule', 'Presynaptic type & ' + ' & '.join(n for _, _, n, _ in DS) + '\\\\', '\\midrule']
for t in ER + ['ExR1', 'ExR3', 'ExR6']:
    L.append(('\\textbf{%s}' % t if t == 'ER5' else t) + ' & ' + ' & '.join(f2(D[d]['ring_type_preference'][t]['share_ratio_EL_over_EPG']) for d, *_ in DS) + '\\\\')
    if t == 'ER6': L.append('\\addlinespace')
L.append('\\midrule')
L.append('All ER types together & ' + ' & '.join(f2(D[d]['all_ring_neurons']['share_ratio_EL_over_EPG']) for d, *_ in DS) + '\\\\')
L += ['\\bottomrule', '\\end{tabular}']
w('tab_ring.tex', L)

L = ['\\begin{tabular}{lrrrr}', '\\toprule', ' & ' + ' & '.join(n for _, _, n, _ in DS) + '\\\\', '\\midrule']
def row(label, f): L.append(label + ' & ' + ' & '.join(f(D[d]) for d, *_ in DS) + '\\\\')
L.append('\\multicolumn{5}{l}{\\emph{Input from all ER types together (\\% of the target\'s total input)}}\\\\')
row('\\quad onto EL', lambda r: pct(r['all_ring_neurons']['share_of_EL_input']))
row('\\quad onto EPG', lambda r: pct(r['all_ring_neurons']['share_of_EPG_input']))
L.append('\\multicolumn{5}{l}{\\emph{ER5 as a fraction of the target\'s ring-neuron input (\\%)}}\\\\')
row('\\quad EL', lambda r: pct(r['all_ring_neurons']['ER5_fraction_of_ring_input_to_EL']))
row('\\quad EPG', lambda r: pct(r['all_ring_neurons']['ER5_fraction_of_ring_input_to_EPG']))
L.append('\\multicolumn{5}{l}{\\emph{Observed/expected, ring-proportional null}}\\\\')
row('\\quad ER5$\\to$EL', lambda r: f2(r['null_ring_proportional_obs_over_exp']['ER5']['EL']))
row('\\quad ER5$\\to$EPG', lambda r: f2(r['null_ring_proportional_obs_over_exp']['ER5']['EPG']))
L.append('\\multicolumn{5}{l}{\\emph{Observed/expected, EB-opportunity null (synapses inside the EB)}}\\\\')
nb = lambda r, k: f2(r['null_EB_opportunity_obs_over_exp']['ER5'][k]) if 'null_EB_opportunity_obs_over_exp' in r else 'n/a'
row('\\quad ER5$\\to$EL', lambda r: nb(r, 'EL'))
row('\\quad ER5$\\to$EPG', lambda r: nb(r, 'EPG'))
row('\\quad ER5$\\to$ER5', lambda r: nb(r, 'same_type'))
row('EB-restricted share ratio EL/EPG [95\\% CI]', lambda r: ci(r['eb_restricted']['share_ratio_of_means']) if 'eb_restricted' in r else 'n/a')
L += ['\\bottomrule', '\\end{tabular}']
w('tab_null.tex', L)

L = ['\\begin{tabular}{lrrrr}', '\\toprule', ' & ' + ' & '.join(n for _, _, n, _ in DS) + '\\\\', '\\midrule']
L.append('\\multicolumn{5}{l}{\\emph{ER5 output synapses by target (\\%)}}\\\\')
for k, lab in [('to_ER5', 'other ER5 cells'), ('to_EL', 'EL'), ('to_ExR1', 'ExR1'), ('to_EPG', 'EPG'), ('to_other_ER', 'other ER types')]:
    if k == 'to_ExR1':
        row('\\quad ' + lab, lambda r: pct(dict(r['ER5_output_budget']['top']).get('ExR1', 0)))
    else:
        row('\\quad ' + lab, lambda r, k=k: pct(r['ER5_output_budget'][k]))
row('\\quad total output synapses', lambda r: f"{r['ER5_output_budget']['total_output_synapses']:,}".replace(',', '{,}'))
L.append('\\multicolumn{5}{l}{\\emph{ER5 input synapses from (\\%)}}\\\\')
row('\\quad EL', lambda r: pct(r['ER5_input_from']['EL']))
row('\\quad EPG', lambda r: pct(r['ER5_input_from']['EPG'], 2))
L.append('\\multicolumn{5}{l}{\\emph{Share ratio EL/EPG in subsets}}\\\\')
sr = lambda r, k: f1(r['by_side'][k]['share_ratio_of_means']['ratio']) if k in r['by_side'] else '--'
row('\\quad left ER5 cells only', lambda r: sr(r, 'ER5_L'))
row('\\quad right ER5 cells only', lambda r: sr(r, 'ER5_R'))
row('\\quad left EL and EPG cells only', lambda r: sr(r, 'targets_L'))
row('\\quad right EL and EPG cells only', lambda r: sr(r, 'targets_R'))
row('\\quad second set of type labels', lambda r: f1(r['alt_labels']['share_ratio_of_means']['ratio']) if 'alt_labels' in r else 'n/a')
L += ['\\bottomrule', '\\end{tabular}']
w('tab_budget.tex', L)

# ---------------------------------------------------------------- numbers quoted in the text
N = {}
for d, a, name, sex in DS:
    r = D[d]; m = r['main']['thr1']; s = m['per_source_cell']; t5 = r['main']['thr5']; t10 = r['main']['thr10']
    ar = r['all_ring_neurons']; nA = r['null_ring_proportional_obs_over_exp']; ob = r['ER5_output_budget']; pr = r['ring_type_preference']
    N.update({f'{a}.nER': m['n_src'], f'{a}.nEL': m['n_EL'], f'{a}.nEPG': m['n_EPG'],
              f'{a}.synEL': f"{m['syn_to_EL_total']:,}".replace(',', '{,}'), f'{a}.synEPG': f"{m['syn_to_EPG_total']:,}".replace(',', '{,}'),
              f'{a}.perEL': f"{m['syn_per_EL_cell_mean']:.0f}", f'{a}.perEPG': f"{m['syn_per_EPG_cell_mean']:.1f}",
              f'{a}.synratio': f1(m['per_target_synapse_ratio']['ratio']), f'{a}.shEL': pct(m['share_EL_mean']), f'{a}.shEPG': pct(m['share_EPG_mean'], 2),
              f'{a}.shratio': f1(m['share_ratio_of_means']['ratio']), f'{a}.shlo': f1(m['share_ratio_of_means']['ci95'][0]), f'{a}.shhi': f1(m['share_ratio_of_means']['ci95'][1]),
              f'{a}.auc': f"{m['share_mwu_EL_gt_EPG']['auc']:.2f}", f'{a}.pref': f"{s['n_prefer_EL']}/{s['n']}",
              f'{a}.ringEL': pct(ar['ER5_fraction_of_ring_input_to_EL'], 0), f'{a}.ringEPG': pct(ar['ER5_fraction_of_ring_input_to_EPG'], 1),
              f'{a}.allratio': f2(ar['share_ratio_EL_over_EPG']), f'{a}.allEL': pct(ar['share_of_EL_input'], 0), f'{a}.allEPG': pct(ar['share_of_EPG_input'], 0),
              f'{a}.nullAEL': f2(nA['ER5']['EL']), f'{a}.nullAEPG': f2(nA['ER5']['EPG']),
              f'{a}.outEL': pct(ob['to_EL'], 0), f'{a}.outEPG': pct(ob['to_EPG'], 0), f'{a}.outER': pct(ob['to_ER5'], 0), f'{a}.outExR': pct(dict(ob['top']).get('ExR1', 0), 0),
              f'{a}.thrfiveratio': f1(t5['share_ratio_of_means']['ratio']), f'{a}.thrfivesynratio': f1(t5['per_target_synapse_ratio']['ratio']),
              f'{a}.thrfivesynEPG': f"{t5['syn_to_EPG_total']:,}".replace(',', '{,}'), f'{a}.thrfivecells': f"{t5['n_EPG_cells_with_input']}/{t5['n_EPG']}",
              f'{a}.thrtensynEPG': t10['syn_to_EPG_total'],
              f'{a}.ERthreea': f1(pr['ER3a']['share_ratio_EL_over_EPG']), f'{a}.ExRthree': f1(pr['ExR3']['share_ratio_EL_over_EPG']),
              f'{a}.inEL': pct(r['ER5_input_from']['EL'], 1), f'{a}.totEL': f"{r['labels']['EL']['total_input_synapses_mean']:,.0f}".replace(',', '{,}'),
              f'{a}.ERfiverank': 1 + [k for k, _ in r['input_composition']['EL']['top']].index('ER5')})
    if 'eb_restricted' in r:
        nB = r['null_EB_opportunity_obs_over_exp']['ER5']; eb = r['eb_restricted']; mn = r['null_EB_opportunity_ER5_multinomial']
        N.update({f'{a}.nullBEL': f2(nB['EL']), f'{a}.nullBEPG': f2(nB['EPG']), f'{a}.nullBself': f1(nB['same_type']), f'{a}.ebratio': f1(eb['share_ratio_of_means']['ratio']),
                  f'{a}.ebfracEL': pct(eb['EB_fraction_of_total_input']['EL'], 0), f'{a}.ebfracEPG': pct(eb['EB_fraction_of_total_input']['EPG'], 0),
                  f'{a}.ebout': pct(eb['ER5_fraction_of_output_inside_EB'], 0),
                  f'{a}.mnobs': f"{mn['obs_EL']:,}".replace(',', '{,}'), f'{a}.mnmax': f"{mn['null_EL_max']:,}".replace(',', '{,}')})
    if 'alt_labels' in r:
        N[f'{a}.altratio'] = f1(r['alt_labels']['share_ratio_of_means']['ratio']); N[f'{a}.altdis'] = r['alt_labels']['n_label_disagreements']['ER5']
def rng_(f, d=1):
    v = [f(D[x]) for x, *_ in DS]; return f'{min(v):.{d}f}', f'{max(v):.{d}f}'
ab = R['across_brains']
for key, lab, d in [('share_ratio_of_means', 'sh', 1), ('per_target_synapse_ratio', 'syn', 1), ('all_ring_share_ratio', 'all', 2), ('ER5_ring_fraction_ratio', 'ringfrac', 1)]:
    N[f'x.{lab}min'] = f"{ab[key]['min']:.{d}f}"; N[f'x.{lab}max'] = f"{ab[key]['max']:.{d}f}"; N[f'x.{lab}gm'] = f"{ab[key]['geometric_mean']:.{d}f}"
for lab, f, d in [('shEL', lambda r: 100 * r['main']['thr1']['share_EL_mean'], 0), ('shEPG', lambda r: 100 * r['main']['thr1']['share_EPG_mean'], 1),
                  ('ERthreea', lambda r: r['ring_type_preference']['ER3a']['share_ratio_EL_over_EPG'], 1), ('ExRthree', lambda r: r['ring_type_preference']['ExR3']['share_ratio_EL_over_EPG'], 1),
                  ('ExRone', lambda r: r['ring_type_preference']['ExR1']['share_ratio_EL_over_EPG'], 1),
                  ('ringEL', lambda r: 100 * r['all_ring_neurons']['ER5_fraction_of_ring_input_to_EL'], 0), ('ringEPG', lambda r: 100 * r['all_ring_neurons']['ER5_fraction_of_ring_input_to_EPG'], 0),
                  ('nullAEL', lambda r: r['null_ring_proportional_obs_over_exp']['ER5']['EL'], 1), ('nullAEPG', lambda r: r['null_ring_proportional_obs_over_exp']['ER5']['EPG'], 2),
                  ('outEL', lambda r: 100 * r['ER5_output_budget']['to_EL'], 0), ('outEPG', lambda r: 100 * r['ER5_output_budget']['to_EPG'], 0),
                  ('outER', lambda r: 100 * r['ER5_output_budget']['to_ER5'], 0), ('outExR', lambda r: 100 * dict(r['ER5_output_budget']['top']).get('ExR1', 0), 0),
                  ('inEL', lambda r: 100 * r['ER5_input_from']['EL'], 1), ('inEPG', lambda r: 100 * r['ER5_input_from']['EPG'], 1),
                  ('allEL', lambda r: 100 * r['all_ring_neurons']['share_of_EL_input'], 0), ('allEPG', lambda r: 100 * r['all_ring_neurons']['share_of_EPG_input'], 0),
                  ('mwp', lambda r: r['main']['thr1']['share_mwu_EL_gt_EPG']['p'], 99), ('wilp', lambda r: r['main']['thr1']['per_source_cell']['wilcoxon_p_EL_gt_EPG'], 99)]:
    v = [f(D[x]) for x, *_ in DS]
    if d == 99:
        N[f'x.{lab}max'] = sci(max(v)).strip('$')
    else:
        N[f'x.{lab}min'] = f'{min(v):.{d}f}'; N[f'x.{lab}max'] = f'{max(v):.{d}f}'
# other ER types (not ER5, not ER3a): range of the EL/EPG share ratio over types and datasets
oth = [D[x]['ring_type_preference'][t]['share_ratio_EL_over_EPG'] for x, *_ in DS for t in ER if t not in ('ER5', 'ER3a')]
N['x.othermin'] = f'{min(oth):.2f}'; N['x.othermax'] = f'{max(oth):.2f}'
oth6 = [D[x]['ring_type_preference'][t]['share_ratio_EL_over_EPG'] for x, *_ in DS for t in ER if t not in ('ER5', 'ER3a', 'ER6')]
N['x.othersixmin'] = f'{min(oth6):.2f}'; N['x.othersixmax'] = f'{max(oth6):.2f}'
e6 = [D[x]['ring_type_preference']['ER6']['share_ratio_EL_over_EPG'] for x, *_ in DS]
N['x.ERsixmin'] = f'{min(e6):.1f}'; N['x.ERsixmax'] = f'{max(e6):.1f}'
sides = [v['share_ratio_of_means']['ratio'] for x, *_ in DS for v in D[x]['by_side'].values()]
N['x.sidemin'] = f'{min(sides):.1f}'; N['x.sidemax'] = f'{max(sides):.1f}'
ebs = [D[x]['null_EB_opportunity_obs_over_exp']['ER5'] for x in ('hemibrain', 'flywire')]
N['x.totalsyn'] = f"{sum(R['extract_info'][x]['synapses_streamed'] for x, *_ in DS) / 1e6:.0f}"
for x, a, *_ in DS:
    N[f'{a}.rows'] = f"{R['extract_info'][x]['rows_streamed'] / 1e6:.1f}"; N[f'{a}.allsyn'] = f"{R['extract_info'][x]['synapses_streamed'] / 1e6:.1f}"
N['x.prefsum'] = sum(D[x]['main']['thr1']['per_source_cell']['n_prefer_EL'] for x, *_ in DS); N['x.ERsum'] = sum(D[x]['main']['thr1']['n_src'] for x, *_ in DS)
N['x.aucmin'] = f"{min(D[x]['main']['thr1']['share_mwu_EL_gt_EPG']['auc'] for x, *_ in DS):.2f}"
N['x.thrfivemax'] = f"{max(D[x]['main']['thr5']['share_ratio_of_means']['ratio'] for x, *_ in DS):.0f}"
infl = [D[x]['main']['thr5']['share_ratio_of_means']['ratio'] / D[x]['main']['thr1']['share_ratio_of_means']['ratio'] for x, *_ in DS]
N['x.inflmin'] = f'{min(infl):.1f}'; N['x.inflmax'] = f'{max(infl):.1f}'
nr = [D[x]['main']['thr1']['n_EPG'] / D[x]['main']['thr1']['n_EL'] for x, *_ in DS]
N['x.nratiomin'] = f'{min(nr):.1f}'; N['x.nratiomax'] = f'{max(nr):.1f}'
N['x.nboot'] = f"{R['settings']['n_bootstrap']:,}".replace(',', '{,}')
w('numbers.tex', ['\\newcommand{\\num}[1]{\\csname n@#1\\endcsname}'] + [f'\\expandafter\\def\\csname n@{k}\\endcsname{{{v}}}' for k, v in sorted(N.items())])
json.dump(N, open(os.path.join(HERE, 'numbers.json'), 'w'), indent=1, sort_keys=True)

# ---------------------------------------------------------------- figures
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})
jit = np.random.default_rng(1)
fig = plt.figure(figsize=(7.4, 4.9)); gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1])
top = [fig.add_subplot(gs[0, j]) for j in range(4)]; bot = fig.add_subplot(gs[1, :])
for j, (d, a, name, sex) in enumerate(DS):
    ax = top[j]
    for x0, key, col in [(0, 's_el', COL_EL), (1, 's_epg', COL_EPG)]:
        v = 100 * Z[f'{d}__{key}']
        ax.scatter(x0 + jit.uniform(-0.18, 0.18, len(v)), v, s=9, color=col, alpha=0.75, linewidths=0)
        ax.plot([x0 - 0.3, x0 + 0.3], [np.median(v)] * 2, color='k', lw=1.2)
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"EL\n(n={len(Z[f'{d}__s_el'])})", f"EPG\n(n={len(Z[f'{d}__s_epg'])})"])
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 22); ax.set_title(f'{name} ({sex})', fontsize=8)
    if j == 0: ax.set_ylabel('ER5 share of the cell\'s\ntotal synaptic input (%)')
    x = Z[f'{d}__src_b']; y = Z[f'{d}__src_a']; ok = x > 0; r = y[ok] / x[ok]
    bot.scatter(j + jit.uniform(-0.2, 0.2, len(r)), r, s=12, color='#444444', alpha=0.8, linewidths=0)
    bot.plot([j - 0.3, j + 0.3], [np.median(r)] * 2, color='k', lw=1.2)
bot.axhline(1, color='0.5', lw=0.8, ls='--'); bot.set_yscale('log'); bot.set_ylim(0.3, 60); bot.set_yticks([1, 3, 10, 30]); bot.set_yticklabels(['1', '3', '10', '30'])
bot.set_xticks(range(4)); bot.set_xticklabels([f"{n}\n(n={len(Z[f'{d}__src_a'])} ER5 cells)" for d, _, n, _ in DS]); bot.set_xlim(-0.6, 3.6)
bot.set_ylabel('One ER5 cell: synapses per EL cell\n/ synapses per EPG cell')
top[0].text(-0.42, 1.08, 'A', transform=top[0].transAxes, fontsize=11, fontweight='bold'); bot.text(-0.085, 1.05, 'B', transform=bot.transAxes, fontsize=11, fontweight='bold')
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'fig1_cells.pdf')); plt.close(fig)

fig, axes = plt.subplots(1, 5, figsize=(7.4, 4.3), gridspec_kw={'width_ratios': [1, 1, 1, 1, 0.9]})
rows = ER + EXR
for j, (d, a, name, sex) in enumerate(DS):
    mx = D[d]['matrix']; M = np.array(mx['pooled_input_share'])
    sub = 100 * np.array([[M[mx['sources'].index(s), mx['targets'].index(t)] for t in COLUMNAR] for s in rows])
    ax = axes[j]; im = ax.imshow(np.maximum(sub, 0.05), cmap='cividis', norm=LogNorm(0.05, 20), aspect='auto')
    ax.set_xticks(range(len(COLUMNAR))); ax.set_xticklabels(COLUMNAR, rotation=90, fontsize=7)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows if j == 0 else [], fontsize=7); ax.set_title(name, fontsize=8)
    for i, s in enumerate(rows):
        for k in range(2):
            ax.text(k, i, f'{sub[i, k]:.1f}', ha='center', va='center', fontsize=5, color='white' if sub[i, k] < 3 else 'black')
    i5 = rows.index('ER5'); ax.add_patch(plt.Rectangle((-0.5, i5 - 0.5), 2, 1, fill=False, ec='#D55E00', lw=1.3))
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0)
    if j == 0: ax.set_ylabel('Presynaptic type'); ax.text(-0.55, 1.03, 'A', transform=ax.transAxes, fontsize=11, fontweight='bold')
cb = fig.colorbar(im, ax=axes[:4], orientation='horizontal', fraction=0.035, pad=0.13, aspect=45); cb.set_label("Share of the target type's total synaptic input (%)")
ax = axes[4]
G = np.array([[D[d]['ring_type_preference'][t]['share_ratio_EL_over_EPG'] or np.nan for d, *_ in DS] for t in rows], float)
im2 = ax.imshow(np.log2(G), cmap='PuOr', norm=TwoSlopeNorm(0, -4, 4), aspect='auto')
ax.set_xticks(range(4)); ax.set_xticklabels([n.split(' ')[0] for _, _, n, _ in DS], rotation=90, fontsize=7); ax.set_yticks(range(len(rows))); ax.set_yticklabels([])
for i in range(len(rows)):
    for k in range(4):
        if np.isfinite(G[i, k]): ax.text(k, i, f'{G[i, k]:.1f}', ha='center', va='center', fontsize=5, color='white' if abs(np.log2(G[i, k])) > 2.2 else 'black')
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0); ax.set_title('EL/EPG ratio', fontsize=8); ax.text(-0.2, 1.03, 'B', transform=ax.transAxes, fontsize=11, fontweight='bold')
cb2 = fig.colorbar(im2, ax=ax, orientation='horizontal', fraction=0.035, pad=0.13, aspect=12, ticks=[-4, 0, 4]); cb2.set_ticklabels(['1/16', '1', '16']); cb2.set_label('share ratio')
fig.savefig(os.path.join(HERE, 'fig2_matrix.pdf'), bbox_inches='tight'); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={'width_ratios': [1.25, 1]})
ax = axes[0]
cols = {'other ER5 cells': '#999999', 'EL': COL_EL, 'ExR1': '#009E73', 'EPG': COL_EPG, 'other ER types': '#CC79A7', 'all other targets': '#DDDDDD'}
for j, (d, a, name, sex) in enumerate(DS):
    ob = D[d]['ER5_output_budget']
    parts = [('other ER5 cells', ob['to_ER5']), ('EL', ob['to_EL']), ('ExR1', dict(ob['top']).get('ExR1', 0)), ('EPG', ob['to_EPG']), ('other ER types', ob['to_other_ER'])]
    parts.append(('all other targets', 1 - sum(v for _, v in parts))); left = 0
    for lab, v in parts:
        ax.barh(j, 100 * v, left=left, color=cols[lab], edgecolor='white', lw=0.5, label=lab if j == 0 else None)
        if v > 0.045: ax.text(left + 50 * v, j, f'{100 * v:.0f}', ha='center', va='center', fontsize=6.5, color='white' if lab in ('EL', 'ExR1', 'other ER5 cells') else 'black')
        left += 100 * v
ax.set_yticks(range(4)); ax.set_yticklabels([n for _, _, n, _ in DS]); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel('ER5 output synapses (%)')
ax.legend(frameon=False, fontsize=6.5, ncol=3, loc='lower center', bbox_to_anchor=(0.45, 1.0)); ax.text(-0.3, 1.2, 'A', transform=ax.transAxes, fontsize=11, fontweight='bold')
ax = axes[1]
mk = ['o', 's', '^', 'D']
for j, (d, a, name, sex) in enumerate(DS):
    th = R['settings']['thresholds']; v = [D[d]['main'][f'thr{t}']['share_ratio_of_means']['ratio'] for t in th]
    xs = [t for t, q in zip(th, v) if q is not None]; ys = [q for q in v if q is not None]
    ax.plot(xs, ys, marker=mk[j], ms=4, lw=1, color=['#000000', '#0072B2', '#D55E00', '#009E73'][j], label=name)
ax.set_yscale('log'); ax.set_xticks(R['settings']['thresholds']); ax.set_xlabel('Minimum synapses per connection'); ax.set_ylabel('ER5 input-share ratio EL/EPG')
ax.legend(frameon=False, fontsize=6.5, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0)); ax.text(-0.25, 1.2, 'B', transform=ax.transAxes, fontsize=11, fontweight='bold')
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'fig3_budget_threshold.pdf')); plt.close(fig)
print('ok', len(N), 'numbers')
