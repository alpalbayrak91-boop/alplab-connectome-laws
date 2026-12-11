"""Build every table, figure and in-text number of the paper (version 4) from analysis outputs.

Inputs (no number is typed by hand):
  pipelines/paper1_controls_v3/{results.json,arrays.npz}        four-connectome synapse counts (as in v3)
  pipelines/paper6_eb_3d_overlap_v1/study71_eb_3d_overlap_results.json
                                                                synapse-position (PSD) kernel models
  papers/paper1_v4/review/r1_membrane_contact.json              hemibrain membrane contact (re-derived)
  papers/paper1_v4/review/r2_cable_overlap.json                 FlyWire skeleton cable overlap (re-derived)
  papers/paper1_v4/review/r3_psd_kernel_from_log.json           hemibrain exact-kernel check (re-derived)
Figures 1, 2 and 4 are the version-3 figures (same data); Figure 3 is drawn here.
"""
import json
import math
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
C1 = os.path.join(REPO, 'pipelines', 'paper1_controls_v3')
C6 = os.path.join(REPO, 'pipelines', 'paper6_eb_3d_overlap_v1')
REV = os.path.join(HERE, 'review')

R = json.load(open(os.path.join(C1, 'results.json'), encoding='utf-8'))
Z = np.load(os.path.join(C1, 'arrays.npz'))
R6 = json.load(open(os.path.join(C6, 'study71_eb_3d_overlap_results.json'), encoding='utf-8'))
M1 = json.load(open(os.path.join(REV, 'r1_membrane_contact.json'), encoding='utf-8'))
K2 = json.load(open(os.path.join(REV, 'r2_cable_overlap.json'), encoding='utf-8'))
K3 = json.load(open(os.path.join(REV, 'r3_psd_kernel_from_log.json'), encoding='utf-8'))

D = R['datasets']
DS = [('hemibrain', 'hb', 'Hemibrain v1.2', 'F'), ('flywire', 'fw', 'FlyWire v783', 'F'), ('malecns', 'mc', 'MaleCNS v0.9', 'M'), ('banc', 'ba', 'BANC v888', 'F')]
COL_EL, COL_EPG = '#0072B2', '#E69F00'
ER = ['ER1', 'ER2', 'ER3a', 'ER3d', 'ER3m', 'ER3p', 'ER3w', 'ER4d', 'ER4m', 'ER5', 'ER6']
EXR = ['ExR1', 'ExR2', 'ExR3', 'ExR4', 'ExR5', 'ExR6', 'ExR7', 'ExR8']
COLUMNAR = ['EL', 'EPG', 'EPGt', 'PEG', 'PEN_a', 'PEN_b']
BS = chr(92)


def w(name, lines):
    txt = '\n'.join(lines) + '\n'
    assert chr(36) not in txt, f'ASCII-36 found in {name}'
    open(os.path.join(HERE, name), 'w', encoding='utf-8').write(txt)


def f1(x): return '--' if x is None else f'{x:.1f}'
def f2(x): return '--' if x is None else f'{x:.2f}'
def pct(x, d=1): return f'{100 * x:.{d}f}'
def ci(b, d=1): return f"{b['ratio']:.{d}f} [{b['ci95'][0]:.{d}f}, {b['ci95'][1]:.{d}f}]" if b['ratio'] is not None else '--'
def sci_bare(p):
    m, e = f'{p:.1e}'.split('e')
    return f'{m}\\times10^{{{int(e)}}}'
def fmt_int(n): return f'{int(n):,}'


# ---------------------------------------------------------------- tables (4-connectome baseline)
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

L = ['\\begin{tabular}{llrrrr}', '\\toprule', 'Connectome & Threshold & ER5\\(\\to\\)EL & ER5\\(\\to\\)EPG & EPG cells with & Share ratio\\\\', ' & (synapses) & synapses & synapses & ER5 input & EL/EPG\\\\', '\\midrule']
for d, a, name, sex in DS:
    for thr in R['settings']['thresholds']:
        m = D[d]['main'][f'thr{thr}']; r = m['share_ratio_of_means']['ratio']
        L.append(f"{name if thr == 1 else ''} & \\(\\geq{thr}\\) & {m['syn_to_EL_total']:,} & {m['syn_to_EPG_total']:,} & {m['n_EPG_cells_with_input']}/{m['n_EPG']} & {f1(r) if r is not None else 'undefined'}\\\\".replace(',', '{,}'))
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
row('\\quad ER5\\(\\to\\)EL', lambda r: f2(r['null_ring_proportional_obs_over_exp']['ER5']['EL']))
row('\\quad ER5\\(\\to\\)EPG', lambda r: f2(r['null_ring_proportional_obs_over_exp']['ER5']['EPG']))
L.append('\\multicolumn{5}{l}{\\emph{Observed/expected, whole-EB opportunity null (synapses inside the EB)}}\\\\')
nb = lambda r, k: f2(r['null_EB_opportunity_obs_over_exp']['ER5'][k]) if 'null_EB_opportunity_obs_over_exp' in r else 'n/a'
row('\\quad ER5\\(\\to\\)EL', lambda r: nb(r, 'EL'))
row('\\quad ER5\\(\\to\\)EPG', lambda r: nb(r, 'EPG'))
row('\\quad ER5\\(\\to\\)ER5', lambda r: nb(r, 'same_type'))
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

# ---------------------------------------------------------------- finer-scale geometric controls
h2 = R6['H2_hemibrain_3d_synapse_position_opportunity']
h3 = R6['H3_flywire_3d_connector_position_opportunity']
h5 = R6['H5_cross_brain_11_ring_classes_3d_residual_replication']
KB = K2['bounding_box']
KM = K2['occupancy_mask']
PSD_SCALES = [('inf', 'whole EB'), ('8.0', '8'), ('4.0', '4'), ('2.0', '2'), ('vox4', '4 (voxels)')]
CAB_SCALES = ['8um', '4um', '2um', '1um']


def gfrac(r_geom, r_obs):
    return math.log(r_geom) / math.log(r_obs)


def psd_row(h, sk):
    sc = h['scales'][sk]
    ro, rs = sc['pooled_R_observed_EB'], sc['pooled_R_spatial_opportunity']
    return ro, rs, ro / rs, gfrac(rs, ro)


T = ['\\begin{tabular}{llrrrr}', '\\toprule',
     'Control (dataset) & Scale & Predicted & Observed & Unexplained & Geometric share\\\\',
     ' & (\\textmu m) & ratio & ratio & factor & of log ratio\\\\', '\\midrule',
     '\\multicolumn{6}{l}{\\emph{Synapse-position model, kernel width \\(\\sigma\\) (target synapses included; see text)}}\\\\']
for h, lab in ((h2, 'hemibrain'), (h3, 'FlyWire')):
    for sk, sl in PSD_SCALES:
        ro, rs, res, gf = psd_row(h, sk)
        T.append(f"\\quad {lab if sk == 'inf' else ''} & {sl} & {rs:.2f} & {ro:.2f} & {res:.2f} & {gf:.2f}\\\\")
T.append('\\multicolumn{6}{l}{\\emph{Skeleton cable overlap, voxel edge (FlyWire)}}\\\\')
for src in ('ER5', 'ER3a', 'ER3m'):
    d = KB[src]
    for i, vs in enumerate(CAB_SCALES):
        e = d[vs]
        gf = f"{e['geometric_fraction_of_log_R_obs']:.2f}" if src != 'ER3m' else '--'
        lab = (src + ' (control)' if src == 'ER3m' else src) if i == 0 else ''
        dg = 3 if src == 'ER3m' else 2
        T.append(f"\\quad {lab} & {vs[:-2]} & {e['R_geom_overlap_predicted']:.2f} & {d['R_obs_pooled_share']:.{dg}f} & {e['residual_pooled']:.{dg}f} & {gf}\\\\")
mc = M1['contact_share']
T.append('\\multicolumn{6}{l}{\\emph{Membrane contact (hemibrain, whole neurons)}}\\\\')
T.append(f"\\quad ER5 & contact & {mc['ratio_of_means']:.2f} & {M1['synapse_share_same_cells']['ratio_of_means']:.2f} & "
         f"{M1['synapse_share_same_cells']['ratio_of_means'] / mc['ratio_of_means']:.2f} & "
         f"{gfrac(mc['ratio_of_means'], M1['synapse_share_same_cells']['ratio_of_means']):.2f}\\\\")
T += ['\\bottomrule', '\\end{tabular}']
w('tab_scale.tex', T)

# ---------------------------------------------------------------- Figure 3 (drawn here)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={'width_ratios': [0.8, 1, 1]})
a0 = ax[0]
rng = np.random.default_rng(1)
for i, (key, col, lab) in enumerate((('per_cell_contact_share_EL', COL_EL, 'EL'), ('per_cell_contact_share_EPG', COL_EPG, 'EPG'))):
    v = 100 * np.array(M1[key])
    a0.scatter(i + rng.uniform(-0.15, 0.15, v.size), v, s=9, color=col, alpha=0.85, lw=0)
    a0.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color='k', lw=1.2)
a0.set_xticks([0, 1]); a0.set_xticklabels([f"EL\n(n={M1['n_EL']})", f"EPG\n(n={M1['n_EPG']})"])
a0.set_xlim(-0.6, 1.6); a0.set_ylim(0, None)
a0.set_ylabel('ER5 share of membrane contact (%)')
a0.set_title('A  Membrane contact (hemibrain)', loc='left', fontsize=8)
a1 = ax[1]
xs = np.arange(len(PSD_SCALES))
for h, lab, col, mk in ((h2, 'hemibrain', '#0072B2', 'o'), (h3, 'FlyWire', '#D55E00', 's')):
    rows = [psd_row(h, sk) for sk, _ in PSD_SCALES]
    a1.plot(xs, [r[1] for r in rows], ls='--', color=col, marker=mk, ms=3.5, lw=1, label=f'{lab}: predicted')
    a1.plot(xs, [r[2] for r in rows], ls='-', color=col, marker=mk, ms=3.5, lw=1, label=f'{lab}: unexplained')
a1.axhline(1, color='0.5', lw=0.7, ls=':')
a1.set_yscale('log'); a1.set_yticks([1, 2, 4, 8]); a1.set_yticklabels(['1', '2', '4', '8'])
a1.set_xticks(xs); a1.set_xticklabels(['whole\nEB', '8', '4', '2', '4\n(vox)'])
a1.set_xlabel('kernel width σ (µm)'); a1.set_ylabel('EL/EPG factor')
a1.set_title('B  Synapse-position model (ER5)', loc='left', fontsize=8)
a1.set_ylim(0.8, 40); a1.legend(fontsize=5.5, frameon=False, loc='upper center', ncol=2, columnspacing=0.8, handlelength=2.4, handletextpad=0.5)
a2 = ax[2]
xs2 = np.arange(len(CAB_SCALES))
for src, col, mk in (('ER5', '#000000', 'o'), ('ER3a', '#009E73', '^'), ('ER3m', '#CC79A7', 'v')):
    a2.plot(xs2, [KB[src][vs]['residual_pooled'] for vs in CAB_SCALES], color=col, marker=mk, ms=3.5, lw=1, label=src)
a2.axhline(1, color='0.5', lw=0.7, ls=':')
a2.set_yscale('log'); a2.set_yticks([0.05, 0.1, 0.25, 0.5, 1, 2, 4]); a2.set_yticklabels(['0.05', '0.1', '0.25', '0.5', '1', '2', '4'])
a2.set_xticks(xs2); a2.set_xticklabels([v[:-2] for v in CAB_SCALES])
a2.set_xlabel('voxel edge (µm)'); a2.set_ylabel('unexplained factor (EL/EPG)')
a2.set_title('C  Cable overlap (FlyWire)', loc='left', fontsize=8)
a2.legend(fontsize=6, frameon=False, loc='center right')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'fig3_scale.pdf'))
plt.close(fig)

# ---------------------------------------------------------------- numbers.tex (unified)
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
        N[f'x.{lab}max'] = sci_bare(max(v))
    else:
        N[f'x.{lab}min'] = f'{min(v):.{d}f}'; N[f'x.{lab}max'] = f'{max(v):.{d}f}'
oth = [D[x]['ring_type_preference'][t]['share_ratio_EL_over_EPG'] for x, *_ in DS for t in ER if t not in ('ER5', 'ER3a')]
N['x.othermin'] = f'{min(oth):.2f}'; N['x.othermax'] = f'{max(oth):.2f}'
oth6 = [D[x]['ring_type_preference'][t]['share_ratio_EL_over_EPG'] for x, *_ in DS for t in ER if t not in ('ER5', 'ER3a', 'ER6')]
N['x.othersixmin'] = f'{min(oth6):.2f}'; N['x.othersixmax'] = f'{max(oth6):.2f}'
e6 = [D[x]['ring_type_preference']['ER6']['share_ratio_EL_over_EPG'] for x, *_ in DS]
N['x.ERsixmin'] = f'{min(e6):.1f}'; N['x.ERsixmax'] = f'{max(e6):.1f}'
sides = [v['share_ratio_of_means']['ratio'] for x, *_ in DS for v in D[x]['by_side'].values()]
N['x.sidemin'] = f'{min(sides):.1f}'; N['x.sidemax'] = f'{max(sides):.1f}'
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

# macros for the finer-scale controls (used as \num{g.key})
cd = M1['contact_voxels_per_synapse_directed_ER5_to_target']
cb = M1['contact_voxels_per_synapse_both_directions']
fmtk = lambda x: f"{x:,.0f}".replace(',', '{,}')
lr = lambda h, k: [math.log2(r[f'{h}_{k}']) for r in h5['per_ring_class_4um_table']]
N.update({
    'g.csrows': f"{M1['raw_rows_read'] / 1e6:.1f}",
    'g.memEL': f"{mc['mean_EL_pct']:.1f}", 'g.memEPG': f"{mc['mean_EPG_pct']:.2f}",
    'g.memratio': f"{mc['ratio_of_means']:.1f}", 'g.memlo': f"{mc['ratio_ci95_boot'][0]:.1f}", 'g.memhi': f"{mc['ratio_ci95_boot'][1]:.1f}",
    'g.memminEL': f"{mc['min_EL_pct']:.1f}", 'g.memmaxEPG': f"{mc['max_EPG_pct']:.1f}",
    'g.memsyn': f"{M1['synapse_share_same_cells']['ratio_of_means']:.1f}",
    'g.vpsEL': fmtk(cd['median_EL']), 'g.vpsEPG': fmtk(cd['median_EPG']), 'g.vpsmed': f"{cd['median_ratio_EL_over_EPG']:.1f}",
    'g.vpspool': f"{cd['pooled_ratio_EL_over_EPG']:.1f}", 'g.vpsboth': f"{cb['pooled_ratio_EL_over_EPG']:.1f}",
    'g.spc': f"{cd['pooled_synapses_per_contact_ratio_EL_over_EPG']:.2f}",
    'g.npairEL': cd['n_pairs_EL'], 'g.npairEPG': cd['n_pairs_EPG'],
    'g.hbpts': fmtk(h2['n_eb_traced_synapse_points']), 'g.fwlinks': fmtk(h3['n_eb_S_directed_connector_links']),
    'g.cabERfive': fmtk(KB['ER5_cable_um']),
})
for h, a_ in ((h2, 'hb'), (h3, 'fw')):
    for sk, tag in (('inf', 'inf'), ('8.0', 'eight'), ('4.0', 'four'), ('2.0', 'two'), ('vox4', 'vox')):
        ro, rs, res, gf = psd_row(h, sk)
        N[f'g.{a_}obs'] = f'{ro:.1f}'
        N[f'g.{a_}sp{tag}'] = f'{rs:.2f}'; N[f'g.{a_}res{tag}'] = f'{res:.2f}'; N[f'g.{a_}gf{tag}'] = f'{gf:.2f}'
for src, a_ in (('ER5', 'five'), ('ER3a', 'threea'), ('ER3m', 'threem')):
    d = KB[src]
    N[f'g.cab{a_}obs'] = f"{d['R_obs_pooled_share']:.2f}" if src == 'ER3m' else f"{d['R_obs_pooled_share']:.1f}"
    for vs in CAB_SCALES:
        e = d[vs]; t_ = vs[:-2]
        N[f'g.cab{a_}geom{t_}'] = f"{e['R_geom_overlap_predicted']:.2f}"
        N[f'g.cab{a_}res{t_}'] = f"{e['residual_pooled']:.3f}" if src == 'ER3m' else f"{e['residual_pooled']:.2f}"
        N[f'g.cab{a_}gf{t_}'] = f"{e['geometric_fraction_of_log_R_obs']:.2f}"
        N[f'g.cab{a_}cm{t_}'] = f"{e['syn_per_overlap_cellmean_ratio']:.2f}"
        N[f'g.cab{a_}exp{t_}'] = f"{e['exposure_ratio_cellmean']:.2f}"
# sensitivity ranges over EB definition and grid offsets (ER5)
for vs in CAB_SCALES:
    t_ = vs[:-2]
    lo_ = min(KB['ER5'][vs]['geomfrac_range_over_grid_offsets'] + KM['ER5'][vs]['geomfrac_range_over_grid_offsets'])
    hi_ = max(KB['ER5'][vs]['geomfrac_range_over_grid_offsets'] + KM['ER5'][vs]['geomfrac_range_over_grid_offsets'])
    N[f'g.cabfivegf{t_}lo'] = f'{lo_:.2f}'; N[f'g.cabfivegf{t_}hi'] = f'{hi_:.2f}'
m3 = [KB['ER3m'][vs]['residual_pooled'] for vs in CAB_SCALES]
N['g.threemresmin'] = f'{min(m3):.2f}'; N['g.threemresmax'] = f'{max(m3):.2f}'
N['g.threemfoldmin'] = f'{1 / max(m3):.0f}'; N['g.threemfoldmax'] = f'{1 / min(m3):.0f}'
g3 = [KB['ER3m'][vs]['R_geom_overlap_predicted'] for vs in CAB_SCALES]
N['g.threemgeommin'] = f'{min(g3):.1f}'; N['g.threemgeommax'] = f'{max(g3):.1f}'
N['g.threemsynEL'] = KB['ER3m']['syn_EL']; N['g.threemsynEPG'] = f"{KB['ER3m']['syn_EPG']:,}".replace(',', '{,}')
N['g.rhores'] = f"{stats.spearmanr(lr('hemibrain', 'R_residual_4um'), lr('flywire', 'R_residual_4um')).statistic:.2f}"
N['g.rhoobs'] = f"{stats.spearmanr(lr('hemibrain', 'R_obs_EB'), lr('flywire', 'R_obs_EB')).statistic:.2f}"
N['g.nring'] = len(h5['per_ring_class_4um_table'])
e3 = K3['ER5']
N['g.hbspone'] = f"{e3['sigma1']['R_spatial']:.2f}"; N['g.hbresone'] = f"{e3['sigma1']['residual']:.2f}"
N['g.exclmax'] = f"{100 * max(abs(e3[f'sigma{k}_exclude_within_1um']['R_spatial'] / e3[f'sigma{k}']['R_spatial'] - 1) for k in (4, 2, 1)):.1f}"

num_lines = ['\\newcommand{\\num}[1]{\\csname n@#1\\endcsname}']
num_lines += [f'\\expandafter\\def\\csname n@{k}\\endcsname{{{v}}}' for k, v in sorted(N.items())]
w('numbers.tex', num_lines)

# Figures 1, 2 and 4 are the version-3 figures (identical data); copied under new numbers
for src_fn, dst_fn in [('fig1_cells.pdf', 'fig1_cells.pdf'), ('fig2_matrix.pdf', 'fig2_matrix.pdf'),
                       ('fig3_budget_threshold.pdf', 'fig4_budget_threshold.pdf')]:
    shutil.copyfile(os.path.join(REPO, 'papers', 'paper1_v3', src_fn), os.path.join(HERE, dst_fn))

print('paper1_v4 tables, figures and numbers.tex built:', len(N), 'macros')
