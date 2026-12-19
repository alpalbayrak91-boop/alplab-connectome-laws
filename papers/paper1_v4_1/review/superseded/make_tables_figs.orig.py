"""Build every table, figure and in-text number of Paper 1 v4 from verified pipeline outputs.

Unifies pipelines/paper1_controls_v3/{results.json,arrays.npz} and
pipelines/paper6_eb_3d_overlap_v1/study71_eb_3d_overlap_results.json with zero hand-typed numbers
and zero ASCII-36 characters (using \\(...\\) math delimiters).
"""
import json
import math
import os
import shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
C1 = os.path.join(REPO, 'pipelines', 'paper1_controls_v3')
C6 = os.path.join(REPO, 'pipelines', 'paper6_eb_3d_overlap_v1')
P6_DIR = os.path.join(REPO, 'papers', 'paper6_v1')

R = json.load(open(os.path.join(C1, 'results.json'), encoding='utf-8'))
Z = np.load(os.path.join(C1, 'arrays.npz'))
R6 = json.load(open(os.path.join(C6, 'study71_eb_3d_overlap_results.json'), encoding='utf-8'))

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

# ---------------------------------------------------------------- tables (3D radial-shell & cable overlap)
h1 = R6['H1_hemibrain_em_membrane_contact_area']
h2 = R6['H2_hemibrain_3d_synapse_position_opportunity']
h3 = R6['H3_flywire_3d_connector_position_opportunity']
h4 = R6['H4_flywire_3d_axon_dendrite_cable_overlap']
h5 = R6['H5_cross_brain_11_ring_classes_3d_residual_replication']

m_all = h1['all_membrane_apposition_share']
m_pre = h1['directed_presyn_partner_membrane_share']
vps = h1['contact_voxels_per_synapse']
vps_ratio = vps['median_ER5_to_EL_vox_per_syn'] / max(vps['median_ER5_to_EPG_vox_per_syn'], 1.0)
hb4 = h2['scales']['4.0']
fw4 = h3['scales']['4.0']
c4 = h4['4um_primary']
c2 = h4['2um_sensitivity']
r_tbl = {r['ring_class']: r for r in h5['per_ring_class_4um_table']}
no_er6_hb = [math.log2(r['hemibrain_R_residual_4um']) for r in h5['per_ring_class_4um_table'] if r['ring_class'] != 'ER6']
no_er6_fw = [math.log2(r['flywire_R_residual_4um']) for r in h5['per_ring_class_4um_table'] if r['ring_class'] != 'ER6']
r_ten = float(np.corrcoef(no_er6_hb, no_er6_fw)[0, 1])

t1 = [
    '\\begin{tabular}{lrrrrrr}',
    '\\toprule',
    ' & \\multicolumn{3}{c}{Hemibrain v1.2 (EB synapses)} & \\multicolumn{3}{c}{FlyWire v783 (EB connectors)} \\\\',
    '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
    'Spatial model / scale & \\(R_\\mathrm{obs}\\) & \\(R_\\mathrm{spatial}\\) & \\(R_\\mathrm{residual}\\) & \\(R_\\mathrm{obs}\\) & \\(R_\\mathrm{spatial}\\) & \\(R_\\mathrm{residual}\\) \\\\',
    '\\midrule',
]
scale_labels = [
    ('inf', 'Whole-EB single compartment (\\(\\sigma = \\infty\\))'),
    ('8.0', '3D Gaussian synapse field (\\(\\sigma = 8\\)\\um)'),
    ('4.0', '3D Gaussian synapse field (\\(\\sigma = 4\\)\\um)'),
    ('2.0', '3D Gaussian synapse field (\\(\\sigma = 2\\)\\um, PSD self-incl.)'),
]
for sk, lbl in scale_labels:
    sh = h2['scales'][sk]
    sf = h3['scales'][sk]
    t1.append(
        f"{lbl} & {sh['pooled_R_observed_EB']:.2f} & {sh['pooled_R_spatial_opportunity']:.2f} & {sh['pooled_R_residual_specificity']:.2f} & "
        f"{sf['pooled_R_observed_EB']:.2f} & {sf['pooled_R_spatial_opportunity']:.2f} & {sf['pooled_R_residual_specificity']:.2f} \\\\"
    )
t1.append('\\midrule')
for k_v, lbl_v in [('8um_sensitivity', '3D axon--dendrite cable overlap (8\\um voxels)'), ('4um_primary', '3D axon--dendrite cable overlap (4\\um voxels)'), ('2um_sensitivity', '3D axon--dendrite cable overlap (2\\um voxels)')]:
    cv = h4[k_v]
    t1.append(
        f"{lbl_v} & --- & --- & --- & {fw4['pooled_R_observed_EB']:.2f} & {cv['cable_exposure_ratio_EL_over_EPG']:.2f} & {cv['pooled_syn_per_overlap_ratio_EL_over_EPG']:.2f} \\\\"
    )
t1.extend(['\\bottomrule', '\\end{tabular}'])
w('tab_multiscale.tex', t1)

t2 = [
    '\\begin{tabular}{lrrrrrr}',
    '\\toprule',
    ' & \\multicolumn{3}{c}{Hemibrain v1.2 (\\(\\sigma = 4\\)\\um)} & \\multicolumn{3}{c}{FlyWire v783 (\\(\\sigma = 4\\)\\um)} \\\\',
    '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
    'Ring class & \\(R_\\mathrm{obs}\\) & \\(R_\\mathrm{spatial}\\) & \\(R_\\mathrm{residual}\\) & \\(R_\\mathrm{obs}\\) & \\(R_\\mathrm{spatial}\\) & \\(R_\\mathrm{residual}\\) \\\\',
    '\\midrule',
]
for r in h5['per_ring_class_4um_table']:
    rc = r['ring_class']
    lbl = f'\\textbf{{{rc}}}' if rc == 'ER5' else rc
    t2.append(
        f"{lbl} & {r['hemibrain_R_obs_EB']:.2f} & {r['hemibrain_R_spatial_4um']:.2f} & {r['hemibrain_R_residual_4um']:.2f} & "
        f"{r['flywire_R_obs_EB']:.2f} & {r['flywire_R_spatial_4um']:.2f} & {r['flywire_R_residual_4um']:.2f} \\\\"
    )
t2.extend(['\\bottomrule', '\\end{tabular}'])
w('tab_ring_classes.tex', t2)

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

macros_3d = [
    ('hbELN', str(h1['n_EL'])),
    ('hbEPGN', str(h1['n_EPG'])),
    ('memELPct', f"{100.0 * m_all['mean_EL']:.2f}"),
    ('memEPGPct', f"{100.0 * m_all['mean_EPG']:.2f}"),
    ('memRatio', f"{m_all['ratio_of_means']:.2f}"),
    ('memRatioCI', f"{m_all['ratio_ci95'][0]:.2f}--{m_all['ratio_ci95'][1]:.2f}"),
    ('memPreRatio', f"{m_pre['ratio_of_means']:.2f}"),
    ('vpsEL', fmt_int(round(vps['median_ER5_to_EL_vox_per_syn']))),
    ('vpsEPG', fmt_int(round(vps['median_ER5_to_EPG_vox_per_syn']))),
    ('vpsFold', f'{vps_ratio:.2f}'),
    ('hbEBPts', fmt_int(h2['n_eb_traced_synapse_points'])),
    ('fwEBLinks', fmt_int(h3['n_eb_S_directed_connector_links'])),
    ('hbObsR', f"{hb4['pooled_R_observed_EB']:.2f}"),
    ('hbSpaFour', f"{hb4['pooled_R_spatial_opportunity']:.2f}"),
    ('hbResFour', f"{hb4['pooled_R_residual_specificity']:.2f}"),
    ('hbCellFour', f"{hb4['cell_enrichment_test']['ratio_of_means']:.2f}"),
    ('hbCellFourCI', f"{hb4['cell_enrichment_test']['ratio_ci95'][0]:.2f}--{hb4['cell_enrichment_test']['ratio_ci95'][1]:.2f}"),
    ('fwObsR', f"{fw4['pooled_R_observed_EB']:.2f}"),
    ('fwSpaFour', f"{fw4['pooled_R_spatial_opportunity']:.2f}"),
    ('fwResFour', f"{fw4['pooled_R_residual_specificity']:.2f}"),
    ('fwCellFour', f"{fw4['cell_enrichment_test']['ratio_of_means']:.2f}"),
    ('fwCellFourCI', f"{fw4['cell_enrichment_test']['ratio_ci95'][0]:.2f}--{fw4['cell_enrichment_test']['ratio_ci95'][1]:.2f}"),
    ('cabERFiveTot', fmt_int(round(c4['total_ER5_EB_cable_um']))),
    ('cabExpEL', f"{c4['mean_ER5_cable_exposure_EL_um']:.2f}"),
    ('cabExpEPG', f"{c4['mean_ER5_cable_exposure_EPG_um']:.2f}"),
    ('cabExpRatioFour', f"{c4['cable_exposure_ratio_EL_over_EPG']:.2f}"),
    ('cabExpRatioTwo', f"{c2['cable_exposure_ratio_EL_over_EPG']:.2f}"),
    ('cabSynPoolFour', f"{c4['pooled_syn_per_overlap_ratio_EL_over_EPG']:.2f}"),
    ('cabSynCellFour', f"{c4['synapses_per_overlap_test']['ratio_of_means']:.2f}"),
    ('cabSynCellFourCI', f"{c4['synapses_per_overlap_test']['ratio_ci95'][0]:.2f}--{c4['synapses_per_overlap_test']['ratio_ci95'][1]:.2f}"),
    ('cabSynPoolTwo', f"{c2['pooled_syn_per_overlap_ratio_EL_over_EPG']:.2f}"),
    ('ringRho', f"{h5['spearman_rho_log2_residual']:.3f}"),
    ('ringRTen', f'{r_ten:.3f}'),
    ('erThreeMSpaHB', f"{r_tbl['ER3m']['hemibrain_R_spatial_4um']:.2f}"),
    ('erThreeMResHB', f"{r_tbl['ER3m']['hemibrain_R_residual_4um']:.2f}"),
    ('erThreeMSpaFW', f"{r_tbl['ER3m']['flywire_R_spatial_4um']:.2f}"),
    ('erThreeMResFW', f"{r_tbl['ER3m']['flywire_R_residual_4um']:.2f}"),
    ('erThreeAResHB', f"{r_tbl['ER3a']['hemibrain_R_residual_4um']:.2f}"),
    ('erThreeAResFW', f"{r_tbl['ER3a']['flywire_R_residual_4um']:.2f}"),
]

num_lines = ['\\newcommand{\\num}[1]{\\csname n@#1\\endcsname}']
num_lines += [f'\\expandafter\\def\\csname n@{k}\\endcsname{{{v}}}' for k, v in sorted(N.items())]
num_lines += [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in macros_3d]
w('numbers.tex', num_lines)

# Copy verified vector PDF figures from paper1_v3 and paper6_v1
for src_dir, src_fn, dst_fn in [
    (os.path.join(REPO, 'papers', 'paper1_v3'), 'fig1_cells.pdf', 'fig1_cells.pdf'),
    (os.path.join(REPO, 'papers', 'paper1_v3'), 'fig2_matrix.pdf', 'fig3_matrix.pdf'),
    (os.path.join(REPO, 'papers', 'paper1_v3'), 'fig3_budget_threshold.pdf', 'fig6_budget_threshold.pdf'),
    (P6_DIR, 'fig1_membrane_and_multiscale.pdf', 'fig2_membrane_and_multiscale.pdf'),
    (P6_DIR, 'fig2_cable_overlap_and_radial_shells.pdf', 'fig4_cable_overlap_and_radial_shells.pdf'),
    (P6_DIR, 'fig3_eleven_ring_classes_cross_brain.pdf', 'fig5_eleven_ring_classes_cross_brain.pdf'),
]:
    shutil.copyfile(os.path.join(src_dir, src_fn), os.path.join(HERE, dst_fn))

print('paper1_v4 tables, figures, and numbers.tex built:', len(N) + len(macros_3d), 'macros')
