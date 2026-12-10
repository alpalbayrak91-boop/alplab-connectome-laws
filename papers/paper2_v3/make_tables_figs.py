"""Build every table (tab_*.tex), figure (fig*.pdf) and the number macros (numbers.tex) of the paper
directly from the outputs of pipelines/paper2_controls_v3/ (controls.json, arrays.npz, column_replication.json).
No number is typed by hand. Run from this directory:  python make_tables_figs.py
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, '..', '..', 'pipelines', 'paper2_controls_v3')
R = json.load(open(os.path.join(P, 'controls.json'))); K = json.load(open(os.path.join(P, 'column_replication.json')))
Z = np.load(os.path.join(P, 'arrays.npz'))
COL = {'PTC': '#0072B2', 'DTC': '#D55E00', 'STC': '#009E73', 'ITC': '#CC79A7', 'EXC': '#7F7F7F'}   # Okabe-Ito
NAME = {'PTC': 'Perisomatic-targeting (PTC)', 'DTC': 'Distal-targeting (DTC)', 'STC': 'Sparsely targeting (STC)', 'ITC': 'Inhibitory-targeting (ITC)', 'EXC': 'Excitatory'}
def M(x): return '\\(' + x + '\\)'
def f1(x): return '--' if x is None else f'{x:.1f}'
def f2(x): return '--' if x is None else f'{x:.2f}'
def ci(c, f=f1): return '--' if c is None else f'{f(c[0])}--{f(c[1])}'
def fp(p):
    if p is None: return '--'
    if p >= 0.001: return f'{p:.2f}' if p >= 0.0095 else f'{p:.3f}'
    m, e = f'{p:.0e}'.split('e'); return M(f'{m}\\times10^{{{int(e)}}}')
def out(name, lines): open(os.path.join(HERE, name), 'w').write('\n'.join(lines) + '\n')

# ------------------------------------------------------------------ Table 1: classes
L = ['\\begin{tabular}{lrrrrrrr}', '\\toprule',
     'Presynaptic class & Cells & Connections & ' + M('D_L') + ' (\\textmu m) & 95\\% CI & ' + M('D_E') + ' (\\textmu m) & Path length (\\textmu m) & Target-soma dist.\\ (\\textmu m)\\\\', '\\midrule']
for c in ['PTC', 'DTC', 'STC', 'ITC', 'EXC']:
    v = R['main']['per_class'][c]
    L.append(f"{NAME[c]} & {v['n_cells']} & {v['n_connections']:,} & {f1(v['D_L_median'])} & {ci(v['D_L_ci95'])} & {f1(v['D_E_median'])} & {v['L_mean_median']:.0f} & {v['dpost_median']:.0f}\\\\".replace(',', '{,}'))
L += ['\\bottomrule', '\\end{tabular}']; out('tab_classes.tex', L)

# ------------------------------------------------------------------ Table 2: strata of spatial spread
L = ['\\begin{tabular}{lrrrrrrrr}', '\\toprule',
     '& \\multicolumn{2}{c}{Cells} & \\multicolumn{3}{c}{Median ' + M('D_L') + ' (\\textmu m)} & & & \\\\', '\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}',
     M('D_E') + ' stratum (\\textmu m) & PTC & DTC & PTC & DTC & Exc. & DTC/PTC & 95\\% CI & ' + M('p') + '\\\\', '\\midrule']
for b, o in R['strata_DE'].items():
    lo, hi = b.strip('[)').split(', '); lab = f'{float(lo):.0f}--{float(hi):.0f}' if hi != 'inf' else M('\\geq') + f'{float(lo):.0f}'
    L.append(f"{lab} & {o['n_a']} & {o['n_b']} & {f1(o['median_a'])} & {f1(o['median_b'])} & {f1(o['EXC']['median'])} & {f2(o['ratio_b_over_a'])} & {ci(o['ratio_ci95'], f2)} & {fp(o['mwu_p'])}\\\\")
L += ['\\bottomrule', '\\end{tabular}']; out('tab_strata.tex', L)

# ------------------------------------------------------------------ Table 3: regression
L = ['\\begin{tabular}{llrrr}', '\\toprule', 'Data & Covariates besides class & DTC/PTC fold & 95\\% CI & ' + M('p') + '\\\\', '\\midrule']
rows = [('unadjusted', 'none'), ('plus_k_L', M('\\log_2 k') + ', ' + M('\\log_2\\bar L')), ('target_distance_only', M('\\log_2') + ' target-soma distance'),
        ('plus_spread', M('\\log_2 D_E')), ('plus_spread_quadratic_k_L', M('\\log_2 D_E') + ' (quadratic), ' + M('\\log_2 k') + ', ' + M('\\log_2\\bar L')),
        ('plus_spread_quadratic_k_L_post', 'the above and ' + M('\\log_2') + ' target-soma distance')]
g = R['regression']
for i, (k, lab) in enumerate(rows):
    d = g[k]['DTC']; L.append(f"{'Main table' if i == 0 else ''} & {lab} & {f2(2 ** d['coef'])} & {f2(2 ** d['ci95'][0])}--{f2(2 ** d['ci95'][1])} & {fp(d['p'])}\\\\")
L.append('\\midrule')
for i, (k, lab) in enumerate([rows[0], rows[3], rows[4]]):
    d = K['regression'][k]; L.append(f"{'Column data' if i == 0 else ''} & {lab} & {f2(d['fold'])} & {f2(2 ** d['ci95'][0])}--{f2(2 ** d['ci95'][1])} & {fp(d['p'])}\\\\")
L += ['\\bottomrule', '\\end{tabular}']; out('tab_regression.tex', L)

# ------------------------------------------------------------------ Table 4: target compartment
L = ['\\begin{tabular}{lrrrrrrrrr}', '\\toprule',
     '& \\multicolumn{3}{c}{Cells} & \\multicolumn{3}{c}{Median ' + M('D_L') + ' (\\textmu m)} & \\multicolumn{3}{c}{Median ' + M('D_E') + ' (\\textmu m)}\\\\',
     '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}', 'Mean distance of siblings from target soma & PTC & DTC & Exc. & PTC & DTC & Exc. & PTC & DTC & Exc.\\\\', '\\midrule']
for cn, o in R['compartment'].items():
    lab = cn.replace('um', '\\textmu m').replace('<', M('<')).replace('>', M('>'))
    L.append(f"{lab} & " + ' & '.join(str(o[c]['n_cells']) for c in ['PTC', 'DTC', 'EXC']) + ' & ' + ' & '.join(f1(o[c]['D_L_median']) for c in ['PTC', 'DTC', 'EXC']) + ' & ' + ' & '.join(f1(o[c]['D_E_median']) for c in ['PTC', 'DTC', 'EXC']) + '\\\\')
L += ['\\bottomrule', '\\end{tabular}']; out('tab_compartment.tex', L)

# ------------------------------------------------------------------ number macros used in the text
mt = R['main']['tests']; W = R['within_cell_null']; rep = R['replication']; pc = R['main']['per_class']
def cmp_macros(pref, o, f=f1):
    d = {pref + 'A': f(o['median_a']), pref + 'B': f(o['median_b'])}
    if 'ratio_b_over_a' in o: d.update({pref + 'R': f2(o['ratio_b_over_a']), pref + 'CI': ci(o['ratio_ci95'], f2), pref + 'P': fp(o['mwu_p']), pref + 'AUC': f2(o['auc_b_gt_a'])})
    d.update({pref + 'NA': str(o['n_a']), pref + 'NB': str(o['n_b'])}); return d
N = {}
I = R['input']; S_ = R['sanity']
N.update(nSynTable=f"{I['n_synapses_table']:,}", nSynPos=f"{I['n_with_position']:,}", nSynL=f"{I['n_with_path_length']:,}", nSynGood=f"{I['n_snap_le_5um']:,}",
         nCellsProof=f"{I['n_cells_axon_and_dendrite_proofread']:,}", nCellsTable=f"{I['n_cells_table']:,}", nPreCells=f"{S_['n_presyn_cells_with_synapses']:,}",
         nConn=f"{R['connections']['n_multisynapse_connections']:,}", snapMed=f2(S_['snap_axon_um_median']), snapP=f1(S_['snap_axon_um_p99']),
         tortMed=f2(S_['path_over_euclid_quantiles_1_50_99'][1]), minTort=f2(S_['min_path_over_euclid']),
         nConnPTC=f"{R['connections']['by_presyn_class_and_target']['PTC->EXC']:,}", nConnDTC=f"{R['connections']['by_presyn_class_and_target']['DTC->EXC']:,}",
         nConnEXC=f"{R['connections']['by_presyn_class_and_target']['EXC->EXC']:,}")
N.update(cmp_macros('mainDL', mt['PTC_vs_DTC_D_L'])); N.update(cmp_macros('mainDE', mt['PTC_vs_DTC_D_E'])); N.update(cmp_macros('mainSD', mt['PTC_vs_DTC_SD_L']))
N.update(cmp_macros('mainLm', mt['PTC_vs_DTC_L_mean'], lambda x: f'{x:.0f}')); N.update(cmp_macros('excDL', mt['PTC_vs_EXC_D_L'])); N.update(cmp_macros('excDE', mt['PTC_vs_EXC_D_E']))
N.update(mainDLciA=ci(mt['PTC_vs_DTC_D_L']['median_a_ci95']), mainDLciB=ci(mt['PTC_vs_DTC_D_L']['median_b_ci95']),
         kruskalP=fp(R['main']['kruskal_inh_types_p']), rhoCell=f2(R['main']['spearman_cell_DL_vs_DE_ptc_dtc'][0]), rhoConn=f2(R['main']['spearman_connection_DL_vs_DE_ptc_dtc']),
         dpostPTC=f"{pc['PTC']['dpost_median']:.0f}", dpostDTC=f"{pc['DTC']['dpost_median']:.0f}", stcDL=f1(pc['STC']['D_L_median']), itcDL=f1(pc['ITC']['D_L_median']),
         stcN=str(pc['STC']['n_cells']), itcN=str(pc['ITC']['n_cells']), stcCI=ci(pc['STC']['D_L_ci95']), itcCI=ci(pc['ITC']['D_L_ci95']))
for v, tag in [('0.25', 'Slow'), ('0.5', 'Mid'), ('1.5', 'Fast')]:
    N['tP' + tag] = f"{R['time_conversion'][v]['PTC']:.0f}"; N['tD' + tag] = f"{R['time_conversion'][v]['DTC']:.0f}"
rg = R['regression']
for k, tag in [('unadjusted', 'regU'), ('plus_k_L', 'regKL'), ('plus_spread', 'regS'), ('plus_spread_quadratic_k_L', 'regSQ'), ('target_distance_only', 'regT')]:
    d = rg[k]['DTC']; N[tag] = f2(2 ** d['coef']); N[tag + 'CI'] = f"{f2(2 ** d['ci95'][0])}--{f2(2 ** d['ci95'][1])}"; N[tag + 'P'] = fp(d['p']); N[tag + 'Rsq'] = f2(rg[k]['r2'])
N.update(regN=f"{rg['unadjusted']['n']:,}", regG=str(rg['unadjusted']['n_clusters']))
d = R['regression_with_exc']['plus_spread_quadratic_k_L']['EXCpre']; N.update(regExc=f2(2 ** d['coef']), regExcCI=f"{f2(2 ** d['ci95'][0])}--{f2(2 ** d['ci95'][1])}", regExcP=fp(d['p']))
sh = R['strata_DE_share']
N.update(shareSmallPTC=f"{100 * sum(sh['PTC'][b] for b in list(sh['PTC'])[:3]):.0f}", shareSmallDTC=f"{100 * sum(sh['DTC'][b] for b in list(sh['DTC'])[:3]):.0f}",
         shareLargePTC=f"{100 * sh['PTC']['[80.0, inf)']:.0f}", shareLargeDTC=f"{100 * sh['DTC']['[80.0, inf)']:.0f}")
cs = R['compartment_share']
N.update(compPeriPTC=f"{100 * cs['PTC']['perisomatic (<15 um)']:.0f}", compProxPTC=f"{100 * cs['PTC']['proximal (15-50 um)']:.0f}", compDistPTC=f"{100 * cs['PTC']['distal (>50 um)']:.0f}",
         compDistDTC=f"{100 * cs['DTC']['distal (>50 um)']:.0f}", compDistEXC=f"{100 * cs['EXC']['distal (>50 um)']:.0f}")
cd = R['compartment']['distal (>50 um)']; cpx = R['compartment']['proximal (15-50 um)']
N.update(cmp_macros('distDL', cd['PTC_vs_DTC'])); N.update(cmp_macros('distDE', cd['PTC_vs_DTC_D_E'])); N.update(cmp_macros('distExc', cd['PTC_vs_EXC']))
N.update(cmp_macros('proxDL', cpx['PTC_vs_DTC'])); N.update(cmp_macros('proxDE', cpx['PTC_vs_DTC_D_E'])); N.update(cmp_macros('proxExc', cpx['PTC_vs_EXC']))
for c in ['PTC', 'DTC', 'EXC']:
    v = W['per_class'][c]
    N['null' + c + 'n'] = str(v['n_cells']); N['null' + c + 'ratio'] = f2(v['obs_over_null_median']); N['null' + c + 'ratioCI'] = ci(v['obs_over_null_ci95'], f2)
    N['null' + c + 'pct'] = f"{v['pct_mean_median']:.3f}"; N['null' + c + 'pctCI'] = f"{v['pct_ci95'][0]:.3f}--{v['pct_ci95'][1]:.3f}"; N['null' + c + 'W'] = fp(v['wilcoxon_p_vs_0.5'])
    N['null' + c + 'obs'] = f1(v['obs_median_um']); N['null' + c + 'exp'] = f1(v['null_matched_median_um'])
N.update(nullPDp=fp(W['PTC_vs_DTC_obs_over_null']['mwu_p']), nullPDpctP=fp(W['PTC_vs_DTC_pct']['mwu_p']))
pb = {int(o['bin_lo_um']): o for o in W['per_bin_PTC_vs_DTC']}
for lo, tag in [(10, 'binTen'), (50, 'binFifty'), (100, 'binHundred'), (200, 'binTwoHundred')]:
    o = pb[lo]['nonsibling']; N.update(cmp_macros(tag + 'NS', o)); N.update(cmp_macros(tag + 'S', pb[lo]['sibling']))
big = [o['nonsibling']['ratio_b_over_a'] for lo, o in pb.items() if 32 <= lo <= 130]; N.update(nsRatioLo=f2(min(big)), nsRatioHi=f2(max(big)))
small = [o['nonsibling']['ratio_b_over_a'] for lo, o in pb.items() if lo < 25]; N.update(nsSmallLo=f2(min(small)), nsSmallHi=f2(max(small)))
for k, tag in [('k = 2 only', 'repKtwo'), ('k >= 3', 'repKthree'), ('inhibitory targets', 'repInh'), ('presynaptic soma in L2/3', 'repLa'), ('presynaptic soma in L4', 'repLb'),
               ('presynaptic soma in L5/6', 'repLc'), ('axon partially extended', 'repPart'), ('axon fully extended', 'repFull'),
               ('all sibling synapses within 1 um of the skeleton', 'repSnap'), ('mean path length 150-300 um', 'repLen')]:
    N.update(cmp_macros(tag, rep[k]['D_L'])); N.update(cmp_macros(tag + 'E', rep[k]['D_E']))
allr = [v['D_L']['ratio_b_over_a'] for k, v in rep.items() if 'ratio_b_over_a' in v['D_L']]; N.update(repMin=f2(min(allr)), repMax=f2(max(allr)), repCount=str(len(allr)))
N.update(cmp_macros('sensTen', R['sensitivity']['min_conn_10']['D_L'])); N.update(cmp_macros('sensMean', R['sensitivity']['cell_mean_instead_of_median']))
# column data
x = K['cross_check_main_table']
N.update(colSyn=f"{K['input']['n_synapses']:,}", colCells=str(K['input']['n_presyn_cells']), colConn=f"{K['connections']['n_multisynapse_connections_exc_targets']:,}",
         colShared=f"{x['n_shared_synapses_compared']:,}", colAbsMed=f"{x['abs_diff_um_quantiles_50_90_99'][0]:.3f}", colAbsNinety=f1(x['abs_diff_um_quantiles_50_90_99'][1]),
         colFracBig=f"{100 * x['frac_abs_diff_gt_10um']:.1f}", colR=f"{x['pearson_r']:.3f}", colCellRho=f2(x['spearman']), colCellN=str(x['n_cells_matched_by_shared_synapses']),
         colLabel=f"{100 * x['label_agreement']:.0f}", colCellsBoth=str(x['n_presyn_cells_in_both']),
         colClumpPTC=f2(K['authors_clumped_fraction_per_cell_median']['PTC']), colClumpDTC=f2(K['authors_clumped_fraction_per_cell_median']['DTC']), colClumpP=fp(K['authors_clumped_PTC_vs_DTC']['mwu_p']),
         colRegU=f2(K['regression']['unadjusted']['fold']), colRegS=f2(K['regression']['plus_spread']['fold']), colRegSP=fp(K['regression']['plus_spread']['p']),
         colRegSQ=f2(K['regression']['plus_spread_quadratic_k_L']['fold']), colRegSQP=fp(K['regression']['plus_spread_quadratic_k_L']['p']),
         colRhoClump=f2(K['spearman_connection_D_L_vs_clumped_fraction']), colSnapMed=f2(K['skeletons']['snap_um_median']))
N.update(cmp_macros('colDL', K['PTC_vs_DTC_D_L'])); N.update(cmp_macros('colDE', K['PTC_vs_DTC_D_E']))
out('numbers.tex', ['% generated by make_tables_figs.py; do not edit'] + [f'\\newcommand{{\\{k}}}{{{v}}}'.replace(',', '{,}') for k, v in N.items()])
assert all(k.isalpha() for k in N), [k for k in N if not k.isalpha()]

# ------------------------------------------------------------------ figures
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'axes.linewidth': 0.6, 'legend.frameon': False})
rng = np.random.default_rng(1)
def strip(ax, x, y, c, w=0.28, s=9, a=0.6, hb=0.36):
    ax.scatter(x + rng.uniform(-w, w, len(y)), y, s=s, color=c, alpha=a, linewidths=0, zorder=2)
    ax.plot([x - hb, x + hb], [np.median(y)] * 2, color='k', lw=1.4, zorder=3)

# Fig 1: main effect and its relation to spatial spread
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={'width_ratios': [1.25, 1.25, 1.3]})
for ax, q, lab in [(axes[0], 'D_L', ''), (axes[1], 'D_E', '')]:
    for i, c in enumerate(['PTC', 'DTC', 'STC', 'ITC', 'EXC']):
        y = Z[f'cell_{c}_{q}']; strip(ax, i, np.maximum(y, 1.0), COL[c], s=4 if c == 'EXC' else 9, a=0.35 if c == 'EXC' else 0.65)
    ax.set_yscale('log'); ax.set_ylim(1, 400); ax.set_xticks(range(5)); ax.set_xticklabels(['PTC', 'DTC', 'STC', 'ITC', 'Exc.'])
    ax.set_yticks([1, 3, 10, 30, 100, 300]); ax.set_yticklabels(['1', '3', '10', '30', '100', '300'])
    ax.set_xlabel('Presynaptic class'); ax.set_xlim(-0.6, 4.6)
ax = axes[2]
ax.scatter(Z['cell_EXC_D_E'], np.maximum(Z['cell_EXC_D_L'], 1), s=3, color=COL['EXC'], alpha=0.25, linewidths=0, label='Exc.')
for c in ['DTC', 'PTC']: ax.scatter(Z[f'cell_{c}_D_E'], Z[f'cell_{c}_D_L'], s=10, color=COL[c], alpha=0.75, linewidths=0, label=c)
ax.plot([1, 400], [1, 400], color='k', lw=0.6, ls=':'); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(3, 400); ax.set_ylim(1, 400)
ax.set_xticks([3, 10, 30, 100, 300]); ax.set_xticklabels(['3', '10', '30', '100', '300']); ax.set_yticks([1, 3, 10, 30, 100, 300]); ax.set_yticklabels(['1', '3', '10', '30', '100', '300'])
ax.set_xlabel('Sibling spatial spread ' + chr(36) + 'D_E' + chr(36) + ' (µm)'); ax.set_ylabel('Path-length dispersion ' + chr(36) + 'D_L' + chr(36) + ' (µm)')
ax.legend(loc='upper left', handletextpad=0.1, borderpad=0.1, markerscale=1.5)
for ax, t in zip(axes, 'ABC'): ax.set_title(t, loc='left', fontweight='bold', fontsize=9)
axes[0].set_ylabel('Sibling path-length dispersion ' + chr(36) + 'D_L' + chr(36) + ' (µm)'); axes[1].set_ylabel('Sibling spatial spread ' + chr(36) + 'D_E' + chr(36) + ' (µm)')
fig.tight_layout(w_pad=1.0); fig.savefig(os.path.join(HERE, 'fig1_main.pdf')); plt.close(fig)

# Fig 2: controls for spatial spread
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.85), gridspec_kw={'width_ratios': [1.35, 1.5, 0.95]})
ax = axes[0]; labs = []
for i, b in enumerate(R['strata_DE']):
    for j, c in enumerate(['PTC', 'DTC']):
        y = Z[f'strat_{b}_{c}']; strip(ax, i + (j - 0.5) * 0.42, np.maximum(y, 0.5), COL[c], w=0.13, s=3, a=0.5, hb=0.18)
    lo, hi = b.strip('[)').split(', '); labs.append(f'{float(lo):.0f}–{float(hi):.0f}' if hi != 'inf' else f'≥{float(lo):.0f}')
ax.set_yscale('log'); ax.set_ylim(0.5, 400); ax.set_yticks([1, 3, 10, 30, 100, 300]); ax.set_yticklabels(['1', '3', '10', '30', '100', '300'])
ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, fontsize=6.5, rotation=35); ax.set_xlabel('Stratum of sibling spatial spread ' + chr(36) + 'D_E' + chr(36) + ' (µm)')
ax.set_ylabel('Cell median ' + chr(36) + 'D_L' + chr(36) + ' within stratum (µm)')
for c in ['PTC', 'DTC']: ax.scatter([], [], s=12, color=COL[c], label=c)
ax.legend(loc='upper left', handletextpad=0.1, borderpad=0.1)
ax = axes[1]; bins = Z['null_bins']; ctr = np.sqrt(np.maximum(bins[:-1], 1.0) * np.minimum(bins[1:], 550.0))
for c in ['PTC', 'DTC']:
    cu = Z[f'curve_{c}']
    for j, (ls, mk, nm) in enumerate([('--', None, 'different targets'), ('-', 'o', 'same target (siblings)')]):
        ok = np.isfinite(cu[:, j, :]).sum(0) >= 20
        md = np.array([np.nanmedian(cu[:, j, i]) if ok[i] else np.nan for i in range(len(ctr))])
        q1 = np.array([np.nanpercentile(cu[:, j, i], 25) if ok[i] else np.nan for i in range(len(ctr))]); q3 = np.array([np.nanpercentile(cu[:, j, i], 75) if ok[i] else np.nan for i in range(len(ctr))])
        ax.plot(ctr, md, ls=ls, marker=mk, ms=2.5, color=COL[c], lw=1.1, label=f'{c}, {nm}')
        if j == 0: ax.fill_between(ctr, q1, q3, color=COL[c], alpha=0.15, lw=0)
ax.plot([1, 500], [1, 500], color='k', lw=0.6, ls=':'); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1, 500); ax.set_ylim(0.7, 500)
ax.set_xticks([1, 3, 10, 30, 100, 300]); ax.set_xticklabels(['1', '3', '10', '30', '100', '300']); ax.set_yticks([1, 3, 10, 30, 100, 300]); ax.set_yticklabels(['1', '3', '10', '30', '100', '300'])
ax.set_xlabel('Euclidean separation of two boutons\nof the same axon (µm)'); ax.set_ylabel('Median path-length difference (µm)'); ax.legend(loc='lower right', fontsize=6.3, handlelength=2.2, borderpad=0.1, labelspacing=0.25)
ax = axes[2]
for i, c in enumerate(['PTC', 'DTC', 'EXC']): strip(ax, i, Z[f'null_{c}_obs_over_null'], COL[c], s=6)
ax.axhline(1, color='k', lw=0.6, ls=':'); ax.set_yscale('log'); ax.set_ylim(0.3, 3); ax.set_yticks([0.3, 0.5, 1, 2, 3]); ax.set_yticklabels(['0.3', '0.5', '1', '2', '3']); ax.minorticks_off()
ax.set_xticks(range(3)); ax.set_xticklabels(['PTC', 'DTC', 'Exc.']); ax.set_xlim(-0.6, 2.6); ax.set_xlabel('Presynaptic class')
ax.set_ylabel('Sibling / matched non-sibling\npath-length difference (per cell)')
for ax, t in zip(axes, 'ABC'): ax.set_title(t, loc='left', fontweight='bold', fontsize=9)
fig.tight_layout(w_pad=0.8); fig.savefig(os.path.join(HERE, 'fig2_controls.pdf')); plt.close(fig)

# Fig 3: replication forest (ratio DTC/PTC of cell medians, with bootstrap CI), for D_L and D_E
keys = [k for k in rep if 'ratio_b_over_a' in rep[k]['D_L']]
rowsF = [(k, rep[k]['D_L'], rep[k]['D_E']) for k in keys] + [('column data (authors\' labels and skeleton files)', K['PTC_vs_DTC_D_L'], K['PTC_vs_DTC_D_E'])]
fig, ax = plt.subplots(figsize=(6.6, 0.21 * len(rowsF) + 0.9))
for i, (k, a, b) in enumerate(rowsF):
    y = len(rowsF) - 1 - i
    for o, col, dy, mk in [(a, '#000000', 0.16, 'o'), (b, '#999999', -0.16, 's')]:
        ax.plot(o['ratio_ci95'], [y + dy] * 2, color=col, lw=1.0); ax.plot([o['ratio_b_over_a']], [y + dy], mk, color=col, ms=3.5)
    ax.text(4.9, y, f"{a['n_a']} / {a['n_b']}", va='center', ha='left', fontsize=6.5)
ax.text(4.9, len(rowsF) - 0.25, 'cells PTC / DTC', va='bottom', ha='left', fontsize=6.5)
ax.axvline(1, color='k', lw=0.6, ls=':'); ax.set_yticks(range(len(rowsF))); ax.set_yticklabels([k.replace(' um', ' µm').replace('>=', '≥') for k, _, _ in rowsF][::-1], fontsize=7)
ax.set_xscale('log'); ax.set_xlim(0.8, 4.8); ax.set_xticks([1, 1.5, 2, 3, 4]); ax.set_xticklabels(['1', '1.5', '2', '3', '4']); ax.minorticks_off(); ax.set_ylim(-0.7, len(rowsF) - 0.3)
ax.set_xlabel('Ratio of cell medians, DTC / PTC (95% bootstrap CI)')
ax.plot([], [], 'o-', color='#000000', ms=3.5, lw=1, label='path-length dispersion ' + chr(36) + 'D_L' + chr(36)); ax.plot([], [], 's-', color='#999999', ms=3.5, lw=1, label='spatial spread ' + chr(36) + 'D_E' + chr(36))
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'fig3_replication.pdf')); plt.close(fig)
print('tables, numbers.tex and figures written:', len(N), 'macros')
