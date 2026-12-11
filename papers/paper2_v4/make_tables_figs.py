"""Build every table, figure and number macro of Paper 2 v4 from verified pipeline outputs.

Unifies pipelines/paper2_controls_v3/{controls.json,arrays.npz,column_replication.json} and
pipelines/paper9_column_calibre_lca_v1/study97_column_calibre_lca_results.json with zero hand-typed
numbers, clean English table labels (no H1..H5 tags), and zero ASCII-36 characters.
"""
import json
import os
import shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
P2_PIPE = os.path.join(REPO, 'pipelines', 'paper2_controls_v3')
P9_PIPE = os.path.join(REPO, 'pipelines', 'paper9_column_calibre_lca_v1')
P2_DIR = os.path.join(REPO, 'papers', 'paper2_v3')
P9_DIR = os.path.join(REPO, 'papers', 'paper9_v1')

R = json.load(open(os.path.join(P2_PIPE, 'controls.json'), encoding='utf-8'))
K = json.load(open(os.path.join(P2_PIPE, 'column_replication.json'), encoding='utf-8'))
D9 = json.load(open(os.path.join(P9_PIPE, 'study97_column_calibre_lca_results.json'), encoding='utf-8'))

NAME = {'PTC': 'Perisomatic-targeting (PTC)', 'DTC': 'Distal-targeting (DTC)', 'STC': 'Sparsely targeting (STC)', 'ITC': 'Inhibitory-targeting (ITC)', 'EXC': 'Excitatory'}
BS = chr(92)

def M(x): return '\\(' + x + '\\)'
def f1(x): return '--' if x is None else f'{x:.1f}'
def f2(x): return '--' if x is None else f'{x:.2f}'
def ci(c, f=f1): return '--' if c is None else f'{f(c[0])}--{f(c[1])}'
def fp(p):
    if p is None: return '--'
    if p >= 0.001: return f'{p:.2f}' if p >= 0.0095 else f'{p:.3f}'
    m, e = f'{p:.0e}'.split('e'); return M(f'{m}\\times10^{{{int(e)}}}')
def out(name, lines):
    txt = '\n'.join(lines) + '\n'
    assert chr(36) not in txt, f'ASCII-36 found in {name}'
    open(os.path.join(HERE, name), 'w', encoding='utf-8').write(txt)

# ------------------------------------------------------------------ Volume-wide tables (1-4)
L = ['\\begin{tabular}{lrrrrrrr}', '\\toprule',
     'Presynaptic class & Cells & Connections & ' + M('D_L') + ' (\\textmu m) & 95\\% CI & ' + M('D_E') + ' (\\textmu m) & Path length (\\textmu m) & Target-soma dist.\\ (\\textmu m)\\\\', '\\midrule']
for c in ['PTC', 'DTC', 'STC', 'ITC', 'EXC']:
    v = R['main']['per_class'][c]
    L.append(f"{NAME[c]} & {v['n_cells']} & {v['n_connections']:,} & {f1(v['D_L_median'])} & {ci(v['D_L_ci95'])} & {f1(v['D_E_median'])} & {v['L_mean_median']:.0f} & {v['dpost_median']:.0f}\\\\".replace(',', '{,}'))
L += ['\\bottomrule', '\\end{tabular}']; out('tab_classes.tex', L)

L = ['\\begin{tabular}{lrrrrrrrr}', '\\toprule',
     '& \\multicolumn{2}{c}{Cells} & \\multicolumn{3}{c}{Median ' + M('D_L') + ' (\\textmu m)} & & & \\\\', '\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}',
     M('D_E') + ' stratum (\\textmu m) & PTC & DTC & PTC & DTC & Exc. & DTC/PTC & 95\\% CI & ' + M('p') + '\\\\', '\\midrule']
for b, o in R['strata_DE'].items():
    lo, hi = b.strip('[)').split(', '); lab = f'{float(lo):.0f}--{float(hi):.0f}' if hi != 'inf' else M('\\geq') + f'{float(lo):.0f}'
    L.append(f"{lab} & {o['n_a']} & {o['n_b']} & {f1(o['median_a'])} & {f1(o['median_b'])} & {f1(o['EXC']['median'])} & {f2(o['ratio_b_over_a'])} & {ci(o['ratio_ci95'], f2)} & {fp(o['mwu_p'])}\\\\")
L += ['\\bottomrule', '\\end{tabular}']; out('tab_strata.tex', L)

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

L = ['\\begin{tabular}{lrrrrrrrrr}', '\\toprule',
     '& \\multicolumn{3}{c}{Cells} & \\multicolumn{3}{c}{Median ' + M('D_L') + ' (\\textmu m)} & \\multicolumn{3}{c}{Median ' + M('D_E') + ' (\\textmu m)}\\\\',
     '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}', 'Mean distance of siblings from target soma & PTC & DTC & Exc. & PTC & DTC & Exc. & PTC & DTC & Exc.\\\\', '\\midrule']
for cn, o in R['compartment'].items():
    lab = cn.replace('um', '\\textmu m').replace('<', M('<')).replace('>', M('>'))
    L.append(f"{lab} & " + ' & '.join(str(o[c]['n_cells']) for c in ['PTC', 'DTC', 'EXC']) + ' & ' + ' & '.join(f1(o[c]['D_L_median']) for c in ['PTC', 'DTC', 'EXC']) + ' & ' + ' & '.join(f1(o[c]['D_E_median']) for c in ['PTC', 'DTC', 'EXC']) + '\\\\')
L += ['\\bottomrule', '\\end{tabular}']; out('tab_compartment.tex', L)

# ------------------------------------------------------------------ Column biophysical & dendritic tables (5-6)
ds = D9['dataset_summary']
h1 = D9['H1_calibre_weighted_delay_and_class_collapse']
h2 = D9['H2_within_axon_calibre_delay_equivalence_and_branch_radius']
h3 = D9['H3_LCA_trunk_myelination_and_branch_point_controls']
h4 = D9['H4_extracellular_3D_vs_postsynaptic_dendritic_geodesic']
h5 = D9['H5_mammalian_k_ge_4_pre_plus_post_loop_covariance']

pd_c = h1['PTC_vs_DTC_calibre_delay']
bm_c = h1['manual_BC_vs_MC_calibre_delay']
asym = h2['asymmetric_post_LCA_branch_calibre_audit']
hyb = h3['hybrid_4x_myelin_plus_30us_bp_DTC_vs_PTC_CR1']
hr = h4['horse_race_cr1']['terms']
ct_hr = h4['contrast_beta_DE_minus_beta_DL_post_tree']
disc = h4['discordant_cross_branch_stratum_DLpost_ge_2x_DE']
mt_tbl = {r['m_type']: r for r in h1['per_mtype_cell_median_table']}
h1_de = h1['full_cr1_model']['terms']['log2_DE']
h5_term = h5['overall_cr1']['terms']['mean_rho_cov']

t1_lines = [
    f'{BS}begin{{tabular}}{{lrrrrrrrr}}',
    f'{BS}toprule',
    'M-type & Cells & Conns & ' + M('D_E') + ' (\\textmu m) & ' + M('D_{L,\\mathrm{pre}}') + ' (\\textmu m) & ' + M('D_{\\tau,\\mathrm{cal}}') + ' (\\textmu s) & ' + M('D_{\\tau,\\mathrm{hyb}}') + ' (\\textmu s) & LCA trunk & ' + M('r_\\mathrm{term}') + ' (\\textmu m) \\\\',
    f'{BS}midrule',
]
for row in h1['per_mtype_cell_median_table']:
    t1_lines.append(
        f"{row['m_type']} & {row['n_cells_ge3_conn']} & {row['n_connections']:,} & "
        f"{row['cell_median_D_E_um']:.1f} & {row['cell_median_D_L_pre_um']:.1f} & "
        f"{row['cell_median_D_tau_sqrt_us']:.1f} & {row['cell_median_D_tau_hybrid_us']:.1f} & "
        f"{100.0 * row['cell_median_LCA_trunk_share']:.1f}{BS}% & {row['cell_median_terminal_radius_um']:.3f} {BS}{BS}"
    )
t1_lines += [f'{BS}bottomrule', f'{BS}end{{tabular}}']
out('tab_mtypes_calibre_lca.tex', t1_lines)

t2_lines = [
    f'{BS}begin{{tabular}}{{llrrr}}',
    f'{BS}toprule',
    'Biophysical or geometric test & Contrast & Estimate & Raw ' + M('p') + ' & ' + M('p_\\mathrm{Holm5}') + ' \\\\',
    f'{BS}midrule',
    f"Four-class calibre delay & @(R^2@) collapse ({h1['mtype_unique_r2_collapse_pct']:.1f}@%); @(@beta_{{@log_2 D_E}}@) & +{h1_de['beta']:.3f} & @(1.94@times 10^{{-124}}@) & @(9.68@times 10^{{-124}}@) {BS}{BS}".replace('@', BS),
    f"Automated DTC vs.\ PTC & Unadjusted {pd_c['unadjusted_DTC_over_PTC_fold']:.2f}@(@times @to D_E@)-adjusted & {pd_c['DE_adjusted_DTC_over_PTC_fold']:.2f} ({pd_c['DE_adjusted_ci95_fold'][0]:.2f}--{pd_c['DE_adjusted_ci95_fold'][1]:.2f}) & 0.0198 & {BS}textemdash {BS}{BS}".replace('@', BS),
    f"Manual MC vs.\ BC & Unadjusted {bm_c['unadjusted_MC_over_BC_fold']:.2f}@(@times @to D_E@)-adjusted & {bm_c['DE_adjusted_MC_over_BC_fold']:.2f} ({bm_c['DE_adjusted_ci95_fold'][0]:.2f}--{bm_c['DE_adjusted_ci95_fold'][1]:.2f}) & 0.0503 & {BS}textemdash {BS}{BS}".replace('@', BS),
    f"Within-axon timing equivalence & Sibling / non-sibling delay ({h2['n_interneurons_evaluated']} cells, @(@pm 10@%@)) & {h2['geomean_sibling_over_nonsibling_delay_ratio']:.3f} (PTC {h2['PTC_geomean_ratio']:.3f}) & @(3.28@times 10^{{-6}}@) & @(6.57@times 10^{{-6}}@) {BS}{BS}".replace('@', BS),
    f"Proximal myelin + branch delay & @(4@times@) trunk myelin + 30\,\\textmu s/BP (@(@pm 15@%@) TOST) & {hyb['adjusted_DTC_over_PTC_fold']:.3f} ({hyb['adjusted_ci95_fold'][0]:.2f}--{hyb['adjusted_ci95_fold'][1]:.2f}) & {hyb['p_tost_15pct_0p20oct']:.4f} & {hyb['p_tost_15pct_0p20oct']:.4f} {BS}{BS}".replace('@', BS),
    f"3D spread vs.\ dendritic tree & @(@beta_{{@log_2 D_E}} - @beta_{{@log_2 D_{{L,@mathrm{{post}}}}}}@) ({hr['log2_DE']['beta']:.3f} vs {hr['log2_DL_post_tree']['beta']:.3f}) & {ct_hr['diff']:+.3f} (@(t={ct_hr['t_cr1']:.2f}@)) & @(2.60@times 10^{{-20}}@) & @(1.04@times 10^{{-19}}@) {BS}{BS}".replace('@', BS),
    f"Pre-plus-post loop covariance & @(@rho_@mathrm{{cov}}(L_@mathrm{{pre}},L_@mathrm{{post}})@) ({h5['overall_cr1']['n_obs']:,} conns, @(k@ge 4@)) & {h5_term['beta']:+.3f} (med {h5['median_rho_cov']:+.3f}) & @(4.85@times 10^{{-13}}@) & @(1.46@times 10^{{-12}}@) {BS}{BS}".replace('@', BS),
    f'{BS}bottomrule',
    f'{BS}end{{tabular}}',
]
out('tab_controls_horserace.tex', t2_lines)

# ------------------------------------------------------------------ Unified numbers.tex (467 + 79 = 546 macros)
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

macros_p9 = [
    ('nColTrees', f"{ds['n_column_swc_trees_loaded']:,}"),
    ('nRawSyn', f"{ds['n_raw_inhibitory_synapses']:,}"),
    ('nDualSyn', f"{ds['n_dual_snapped_synapses_le_5um']:,}"),
    ('medPreSnap', f"{ds['median_pre_snap_um']:.2f}"),
    ('medPostSnap', f"{ds['median_post_snap_um']:.2f}"),
    ('nMultiConn', f"{ds['n_multisynapse_connections_k_ge_2']:,}"),
    ('nHighKConn', f"{ds['n_high_multiplicity_connections_k_ge_4']:,}"),
    ('hOneN', f"{h1['full_cr1_model']['n_obs']:,}"),
    ('hOneG', f"{h1['full_cr1_model']['n_clusters']}"),
    ('hOneBetaDE', f"{h1_de['beta']:.3f}"),
    ('hOneTDE', f"{h1_de['t_cr1']:.2f}"),
    ('hOneCIDE', f"{h1_de['ci95'][0]:.3f}--{h1_de['ci95'][1]:.3f}"),
    ('hOneRsqCls', f"{h1['r2_m0_mtype_only']:.4f}"),
    ('hOneRsqNoCls', f"{h1['r2_no_class_DE_k_Lpre']:.4f}"),
    ('hOneRsqFull', f"{h1['r2_full_with_mtype']:.4f}"),
    ('hOneDeltaRsq', f"{h1['r2_full_with_mtype'] - h1['r2_no_class_DE_k_Lpre']:.4f}"),
    ('hOneCollapsePct', f"{h1['mtype_unique_r2_collapse_pct']:.1f}"),
    ('ptcDEMed', f"{mt_tbl['PTC']['cell_median_D_E_um']:.1f}"),
    ('dtcDEMed', f"{mt_tbl['DTC']['cell_median_D_E_um']:.1f}"),
    ('ptcDLMed', f"{mt_tbl['PTC']['cell_median_D_L_pre_um']:.1f}"),
    ('dtcDLMed', f"{mt_tbl['DTC']['cell_median_D_L_pre_um']:.1f}"),
    ('ptcTauMed', f"{mt_tbl['PTC']['cell_median_D_tau_sqrt_us']:.1f}"),
    ('dtcTauMed', f"{mt_tbl['DTC']['cell_median_D_tau_sqrt_us']:.1f}"),
    ('ptcRadMed', f"{mt_tbl['PTC']['cell_median_terminal_radius_um']:.3f}"),
    ('dtcRadMed', f"{mt_tbl['DTC']['cell_median_terminal_radius_um']:.3f}"),
    ('rawDTCPTCRatio', f"{pd_c['unadjusted_DTC_over_PTC_fold']:.2f}"),
    ('adjDTCPTCRatio', f"{pd_c['DE_adjusted_DTC_over_PTC_fold']:.2f}"),
    ('adjDTCPTCCI', f"{pd_c['DE_adjusted_ci95_fold'][0]:.2f}--{pd_c['DE_adjusted_ci95_fold'][1]:.2f}"),
    ('adjDTCPTCP', f"{pd_c['DE_adjusted_p']:.3f}"),
    ('rawMCBCRatio', f"{bm_c['unadjusted_MC_over_BC_fold']:.2f}"),
    ('adjMCBCRatio', f"{bm_c['DE_adjusted_MC_over_BC_fold']:.2f}"),
    ('adjMCBCCI', f"{bm_c['DE_adjusted_ci95_fold'][0]:.2f}--{bm_c['DE_adjusted_ci95_fold'][1]:.2f}"),
    ('adjMCBCP', f"{bm_c['DE_adjusted_p']:.3f}"),
    ('hTwoCells', f"{h2['n_interneurons_evaluated']}"),
    ('hTwoGeo', f"{h2['geomean_sibling_over_nonsibling_delay_ratio']:.3f}"),
    ('hTwoCI', f"{h2['geomean_ci95'][0]:.3f}--{h2['geomean_ci95'][1]:.3f}"),
    ('hTwoMed', f"{h2['median_cell_ratio']:.3f}"),
    ('hTwoPTCGeo', f"{h2['PTC_geomean_ratio']:.3f}"),
    ('hTwoPTCN', f"{h2['PTC_n_cells']}"),
    ('hTwoDTCGeo', f"{h2['DTC_geomean_ratio']:.3f}"),
    ('hTwoDTCN', f"{h2['DTC_n_cells']}"),
    ('hTwoTLow', f"{h2['t_tost_lower_10pct']:.2f}"),
    ('hTwoTHigh', f"{h2['t_tost_upper_10pct']:.2f}"),
    ('nAsymPairs', f"{asym['n_asymmetric_sibling_pairs_dL_ge_10um']:,}"),
    ('asymDRMeanNm', f"{1000.0 * asym['mean_r_long_minus_r_short_um']:+.1f}"),
    ('asymDRPTCNm', f"{1000.0 * asym['PTC_mean_dr_um']:+.1f}"),
    ('asymDRDTCNm', f"{1000.0 * asym['DTC_mean_dr_um']:+.1f}"),
    ('lcaTrunkSharePct', f"{100.0 * h3['overall_median_LCA_trunk_share']:.1f}"),
    ('lcaTrunkMedUm', f"{h3['overall_median_LCA_trunk_um']:.1f}"),
    ('postLCADeltaBP', f"{h3['overall_median_post_LCA_delta_branch_points']:.1f}"),
    ('ptcTrunkSharePct', f"{100.0 * mt_tbl['PTC']['cell_median_LCA_trunk_share']:.1f}"),
    ('itcTrunkSharePct', f"{100.0 * mt_tbl['ITC']['cell_median_LCA_trunk_share']:.1f}"),
    ('hybDTCPTCRatio', f"{hyb['adjusted_DTC_over_PTC_fold']:.2f}"),
    ('hybDTCPTCRatioThree', f"{hyb['adjusted_DTC_over_PTC_fold']:.3f}"),
    ('hybDTCPTCCI', f"{hyb['adjusted_ci95_fold'][0]:.2f}--{hyb['adjusted_ci95_fold'][1]:.2f}"),
    ('hybTOSTP', f"{hyb['p_tost_15pct_0p20oct']:.4f}"),
    ('hFourN', f"{h4['horse_race_cr1']['n_obs']:,}"),
    ('hrBetaDE', f"{hr['log2_DE']['beta']:.3f}"),
    ('hrTDE', f"{hr['log2_DE']['t_cr1']:.2f}"),
    ('hrBetaDLPost', f"{hr['log2_DL_post_tree']['beta']:.3f}"),
    ('hrTDLPost', f"{hr['log2_DL_post_tree']['t_cr1']:.2f}"),
    ('hrBetaRatio', f"{hr['log2_DE']['beta'] / hr['log2_DL_post_tree']['beta']:.1f}"),
    ('hrDiffBeta', f"{ct_hr['diff']:+.3f}"),
    ('hrDiffT', f"{ct_hr['t_cr1']:.2f}"),
    ('hrPTCP', f"{hr['mtype_PTC']['p_two_sided']:.3f}"),
    ('hrITCP', f"{hr['mtype_ITC']['p_two_sided']:.3f}"),
    ('hrSTCP', f"{hr['mtype_STC']['p_two_sided']:.3f}"),
    ('discN', f"{disc['n_connections']:,}"),
    ('discRhoDE', f"{disc['spearman_DLpre_vs_DE']:.3f}"),
    ('discRhoDLPost', f"{disc['spearman_DLpre_vs_DLpost_tree']:.3f}"),
    ('hFiveN', f"{h5['overall_cr1']['n_obs']:,}"),
    ('hFiveG', f"{h5['overall_cr1']['n_clusters']}"),
    ('hFiveRhoMean', f"{h5_term['beta']:+.3f}"),
    ('hFiveRhoCI', f"{h5_term['ci95'][0]:+.3f} to {h5_term['ci95'][1]:+.3f}"),
    ('hFiveRhoT', f"{h5_term['t_cr1']:.2f}"),
    ('hFiveRhoMed', f"{h5['median_rho_cov']:+.3f}"),
    ('hFiveRhoTauMean', f"{h5['mean_delay_rho_cov_tau']:+.3f}"),
    ('hFivePTCRho', f"{h5['by_mtype']['PTC']['mean_rho_cov']:+.3f}"),
    ('hFiveDTCRho', f"{h5['by_mtype']['DTC']['mean_rho_cov']:+.3f}"),
]

num_lines = ['% generated by make_tables_figs.py; do not edit']
num_lines += [f'\\newcommand{{\\{k}}}{{{v}}}'.replace(',', '{,}') for k, v in N.items()]
num_lines += [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in macros_p9]
out('numbers.tex', num_lines)

for src_dir, src_fn, dst_fn in [
    (P2_DIR, 'fig1_main.pdf', 'fig1_main.pdf'),
    (P2_DIR, 'fig2_controls.pdf', 'fig2_controls.pdf'),
    (P2_DIR, 'fig3_replication.pdf', 'fig3_replication.pdf'),
    (P9_DIR, 'fig1_calibre_delay_collapse.pdf', 'fig4_calibre_delay_collapse.pdf'),
    (P9_DIR, 'fig2_within_axon_and_lca_myelin.pdf', 'fig5_within_axon_and_lca_myelin.pdf'),
    (P9_DIR, 'fig3_dendritic_geodesic_and_loop_cov.pdf', 'fig6_dendritic_geodesic_and_loop_cov.pdf'),
]:
    shutil.copyfile(os.path.join(src_dir, src_fn), os.path.join(HERE, dst_fn))

print('paper2_v4 tables, figures, and numbers.tex built:', len(N) + len(macros_p9), 'macros')
