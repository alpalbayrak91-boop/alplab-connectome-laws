"""Build every table, figure and number macro of the paper (version 4).

Volume-wide part (Sections 4.1-4.6): from pipelines/paper2_controls_v3/{controls.json, column_replication.json};
figures 1-3 are those of version 3 (papers/paper2_v3/), copied unchanged.
Column part (Section 4.7): from review/recompute_column_independent.{json,npz}, written by
review/recompute_column_independent.py from the public column files (Zenodo 10.5281/zenodo.16905603).
verify_paper2_v4.py checks these numbers against the column pipeline output
(pipelines/paper9_column_calibre_lca_v1/) and against its own recomputation.
No number is typed by hand. Run from this directory:  python make_tables_figs.py
"""
import json
import os
import shutil
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
P2_PIPE = os.path.join(REPO, 'pipelines', 'paper2_controls_v3')
P2_DIR = os.path.join(REPO, 'papers', 'paper2_v3')
REV = os.path.join(HERE, 'review')

R = json.load(open(os.path.join(P2_PIPE, 'controls.json'), encoding='utf-8'))
K = json.load(open(os.path.join(P2_PIPE, 'column_replication.json'), encoding='utf-8'))
C = json.load(open(os.path.join(REV, 'recompute_column_independent.json'), encoding='utf-8'))
CZ = np.load(os.path.join(REV, 'recompute_column_independent.npz'))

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


# ------------------------------------------------------------------ Column data (Section 4.7): tables 5-6
cc = C['class_contrasts']; tab = C['cell_median_table']
def fci(d): return f"{f2(d['fold'])} ({f2(d['ci'][0])}--{f2(d['ci'][1])})"
L = ['\\begin{tabular}{lrrrrrrr}', '\\toprule',
     'Presynaptic class & Cells & Connections & ' + M('D_E') + ' (\\textmu m) & ' + M('D_L') + ' (\\textmu m) & ' + M('D_\\tau') + ' (\\textmu s) & ' + M('r') + ' (\\textmu m) & Shared trunk (\\%)\\\\', '\\midrule']
for c in ['PTC', 'DTC', 'STC', 'ITC']:
    v = tab[c]
    L.append(f"{c} & {v['cells']} & {v['conns']:,} & {f1(v['DE'])} & {f1(v['DL'])} & {v['DT']:.0f} & {v['r']:.3f} & {100 * v['ts']:.0f}\\\\".replace(',', '{,}'))
L += ['\\bottomrule', '\\end{tabular}']; out('tab_column_classes.tex', L)

L = ['\\begin{tabular}{lcccc}', '\\toprule',
     '& \\multicolumn{2}{c}{DTC/PTC (automated classes)} & \\multicolumn{2}{c}{MC/BC (manual labels)}\\\\', '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}',
     'Dispersion of & unadjusted & adjusted & unadjusted & adjusted\\\\', '\\midrule']
for key, lab in [('DL', 'path length'), ('DT', 'model delay'), ('DH', 'sensitivity model')]:
    d = cc[key]
    L.append(f"{lab} & {fci(d['DTC_PTC_raw'])} & {fci(d['DTC_PTC_adj'])} & {fci(d['MC_BC_raw'])} & {fci(d['MC_BC_adj'])}\\\\")
L.append('\\midrule')
L.append(f"Connections (cells) & \\multicolumn{{2}}{{c}}{{{cc['DL']['DTC_PTC_raw']['n']:,} ({cc['DL']['DTC_PTC_raw']['n_cells']})}} & \\multicolumn{{2}}{{c}}{{{cc['DL']['MC_BC_raw']['n']:,} ({cc['DL']['MC_BC_raw']['n_cells']})}}\\\\".replace(',', '{,}'))
L += ['\\bottomrule', '\\end{tabular}']; out('tab_column_contrasts.tex', L)

# ------------------------------------------------------------------ Column data: number macros
wa_t = C['within_axon']['tau_all']; wa_l = C['within_axon']['L_all']   # all pairs; t-based 95% CI over cells
assert wa_t['p_tost'] < 0.001 and wa_l['p_tost'] < 0.001          # text says p < 0.001
assert all(abs(np.log2(x)) < np.log2(10 / 9) for x in wa_t['ci_t'] + wa_l['ci_t'])   # text: within +-10 percent
dr = CZ['branch_cell_dr_um']; dr_m = dr.mean(); dr_h = stats.t.ppf(0.975, len(dr) - 1) * dr.std(ddof=1) / np.sqrt(len(dr))
geo = C['pre_vs_post_geometry']; xt = C['crosstab_mtype_manual']
n_pos = C['n_conn_positive']
CR = dict(
    crSynRaw=f"{C['n_raw_synapses']:,}", crSynDual=f"{C['n_dual_snapped']:,}", crPreSnap=f2(C['median_pre_snap_um']), crPostSnap=f2(C['median_post_snap_um']),
    crConn=f"{C['n_conn_k2']:,}", crConnZero=f"{C['n_conn_k2'] - n_pos:,}",
    crRadPTC=f"{tab['PTC']['r']:.3f}", crRadDTC=f"{tab['DTC']['r']:.3f}", crRadRatio=f2(cc['r_DTC_PTC_raw']['fold']),
    crRadRatioCI=f"{f2(cc['r_DTC_PTC_raw']['ci'][0])}--{f2(cc['r_DTC_PTC_raw']['ci'][1])}",
    crTauPTC=f"{tab['PTC']['DT']:.0f}", crTauDTC=f"{tab['DTC']['DT']:.0f}",
    crDLRaw=f2(cc['DL']['DTC_PTC_raw']['fold']), crDTRaw=f2(cc['DT']['DTC_PTC_raw']['fold']),
    crDLAdj=f2(cc['DL']['DTC_PTC_adj']['fold']), crDLAdjCI=f"{f2(cc['DL']['DTC_PTC_adj']['ci'][0])}--{f2(cc['DL']['DTC_PTC_adj']['ci'][1])}",
    crDTAdj=f2(cc['DT']['DTC_PTC_adj']['fold']), crDTAdjCI=f"{f2(cc['DT']['DTC_PTC_adj']['ci'][0])}--{f2(cc['DT']['DTC_PTC_adj']['ci'][1])}", crDTAdjP=fp(cc['DT']['DTC_PTC_adj']['p']),
    crDHAdj=f2(cc['DH']['DTC_PTC_adj']['fold']), crDHAdjCI=f"{f2(cc['DH']['DTC_PTC_adj']['ci'][0])}--{f2(cc['DH']['DTC_PTC_adj']['ci'][1])}",
    crMBDLRaw=f2(cc['DL']['MC_BC_raw']['fold']), crMBDLAdj=f2(cc['DL']['MC_BC_adj']['fold']),
    crMBDLAdjCI=f"{f2(cc['DL']['MC_BC_adj']['ci'][0])}--{f2(cc['DL']['MC_BC_adj']['ci'][1])}",
    crMBDTRaw=f2(cc['DT']['MC_BC_raw']['fold']), crMBDTAdj=f2(cc['DT']['MC_BC_adj']['fold']),
    crMBDTAdjCI=f"{f2(cc['DT']['MC_BC_adj']['ci'][0])}--{f2(cc['DT']['MC_BC_adj']['ci'][1])}", crMBDTAdjP=fp(cc['DT']['MC_BC_adj']['p']),
    crPTCn=str(xt['BC']['PTC'] + xt['BPC']['PTC'] + xt['MC']['PTC'] + xt['NGC']['PTC'] + xt['Unsure I']['PTC']),
    crBCasPTC=str(xt['BC']['PTC']), crMCasDTC=str(xt['MC']['DTC']),
    crDTCn=str(sum(xt[m]['DTC'] for m in xt)),
    crWAn=str(wa_t['n_cells']), crWAtau=f2(wa_t['geomean']), crWAtauCI=f"{f2(wa_t['ci_t'][0])}--{f2(wa_t['ci_t'][1])}",
    crWAL=f2(wa_l['geomean']), crWALCI=f"{f2(wa_l['ci_t'][0])}--{f2(wa_l['ci_t'][1])}",
    crTrunkPct=f"{100 * C['trunk']['median_trunk_share']:.0f}", crTrunkUm=f"{C['trunk']['median_trunk_um']:.0f}",
    crBrPairs=f"{C['branch_radius']['n_pairs']:,}", crBrCells=str(len(dr)), crBrNm=f1(1000 * dr_m),
    crBrCINm=f"{f1(1000 * (dr_m - dr_h))}--{f1(1000 * (dr_m + dr_h))}",
    crGeoN=f"{geo['n_conn']:,}", crGeoRho=f2(geo['spearman_DE_DLpost']), crGeoRatio=f1(geo['median_ratio_DLpost_over_DE']),
    crGeoRsqE=f2(geo['r2_DE_only']), crGeoRsqP=f2(geo['r2_DLpost_only']),
    crGeoBE=f2(geo['beta_DE']), crGeoBECI=f"{f2(geo['beta_DE_ci'][0])}--{f2(geo['beta_DE_ci'][1])}",
    crGeoBP=f2(geo['beta_DLpost']), crGeoBPCI=f"{f2(geo['beta_DLpost_ci'][0])}--{f2(geo['beta_DLpost_ci'][1])}",
    crGeoDLAdj=f2(cc['DL_DTC_PTC_adj_DLpost']['fold']),
    crGeoDLAdjCI=f"{f2(cc['DL_DTC_PTC_adj_DLpost']['ci'][0])}--{f2(cc['DL_DTC_PTC_adj_DLpost']['ci'][1])}",
)
assert xt['BC']['PTC'] == int(CR['crPTCn'])     # text: all PTCs are labelled BC
assert not (set(CR) & set(N)), set(CR) & set(N)
N.update(CR)
out('numbers.tex', ['% generated by make_tables_figs.py; do not edit'] + [f'\\newcommand{{\\{k}}}{{{v}}}'.replace(',', '{,}') for k, v in N.items()])
assert all(k.isalpha() for k in N), [k for k in N if not k.isalpha()]

# ------------------------------------------------------------------ figures 1-3: version 3, unchanged
for fn in ['fig1_main.pdf', 'fig2_controls.pdf', 'fig3_replication.pdf']:
    shutil.copyfile(os.path.join(P2_DIR, fn), os.path.join(HERE, fn))

# ------------------------------------------------------------------ figure 4: column data
COL = {'PTC': '#0072B2', 'DTC': '#D55E00', 'STC': '#009E73', 'ITC': '#CC79A7'}   # Okabe-Ito, as in figures 1-3
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'axes.linewidth': 0.6, 'legend.frameon': False})
rng = np.random.default_rng(1)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={'width_ratios': [1.0, 1.6]})
ax = axes[0]
for i, c in enumerate(['PTC', 'DTC', 'STC', 'ITC']):
    y = CZ[f'cell_{c}_r']
    ax.scatter(i + rng.uniform(-0.25, 0.25, len(y)), y, s=9, color=COL[c], alpha=0.65, linewidths=0, zorder=2)
    ax.plot([i - 0.33, i + 0.33], [np.median(y)] * 2, color='k', lw=1.4, zorder=3)
ax.set_xticks(range(4)); ax.set_xticklabels(['PTC', 'DTC', 'STC', 'ITC']); ax.set_xlim(-0.6, 3.6)
ax.set_xlabel('Presynaptic class'); ax.set_ylabel('Skeleton radius at synapses (µm)')
ax = axes[1]
rows = [('DL', 'DTC_PTC', 'Path length, DTC/PTC'), ('DT', 'DTC_PTC', 'Model delay, DTC/PTC'), ('DH', 'DTC_PTC', 'Sensitivity model, DTC/PTC'),
        ('DL', 'MC_BC', 'Path length, MC/BC'), ('DT', 'MC_BC', 'Model delay, MC/BC'), ('DH', 'MC_BC', 'Sensitivity model, MC/BC')]
for j, (key, cmp_, lab) in enumerate(rows):
    yy = len(rows) - 1 - j
    for kind, off, mfc in [('raw', 0.15, 'white'), ('adj', -0.15, 'k')]:
        d = cc[key][f'{cmp_}_{kind}']
        ax.plot(d['ci'], [yy + off] * 2, color='k', lw=0.9)
        ax.plot([d['fold']], [yy + off], 'o', ms=4.5, mfc=mfc, mec='k', mew=0.9)
ax.axvline(1.0, color='k', lw=0.6, ls=':')
ax.set_xscale('log'); ax.set_xlim(0.8, 3.0); ax.set_xticks([0.8, 1, 1.5, 2, 3]); ax.set_xticklabels(['0.8', '1', '1.5', '2', '3'])
ax.minorticks_off()
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[2] for r in rows][::-1])
ax.set_xlabel('Ratio of sibling dispersions (95% CI)')
ax.plot([], [], 'o', ms=4.5, mfc='white', mec='k', label='unadjusted'); ax.plot([], [], 'o', ms=4.5, mfc='k', mec='k', label='adjusted for spread')
ax.legend(loc='lower center', bbox_to_anchor=(0.55, 0.99), ncol=2, handletextpad=0.2, borderpad=0.1, columnspacing=1.2)
for a, t in zip(axes, 'AB'): a.set_title(t, loc='left', fontweight='bold', fontsize=9)
fig.tight_layout(w_pad=1.5); fig.savefig(os.path.join(HERE, 'fig4_column.pdf')); plt.close(fig)
print('tables, figures and numbers.tex built:', len(N), 'macros')
