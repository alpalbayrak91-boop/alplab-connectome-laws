"""Build every table, figure and number macro of Paper 4 v3 from analysis outputs (no hand-typed numbers).

Sources
  pipelines/neck_controls_claude/controls_{mcns,banc}_syn5.json  version-2 unsplit analyses
  papers/paper4_v2/tab_*.tex, fig1-3                              version-2 tables and figures (unchanged)
  pipelines/paper7_neck_compartment_v1/study76_neck_controls_results.json
                                                                  compartment / transmitter-label / hemilineage /
                                                                  matched-type / three-hop analyses
  papers/paper4_v3/review/recompute_results.json                  referee re-implementation; used only for quantities
                                                                  the pipeline did not compute (AN>MN tests on the
                                                                  dendritic compartment, BANC v2-synapse replication,
                                                                  label agreement, baseline correlation)
  papers/paper4_v3/review/input_composition.json                  source composition of AN input
"""
import json
import os
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
P4_DIR = os.path.join(REPO, 'papers', 'paper4_v2')
P4_PIPE = os.path.join(REPO, 'pipelines', 'neck_controls_claude')
P7_JSON = os.path.join(REPO, 'pipelines', 'paper7_neck_compartment_v1', 'study76_neck_controls_results.json')
REV_JSON = os.path.join(HERE, 'review', 'recompute_results.json')
COMP_JSON = os.path.join(HERE, 'review', 'input_composition.json')
BS = chr(92)
NL = chr(10)


def strip_dollar_math(tex_str):
    dm = chr(36)
    return re.sub(re.escape(dm) + '([^' + re.escape(dm) + ']+)' + re.escape(dm), lambda m: BS + '(' + m.group(1) + BS + ')', tex_str)


def spct(x, d=2):
    """Signed value in percentage points; the minus sign is typeset as a math minus."""
    v = 100.0 * x
    return ('+' if v >= 0 else BS + 'ensuremath{-}') + f'{abs(v):.{d}f}'


def pct(x, d=1):
    return f'{100.0 * x:.{d}f}'


def fmt_p(p):
    """Two significant figures; scientific notation below 0.001 (usable in text and math mode)."""
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        m = p / 10.0 ** e
        if round(m, 1) >= 10:
            m, e = m / 10, e + 1
        return f'{BS}ensuremath{{{m:.1f}{BS}times 10^{{{e}}}}}'
    if p < 0.01:
        return f'{p:.4f}'
    if p < 0.1:
        return f'{p:.3f}'
    return f'{p:.2f}' if p < 0.995 else '1.00'


# ------------------------------------------------------------------ version-2 tables (unchanged)
for fn in ('tab_counts.tex', 'tab_main.tex', 'tab_robust.tex'):
    raw = open(os.path.join(P4_DIR, fn), encoding='utf-8').read()
    open(os.path.join(HERE, fn), 'w', encoding='utf-8').write(strip_dollar_math(raw))
for fn in ('fig1_shares.pdf', 'fig2_excess.pdf', 'fig3_effrank.pdf'):
    shutil.copyfile(os.path.join(P4_DIR, fn), os.path.join(HERE, fn))

j_mc = json.load(open(os.path.join(P4_PIPE, 'controls_mcns_syn5.json'), encoding='utf-8'))
j_bc = json.load(open(os.path.join(P4_PIPE, 'controls_banc_syn5.json'), encoding='utf-8'))
d = json.load(open(P7_JSON, encoding='utf-8'))
rv = json.load(open(REV_JSON, encoding='utf-8'))
comp = json.load(open(COMP_JSON, encoding='utf-8'))

mc, bc = d['MaleCNS_v09'], d['BANC_v888']
h4 = d['H4_cross_sex_homolog_conservation']['shared_malecns_cell_type_AN']
th10 = d['sensitivity_TH10']
H1 = {'mc': mc['H1_compartment_analysis'], 'bc': bc['H1_compartment_analysis']}
H2 = {'mc': mc['H2_verified_nt_and_sign_sensitivity'], 'bc': bc['H2_verified_nt_and_sign_sensitivity']}
H3 = {'mc': mc['H3_hemilineage_phylogeny_controls'], 'bc': bc['H3_hemilineage_phylogeny_controls']}
H5 = {'mc': mc['H5_three_hop_signed_motifs'], 'bc': bc['H5_three_hop_signed_motifs']}
RV = {'mc': rv['MaleCNS'], 'bc': rv['BANC_v3syn']}
B2 = rv['BANC_v2syn']

macros = []
# version-2 headline numbers
macros += [
    ('pFourMcShareAN', f"{j_mc['two_hop']['DN_ACh']['AN']['pooled']:.3f}"),
    ('pFourMcShareMN', f"{j_mc['two_hop']['DN_ACh']['MN']['pooled']:.3f}"),
    ('pFourBcShareAN', f"{j_bc['two_hop']['DN_ACh']['AN']['pooled']:.3f}"),
    ('pFourBcShareMN', f"{j_bc['two_hop']['DN_ACh']['MN']['pooled']:.3f}"),
    ('pFourMcRankMN', f"{round(100.0 * j_mc['effective_rank_equal_k']['MN']['obs_over_null'])}"),
    ('pFourMcRankAN', f"{round(100.0 * j_mc['effective_rank_equal_k']['AN']['obs_over_null'])}"),
    ('pFourBcRankMN', f"{round(100.0 * j_bc['effective_rank_equal_k']['MN']['obs_over_null'])}"),
    ('pFourBcRankAN', f"{round(100.0 * j_bc['effective_rank_equal_k']['AN']['obs_over_null'])}"),
]
for k in ('mc', 'bc'):
    h1, h2, h3, h5 = H1[k], H2[k], H3[k], H5[k]
    bud = h1['gaba_synapse_compartment_budget']['AN']
    ad, aa, adm = h1['axo_dendritic_AN'], h1['axo_axonic_AN'], h1['axo_dendritic_MN']
    dual = h1['paired_dual_innervated_AN_dend_vs_axon']
    t10 = th10['MaleCNS_axo_dendritic_AN' if k == 'mc' else 'BANC_axo_dendritic_AN']
    gt = h2['ground_truth_verified_relays_AN']
    hl = h3['AN_hemilineages']
    rg = RV[k]['ground_truth']
    macros += [
        (f'{k}ANDendPolPct', pct(bud['frac_dendritic_among_polarized'], 1)),
        (f'{k}Unlab', pct(1.0 - bud['frac_dendritic_all'] - bud['frac_axonal_all'], 1)),
        (f'{k}DendEx', spct(ad['type_ex_mean'])),
        (f'{k}DendCI', f"{spct(ad['type_ex_ci95'][0])} to {spct(ad['type_ex_ci95'][1])}"),
        (f'{k}DendN', str(ad['n_types'])),
        (f'{k}DendP', fmt_p(ad['type_ex_wilcoxon_p'])),
        (f'{k}DendMNEx', spct(adm['type_ex_mean'])),
        (f'{k}DendTenEx', spct(t10['type_ex_mean'])),
        (f'{k}DendTenN', str(t10['n_types'])),
        (f'{k}DendTenP', fmt_p(t10['type_ex_wilcoxon_p'])),
        (f'{k}DendANvsMNp', fmt_p(RV[k]['AN_gt_MN_p']['axdend_th5'])),
        (f'{k}DendTenANvsMNp', fmt_p(RV[k]['th10']['AN_gt_MN_p_axdend'])),
        (f'{k}DendTenMNEx', spct(RV[k]['th10']['axdend_MN']['ex'])),
        (f'{k}AxEx', spct(aa['type_ex_mean'])),
        (f'{k}AxN', str(aa['n_types'])),
        (f'{k}AxBase', pct(aa['type_s1_mean'], 0)),
        (f'{k}DendBase', pct(ad['type_s1_mean'], 0)),
        (f'{k}DualN', str(dual['n_dual_AN_types'])),
        (f'{k}DualDendEx', spct(dual['dend_ex_mean'])),
        (f'{k}DualAxEx', spct(dual['axon_ex_mean'])),
        (f'{k}DualP', fmt_p(dual['paired_wilcoxon_p'])),
        (f'{k}GTEx', spct(gt['type_ex_mean'])),
        (f'{k}GTGabaN', f"{rg['n_gaba']:,}"),
        (f'{k}GTAchN', f"{rg['n_ach']:,}"),
        (f'{k}GTCover', pct(rg['frac_int_with_label'], 1)),
        (f'{k}GTUnlab', f"{rg['n_pred_gaba_or_ach_without_label']:,}"),
        (f'{k}GTAgree', pct(rg['frac_label_equals_prediction'], 1)),
        (f'{k}GTMNEx', spct(h2['ground_truth_verified_relays_MN']['type_ex_mean'])),
        (f'{k}GluInhEx', spct(h2['glutamate_as_inhibitory_GluClalpha_AN']['type_ex_mean'])),
        (f'{k}GluExcEx', spct(h2['glutamate_as_excitatory_AN']['type_ex_mean'])),
        (f'{k}HLN', str(hl['n_hemilineages'])),
        (f'{k}HLEx', spct(hl['hl_ex_mean'])),
        (f'{k}HLCI', f"{spct(hl['hl_ex_ci95'][0])} to {spct(hl['hl_ex_ci95'][1])}"),
        (f'{k}HLP', fmt_p(hl['hl_ex_wilcoxon_p'])),
        (f'{k}HLPos', str(round(hl['hl_pos_frac'] * hl['n_hemilineages']))),
        (f'{k}HLANvsMNp', fmt_p(RV[k]['hemilineage']['AN_gt_MN_p'])),
        (f'{k}LOHOMin', spct(h3['loho_relay_hemilineage_ablation']['min_type_ex_mean'])),
        (f'{k}LOHON', str(h3['loho_relay_hemilineage_ablation']['n_ablated_hemilineages'])),
        (f'{k}TwoHopEx', spct(h5['AN']['paired_2hop_vs_3hop']['e2_mean'])),
        (f'{k}ThreeHopEx', spct(h5['AN']['type_e3_net_inh_mean'])),
        (f'{k}ThreeHopP', fmt_p(h5['AN']['type_e3_net_inh_wilcoxon_p'])),
        (f'{k}LastHopP', fmt_p(h5['AN']['type_e3_lasthop_gaba_wilcoxon_p'])),
        (f'{k}LastHopEx', spct(h5['AN']['type_e3_lasthop_gaba_mean'])),
        (f'{k}LastHopMNEx', spct(h5['MN']['type_e3_lasthop_gaba_mean'])),
        (f'{k}DisinhPct', pct(h5['AN']['pooled_motif_shares']['GABA_to_GABA_disinh_pos'], 1)),
        (f'{k}DisinhMNPct', pct(h5['MN']['pooled_motif_shares']['GABA_to_GABA_disinh_pos'], 1)),
    ]
ck = {'mc': 'MaleCNS', 'bc': 'BANC_v3syn'}
for k in ('mc', 'bc'):
    macros += [(f'{k}DNdirect', pct(comp[ck[k]]['DN'], 0)), (f'{k}INTin', pct(comp[ck[k]]['INT'], 0))]
macros += [
    ('homologN', str(h4['two_hop_gaba_share_spearman']['n'])),
    ('homologShareRho', f"{h4['two_hop_gaba_share_spearman']['rho']:.2f}"),
    ('homologExRho', f"{h4['dn_ach_excess_spearman']['rho']:.2f}"),
    ('homologExCI', f"{h4['dn_ach_excess_spearman']['ci95'][0]:.2f}--{h4['dn_ach_excess_spearman']['ci95'][1]:.2f}"),
    ('homologBaseRho', f"{rv['homologs']['rho_s1']:.2f}"),
    ('homologMultiMap', str(rv['homologs']['banc_types_with_gt1_malecns_type'])),
    # BANC replication on the v2 synapse snapshot (referee re-implementation)
    ('bcVtwoDendPolPct', pct(B2['compartment_budget']['AN']['dend_frac_polarized'], 1)),
    ('bcVtwoSumEx', spct(B2['celltype']['unsplit_sum_AN']['ex'])),
    ('bcVtwoDendEx', spct(B2['celltype']['axdend_AN']['ex'])),
    ('bcVtwoDendN', str(B2['celltype']['axdend_AN']['n_types'])),
    ('bcVtwoUnlab', pct(1.0 - B2['compartment_budget']['AN']['dend_frac_all'] - B2['compartment_budget']['AN']['axon_frac_all'], 0)),
    ('bcVtwoDendP', fmt_p(B2['celltype']['axdend_AN']['p_wilcoxon'])),
    ('bcVtwoDendMNEx', spct(B2['celltype']['axdend_MN']['ex'])),
    ('bcVtwoDendANvsMNp', fmt_p(B2['AN_gt_MN_p']['axdend_th5'])),
    ('bcVtwoTenDendEx', spct(B2['th10']['axdend_AN']['ex'])),
    ('bcVtwoTenDendP', fmt_p(B2['th10']['axdend_AN']['p_wilcoxon'])),
    ('bcVtwoTenANvsMNp', fmt_p(B2['th10']['AN_gt_MN_p_axdend'])),
    ('bcVtwoTenSumANvsMNp', fmt_p(B2['th10']['AN_gt_MN_p_unsplit_sum'])),
]
num_txt = NL.join(f'{BS}newcommand{{{BS}{k}}}{{{v}}}' for k, v in macros) + NL
open(os.path.join(HERE, 'numbers.tex'), 'w', encoding='utf-8').write(num_txt)


# ------------------------------------------------------------------ compartment / label / lineage table
def row(label, a, b, n='n_types', s2='type_s2_mean', s1='type_s1_mean', ex='type_ex_mean', p='type_ex_wilcoxon_p'):
    cells = [label]
    for r in (a, b):
        cells += [str(r[n]), (pct(r[s2]) + BS + '%') if s2 else '---', (pct(r[s1]) + BS + '%') if s1 else '---',
                  spct(r[ex]), fmt_p(r[p])]
    return ' & '.join(cells) + f' {BS}{BS}'


L = [f'{BS}begin{{tabular}}{{lrrrrrrrrrr}}', f'{BS}toprule',
     f' & {BS}multicolumn{{5}}{{c}}{{MaleCNS v0.9 (male)}} & {BS}multicolumn{{5}}{{c}}{{BANC v888 (female)}} {BS}{BS}',
     f'{BS}cmidrule(lr){{2-6}}{BS}cmidrule(lr){{7-11}}',
     f'Analysis & {BS}(N{BS}) & 2-hop & 1-hop & excess & {BS}(p{BS}) & {BS}(N{BS}) & 2-hop & 1-hop & excess & {BS}(p{BS}) {BS}{BS}',
     f'{BS}midrule',
     row('AN, all compartments', mc['baseline_unsplit']['AN'], bc['baseline_unsplit']['AN']),
     row('AN, dendritic compartment', H1['mc']['axo_dendritic_AN'], H1['bc']['axo_dendritic_AN']),
     row('AN, dendritic, both synapses', H1['mc']['both_hops_axo_dendritic_AN'], H1['bc']['both_hops_axo_dendritic_AN']),
     row(f'AN, dendritic, {BS}({BS}theta=10{BS})', th10['MaleCNS_axo_dendritic_AN'], th10['BANC_axo_dendritic_AN']),
     row('AN, axonal compartment', H1['mc']['axo_axonic_AN'], H1['bc']['axo_axonic_AN']),
     row('MN, dendritic compartment', H1['mc']['axo_dendritic_MN'], H1['bc']['axo_dendritic_MN']),
     f'{BS}midrule',
     row('AN, lineage-assigned NT relays', H2['mc']['ground_truth_verified_relays_AN'], H2['bc']['ground_truth_verified_relays_AN']),
     row('MN, lineage-assigned NT relays', H2['mc']['ground_truth_verified_relays_MN'], H2['bc']['ground_truth_verified_relays_MN']),
     row('AN, glutamate as inhibitory', H2['mc']['glutamate_as_inhibitory_GluClalpha_AN'], H2['bc']['glutamate_as_inhibitory_GluClalpha_AN']),
     row('AN, glutamate as excitatory', H2['mc']['glutamate_as_excitatory_AN'], H2['bc']['glutamate_as_excitatory_AN']),
     f'{BS}midrule',
     row('AN hemilineages', H3['mc']['AN_hemilineages'], H3['bc']['AN_hemilineages'], n='n_hemilineages', s2=None, s1=None,
         ex='hl_ex_mean', p='hl_ex_wilcoxon_p'),
     f'{BS}bottomrule', f'{BS}end{{tabular}}']
open(os.path.join(HERE, 'tab_compartment.tex'), 'w', encoding='utf-8').write(NL.join(L) + NL)

# ------------------------------------------------------------------ three-hop table
L = [f'{BS}begin{{tabular}}{{lrrrrrrrr}}', f'{BS}toprule',
     'Dataset, target & types & ' + ' & '.join(f'{a}{BS}({BS}to{BS}){b}' for a, b in (('ACh', 'ACh'), ('ACh', 'GABA'), ('GABA', 'ACh'), ('GABA', 'GABA'))) + f' & 2-hop excess & 3-hop last relay & 3-hop sign model {BS}{BS}',
     f'{BS}midrule']
for k, name in (('mc', 'MaleCNS'), ('bc', 'BANC')):
    for t in ('AN', 'MN'):
        h = H5[k][t]
        s = h['pooled_motif_shares']
        e2 = (mc if k == 'mc' else bc)['baseline_unsplit'][t]['type_ex_mean']
        L.append(f"{name}, {t} & {h['n_types']} & {pct(s['ACh_to_ACh_pos'])}{BS}% & {pct(s['ACh_to_GABA_neg'])}{BS}% & "
                 f"{pct(s['GABA_to_ACh_neg'])}{BS}% & {pct(s['GABA_to_GABA_disinh_pos'])}{BS}% & {spct(e2)} & "
                 f"{spct(h['type_e3_lasthop_gaba_mean'])} & {spct(h['type_e3_net_inh_mean'])} {BS}{BS}")
L += [f'{BS}bottomrule', f'{BS}end{{tabular}}']
open(os.path.join(HERE, 'tab_threehop.tex'), 'w', encoding='utf-8').write(NL.join(L) + NL)

# ------------------------------------------------------------------ figures
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
C_MC, C_BC = '#1b6ca8', '#d95f02'

# Figure 4: AN compartment allocation and excess across controls
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.9), gridspec_kw={'width_ratios': [0.55, 1.45]})
cats = ['MaleCNS', 'BANC']
dv = [100 * H1[k]['gaba_synapse_compartment_budget']['AN']['frac_dendritic_among_polarized'] for k in ('mc', 'bc')]
x = np.arange(2)
ax1.bar(x, dv, width=0.55, color='#4c78a8', label='dendritic compartment')
ax1.bar(x, [100 - v for v in dv], width=0.55, bottom=dv, color='#f2a65a', label='axonal compartment')
for i, v in enumerate(dv):
    ax1.text(i, v / 2, f'{v:.1f}%', ha='center', va='center', color='white', fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(cats)
ax1.set_ylim(0, 118)
ax1.set_ylabel('GABAergic interneuron synapses onto ANs (%)')
ax1.set_title('A', fontweight='bold', loc='left')
ax1.legend(frameon=False, loc='upper center', fontsize=7.5, ncol=1)

items = [
    ('AN, all compartments', lambda k: (mc if k == 'mc' else bc)['baseline_unsplit']['AN'], 'type'),
    ('AN, dendritic compartment', lambda k: H1[k]['axo_dendritic_AN'], 'type'),
    ('AN, dendritic, threshold 10', lambda k: th10['MaleCNS_axo_dendritic_AN' if k == 'mc' else 'BANC_axo_dendritic_AN'], 'type'),
    ('AN, axonal compartment', lambda k: H1[k]['axo_axonic_AN'], 'type'),
    ('AN, lineage-assigned NT relays', lambda k: H2[k]['ground_truth_verified_relays_AN'], 'type'),
    ('AN, glutamate as inhibitory', lambda k: H2[k]['glutamate_as_inhibitory_GluClalpha_AN'], 'type'),
    ('AN hemilineages', lambda k: H3[k]['AN_hemilineages'], 'hl'),
    ('MN, dendritic compartment', lambda k: H1[k]['axo_dendritic_MN'], 'type'),
]
yy = np.arange(len(items))[::-1]
ax2.axvline(0, color='#777777', ls='--', lw=0.9)
for off, k, col, name in ((0.15, 'mc', C_MC, 'MaleCNS'), (-0.15, 'bc', C_BC, 'BANC')):
    m, lo, hi = [], [], []
    for _, f, kind in items:
        r = f(k)
        mu = r['type_ex_mean'] if kind == 'type' else r['hl_ex_mean']
        ci = r['type_ex_ci95'] if kind == 'type' else r['hl_ex_ci95']
        m.append(100 * mu); lo.append(100 * (mu - ci[0])); hi.append(100 * (ci[1] - mu))
    ax2.errorbar(m, yy + off, xerr=[lo, hi], fmt='o', color=col, capsize=2.5, ms=4.5, label=name)
ax2.set_yticks(yy)
ax2.set_yticklabels([it[0] for it in items])
ax2.set_xlabel('Excess of two-hop GABA share over baseline (percentage points)')
ax2.set_title('B', fontweight='bold', loc='left')
ax2.legend(frameon=False, loc='lower right', fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'fig4_compartments_controls.pdf'))
plt.close(fig)

# Figure 5: hemilineages and matched cell types
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.9))
vals = [[100 * r['ex'] for r in H3[k]['per_AN_hemilineage_table']] for k in ('mc', 'bc')]
bp = ax1.boxplot(vals, positions=[1, 2], widths=0.45, patch_artist=True, showfliers=False)
for patch, col in zip(bp['boxes'], ['#a6cee3', '#fdbf6f']):
    patch.set_facecolor(col)
rng = np.random.default_rng(3)
for i, (v, col) in enumerate(zip(vals, (C_MC, C_BC))):
    ax1.scatter(i + 1 + rng.uniform(-0.12, 0.12, len(v)), v, s=16, color=col, zorder=3)
ax1.axhline(0, color='#777777', ls='--', lw=0.9)
ax1.set_xticks([1, 2])
ax1.set_xticklabels([f'MaleCNS ({len(vals[0])} hemilineages)', f'BANC ({len(vals[1])} hemilineages)'])
ax1.set_ylabel('Mean excess of AN hemilineage (percentage points)')
ax1.set_title('A', fontweight='bold', loc='left')
hp = d['H4_cross_sex_homolog_conservation']['homolog_pairs']
xs = np.array([100 * r['mcns_ex'] for r in hp])
ys = np.array([100 * r['banc_ex'] for r in hp])
ax2.scatter(xs, ys, s=10, alpha=0.55, color='#2b8cbe', edgecolors='none')
lim = [min(xs.min(), ys.min()) - 2, max(xs.max(), ys.max()) + 2]
ax2.plot(lim, lim, ls='--', color='#777777', lw=0.9)
ax2.axhline(0, color='#bbbbbb', lw=0.6)
ax2.axvline(0, color='#bbbbbb', lw=0.6)
ax2.set_xlim(lim)
ax2.set_ylim(lim)
ax2.text(0.03, 0.97, f"{len(hp)} matched AN types\nSpearman ρ = {h4['dn_ach_excess_spearman']['rho']:.2f}",
         transform=ax2.transAxes, va='top', fontsize=8)
ax2.set_xlabel('MaleCNS excess (percentage points)')
ax2.set_ylabel('BANC excess (percentage points)')
ax2.set_title('B', fontweight='bold', loc='left')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'fig5_hemilineages_matched_types.pdf'))
plt.close(fig)

print('paper4_v3 tables, figures and numbers.tex built:', len(macros), 'macros')
