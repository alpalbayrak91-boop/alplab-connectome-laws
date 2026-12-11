"""Build the tables, figures and number macros of Paper 3 (version 2).

Sources
  papers/paper3_v3/controls_p3.json, tab_*.tex, fig1/fig2   -> composition analysis of version 1 (unchanged)
  review/reanalysis_results.json                            -> same-cell morphology analyses (review/reanalysis.py,
                                                               which also writes fig3_depth_and_area.pdf and
                                                               fig4_species_area_rin.pdf)
All numbers of the version-2 analyses enter the manuscript through numbers.tex and the tab_*.tex files generated here;
the version-1 text and its numbers are unchanged.
"""
import json
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
P3_DIR = os.path.join(REPO, 'papers', 'paper3_v3')
J3 = json.load(open(os.path.join(P3_DIR, 'controls_p3.json'), encoding='utf-8'))
JR = json.load(open(os.path.join(HERE, 'review', 'reanalysis_results.json'), encoding='utf-8'))
BS = chr(92)
DOLLAR = chr(36)


def strip_dollar_math(tex: str) -> str:
    d = re.escape(DOLLAR)
    return re.sub(d + '([^' + d + ']+)' + d, lambda m: BS + '(' + m.group(1) + BS + ')', tex)


# 1. Version-1 tables and figures (composition analysis), unchanged apart from math delimiters
for fn in ('tab_cohorts.tex', 'tab_l5_donor.tex', 'tab_multivariable_and_l23.tex'):
    raw = open(os.path.join(P3_DIR, fn), encoding='utf-8').read()
    clean = strip_dollar_math(raw)
    if fn == 'tab_cohorts.tex':
        # version 2 correction: the Berg et al. cohorts are not exclusively MTG / VISp
        for a, b_ in (('& Human MTG & 283', '& Human, mostly MTG & 283'), ('& Mouse VISp & 120', '& Mouse visual, mostly VISp & 120')):
            assert a in clean, a
            clean = clean.replace(a, b_)
    open(os.path.join(HERE, fn), 'w', encoding='utf-8').write(clean)
for fn in ('fig1_l5_donor_simpson.pdf', 'fig2_udr_and_l23_tost.pdf'):
    shutil.copyfile(os.path.join(P3_DIR, fn), os.path.join(HERE, fn))


def sgn(x, nd=3):
    return f"{x:+.{nd}f}".replace('-', '-')


def pfmt(p):
    if p < 1e-3:
        m, e = f"{p:.1e}".split('e')
        return f"{m}" + BS + "times 10^{" + str(int(e)) + "}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


macros = []
cnts = J3['allen2026_temporal_L5_counts']
rin_st = J3['allen2026_strata']['R_in_MOhm']
macros += [
    ('pThreeHumCells', str(cnts['human']['n_total'])),
    ('pThreeHumDonors', str(cnts['human']['n_donors'])),
    ('pThreeMacCells', str(cnts['macaque']['n_total'])),
    ('pThreeMacDonors', str(cnts['macaque']['n_donors'])),
    ('pThreeMseCells', str(cnts['mouse']['n_total'])),
    ('pThreeMseDonors', str(cnts['mouse']['n_donors'])),
    ('pThreeHumITPct', f"{100.0 * cnts['human']['n_L5_IT'] / cnts['human']['n_total']:.1f}"),
    ('pThreeMacITPct', f"{100.0 * cnts['macaque']['n_L5_IT'] / cnts['macaque']['n_total']:.1f}"),
    ('pThreePoolHumRin', f"{rin_st['pooled_L5']['species']['human']['donor_mean']:.1f}"),
    ('pThreePoolMacRin', f"{rin_st['pooled_L5']['species']['macaque']['donor_mean']:.1f}"),
    ('pThreeITHumRin', f"{rin_st['L5_IT']['species']['human']['donor_mean']:.1f}"),
    ('pThreeITMacRin', f"{rin_st['L5_IT']['species']['macaque']['donor_mean']:.1f}"),
    ('pThreeITMseRin', f"{rin_st['L5_IT']['species']['mouse']['donor_mean']:.1f}"),
    ('pThreeITDiff', f"{rin_st['L5_IT']['species']['human']['donor_mean'] - rin_st['L5_IT']['species']['macaque']['donor_mean']:.1f}"),
]

# 2. Human all-layer cohort: depth below the slice surface
pc = JR['human_cut_depth_pipeline_convention']
pv = JR['human_cut_depth_provider_convention']
za, zr, zp = (pc[k]['Z100'] for k in ('area_on_Z_within_subclass', 'Rin_on_Z_within_subclass', 'RA_on_Z_within_subclass'))
macros += [
    ('hOneN', str(pc['n'])), ('hOneDonors', str(pc['donors'])), ('hOneRinN', str(pc['n_Rin'])),
    ('hOneSubclasses', str(pc['subclasses'])),
    ('zCutMedian', f"{pc['Z_median']:.0f}"), ('zCutQOne', f"{pc['Z_IQR'][0]:.0f}"), ('zCutQThree', f"{pc['Z_IQR'][1]:.0f}"),
    ('zCutAreaBeta', sgn(za['b'])), ('zCutAreaLo', sgn(za['ci'][0])), ('zCutAreaHi', sgn(za['ci'][1])), ('zCutAreaP', pfmt(za['p'])),
    ('zCutRinBeta', sgn(zr['b'])), ('zCutRinLo', sgn(zr['ci'][0])), ('zCutRinHi', sgn(zr['ci'][1])), ('zCutRinP', pfmt(zr['p'])),
    ('zCutRABeta', sgn(zp['b'])), ('zCutRALo', sgn(zp['ci'][0])), ('zCutRAHi', sgn(zp['ci'][1])), ('zCutRAP', pfmt(zp['p'])),
    ('zCutMeasN', str(pv['lims_only']['n'])),
    ('zCutMeasArea', sgn(pv['lims_only']['area']['Z100']['b'])), ('zCutMeasRin', sgn(pv['lims_only']['Rin']['Z100']['b'])),
    ('zCutFEArea', sgn(pv['area_on_Z_subclass_plus_donor_FE']['b'], 2)), ('zCutFERin', sgn(pv['Rin_on_Z_subclass_plus_donor_FE']['b'], 2)),
]
hs = JR['human_scaling']
macros += [
    ('cableN', str(hs['n'])), ('cableDonors', str(hs['donors'])),
    ('cableBivBeta', f"{hs['pooled']['l2A']['b']:.3f}"), ('cableBivLo', f"{hs['pooled']['l2A']['ci'][0]:.3f}"),
    ('cableBivHi', f"{hs['pooled']['l2A']['ci'][1]:.3f}"), ('cableBivRsq', f"{hs['pooled']['r2']:.3f}"),
    ('cableWithinBeta', f"{hs['within_subclass']['l2A']['b']:.3f}"),
    ('cableWithinLo', f"{hs['within_subclass']['l2A']['ci'][0]:.3f}"), ('cableWithinHi', f"{hs['within_subclass']['l2A']['ci'][1]:.3f}"),
    ('cableRevBeta', f"{hs['reverse_regression_implied_slope']:.2f}"),
    ('cableRevWithinBeta', f"{hs['reverse_regression_within_subclass_implied_slope']:.2f}"),
]
# 3. Berg et al. L2/3 IT
b = JR['berg_L23']
def rci(d):
    return f"{d['ratio_ci95_donor_boot'][0]:.2f}", f"{d['ratio_ci95_donor_boot'][1]:.2f}"
macros += [
    ('bergHumN', str(b['RA']['human']['cells'])), ('bergHumD', str(b['RA']['human']['donors'])),
    ('bergMseN', str(b['RA']['mouse']['cells'])), ('bergMseD', str(b['RA']['mouse']['donors'])),
    ('bergAreaRatio', f"{b['A']['ratio']:.2f}"), ('bergAreaLo', rci(b['A'])[0]), ('bergAreaHi', rci(b['A'])[1]),
    ('bergRinRatio', f"{b['Rin']['ratio']:.2f}"), ('bergRinLo', rci(b['Rin'])[0]), ('bergRinHi', rci(b['Rin'])[1]),
    ('bergRmHum', f"{b['RA']['human']['donor_mean']:.2f}"), ('bergRmMse', f"{b['RA']['mouse']['donor_mean']:.2f}"),
    ('bergRmRatio', f"{b['RA']['ratio']:.2f}"), ('bergRmLo', rci(b['RA'])[0]), ('bergRmHi', rci(b['RA'])[1]),
    ('bergRmP', pfmt(b['RA']['mw_p'])),
    ('bergTauRatio', f"{b['tau']['ratio']:.2f}"), ('bergCappRatio', f"{b['Capp']['ratio']:.2f}"),
    ('bergCappLo', rci(b['Capp'])[0]), ('bergCappHi', rci(b['Capp'])[1]), ('bergCappP', pfmt(b['Capp']['mw_p'])),
    ('bergHumMTG', str(b['human_structures'].get('MTG', 0))), ('bergMseVISp', str(b['mouse_structures'].get('VISp2/3', 0) + b['mouse_structures'].get('VISp1', 0))),
]

# 4. Dalley et al. L5 three-species reconstructed subset
dl = JR['dalley_L5_3D']
it = dl['L5 IT']
def rr(d):
    return f"{d['ratio']:.2f}", f"{d['ratio_ci95'][0]:.2f}", f"{d['ratio_ci95'][1]:.2f}", pfmt(d['mw_p'])
hm, hu, mu, ar = dl['IT_RA_human_vs_macaque'], dl['IT_RA_human_vs_mouse'], dl['IT_RA_macaque_vs_mouse'], dl['IT_A_human_vs_macaque']
mv = dl['mv_model']
macros += [
    ('lFiveHumN', str(it['human']['RA']['cells'])), ('lFiveHumD', str(it['human']['RA']['donors'])),
    ('lFiveMacN', str(it['macaque']['RA']['cells'])), ('lFiveMacD', str(it['macaque']['RA']['donors'])),
    ('lFiveMseN', str(it['mouse']['RA']['cells'])), ('lFiveMseD', str(it['mouse']['RA']['donors'])),
    ('lFiveHumRm', f"{it['human']['RA']['donor_mean']:.2f}"), ('lFiveMacRm', f"{it['macaque']['RA']['donor_mean']:.2f}"),
    ('lFiveMseRm', f"{it['mouse']['RA']['donor_mean']:.2f}"),
    ('lFiveHumArea', f"{it['human']['A']['donor_mean']:,.0f}"), ('lFiveMacArea', f"{it['macaque']['A']['donor_mean']:,.0f}"),
    ('lFiveHumRin', f"{it['human']['Rin']['donor_mean']:.1f}"), ('lFiveMacRin', f"{it['macaque']['Rin']['donor_mean']:.1f}"),
    ('lFiveHumZ', f"{it['human']['Z']['donor_mean']:.0f}"), ('lFiveMacZ', f"{it['macaque']['Z']['donor_mean']:.0f}"),
    ('lFiveRmHM', rr(hm)[0]), ('lFiveRmHMLo', rr(hm)[1]), ('lFiveRmHMHi', rr(hm)[2]), ('lFiveRmHMP', rr(hm)[3]),
    ('lFiveRmHU', rr(hu)[0]), ('lFiveRmHULo', rr(hu)[1]), ('lFiveRmHUHi', rr(hu)[2]), ('lFiveRmHUP', rr(hu)[3]),
    ('lFiveRmMU', rr(mu)[0]), ('lFiveRmMULo', rr(mu)[1]), ('lFiveRmMUHi', rr(mu)[2]), ('lFiveRmMUP', rr(mu)[3]),
    ('lFiveAreaHM', rr(ar)[0]), ('lFiveAreaHMLo', rr(ar)[1]), ('lFiveAreaHMHi', rr(ar)[2]), ('lFiveAreaHMP', rr(ar)[3]),
    ('lFiveMvN', str(mv['n'])), ('lFiveMvD', str(mv['G'])),
    ('lFiveHumMacAdjOct', sgn(mv['hum']['b'])), ('lFiveHumMacAdjLo', sgn(mv['hum']['ci'][0])),
    ('lFiveHumMacAdjHi', sgn(mv['hum']['ci'][1])), ('lFiveHumMacAdjP', f"{mv['hum']['p']:.2f}"),
]

num_txt = '\n'.join(f'{BS}newcommand{{{BS}{k}}}{{{v}}}' for k, v in macros) + '\n'
assert DOLLAR not in num_txt
open(os.path.join(HERE, 'numbers.tex'), 'w', encoding='utf-8').write(num_txt)

# 5. Table: human subclasses (hierarchical taxonomy, cell medians)
U = BS + '('
V = BS + ')'
hdr = ('Subclass & Cells & Donors & ' + U + 'R_{\\mathrm{in}}' + V + ' (M' + U + '\\Omega' + V + ') & '
       + U + 'A_{\\mathrm{3D}}' + V + ' (' + BS + 'textmu m' + U + '^2' + V + ') & Depth (' + BS + 'textmu m) & '
       + U + 'R_{\\mathrm{in}}A_{\\mathrm{3D}}' + V + ' (k' + U + '\\Omega' + V + ' cm' + U + '^2' + V + ') & '
       + U + '\\tau_m/R_{\\mathrm{in}}' + V + ' (pF)' + BS + BS)
lines = [BS + 'begin{tabular}{lrrrrrrr}', BS + 'toprule', hdr, BS + 'midrule']
for r in hs['subclass_table']:
    lines.append(f"{r['subclass']} & {r['cells']} & {r['donors']} & {r['Rin_med']:.1f} & {r['A_med']:,.0f} & "
                 f"{r['Z_med']:.0f} & {r['RA_med']:.1f} & {r['Capp_med']:.0f}" + BS + BS)
lines += [BS + 'bottomrule', BS + 'end{tabular}']
open(os.path.join(HERE, 'tab_human_subclasses_morpho.tex'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

# 6. Table: species comparison in reconstructed subsets (donor means)
hdr = ('Cohort & Cells & Donors & ' + U + 'R_{\\mathrm{in}}' + V + ' (M' + U + '\\Omega' + V + ') & '
       + U + 'A_{\\mathrm{3D}}' + V + ' (' + BS + 'textmu m' + U + '^2' + V + ') & Depth (' + BS + 'textmu m) & '
       + U + '\\tau_m' + V + ' (ms) & ' + U + '\\tau_m/R_{\\mathrm{in}}' + V + ' (pF) & '
       + U + 'R_{\\mathrm{in}}A_{\\mathrm{3D}}' + V + ' (k' + U + '\\Omega' + V + ' cm' + U + '^2' + V + ')' + BS + BS)
lines = [BS + 'begin{tabular}{lrrrrrrrr}', BS + 'toprule', hdr, BS + 'midrule']
for lab, key in [('L2/3 IT, human', 'human'), ('L2/3 IT, mouse', 'mouse')]:
    lines.append(f"{lab} & {b['RA'][key]['cells']} & {b['RA'][key]['donors']} & {b['Rin'][key]['donor_mean']:.1f} & "
                 f"{b['A'][key]['donor_mean']:,.0f} & -- & {b['tau'][key]['donor_mean']:.1f} & {b['Capp'][key]['donor_mean']:.0f} & "
                 f"{b['RA'][key]['donor_mean']:.2f}" + BS + BS)
lines.append(BS + 'midrule')
for subc in ['L5 IT', 'L5 ET']:
    for sp in ['human', 'macaque', 'mouse']:
        d = dl[subc][sp]
        lines.append(f"{subc}, {sp} & {d['RA']['cells']} & {d['RA']['donors']} & {d['Rin']['donor_mean']:.1f} & "
                     f"{d['A']['donor_mean']:,.0f} & {d['Z']['donor_mean']:.0f} & {d['tau']['donor_mean']:.1f} & "
                     f"{d['Capp']['donor_mean']:.0f} & {d['RA']['donor_mean']:.2f}" + BS + BS)
lines += [BS + 'bottomrule', BS + 'end{tabular}']
open(os.path.join(HERE, 'tab_cross_species_morpho.tex'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

for fn in ('fig3_depth_and_area.pdf', 'fig4_species_area_rin.pdf'):
    assert os.path.exists(os.path.join(HERE, fn)), f'run review/reanalysis.py first ({fn} missing)'
print('paper3 version-2 tables, numbers.tex built:', len(macros), 'macros')
