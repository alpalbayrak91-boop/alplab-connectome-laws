"""Build every table, figure and number macro of Paper 3 v4 from verified pipeline outputs.

Unifies papers/paper3_v3/controls_p3.json and pipelines/paper8_patchseq_morpho_v1/study81_patchseq_morpho_results.json
with zero hand-typed numbers and zero ASCII-36 characters.
"""
import json
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
P3_DIR = os.path.join(REPO, 'papers', 'paper3_v3')
P8_DIR = os.path.join(REPO, 'papers', 'paper8_v1')
P8_PIPE = os.path.join(REPO, 'pipelines', 'paper8_patchseq_morpho_v1')

J3 = json.load(open(os.path.join(P3_DIR, 'controls_p3.json'), encoding='utf-8'))
J8 = json.load(open(os.path.join(P8_PIPE, 'study81_patchseq_morpho_results.json'), encoding='utf-8'))
BS = chr(92)

def strip_dollar_math(tex_str: str) -> str:
        dm = chr(36); return re.sub(re.escape(dm) + '([^' + re.escape(dm) + ']+)' + re.escape(dm), lambda m: '\\(' + m.group(1) + '\\)', tex_str)

for fn in ('tab_cohorts.tex', 'tab_l5_donor.tex', 'tab_multivariable_and_l23.tex'):
    raw = open(os.path.join(P3_DIR, fn), encoding='utf-8').read()
    clean = strip_dollar_math(raw)
    assert chr(36) not in clean, f'ASCII-36 in {fn}'
    open(os.path.join(HERE, fn), 'w', encoding='utf-8').write(clean)

for fn in ('tab_human_subclasses_morpho.tex', 'tab_cross_species_and_temp.tex'):
    raw = open(os.path.join(P8_DIR, fn), encoding='utf-8').read()
    assert chr(36) not in raw, f'ASCII-36 in {fn}'
    open(os.path.join(HERE, fn), 'w', encoding='utf-8').write(raw)

# Combine Paper 8 macros + verified Paper 3 summary macros
p8_num = open(os.path.join(P8_DIR, 'numbers.tex'), encoding='utf-8').read().strip().splitlines()
cnts = J3['allen2026_temporal_L5_counts']
rin_st = J3['allen2026_strata']['R_in_MOhm']

p3_macros = [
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
num_lines = p8_num + [f'{BS}newcommand{{{BS}{k}}}{{{v}}}' for k, v in p3_macros]
num_txt = '\n'.join(num_lines) + '\n'
assert chr(36) not in num_txt
open(os.path.join(HERE, 'numbers.tex'), 'w', encoding='utf-8').write(num_txt)

for src_dir, src_fn, dst_fn in [
    (P3_DIR, 'fig1_l5_donor_simpson.pdf', 'fig1_l5_donor_simpson.pdf'),
    (P3_DIR, 'fig2_udr_and_l23_tost.pdf', 'fig2_udr_and_l23_tost.pdf'),
    (P8_DIR, 'fig1_cut_depth_and_cable_scaling.pdf', 'fig3_cut_depth_and_cable_scaling.pdf'),
    (P8_DIR, 'fig2_cross_species_rm_eff_and_visibility.pdf', 'fig4_cross_species_rm_eff_and_visibility.pdf'),
    (P8_DIR, 'fig3_sag_and_temperature_calibration.pdf', 'fig5_sag_and_temperature_calibration.pdf'),
]:
    shutil.copyfile(os.path.join(src_dir, src_fn), os.path.join(HERE, dst_fn))

print('paper3_v4 tables, figures, and numbers.tex built:', len(num_lines), 'macros')
