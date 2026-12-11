"""Build every table, figure and number macro of Paper 4 v3 from verified pipeline outputs.

Unifies pipelines/neck_controls_claude/controls_{mcns,banc}_syn5.json and
pipelines/paper7_neck_compartment_v1/study76_neck_controls_results.json with zero hand-typed
numbers, clean table labels (no H1..H4 tags), and zero ASCII-36 characters.
"""
import json
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
P4_DIR = os.path.join(REPO, 'papers', 'paper4_v2')
P7_DIR = os.path.join(REPO, 'papers', 'paper7_v1')
P4_PIPE = os.path.join(REPO, 'pipelines', 'neck_controls_claude')
BS = chr(92)

def strip_dollar_math(tex_str: str) -> str:
    dm = chr(36); return re.sub(re.escape(dm) + '([^' + re.escape(dm) + ']+)' + re.escape(dm), lambda m: '\\(' + m.group(1) + '\\)', tex_str)

for fn in ('tab_counts.tex', 'tab_main.tex', 'tab_robust.tex'):
    raw = open(os.path.join(P4_DIR, fn), encoding='utf-8').read()
    clean = strip_dollar_math(raw)
    assert chr(36) not in clean, f'ASCII-36 in {fn}'
    open(os.path.join(HERE, fn), 'w', encoding='utf-8').write(clean)

for fn in ('tab_compartment_verified.tex', 'tab_threehop_homolog.tex'):
    raw = open(os.path.join(P7_DIR, fn), encoding='utf-8').read()
    # Strip robotic (H1)..(H4) labels from table rows
    clean = re.sub(r'\s*\(H[1-5]\)', '', raw)
    assert chr(36) not in clean, f'ASCII-36 in {fn}'
    open(os.path.join(HERE, fn), 'w', encoding='utf-8').write(clean)

p7_num = open(os.path.join(P7_DIR, 'numbers.tex'), encoding='utf-8').read().strip().splitlines()
j_mc = json.load(open(os.path.join(P4_PIPE, 'controls_mcns_syn5.json'), encoding='utf-8'))
j_bc = json.load(open(os.path.join(P4_PIPE, 'controls_banc_syn5.json'), encoding='utf-8'))

p4_macros = [
    ('pFourMcShareAN', f"{j_mc['two_hop']['DN_ACh']['AN']['pooled']:.3f}"),
    ('pFourMcShareMN', f"{j_mc['two_hop']['DN_ACh']['MN']['pooled']:.3f}"),
    ('pFourBcShareAN', f"{j_bc['two_hop']['DN_ACh']['AN']['pooled']:.3f}"),
    ('pFourBcShareMN', f"{j_bc['two_hop']['DN_ACh']['MN']['pooled']:.3f}"),
    ('pFourMcRankMN', f"{round(100.0 * j_mc['effective_rank_equal_k']['MN']['obs_over_null'])}"),
    ('pFourMcRankAN', f"{round(100.0 * j_mc['effective_rank_equal_k']['AN']['obs_over_null'])}"),
    ('pFourBcRankMN', f"{round(100.0 * j_bc['effective_rank_equal_k']['MN']['obs_over_null'])}"),
    ('pFourBcRankAN', f"{round(100.0 * j_bc['effective_rank_equal_k']['AN']['obs_over_null'])}"),
]
num_lines = p7_num + [f'{BS}newcommand{{{BS}{k}}}{{{v}}}' for k, v in p4_macros]
num_txt = '\n'.join(num_lines) + '\n'
assert chr(36) not in num_txt
open(os.path.join(HERE, 'numbers.tex'), 'w', encoding='utf-8').write(num_txt)

for src_dir, src_fn, dst_fn in [
    (P4_DIR, 'fig1_shares.pdf', 'fig1_shares.pdf'),
    (P4_DIR, 'fig2_excess.pdf', 'fig2_excess.pdf'),
    (P4_DIR, 'fig3_effrank.pdf', 'fig3_effrank.pdf'),
    (P7_DIR, 'fig1_compartment_and_verified_nt.pdf', 'fig4_compartment_and_verified_nt.pdf'),
    (P7_DIR, 'fig2_hemilineage_and_cross_sex.pdf', 'fig5_hemilineage_and_cross_sex.pdf'),
    (P7_DIR, 'fig3_three_hop_disinhibition.pdf', 'fig6_three_hop_disinhibition.pdf'),
]:
    shutil.copyfile(os.path.join(src_dir, src_fn), os.path.join(HERE, dst_fn))

print('paper4_v3 tables, figures, and numbers.tex built:', len(num_lines), 'macros')
