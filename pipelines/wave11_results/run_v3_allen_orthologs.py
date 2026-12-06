import json, time
import h5py
import numpy as np
import pandas as pd
from scipy import stats

t0 = time.time()
rng = np.random.default_rng(20261206)
ADIR = '/var/tmp/paper1_wave11/allen'

GENES46 = [
    'CHRM1','CHRM2','CHRM3','CHRM4','CHRM5','CHRNA4','CHRNA7','CHRNB2',
    'ADRA1A','ADRA1B','ADRA1D','ADRA2A','ADRA2C','ADRB1','ADRB2',
    'HTR1A','HTR1B','HTR1F','HTR2A','HTR2C','HTR3A',
    'SSTR1','SSTR2','SSTR3','SSTR4','SSTR5','VIPR1','VIPR2','NPY1R','NPY2R','CCKBR','ADORA1','ADORA2A',
    'GABBR1','GABBR2',
    'KCNK1','KCNK2','KCNK3','KCNK9','KCNJ3','KCNJ5','KCNJ6','KCNJ9','KCNJ2','HCN1','HCN2'
]

CANON_SUBCLASSES_11 = [
    'LAMP5', 'SST_CHODL', 'VIP', 'PVALB', 'SST',
    'L2/3_IT', 'L5_IT', 'L5_ET', 'L6_IT', 'L6_CT', 'L6b'
]
CANON_SUBCLASSES_9 = [
    'LAMP5', 'SST_CHODL', 'VIP', 'PVALB', 'SST',
    'L2/3_IT', 'L5_IT', 'L5_ET', 'L6'
]

# ----------------------------------------------------------------------------
# 1. MOUSE ABC ATLAS (WMB-10X, Yao et al. Nature 2023)
# ----------------------------------------------------------------------------
wgene = pd.read_csv(f'{ADIR}/wmb_gene.csv')
w_sym2ens = {}
for r in wgene.itertuples(index=False):
    sym_up = str(r.gene_symbol).strip().upper()
    if sym_up in GENES46 and sym_up not in w_sym2ens:
        w_sym2ens[sym_up] = str(r.gene_identifier).strip()

with h5py.File(f'{ADIR}/wmb_10x_stats.h5', 'r') as f:
    c2r_w = json.loads(f['cluster_to_row'][()].decode())
    cols_w = json.loads(f['col_names'][()].decode())
    tt_w = json.loads(f['taxonomy_tree'][()].decode())
    nc_w = np.array(f['n_cells'][:], dtype=np.float64)
    col_idx_w = {ens: idx for idx, ens in enumerate(cols_w)}
    
    g_cols_w = [col_idx_w[w_sym2ens[g]] for g in GENES46]
    subc_names_w0 = {k: v['name'] for k, v in tt_w['name_mapper']['CCN20230722_SUBC'].items()}
    target_subs_set = {'049 Lamp5 Gaba','050 Lamp5 Lhx6 Gaba','056 Sst Chodl Gaba','046 Vip Gaba','052 Pvalb Gaba','051 Pvalb chandelier Gaba','053 Sst Gaba','007 L2/3 IT CTX Glut','005 L5 IT CTX Glut','022 L5 ET CTX Glut','004 L6 IT CTX Glut','030 L6 CT CTX Glut','029 L6b CTX Glut'}
    needed_rows = sorted({c2r_w[cl] for sid, sps in tt_w['CCN20230722_SUBC'].items() if subc_names_w0[sid] in target_subs_set for sp in sps for cl in tt_w['CCN20230722_SUPT'].get(sp, []) if cl in c2r_w})
    raw_rows = np.array(f['sum'][needed_rows, :], dtype=np.float64)[:, g_cols_w]
    sum_w_46 = np.zeros((len(nc_w), 46), dtype=np.float64)
    sum_w_46[needed_rows, :] = raw_rows

# Map WMB clusters to subclasses via taxonomy_tree
subc_names_w = {k: v['name'] for k, v in tt_w['name_mapper']['CCN20230722_SUBC'].items()}
supt_to_clus_w = tt_w['CCN20230722_SUPT']
subc_to_supt_w = tt_w['CCN20230722_SUBC']

wmb_map_11 = {
    'LAMP5': ['049 Lamp5 Gaba', '050 Lamp5 Lhx6 Gaba'],
    'SST_CHODL': ['056 Sst Chodl Gaba'],
    'VIP': ['046 Vip Gaba'],
    'PVALB': ['052 Pvalb Gaba', '051 Pvalb chandelier Gaba'],
    'SST': ['053 Sst Gaba'],
    'L2/3_IT': ['007 L2/3 IT CTX Glut'],
    'L5_IT': ['005 L5 IT CTX Glut'],
    'L5_ET': ['022 L5 ET CTX Glut'],
    'L6_IT': ['004 L6 IT CTX Glut'],
    'L6_CT': ['030 L6 CT CTX Glut'],
    'L6b': ['029 L6b CTX Glut'],
}

# Build name -> row indices in WMB
wmb_subname_to_rows = {}
for sub_id, supt_list in subc_to_supt_w.items():
    sname = subc_names_w[sub_id]
    r_list = []
    for sp_id in supt_list:
        for cl_id in supt_to_clus_w.get(sp_id, []):
            if cl_id in c2r_w:
                r_list.append(c2r_w[cl_id])
    wmb_subname_to_rows[sname] = r_list

mouse_abc_mat11 = np.zeros((11, 46), dtype=np.float64)
mouse_abc_cells11 = {}
for si, sc_key in enumerate(CANON_SUBCLASSES_11):
    rows = []
    for target_sub in wmb_map_11[sc_key]:
        rows.extend(wmb_subname_to_rows.get(target_sub, []))
    tot_c = float(nc_w[rows].sum())
    mouse_abc_cells11[sc_key] = int(round(tot_c))
    mouse_abc_mat11[si] = sum_w_46[rows].sum(axis=0) / max(tot_c, 1.0)

# Also compute pure 049 Lamp5 Gaba (L1 neurogliaform) vs 050 Lamp5 Lhx6 separately
r_lamp5_pure_w = wmb_subname_to_rows['049 Lamp5 Gaba']
mouse_lamp5_pure = sum_w_46[r_lamp5_pure_w].sum(axis=0) / nc_w[r_lamp5_pure_w].sum()

# ----------------------------------------------------------------------------
# 2. HUMAN MTG (SEA-AD, precomputed_stats.20231120.sea_ad.MTG.h5)
# ----------------------------------------------------------------------------
sym2ensg = json.load(open(f'{ADIR}/human46_sym2ensg.json'))
with h5py.File(f'{ADIR}/seaad_mtg_stats.h5', 'r') as f:
    c2r_s = json.loads(f['cluster_to_row'][()].decode())
    cols_s = json.loads(f['col_names'][()].decode())
    tt_s = json.loads(f['taxonomy_tree'][()].decode())
    nc_s = np.array(f['n_cells'][:], dtype=np.float64)
    col_idx_s = {ens: idx for idx, ens in enumerate(cols_s)}
    
    g_order_s = [(g, col_idx_s[sym2ensg[g]]) for g in GENES46]
    sorted_s = sorted(enumerate(g_order_s), key=lambda x: x[1][1])
    h5_cols_s = [x[1][1] for x in sorted_s]
    raw_sum_s = np.array(f['sum'][:, h5_cols_s], dtype=np.float64)
    raw_gt0_s = np.array(f['gt0'][:, h5_cols_s], dtype=np.float64)
    sum_s_46 = np.zeros((len(nc_s), 46), dtype=np.float64)
    gt0_s_46 = np.zeros((len(nc_s), 46), dtype=np.float64)
    for sorted_pos, (orig_pos, _) in enumerate(sorted_s):
        sum_s_46[:, orig_pos] = raw_sum_s[:, sorted_pos]
        gt0_s_46[:, orig_pos] = raw_gt0_s[:, sorted_pos]

subc_names_s = {k: v['name'] for k, v in tt_s['name_mapper']['CCN20230505_SUBC'].items()}
subc_to_supt_s = tt_s['CCN20230505_SUBC']
seaad_subname_to_rows = {}
for sub_id, supt_list in subc_to_supt_s.items():
    seaad_subname_to_rows[subc_names_s[sub_id]] = [c2r_s[sp] for sp in supt_list if sp in c2r_s]

seaad_map_11 = {
    'LAMP5': ['Lamp5', 'Lamp5 Lhx6'],
    'SST_CHODL': ['Sst Chodl'],
    'VIP': ['Vip'],
    'PVALB': ['Pvalb', 'Chandelier'],
    'SST': ['Sst'],
    'L2/3_IT': ['L2/3 IT'],
    'L5_IT': ['L5 IT'],
    'L5_ET': ['L5 ET'],
    'L6_IT': ['L6 IT'],
    'L6_CT': ['L6 CT'],
    'L6b': ['L6b'],
}

human_mtg_mat11 = np.zeros((11, 46), dtype=np.float64)
human_mtg_pct_gt0_11 = np.zeros((11, 46), dtype=np.float64)
human_mtg_cells11 = {}
for si, sc_key in enumerate(CANON_SUBCLASSES_11):
    rows = []
    for ts in seaad_map_11[sc_key]:
        rows.extend(seaad_subname_to_rows.get(ts, []))
    tot_c = float(nc_s[rows].sum())
    human_mtg_cells11[sc_key] = int(round(tot_c))
    human_mtg_mat11[si] = sum_s_46[rows].sum(axis=0) / max(tot_c, 1.0)
    human_mtg_pct_gt0_11[si] = (gt0_s_46[rows].sum(axis=0) / max(tot_c, 1.0)) * 100.0

r_lamp5_pure_s = seaad_subname_to_rows['Lamp5']
human_mtg_lamp5_pure = sum_s_46[r_lamp5_pure_s].sum(axis=0) / nc_s[r_lamp5_pure_s].sum()

# ----------------------------------------------------------------------------
# 3. HUMAN M1 10x (Bakken et al. Nature 2021, trimmed_means.csv + metadata.csv)
# ----------------------------------------------------------------------------
m1_meta = pd.read_csv(f'{ADIR}/human_m1_metadata.csv', usecols=['cluster_label', 'subclass_label'])
clus_counts_m1 = m1_meta.groupby(['subclass_label', 'cluster_label']).size().reset_index(name='n_cells')
m1_tm = pd.read_csv(f'{ADIR}/human_m1_trimmed_means.csv')
m1_tm['g_up'] = m1_tm['feature'].astype(str).str.strip().str.upper()
m1_sub = m1_tm[m1_tm['g_up'].isin(GENES46)].drop_duplicates(subset=['g_up']).set_index('g_up')

m1_map_11 = {
    'LAMP5': ['Lamp5'],
    'SST_CHODL': ['Sst Chodl'],
    'VIP': ['Vip'],
    'PVALB': ['Pvalb'],
    'SST': ['Sst'],
    'L2/3_IT': ['L2/3 IT'],
    'L5_IT': ['L5 IT'],
    'L5_ET': ['L5 ET'],
    'L6_IT': ['L6 IT'],
    'L6_CT': ['L6 CT'],
    'L6b': ['L6b'],
}

human_m1_mat11 = np.zeros((11, 46), dtype=np.float64)
human_m1_cells11 = {}
for si, sc_key in enumerate(CANON_SUBCLASSES_11):
    sub_rows = clus_counts_m1[clus_counts_m1['subclass_label'].isin(m1_map_11[sc_key])]
    valid_cl = [r for r in sub_rows.itertuples(index=False) if r.cluster_label in m1_sub.columns]
    tot_c = float(sum(r.n_cells for r in valid_cl))
    human_m1_cells11[sc_key] = int(round(tot_c))
    for gi, gname in enumerate(GENES46):
        if gname in m1_sub.index and tot_c > 0:
            val = sum(float(m1_sub.loc[gname, r.cluster_label]) * r.n_cells for r in valid_cl) / tot_c
            human_m1_mat11[si, gi] = val

# Also build 9-subclass matrices (aggregating L6_IT, L6_CT, L6b by cell count into L6)
def to_mat9(mat11, cells_dict):
    m9 = np.zeros((9, 46), dtype=np.float64)
    m9[:8] = mat11[:8]
    w_l6 = np.array([cells_dict['L6_IT'], cells_dict['L6_CT'], cells_dict['L6b']], dtype=np.float64)
    m9[8] = (mat11[8:11] * w_l6[:, None]).sum(axis=0) / max(w_l6.sum(), 1.0)
    return m9

mouse_m9 = to_mat9(mouse_abc_mat11, mouse_abc_cells11)
mtg_m9 = to_mat9(human_mtg_mat11, human_mtg_cells11)
m1_m9 = to_mat9(human_m1_mat11, human_m1_cells11)

# ----------------------------------------------------------------------------
# 4. CROSS-SPECIES CORRELATIONS (PEARSON r, SPEARMAN rho + 2,000 PERMUTATIONS)
# ----------------------------------------------------------------------------
def corr_stats_2000perm(A, B_arr, n_perm=2000):
    a = A.ravel()
    b = B_arr.ravel()
    r_p, p_param = stats.pearsonr(a, b)
    rho_s, p_spear = stats.spearmanr(a, b)
    a0 = (a - a.mean()) / (a.std() + 1e-12)
    b0 = (b - b.mean()) / (b.std() + 1e-12)
    null_r = np.array([float(np.mean(a0 * rng.permutation(b0))) for _ in range(n_perm)])
    z_p = float(r_p / (null_r.std(ddof=1) + 1e-12))
    p_perm = float((1 + np.sum(np.abs(null_r) >= abs(r_p))) / (n_perm + 1.0))
    return {
        'n_entries': int(len(a)),
        'pearson_r': round(float(r_p), 5),
        'pearson_p_parametric': float(p_param),
        'spearman_rho': round(float(rho_s), 5),
        'spearman_p_parametric': float(p_spear),
        'z_2000perm': round(z_p, 3),
        'p_two_sided_2000perm': round(p_perm, 5),
    }

# Per-subclass correlations across 46 genes
per_subclass_corr = {}
for si, sc_key in enumerate(CANON_SUBCLASSES_11):
    r_mtg, _ = stats.pearsonr(mouse_abc_mat11[si], human_mtg_mat11[si])
    rho_mtg, _ = stats.spearmanr(mouse_abc_mat11[si], human_mtg_mat11[si])
    r_m1, _ = stats.pearsonr(mouse_abc_mat11[si], human_m1_mat11[si])
    rho_m1, _ = stats.spearmanr(mouse_abc_mat11[si], human_m1_mat11[si])
    r_hh, _ = stats.pearsonr(human_mtg_mat11[si], human_m1_mat11[si])
    per_subclass_corr[sc_key] = {
        'mouse_abc_n_cells': mouse_abc_cells11[sc_key],
        'human_mtg_n_cells': human_mtg_cells11[sc_key],
        'human_m1_n_cells': human_m1_cells11[sc_key],
        'mtg_vs_mouse_pearson_r': round(float(r_mtg), 4),
        'mtg_vs_mouse_spearman_rho': round(float(rho_mtg), 4),
        'm1_vs_mouse_pearson_r': round(float(r_m1), 4),
        'm1_vs_mouse_spearman_rho': round(float(rho_m1), 4),
        'human_mtg_vs_m1_pearson_r': round(float(r_hh), 4),
    }

# Per-gene cross-species correlations across the 11 subclasses
per_gene_corr = {}
for gi, gname in enumerate(GENES46):
    vm, vh_mtg, vh_m1 = mouse_abc_mat11[:, gi], human_mtg_mat11[:, gi], human_m1_mat11[:, gi]
    r_mtg = float(stats.pearsonr(vm, vh_mtg)[0]) if (vm.std() > 1e-6 and vh_mtg.std() > 1e-6) else 0.0
    rho_mtg = float(stats.spearmanr(vm, vh_mtg)[0]) if (vm.std() > 1e-6 and vh_mtg.std() > 1e-6) else 0.0
    r_m1 = float(stats.pearsonr(vm, vh_m1)[0]) if (vm.std() > 1e-6 and vh_m1.std() > 1e-6) else 0.0
    rho_m1 = float(stats.spearmanr(vm, vh_m1)[0]) if (vm.std() > 1e-6 and vh_m1.std() > 1e-6) else 0.0
    per_gene_corr[gname] = {
        'mtg_vs_mouse_pearson_r': round(r_mtg, 4),
        'mtg_vs_mouse_spearman_rho': round(rho_mtg, 4),
        'm1_vs_mouse_pearson_r': round(r_m1, 4),
        'm1_vs_mouse_spearman_rho': round(rho_m1, 4),
        'mouse_max_log2cpm': round(float(vm.max()), 4),
        'human_mtg_max_log2cpm': round(float(vh_mtg.max()), 4),
        'human_m1_max_log2cpm': round(float(vh_m1.max()), 4),
    }

# Exact focal biological audits (Conserved vs Broken/Divergent)
g2i = {g: i for i, g in enumerate(GENES46)}
s2i = {s: i for i, s in enumerate(CANON_SUBCLASSES_11)}

def gene_profile_across_species(gname):
    gi = g2i[gname]
    return {
        'ortholog_correlations': per_gene_corr[gname],
        'mouse_abc_log2cpm': {s: round(float(mouse_abc_mat11[si, gi]), 4) for si, s in enumerate(CANON_SUBCLASSES_11)},
        'human_mtg_seaad_log2cpm': {s: round(float(human_mtg_mat11[si, gi]), 4) for si, s in enumerate(CANON_SUBCLASSES_11)},
        'human_mtg_seaad_pct_expressing': {s: round(float(human_mtg_pct_gt0_11[si, gi]), 2) for si, s in enumerate(CANON_SUBCLASSES_11)},
        'human_m1_trimmed_mean_log2cpm': {s: round(float(human_m1_mat11[si, gi]), 4) for si, s in enumerate(CANON_SUBCLASSES_11)},
    }

focal_audits = {
    'conserved_LAMP5_neurogliaform_GABBR1_GABBR2_low_ADORA1': {
        'LAMP5_combined_Mouse_ABC': {g: round(float(mouse_abc_mat11[s2i['LAMP5'], g2i[g]]), 4) for g in ('GABBR1', 'GABBR2', 'ADORA1', 'CHRM1', 'CHRNA7', 'KCNJ3', 'KCNJ6')},
        'LAMP5_pure_L1_NGFC_Mouse_ABC': {g: round(float(mouse_lamp5_pure[g2i[g]]), 4) for g in ('GABBR1', 'GABBR2', 'ADORA1', 'CHRM1', 'CHRNA7', 'KCNJ3', 'KCNJ6')},
        'LAMP5_combined_Human_MTG_SEAAD': {g: round(float(human_mtg_mat11[s2i['LAMP5'], g2i[g]]), 4) for g in ('GABBR1', 'GABBR2', 'ADORA1', 'CHRM1', 'CHRNA7', 'KCNJ3', 'KCNJ6')},
        'LAMP5_pure_L1_NGFC_Human_MTG_SEAAD': {g: round(float(human_mtg_lamp5_pure[g2i[g]]), 4) for g in ('GABBR1', 'GABBR2', 'ADORA1', 'CHRM1', 'CHRNA7', 'KCNJ3', 'KCNJ6')},
        'LAMP5_Human_M1': {g: round(float(human_m1_mat11[s2i['LAMP5'], g2i[g]]), 4) for g in ('GABBR1', 'GABBR2', 'ADORA1', 'CHRM1', 'CHRNA7', 'KCNJ3', 'KCNJ6')},
    },
    'conserved_SST_CHODL_sleep_neuron_extreme_CHRM2_low_ADORA1': {
        'Mouse_ABC': {g: round(float(mouse_abc_mat11[s2i['SST_CHODL'], g2i[g]]), 4) for g in ('CHRM2', 'ADORA1', 'HTR1A', 'SSTR1', 'SSTR2', 'GABBR1', 'GABBR2')},
        'Human_MTG_SEAAD': {g: round(float(human_mtg_mat11[s2i['SST_CHODL'], g2i[g]]), 4) for g in ('CHRM2', 'ADORA1', 'HTR1A', 'SSTR1', 'SSTR2', 'GABBR1', 'GABBR2')},
        'Human_MTG_pct_gt0': {g: round(float(human_mtg_pct_gt0_11[s2i['SST_CHODL'], g2i[g]]), 2) for g in ('CHRM2', 'ADORA1', 'HTR1A', 'SSTR1', 'SSTR2', 'GABBR1', 'GABBR2')},
        'Human_M1': {g: round(float(human_m1_mat11[s2i['SST_CHODL'], g2i[g]]), 4) for g in ('CHRM2', 'ADORA1', 'HTR1A', 'SSTR1', 'SSTR2', 'GABBR1', 'GABBR2')},
    },
    'conserved_pyramidal_ADORA1_KCNJ6_GIRK2_SSTR2_GABBR': {
        sc: {
            'Mouse_ABC': {g: round(float(mouse_abc_mat11[s2i[sc], g2i[g]]), 4) for g in ('ADORA1', 'KCNJ6', 'KCNJ3', 'SSTR2', 'GABBR1', 'GABBR2', 'CHRM1', 'HCN1')},
            'Human_MTG_SEAAD': {g: round(float(human_mtg_mat11[s2i[sc], g2i[g]]), 4) for g in ('ADORA1', 'KCNJ6', 'KCNJ3', 'SSTR2', 'GABBR1', 'GABBR2', 'CHRM1', 'HCN1')},
            'Human_M1': {g: round(float(human_m1_mat11[s2i[sc], g2i[g]]), 4) for g in ('ADORA1', 'KCNJ6', 'KCNJ3', 'SSTR2', 'GABBR1', 'GABBR2', 'CHRM1', 'HCN1')},
        } for sc in ('L2/3_IT', 'L5_IT', 'L5_ET')
    },
    'divergent_or_broken_genes_exact_profiles': {
        'HTR3A': gene_profile_across_species('HTR3A'),
        'HCN1': gene_profile_across_species('HCN1'),
        'HCN2': gene_profile_across_species('HCN2'),
        'CHRNA4': gene_profile_across_species('CHRNA4'),
        'ADRA1B': gene_profile_across_species('ADRA1B'),
        'HTR2C': gene_profile_across_species('HTR2C'),
        'VIPR2': gene_profile_across_species('VIPR2'),
    },
    'all_divergent_genes_r_lt_0p25_in_MTG_vs_Mouse': [
        {'gene': g, **per_gene_corr[g]} for g in GENES46 if per_gene_corr[g]['mtg_vs_mouse_pearson_r'] < 0.25
    ],
}

# Full 11 x 46 matrices as clean dictionaries
def mat_to_dict(mat):
    return {sc: {GENES46[gi]: round(float(mat[si, gi]), 4) for gi in range(46)} for si, sc in enumerate(CANON_SUBCLASSES_11)}

out_v3 = {
    'genes_46_list': GENES46,
    'subclasses_11_list': CANON_SUBCLASSES_11,
    'global_ortholog_matrix_correlations': {
        '9subclass_x_46genes_414entries': {
            'Human_MTG_SEAAD_vs_Mouse_ABC_WMB10X': corr_stats_2000perm(mouse_m9, mtg_m9),
            'Human_M1_10x_vs_Mouse_ABC_WMB10X': corr_stats_2000perm(mouse_m9, m1_m9),
            'Human_MTG_SEAAD_vs_Human_M1_10x': corr_stats_2000perm(mtg_m9, m1_m9),
            'Without_HTR3A_and_HCN1_44genes_MTG_vs_Mouse': corr_stats_2000perm(
                mouse_m9[:, [i for i, g in enumerate(GENES46) if g not in ('HTR3A', 'HCN1')]],
                mtg_m9[:, [i for i, g in enumerate(GENES46) if g not in ('HTR3A', 'HCN1')]],
            ),
        },
        '11subclass_x_46genes_506entries': {
            'Human_MTG_SEAAD_vs_Mouse_ABC_WMB10X': corr_stats_2000perm(mouse_abc_mat11, human_mtg_mat11),
            'Human_M1_10x_vs_Mouse_ABC_WMB10X': corr_stats_2000perm(mouse_abc_mat11, human_m1_mat11),
            'Human_MTG_SEAAD_vs_Human_M1_10x': corr_stats_2000perm(human_mtg_mat11, human_m1_mat11),
        },
    },
    'per_subclass_46gene_correlations': per_subclass_corr,
    'per_gene_11subclass_correlations': per_gene_corr,
    'focal_biological_conservation_and_divergence_audit': focal_audits,
    'full_expression_matrices_log2cpm1': {
        'Mouse_ABC_WMB10X': mat_to_dict(mouse_abc_mat11),
        'Human_MTG_SEAAD': mat_to_dict(human_mtg_mat11),
        'Human_M1_10x_TrimmedMeans': mat_to_dict(human_m1_mat11),
        'Human_MTG_SEAAD_PctCells_Expressing_gt0': mat_to_dict(human_mtg_pct_gt0_11),
    },
}

with open('/var/tmp/paper1_wave11/v3_allen_orthologs.json', 'w') as f:
    json.dump(out_v3, f, indent=2)

print('V3 DONE in', round(time.time() - t0, 2), 's', flush=True)
print('=== GLOBAL ORTHOLOG CORRELATIONS ===')
print(json.dumps(out_v3['global_ortholog_matrix_correlations'], indent=2))
print('=== PER-SUBCLASS CORRELATIONS ===')
print(json.dumps(per_subclass_corr, indent=2))
print('=== FOCAL CONSERVATION & DIVERGENCE (HTR3A / HCN1 / LAMP5 / SST CHODL / ADORA1-KCNJ6) ===')
print(json.dumps(focal_audits, indent=2))
